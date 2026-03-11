"""
eval_lora.py
============
验证 LoRA 权重是否经过有效训练。

对每个 LoRA 目标模块（layer3/layer4 的 9 个 conv2）打印：

  lora_A  : ||A_trained - A_init|| / ||A_init||
              Kaiming 初始化，相对变化率越大说明训练越充分。

  lora_B  : ||B_trained||
              零初始化，绝对范数即等于变化量。

  ΔW      : ||B_trained @ A_trained × (α/r)||
              等效权重更新的 Frobenius 范数。

  ΔW/W    : ||ΔW|| / ||W_conv||
              相对于冻结原始卷积权重的比例，衡量更新强度。

运行：
  python eval_lora.py --ckpt checkpoints/bs64_lr5e-04.pth
  python eval_lora.py --ckpt checkpoints/bs64_lr5e-04.pth --verbose
"""

import argparse
import os
import sys
from pathlib import Path

os.environ["TORCHDYNAMO_DISABLE"] = "1"
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.path.insert(0, str(Path(__file__).parent))

import torch
import torch.nn as nn
from torchvision.models import resnet50, ResNet50_Weights

# ── 与 config 一致的 LoRA 超参（内联，保持脚本独立）──────────────────────────
LORA_R       = 8
LORA_ALPHA   = 16
LORA_DROPOUT = 0.05
LORA_SCALE   = LORA_ALPHA / LORA_R          # 1/r 缩放因子 = 2.0
LORA_TARGET_MODULES = (
    [f"layer3.{b}.conv2" for b in range(6)] +
    [f"layer4.{b}.conv2" for b in range(3)]
)


# ── 模型构建 ──────────────────────────────────────────────────────────────────

def _build_fresh_lora() -> nn.Module:
    """返回仅注入 LoRA、未加载任何 checkpoint 的初始模型（随机 lora_A，零 lora_B）。"""
    try:
        from peft import LoraConfig, get_peft_model
    except ImportError:
        raise ImportError("请先安装 peft：pip install peft>=0.6.0")

    backbone = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2)
    lora_cfg = LoraConfig(
        r=LORA_R, lora_alpha=LORA_ALPHA, lora_dropout=LORA_DROPOUT,
        target_modules=LORA_TARGET_MODULES, bias="none",
    )
    return get_peft_model(backbone, lora_cfg)


def _build_trained_lora(ckpt_path: Path) -> nn.Module:
    """加载 checkpoint 权重的 LoRA 模型。"""
    model = _build_fresh_lora()
    state = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    return model


# ── 权重分析 ──────────────────────────────────────────────────────────────────

def _get_lora_pairs(model: nn.Module) -> dict[str, dict]:
    """
    返回 {module_key: {"lora_A": tensor, "lora_B": tensor}} 字典。
    module_key 形如 "layer3.0.conv2"。
    """
    pairs: dict[str, dict] = {}
    for name, param in model.named_parameters():
        if "lora_A" in name:
            key = _extract_module_key(name)
            pairs.setdefault(key, {})["lora_A"] = param.detach().float()
        elif "lora_B" in name:
            key = _extract_module_key(name)
            pairs.setdefault(key, {})["lora_B"] = param.detach().float()
    return pairs


def _extract_module_key(param_name: str) -> str:
    """
    从参数名提取模块标识符，例如：
      "base_model.model.layer3.0.conv2.lora_A.default.weight" -> "layer3.0.conv2"
    """
    for target in LORA_TARGET_MODULES:
        if target in param_name:
            return target
    # fallback：截取 lora_ 之前的部分
    parts = param_name.split(".")
    for i, p in enumerate(parts):
        if p.startswith("lora_"):
            return ".".join(parts[max(0, i-3):i])
    return param_name


def _get_conv_weight(model: nn.Module, module_key: str) -> torch.Tensor | None:
    """
    提取原始冻结卷积权重。peft 将其存放在
      model.base_model.model.<module_key>.base_layer.weight  (新版)
    或  model.base_model.model.<module_key>.weight            (旧版)
    """
    for name, param in model.named_parameters():
        if "lora_" in name:
            continue
        if module_key in name and name.endswith(".weight"):
            return param.detach().float()
    return None


def analyze(ckpt_path: Path, verbose: bool = False) -> None:
    print(f"\nCheckpoint : {ckpt_path}")
    print(f"LoRA scale : α/r = {LORA_ALPHA}/{LORA_R} = {LORA_SCALE:.2f}\n")

    # 构建两个模型
    print("构建初始化 LoRA 模型（用于对比基准）...")
    model_init    = _build_fresh_lora()
    print("加载 checkpoint LoRA 模型...")
    model_trained = _build_trained_lora(ckpt_path)
    print()

    init_pairs    = _get_lora_pairs(model_init)
    trained_pairs = _get_lora_pairs(model_trained)

    W = 88
    print("=" * W)
    print("  LoRA 权重变化分析（Frobenius Norm）")
    print("=" * W)
    fmt_hdr = (
        f"  {'模块':<22} "
        f"{'A_Δ/A_init':>10} "
        f"{'B_norm':>8} "
        f"{'||ΔW||':>10} "
        f"{'ΔW/W_conv':>10} "
        f"{'已更新?':>6}"
    )
    print(fmt_hdr)
    print("-" * W)

    any_untrained = False

    for key in LORA_TARGET_MODULES:
        if key not in trained_pairs or key not in init_pairs:
            print(f"  {key:<22}  [参数未找到，跳过]")
            continue

        A_init    = init_pairs[key]["lora_A"]
        B_init    = init_pairs[key]["lora_B"]
        A_trained = trained_pairs[key]["lora_A"]
        B_trained = trained_pairs[key]["lora_B"]

        # lora_A 变化率
        norm_A_init  = A_init.norm().item()
        delta_A_norm = (A_trained - A_init).norm().item()
        ratio_A      = delta_A_norm / norm_A_init if norm_A_init > 1e-12 else float("nan")

        # lora_B 范数（初始为 0）
        norm_B = B_trained.norm().item()

        # 等效权重更新 ΔW = B @ A × scale
        A_flat = A_trained.view(LORA_R, -1)          # (r, in*kH*kW)
        B_flat = B_trained.view(-1, LORA_R)           # (out, r)
        delta_W = (B_flat @ A_flat) * LORA_SCALE      # (out, in*kH*kW)
        norm_delta_W = delta_W.norm().item()

        # 原始卷积权重范数
        W_conv = _get_conv_weight(model_trained, key)
        if W_conv is not None:
            norm_W_conv = W_conv.norm().item()
            ratio_dW_W  = norm_delta_W / norm_W_conv if norm_W_conv > 1e-12 else float("nan")
            ratio_str   = f"{ratio_dW_W:>10.5f}"
        else:
            ratio_str   = f"{'N/A':>10}"

        # 判断是否有效更新（B 非零且 A 有变化）
        updated = norm_B > 1e-6 and ratio_A > 1e-4
        flag    = "  ✓" if updated else "  ✗"
        if not updated:
            any_untrained = True

        print(
            f"  {key:<22} "
            f"{ratio_A:>10.5f} "
            f"{norm_B:>8.5f} "
            f"{norm_delta_W:>10.6f} "
            f"{ratio_str} "
            f"{flag}"
        )

        if verbose:
            # 打印 A、B 的完整 shape 和 norm
            print(
                f"    lora_A shape={list(A_trained.shape)}  "
                f"||A_init||={norm_A_init:.5f}  "
                f"||A_trained||={A_trained.norm().item():.5f}  "
                f"||A_Δ||={delta_A_norm:.5f}"
            )
            print(
                f"    lora_B shape={list(B_trained.shape)}  "
                f"||B_init||={B_init.norm().item():.7f}  "
                f"||B_trained||={norm_B:.5f}"
            )

    print("=" * W)

    # 汇总
    print()
    all_pairs = [(k, trained_pairs[k], init_pairs[k]) for k in LORA_TARGET_MODULES
                 if k in trained_pairs and k in init_pairs]

    all_A_ratios  = []
    all_B_norms   = []
    all_dW_norms  = []

    for key, tp, ip in all_pairs:
        A_flat    = tp["lora_A"].view(LORA_R, -1)
        B_flat    = tp["lora_B"].view(-1, LORA_R)
        dW        = (B_flat @ A_flat) * LORA_SCALE
        n_A_init  = ip["lora_A"].norm().item()
        d_A       = (tp["lora_A"] - ip["lora_A"]).norm().item()
        all_A_ratios.append(d_A / n_A_init if n_A_init > 1e-12 else 0.0)
        all_B_norms.append(tp["lora_B"].norm().item())
        all_dW_norms.append(dW.norm().item())

    print(f"  汇总 (9 个模块均值):")
    print(f"    A_Δ/A_init  均值 = {sum(all_A_ratios)/len(all_A_ratios):.5f}")
    print(f"    B_norm      均值 = {sum(all_B_norms)/len(all_B_norms):.5f}")
    print(f"    ||ΔW||      均值 = {sum(all_dW_norms)/len(all_dW_norms):.6f}")

    if any_untrained:
        print("\n  ⚠  部分模块未检测到有效更新，请检查训练是否正常运行。")
    else:
        print("\n  ✓  所有 LoRA 模块均检测到有效权重更新。")
    print()


# ── 入口 ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="LoRA 权重变化诊断工具")
    parser.add_argument(
        "--ckpt", type=str, default=None,
        help="checkpoint 路径（.pth）。不指定时自动查找 checkpoints/ 目录下最新的文件。",
    )
    parser.add_argument(
        "--verbose", action="store_true",
        help="打印每个模块的详细 shape 和范数信息",
    )
    args = parser.parse_args()

    if args.ckpt:
        ckpt_path = Path(args.ckpt)
    else:
        ckpt_dir = Path(__file__).parent / "checkpoints"
        # 排除 _final 和 _log 文件，优先选 best checkpoint
        candidates = [
            p for p in ckpt_dir.glob("*.pth")
            if "_final" not in p.name
        ]
        if not candidates:
            candidates = list(ckpt_dir.glob("*.pth"))
        if not candidates:
            raise FileNotFoundError(
                "未找到任何 .pth 文件。请先运行训练，或通过 --ckpt 指定路径。"
            )
        ckpt_path = max(candidates, key=lambda p: p.stat().st_mtime)
        print(f"[auto] 使用最新 checkpoint: {ckpt_path.name}")

    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint 不存在: {ckpt_path}")

    analyze(ckpt_path, verbose=args.verbose)


if __name__ == "__main__":
    import multiprocessing
    multiprocessing.freeze_support()
    main()
