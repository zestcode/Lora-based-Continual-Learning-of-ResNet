"""
model/lora_resnet.py

build_lora_model()
------------------
构建 peft LoRA 微调版 ResNet-50：

  1. 加载预训练 ResNet50（IMAGENET1K_V2 权重），FC 输出保持 1000 类。
  2. 使用 peft LoraConfig 将 LoRA 注入 layer3 / layer4 的所有 conv2（3×3 卷积）。
     layer3: 6 个 Bottleneck → 6 × conv2
     layer4: 3 个 Bottleneck → 3 × conv2
     合计 9 个目标模块，超参 r=8, alpha=16, dropout=0.05。
  3. peft 默认冻结全部非 LoRA 参数；FC 层保持冻结，仅 LoRA A/B 参与梯度更新。

梯度策略汇总：
  layer1 / layer2（全部参数）    → requires_grad = False
  layer3 / layer4 非 LoRA 权重  → requires_grad = False
  layer3 / layer4 LoRA A / B    → requires_grad = True
  fc.weight / fc.bias           → requires_grad = False

可训练参数估算（r=8）：
  LoRA：9 × (in_ch × r + r × out_ch) ≈ 245 K
  FC  ：冻结（0 可训练参数）
  合计 ≈ 245 K（占 ResNet50 总参数 ~25 M 的 ~1%）
"""

from pathlib import Path
import sys
import types

sys.path.insert(0, str(Path(__file__).parent.parent))

import torch.nn as nn
from torchvision.models import resnet50, ResNet50_Weights

from config import (
    LORA_R, LORA_ALPHA, LORA_DROPOUT,
    LORA_TARGET_MODULES, NUM_CLASSES,
)


def build_lora_model() -> nn.Module:
    """
    返回配置好梯度策略、可直接 .to(device) 并参与训练的 peft LoRA 模型。

    Raises
    ------
    ImportError
        若 peft 未安装，提示安装命令。
    AssertionError
        若 backbone FC 输出维度与 NUM_CLASSES 不符。
    """
    try:
        from peft import LoraConfig, get_peft_model
    except ImportError:
        raise ImportError(
            "缺少 peft 库。请运行：\n"
            "  pip install peft>=0.6.0\n"
            "安装后重试。"
        )

    # ── Step 1: 加载预训练 backbone ───────────────────────────────────────────
    backbone = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2)
    assert backbone.fc.out_features == NUM_CLASSES, (
        f"FC 输出 {backbone.fc.out_features} ≠ NUM_CLASSES {NUM_CLASSES}"
    )

    # ── Step 2: peft LoRA 注入（自动冻结所有非 LoRA 参数）────────────────────
    lora_cfg = LoraConfig(
        r=LORA_R,
        lora_alpha=LORA_ALPHA,
        lora_dropout=LORA_DROPOUT,
        target_modules=LORA_TARGET_MODULES,
        bias="none",
        # task_type 不设置：peft 会根据模型结构自动处理
    )
    model = get_peft_model(backbone, lora_cfg)

    # ── Step 3: 注入 frozen-BN eval patch ────────────────────────────────────
    # FC 层保持 peft 默认冻结状态（requires_grad=False），仅 LoRA A/B 可训练。
    # 冻结层的 BN 即使 requires_grad=False，在 training 模式下仍会用当前
    # mini-batch 更新 running_mean / running_var（buffer，不受 requires_grad 控制）。
    # 用 3000 张猫科特定图片更新这些统计量会破坏原始 ImageNet 全局分布。
    # 解决方案：monkey-patch model.train()，调用后把冻结的 BN 强制置回 eval()。
    _patch_frozen_bn(model)

    # ── 打印参数统计 ──────────────────────────────────────────────────────────
    _print_param_summary(model)

    return model


def _patch_frozen_bn(model: nn.Module) -> None:
    """
    Monkey-patch model.train() 使冻结 BN 层始终保持 eval 模式。

    原理：
      BN 的 running_mean / running_var 是 buffer（非 parameter），
      requires_grad=False 并不能阻止它们在 training 模式下被 mini-batch 更新。
      覆写 train() 后，每次切换到训练模式时自动把冻结 BN 拨回 eval()。

    判断标准：BN 自身的 affine 参数（weight / bias）全部 requires_grad=False，
    则该 BN 的统计量不应被当前 mini-batch 更新。
    """
    _orig_train = model.__class__.train   # 指向 nn.Module.train 或 PeftModel.train

    def _frozen_bn_train(self, mode: bool = True):
        _orig_train(self, mode)
        if mode:
            for m in self.modules():
                if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)):
                    # recurse=False：只检查 BN 自身的 weight/bias，不递归子模块
                    own_params = list(m.parameters(recurse=False))
                    all_frozen = (
                        len(own_params) == 0
                        or all(not p.requires_grad for p in own_params)
                    )
                    if all_frozen:
                        m.eval()
        return self

    model.train = types.MethodType(_frozen_bn_train, model)


def get_trainable_params(model: nn.Module) -> list:
    """返回所有 requires_grad=True 的参数列表（供优化器使用）。"""
    return [p for p in model.parameters() if p.requires_grad]


def _print_param_summary(model: nn.Module) -> None:
    """打印参数统计：总数、可训练数、各模块可训练数明细。"""
    total_params     = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    # 分组统计
    lora_params = sum(
        p.numel() for n, p in model.named_parameters()
        if p.requires_grad and "lora_" in n
    )
    fc_params = sum(
        p.numel() for n, p in model.named_parameters()
        if p.requires_grad and ".fc." in n or n.endswith("fc.weight") or n.endswith("fc.bias")
    )

    print("=" * 55)
    print("  LoRA ResNet50 参数统计")
    print("=" * 55)
    print(f"  总参数:         {total_params:>12,}")
    print(f"  可训练参数:     {trainable_params:>12,}  "
          f"({100 * trainable_params / total_params:.1f}%)")
    print(f"    ├─ LoRA A/B:  {lora_params:>12,}")
    print(f"    └─ FC layer:  {fc_params:>12,}")
    print(f"  冻结参数:       {total_params - trainable_params:>12,}")
    print("=" * 55)
    print(f"  LoRA 目标模块 ({len(LORA_TARGET_MODULES)} 个):")
    for name in LORA_TARGET_MODULES:
        print(f"    • {name}")
    print("=" * 55)
