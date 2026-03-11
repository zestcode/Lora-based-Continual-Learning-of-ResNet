"""
test_all.py
===========
在 ILSVRC2012_img_val（test.csv，50 000 张，每类 50 张）上
并排对比预训练 ResNet50 基准线与 LoRA 微调模型的性能。

指标（真实数据，无投影加权）：
  Overall_Acc      : Top-1 整体准确率
  Cat_Acc          : 猫科 13 类（281-293）准确率
  Non_Cat_Acc      : 非猫科准确率
  Cat_Precision    : 猫科预测精确率
  Cat_Recall       : 猫科召回率
  Cat_F1           : 猫科 F1
  逐类明细          : 猫科 13 个类各自准确率

LoRA checkpoint 查找顺序：
  1. --ckpt 命令行参数
  2. results_summary.csv 中 projected_acc 最高的一行
  3. checkpoints/ 目录下按修改时间最新的 .pth

运行：
  python test_all.py
  python test_all.py --ckpt checkpoints/bs64_lr5e-04.pth
"""

import argparse
import csv
import json
import os
import sys
from pathlib import Path

os.environ["TORCHDYNAMO_DISABLE"] = "1"
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import torch
import torch._dynamo
torch._dynamo.disable()

import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from torchvision.models import resnet50, ResNet50_Weights
from PIL import Image

# ── 路径与常量（直接内联，test_all.py 独立运行）──────────────────────────────
BASE_DIR       = Path(__file__).parent
TEST_CSV       = BASE_DIR / "test.csv"
RESULTS_CSV    = BASE_DIR / "results_summary.csv"
CHECKPOINT_DIR  = BASE_DIR / "checkpoints"
BASELINE_CACHE  = BASE_DIR / "baseline_cache.json"

CAT_LABELS = list(range(281, 294))
CAT_NAMES  = {
    281: "tabby cat",       282: "tiger cat",      283: "Persian cat",
    284: "Siamese cat",     285: "Egyptian cat",   286: "cougar",
    287: "lynx",            288: "leopard",        289: "snow leopard",
    290: "jaguar",          291: "lion",           292: "tiger",
    293: "cheetah",
}
NUM_CLASSES  = 1000
BATCH_SIZE   = 256
NUM_WORKERS  = 4
DEVICE       = torch.device("cuda" if torch.cuda.is_available() else "cpu")
PIN_MEMORY   = DEVICE.type == "cuda"

_IMAGENET_MEAN = [0.485, 0.456, 0.406]
_IMAGENET_STD  = [0.229, 0.224, 0.225]


# ── Dataset ───────────────────────────────────────────────────────────────────

class TestDataset(Dataset):
    def __init__(self, csv_path: Path, base_dir: Path, transform):
        self.df        = list(csv.DictReader(open(csv_path, encoding="utf-8")))
        self.base_dir  = base_dir
        self.transform = transform
        # 兼容 label / pytorch_label 两种列名
        self._label_col = (
            "pytorch_label" if "pytorch_label" in self.df[0] else "label"
        )

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row   = self.df[idx]
        img   = Image.open(self.base_dir / row["path"]).convert("RGB")
        label = int(row[self._label_col])
        return self.transform(img), label


# ── 指标计算 ──────────────────────────────────────────────────────────────────

def compute_metrics(
    all_preds:  list,
    all_labels: list,
) -> dict:
    """纯函数：真实计数，无任何先验加权。"""
    preds  = torch.tensor(all_preds,  dtype=torch.long)
    labels = torch.tensor(all_labels, dtype=torch.long)

    cat_t        = torch.tensor(CAT_LABELS, dtype=torch.long)
    label_is_cat = torch.isin(labels, cat_t)
    pred_is_cat  = torch.isin(preds,  cat_t)
    correct      = preds == labels

    n_total  = len(labels)
    n_cat    = label_is_cat.sum().item()
    n_noncat = n_total - n_cat

    overall_acc  = correct.sum().item() / n_total
    cat_acc      = (correct & label_is_cat).sum().item()  / n_cat    if n_cat    else float("nan")
    noncat_acc   = (correct & ~label_is_cat).sum().item() / n_noncat if n_noncat else float("nan")

    tp = (label_is_cat  &  pred_is_cat).sum().item()
    fp = (~label_is_cat &  pred_is_cat).sum().item()
    fn = (label_is_cat  & ~pred_is_cat).sum().item()

    precision = tp / (tp + fp) if (tp + fp) > 0 else float("nan")
    recall    = tp / (tp + fn) if (tp + fn) > 0 else float("nan")
    f1 = (
        2 * precision * recall / (precision + recall)
        if (precision == precision and recall == recall and (precision + recall) > 0)
        else float("nan")
    )

    # 逐类猫科准确率
    per_class: dict[int, dict] = {}
    for lbl in CAT_LABELS:
        mask = labels == lbl
        n    = mask.sum().item()
        acc  = (correct & mask).sum().item() / n if n > 0 else float("nan")
        per_class[lbl] = {"acc": acc, "n": n}

    return {
        "overall_acc":   overall_acc,
        "cat_acc":       cat_acc,
        "noncat_acc":    noncat_acc,
        "cat_precision": precision,
        "cat_recall":    recall,
        "cat_f1":        f1,
        "n_cat":         n_cat,
        "n_noncat":      n_noncat,
        "per_class":     per_class,
    }


# ── 推理 ──────────────────────────────────────────────────────────────────────

@torch.no_grad()
def run_inference(model: nn.Module, loader: DataLoader) -> tuple[list, list]:
    """返回 (all_preds, all_labels)。"""
    model.eval()
    all_preds, all_labels = [], []

    for images, labels in loader:
        images = images.to(DEVICE, non_blocking=True)
        with torch.amp.autocast("cuda"):
            logits = model(images)
        preds = logits.argmax(dim=1)
        all_preds.extend(preds.cpu().tolist())
        all_labels.extend(labels.tolist())

    return all_preds, all_labels


# ── 模型构建 ──────────────────────────────────────────────────────────────────

def build_baseline() -> nn.Module:
    model = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2)
    return model.to(DEVICE)


def build_lora_from_ckpt(ckpt_path: Path) -> nn.Module:
    """重建 peft LoRA 模型结构，载入 checkpoint 权重。"""
    try:
        from peft import LoraConfig, get_peft_model
    except ImportError:
        raise ImportError("请先安装 peft：pip install peft>=0.6.0")

    LORA_TARGET_MODULES = (
        [f"layer3.{b}.conv2" for b in range(6)] +
        [f"layer4.{b}.conv2" for b in range(3)]
    )
    backbone = resnet50(weights=None)                    # 权重从 ckpt 恢复，不重复下载
    backbone.fc = nn.Linear(2048, NUM_CLASSES)

    lora_cfg = LoraConfig(
        r=8, lora_alpha=16, lora_dropout=0.05,
        target_modules=LORA_TARGET_MODULES,
        bias="none",
    )
    model = get_peft_model(backbone, lora_cfg)

    # 解冻 FC（与训练时一致）
    for param in model.base_model.model.fc.parameters():
        param.requires_grad = True

    state = torch.load(ckpt_path, map_location=DEVICE, weights_only=True)
    model.load_state_dict(state)
    return model.to(DEVICE)


# ── checkpoint 自动查找 ────────────────────────────────────────────────────────

def find_best_ckpt(cli_ckpt: str | None) -> Path:
    # 1. 命令行显式指定
    if cli_ckpt:
        p = Path(cli_ckpt)
        if not p.exists():
            raise FileNotFoundError(f"指定的 checkpoint 不存在: {p}")
        return p

    # 2. results_summary.csv 中 projected_acc 最高的行
    if RESULTS_CSV.exists():
        rows = list(csv.DictReader(open(RESULTS_CSV, encoding="utf-8")))
        if rows:
            best = max(rows, key=lambda r: float(r.get("projected_acc", -1)))
            ckpt = Path(best["ckpt"])
            if ckpt.exists():
                print(f"[auto] 使用 results_summary.csv 最优 checkpoint: {ckpt.name}")
                print(f"       (batch_size={best['batch_size']}, lr={best['lr']}, "
                      f"projected_acc={float(best['projected_acc']):.4f})")
                return ckpt

    # 3. checkpoints/ 目录下最新的 .pth
    ckpts = sorted(CHECKPOINT_DIR.glob("*.pth"), key=lambda p: p.stat().st_mtime)
    if ckpts:
        ckpt = ckpts[-1]
        print(f"[auto] 使用最新 checkpoint: {ckpt.name}")
        return ckpt

    raise FileNotFoundError(
        "未找到 LoRA checkpoint。\n"
        "请先运行 python main.py，或通过 --ckpt 指定路径。"
    )


# ── 打印函数 ───────────────────────────────────────────────────────────────────

def print_comparison(baseline: dict, lora: dict, ckpt_name: str) -> None:
    def pct(v, w=7):
        return f"{v*100:{w}.2f}%" if v == v else f"{'N/A':>{w}}"

    def delta(a, b, w=8):
        if a != a or b != b:
            return f"{'N/A':>{w}}"
        d = (b - a) * 100
        sign = "+" if d >= 0 else ""
        return f"{sign}{d:.2f}%".rjust(w)

    W = 72
    print()
    print("█" * W)
    print("  ResNet50 Baseline  vs  LoRA Fine-tuned")
    print(f"  Checkpoint: {ckpt_name}")
    print("█" * W)

    header = f"{'指标':<22} {'Baseline':>10} {'LoRA':>10} {'Delta':>10}"
    print(header)
    print("─" * W)

    rows = [
        ("Overall_Acc",    baseline["overall_acc"],   lora["overall_acc"]),
        ("Cat_Acc",        baseline["cat_acc"],        lora["cat_acc"]),
        ("Non_Cat_Acc",    baseline["noncat_acc"],     lora["noncat_acc"]),
        ("Cat_Precision",  baseline["cat_precision"],  lora["cat_precision"]),
        ("Cat_Recall",     baseline["cat_recall"],     lora["cat_recall"]),
        ("Cat_F1",         baseline["cat_f1"],         lora["cat_f1"]),
    ]
    for name, bv, lv in rows:
        print(f"  {name:<20} {pct(bv):>10} {pct(lv):>10} {delta(bv, lv):>10}")

    print("─" * W)
    print(f"  样本数: 总计 {baseline['n_cat']+baseline['n_noncat']:,}  "
          f"(猫科 {baseline['n_cat']:,}  非猫科 {baseline['n_noncat']:,})")

    # ── 逐类猫科明细 ──────────────────────────────────────────────────────────
    print()
    print("  猫科 13 类逐类准确率")
    print("─" * W)
    print(f"  {'Label':>5}  {'类别名称':<32}  {'Baseline':>9}  {'LoRA':>9}  {'Delta':>8}  {'N':>4}")
    print("  " + "─" * 68)
    for lbl in CAT_LABELS:
        bv = baseline["per_class"][lbl]["acc"]
        lv = lora["per_class"][lbl]["acc"]
        n  = baseline["per_class"][lbl]["n"]
        print(f"  {lbl:>5}  {CAT_NAMES[lbl]:<32}  "
              f"{pct(bv, 9)}  {pct(lv, 9)}  {delta(bv, lv, 8)}  {n:>4}")
    print("─" * W)

    # 猫科整体汇总行
    bcat = baseline["cat_acc"]
    lcat = lora["cat_acc"]
    print(f"  {'合计 (281-293)':<38}  "
          f"{pct(bcat, 9)}  {pct(lcat, 9)}  {delta(bcat, lcat, 8)}")
    print("█" * W)


# ── main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="ResNet50 Baseline vs LoRA on test set")
    parser.add_argument("--ckpt", type=str, default=None,
                        help="LoRA checkpoint 路径（.pth）")
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--force-baseline", action="store_true",
                        help="强制重新跑 baseline 推理（忽略已有缓存）")
    args = parser.parse_args()

    print(f"Device: {DEVICE}")
    if DEVICE.type == "cuda":
        print(f"GPU:    {torch.cuda.get_device_name(0)}")
    print()

    # ── DataLoader ────────────────────────────────────────────────────────────
    tf = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(_IMAGENET_MEAN, _IMAGENET_STD),
    ])
    test_ds     = TestDataset(TEST_CSV, BASE_DIR, tf)
    test_loader = DataLoader(
        test_ds, batch_size=args.batch_size, shuffle=False,
        num_workers=NUM_WORKERS, pin_memory=PIN_MEMORY,
    )
    print(f"Test set: {len(test_ds):,} 张  "
          f"(猫科 {sum(1 for r in test_ds.df if 281 <= int(r[test_ds._label_col]) <= 293):,} + "
          f"非猫科 {sum(1 for r in test_ds.df if not (281 <= int(r[test_ds._label_col]) <= 293)):,})\n")

    # ── Baseline ──────────────────────────────────────────────────────────────
    if not args.force_baseline and BASELINE_CACHE.exists():
        print(f"── 加载 Baseline 缓存（{BASELINE_CACHE.name}）──")
        raw = json.loads(BASELINE_CACHE.read_text(encoding="utf-8"))
        # per_class keys are stored as strings in JSON; convert back to int
        raw["per_class"] = {int(k): v for k, v in raw["per_class"].items()}
        metrics_b = raw
        print("   (跳过推理；使用 --force-baseline 可强制重新评估)\n")
    else:
        print("── 评估 Baseline（ResNet50 IMAGENET1K_V2）──")
        baseline_model = build_baseline()
        preds_b, labels_b = run_inference(baseline_model, test_loader)
        metrics_b = compute_metrics(preds_b, labels_b)
        BASELINE_CACHE.write_text(
            json.dumps(metrics_b, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(f"   缓存已保存至 {BASELINE_CACHE.name}\n")
        del baseline_model
        if DEVICE.type == "cuda":
            torch.cuda.empty_cache()
    print(f"   Overall={metrics_b['overall_acc']*100:.2f}%  "
          f"Cat={metrics_b['cat_acc']*100:.2f}%  "
          f"Non-Cat={metrics_b['noncat_acc']*100:.2f}%\n")

    # ── LoRA ──────────────────────────────────────────────────────────────────
    ckpt_path = find_best_ckpt(args.ckpt)
    print(f"\n── 评估 LoRA 模型（{ckpt_path.name}）──")
    lora_model = build_lora_from_ckpt(ckpt_path)
    preds_l, labels_l = run_inference(lora_model, test_loader)
    metrics_l = compute_metrics(preds_l, labels_l)
    print(f"   Overall={metrics_l['overall_acc']*100:.2f}%  "
          f"Cat={metrics_l['cat_acc']*100:.2f}%  "
          f"Non-Cat={metrics_l['noncat_acc']*100:.2f}%\n")
    del lora_model

    # ── 对比表 ────────────────────────────────────────────────────────────────
    print_comparison(metrics_b, metrics_l, ckpt_path.name)


if __name__ == "__main__":
    import multiprocessing
    multiprocessing.freeze_support()
    main()
