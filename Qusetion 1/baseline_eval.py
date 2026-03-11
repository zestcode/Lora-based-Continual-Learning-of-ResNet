"""
baseline_eval.py

在 test.csv（ILSVRC2012_img_val 全部）上评估纯预训练 ResNet50，
输出 Overall Top-1 / Top-5 准确率，以及猫科 13 类的准确率和逐类明细。

运行：
  python baseline_eval.py
"""

import os
from pathlib import Path

os.environ["TORCHDYNAMO_DISABLE"] = "1"

import pandas as pd
from PIL import Image
import torch
import torch._dynamo
torch._dynamo.disable()
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from torchvision.models import resnet50, ResNet50_Weights

BASE_DIR    = Path(__file__).parent
TEST_CSV    = BASE_DIR / "test.csv"
BATCH_SIZE  = 64
NUM_WORKERS = 4
DEVICE      = torch.device("cuda" if torch.cuda.is_available() else "cpu")

CAT_INDICES = list(range(281, 294))
CAT_NAMES   = {
    281: "tabby cat",
    282: "tiger cat",
    283: "Persian cat",
    284: "Siamese cat",
    285: "Egyptian cat",
    286: "cougar",
    287: "lynx",
    288: "leopard",
    289: "snow leopard",
    290: "jaguar",
    291: "lion",
    292: "tiger",
    293: "cheetah",
}


class CSVDataset(Dataset):
    def __init__(self, csv_path, base_dir, transform=None):
        self.df        = pd.read_csv(csv_path)
        self.base_dir  = base_dir
        self.transform = transform
        # 兼容两种列名：旧格式用 "label"，新格式用 "pytorch_label"
        self.label_col = "pytorch_label" if "pytorch_label" in self.df.columns else "label"

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row   = self.df.iloc[idx]
        img   = Image.open(self.base_dir / row["path"]).convert("RGB")
        label = int(row[self.label_col])
        if self.transform:
            img = self.transform(img)
        return img, label


def main():
    print(f"Device: {DEVICE}")
    if DEVICE.type == "cuda":
        print(f"GPU:  {torch.cuda.get_device_name(0)}")

    eval_tf = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    test_ds     = CSVDataset(TEST_CSV, BASE_DIR, eval_tf)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False,
                             num_workers=NUM_WORKERS)
    print(f"Test 样本数: {len(test_ds):,}\n")

    model = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2)
    model = model.to(DEVICE)
    model.eval()
    print("权重: ResNet50 IMAGENET1K_V2 (Top-1 80.86%)\n")

    cat_t = torch.tensor(CAT_INDICES, device=DEVICE)

    # 逐类统计：correct[label], total[label]
    per_class_correct = torch.zeros(1000, dtype=torch.long)
    per_class_total   = torch.zeros(1000, dtype=torch.long)

    top1_correct = 0
    top5_correct = 0
    total        = 0

    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = model(images)   # (B, 1000)

            # Top-1
            preds_top1 = outputs.argmax(dim=1)
            top1_correct += (preds_top1 == labels).sum().item()

            # Top-5
            preds_top5 = outputs.topk(5, dim=1).indices   # (B, 5)
            top5_correct += (preds_top5 == labels.unsqueeze(1)).any(dim=1).sum().item()

            total += labels.size(0)

            # 逐类统计（CPU）
            for pred, gt in zip(preds_top1.cpu(), labels.cpu()):
                per_class_total[gt] += 1
                if pred == gt:
                    per_class_correct[gt] += 1

    # ── 汇总 ──────────────────────────────────────────────────────────────────
    overall_top1 = top1_correct / total
    overall_top5 = top5_correct / total

    cat_correct = per_class_correct[CAT_INDICES].sum().item()
    cat_total   = per_class_total[CAT_INDICES].sum().item()
    cat_acc     = cat_correct / cat_total if cat_total > 0 else float("nan")

    print(f"{'─'*45}")
    print(f"  Overall  Top-1 Acc : {overall_top1*100:6.2f}%  ({top1_correct}/{total})")
    print(f"  Overall  Top-5 Acc : {overall_top5*100:6.2f}%  ({top5_correct}/{total})")
    print(f"  Cat (281-293) Acc  : {cat_acc*100:6.2f}%  ({cat_correct}/{cat_total})")
    print(f"{'─'*45}\n")

    print("逐类准确率（猫科 13 类）:")
    print(f"  {'Label':>5}  {'Class':<30}  {'Acc':>7}  {'Correct/Total'}")
    print(f"  {'─'*60}")
    for idx in CAT_INDICES:
        n_correct = per_class_correct[idx].item()
        n_total   = per_class_total[idx].item()
        acc       = n_correct / n_total if n_total > 0 else float("nan")
        print(f"  {idx:>5}  {CAT_NAMES[idx]:<30}  {acc*100:6.2f}%  {n_correct}/{n_total}")


if __name__ == "__main__":
    main()
