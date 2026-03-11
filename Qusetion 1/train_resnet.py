"""
train_resnet.py

使用 train.csv / val.csv / test.csv 对预训练 ResNet50 进行 continue training。
LoRA adapter 接入 FC 层，仅对猫科 13 个类（label 281-293）的 logits 叠加低秩更新。

架构：
  ResNet50 backbone（全部冻结）
  fc: Linear(2048, 1000)（冻结）
  LoRA: feats(2048) → A(2048→rank) → B(rank→13) → 叠加到 logits[:, 281:294]

运行：
  python train_resnet.py
"""

import math
import os
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

# 禁用 torch.compile / dynamo（Windows 不兼容）
os.environ["TORCHDYNAMO_DISABLE"] = "1"

import pandas as pd
from PIL import Image
import torch
import torch._dynamo
torch._dynamo.disable()
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from torchvision.models import resnet50, ResNet50_Weights

# ── 配置 ──────────────────────────────────────────────────────────────────────
BASE_DIR    = Path(__file__).parent
TRAIN_CSV   = BASE_DIR / "train.csv"
VAL_CSV     = BASE_DIR / "val.csv"
TEST_CSV    = BASE_DIR / "test.csv"

LORA_RANK   = 8
BATCH_SIZE  = 64
NUM_EPOCHS  = 20
LR          = 1e-3
NUM_WORKERS = 4
DEVICE      = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SAVE_PATH   = BASE_DIR / "resnet50_lora_cat.pth"

# 猫科 13 类在 1000 类输出中的 0-indexed 位置（281~293）
CAT_INDICES   = list(range(281, 294))
CAT_INDICES_T = torch.tensor(CAT_INDICES)


# ── Dataset ───────────────────────────────────────────────────────────────────
class CSVDataset(Dataset):
    """从 CSV（path, label）加载图像，path 为相对于 base_dir 的路径。
    cat_only=True 时只保留猫科 13 类样本（用于 LoRA 训练）。
    """

    def __init__(self, csv_path: Path, base_dir: Path,
                 transform=None, cat_only: bool = False):
        df = pd.read_csv(csv_path)
        if cat_only:
            cat_set = set(CAT_INDICES)
            df = df[df["label"].isin(cat_set)].reset_index(drop=True)
        self.df        = df
        self.base_dir  = base_dir
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row   = self.df.iloc[idx]
        img   = Image.open(self.base_dir / row["path"]).convert("RGB")
        label = int(row["label"])
        if self.transform:
            img = self.transform(img)
        return img, label


# ── LoRA + ResNet50 ───────────────────────────────────────────────────────────
class ResNetLoRA(nn.Module):
    """
    ResNet50（backbone 全部冻结）+ LoRA adapter。

    forward：
        feats  = backbone_features(x)           (B, 2048)
        logits = fc(feats)                      (B, 1000)
        delta  = lora_B(lora_A(feats)) * scale  (B, 13)
        logits[:, cat_indices] += delta
    """

    def __init__(self, resnet, lora_rank: int = 8, cat_indices: list = None):
        super().__init__()
        self.cat_indices = cat_indices or CAT_INDICES

        # backbone 各层
        self.conv1   = resnet.conv1
        self.bn1     = resnet.bn1
        self.relu    = resnet.relu
        self.maxpool = resnet.maxpool
        self.layer1  = resnet.layer1
        self.layer2  = resnet.layer2
        self.layer3  = resnet.layer3
        self.layer4  = resnet.layer4
        self.avgpool = resnet.avgpool
        self.fc      = resnet.fc          # Linear(2048, 1000)，冻结

        in_features = resnet.fc.in_features   # ResNet50 = 2048
        n_cat       = len(self.cat_indices)   # 13

        # LoRA 参数（唯一可训练部分）
        self.lora_A     = nn.Linear(in_features, lora_rank, bias=False)
        self.lora_B     = nn.Linear(lora_rank,   n_cat,     bias=False)
        self.lora_scale = 1.0 / lora_rank

        # 初始化：B = 0，训练初期 LoRA 输出为零
        nn.init.kaiming_uniform_(self.lora_A.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B.weight)

        # 冻结非 LoRA 参数
        for name, param in self.named_parameters():
            param.requires_grad = name.startswith("lora_")

    def _features(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.avgpool(x)
        return torch.flatten(x, 1)   # (B, 2048)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats  = self._features(x)                                    # (B, 512)
        logits = self.fc(feats)                                       # (B, 1000)
        delta  = self.lora_B(self.lora_A(feats)) * self.lora_scale   # (B, 13)
        full_delta = torch.zeros_like(logits)
        full_delta[:, self.cat_indices] = delta
        return logits + full_delta


# ── 训练 / 验证一个 epoch ─────────────────────────────────────────────────────
def run_epoch(model, loader, criterion, optimizer=None):
    training = optimizer is not None
    model.train() if training else model.eval()

    total_loss  = 0.0
    correct     = 0
    total       = 0
    cat_correct = 0
    cat_total   = 0
    cat_t       = CAT_INDICES_T.to(DEVICE)

    with torch.set_grad_enabled(training):
        for images, labels in loader:
            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = model(images)
            loss    = criterion(outputs, labels)

            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            bs       = labels.size(0)
            preds    = outputs.argmax(dim=1)
            total_loss += loss.item() * bs
            correct    += (preds == labels).sum().item()
            total      += bs

            cat_mask = torch.isin(labels, cat_t)
            if cat_mask.any():
                cat_correct += ((preds == labels) & cat_mask).sum().item()
                cat_total   += cat_mask.sum().item()

    avg_loss = total_loss / total
    acc      = correct / total
    cat_acc  = cat_correct / cat_total if cat_total > 0 else float("nan")
    return avg_loss, acc, cat_acc


# ── main ──────────────────────────────────────────────────────────────────────
def main():
    print(f"Device: {DEVICE}")
    if DEVICE.type == "cuda":
        print(f"GPU:  {torch.cuda.get_device_name(0)}")
        print(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    print()

    train_tf = transforms.Compose([
        transforms.RandomResizedCrop(224),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    eval_tf = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    # 训练只用猫科样本：避免非猫科图片的梯度把 LoRA 往压制猫科方向推
    train_ds = CSVDataset(TRAIN_CSV, BASE_DIR, train_tf, cat_only=True)
    val_ds   = CSVDataset(VAL_CSV,   BASE_DIR, eval_tf)   # 全量验证
    test_ds  = CSVDataset(TEST_CSV,  BASE_DIR, eval_tf)   # 全量测试

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,
                              num_workers=NUM_WORKERS)
    val_loader   = DataLoader(val_ds,   batch_size=BATCH_SIZE, shuffle=False,
                              num_workers=NUM_WORKERS)
    test_loader  = DataLoader(test_ds,  batch_size=BATCH_SIZE, shuffle=False,
                              num_workers=NUM_WORKERS)

    cat_in_val  = val_ds.df["label"].isin(set(CAT_INDICES)).sum()
    print(f"Train(cat only): {len(train_ds):,}  "
          f"Val: {len(val_ds):,}(cat:{cat_in_val})  "
          f"Test: {len(test_ds):,}\n")

    backbone = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2)
    model    = ResNetLoRA(backbone, lora_rank=LORA_RANK, cat_indices=CAT_INDICES)
    model    = model.to(DEVICE)

    lora_params  = [p for p in model.parameters() if p.requires_grad]
    total_params = sum(p.numel() for p in lora_params)
    in_features  = backbone.fc.in_features   # ResNet50 = 2048
    print(f"LoRA 可训练参数: {total_params:,}  "
          f"(rank={LORA_RANK}, A:{in_features}×{LORA_RANK}  B:{LORA_RANK}×{len(CAT_INDICES)})\n")

    # ── epoch 0：纯预训练模型基准线 ────────────────────────────────────────────
    criterion = nn.CrossEntropyLoss()
    bl_loss, bl_acc, bl_cat = run_epoch(model, val_loader, criterion)
    print(f"[Baseline] Val Loss={bl_loss:.4f}  Overall Acc={bl_acc:.4f}  Cat Acc={bl_cat:.4f}\n")

    optimizer = optim.AdamW(lora_params, lr=LR, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=NUM_EPOCHS)

    best_val_cat = 0.0
    header = (f"{'Ep':>3}  {'TrLoss':>8}  {'TrAcc':>7}  {'TrCat':>7}  "
              f"{'VlLoss':>8}  {'VlAcc':>7}  {'VlCat':>7}")
    print(header)
    print("-" * len(header))

    for epoch in range(1, NUM_EPOCHS + 1):
        tr_loss, tr_acc, tr_cat = run_epoch(model, train_loader, criterion, optimizer)
        vl_loss, vl_acc, vl_cat = run_epoch(model, val_loader,   criterion)
        scheduler.step()

        flag = ""
        if vl_cat > best_val_cat:
            best_val_cat = vl_cat
            torch.save(model.state_dict(), SAVE_PATH)
            flag = "  <- best"

        print(f"{epoch:>3}  {tr_loss:>8.4f}  {tr_acc:>7.4f}  {tr_cat:>7.4f}  "
              f"{vl_loss:>8.4f}  {vl_acc:>7.4f}  {vl_cat:>7.4f}{flag}")

    print(f"\n加载最佳模型: {SAVE_PATH.name}")
    model.load_state_dict(torch.load(SAVE_PATH, map_location=DEVICE, weights_only=True))
    ts_loss, ts_acc, ts_cat = run_epoch(model, test_loader, criterion)
    print(f"Test  Loss={ts_loss:.4f}  Overall Acc={ts_acc:.4f}  Cat Acc={ts_cat:.4f}")


if __name__ == "__main__":
    main()
