"""
Train.py
--------
ResNet50 + IsolatedLoRAHead 训练脚本。

数据来源：
  正样本：Data1/SD_HUMAN/           → train 70% / val 15% / test 15%
  负样本 train+val：Data1/imagenet_hf_10k.csv  → 按相同 70/15 比例切分
  负样本 test：Data1/ILSVRC2012_img_val/       → 从 imagenet_val_labels.csv 均匀采样

使用方式：
    python Train.py           # 从头训练 + 测试
    python Train.py --test    # 只测试（加载已有权重）
"""

import csv
import random
import argparse
from collections import defaultdict
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms, models
from PIL import Image

# ============================================================
# 配置
# ============================================================
CFG = {
    # 数据源
    'human_dir':           'Data1/SD_HUMAN',
    'neg_train_val_csv':   'Data1/imagenet_hf_10k.csv',
    'neg_test_labels_csv': 'imagenet_val_labels.csv',
    'neg_test_img_dir':    'Data1/ILSVRC2012_img_val',
    # test 使用全部 50K val，可直接对标 ResNet50 官方 Top-1 76.1%

    # 切分比例（适用于 SD_HUMAN 和 imagenet_hf_10k）
    'train_ratio': 0.70,
    'val_ratio':   0.15,
    # test = 剩余 0.15

    # 模型
    'num_old':    1000,
    'num_new':    1,
    'new_label':  1000,
    'rank':       4,

    # 训练
    'batch_size':  64,
    'lr':          1e-3,
    'epochs':      30,
    'num_workers': 4,      
    'device':      'cuda' if torch.cuda.is_available() else 'cpu',
    'save_path':   'lora_head.pth',
    'seed':        42,
    'valid_exts':  {'.jpg', '.jpeg', '.png', '.bmp', '.webp', '.JPEG', '.PNG'},
}


# ============================================================
# 数据切分
# ============================================================
def build_splits(cfg):
    """
    返回 (train_records, val_records, test_records)
    每条记录为 (image_path: str, label: int)
    """
    rng        = random.Random(cfg['seed'])
    ext_lower  = {e.lower() for e in cfg['valid_exts']}

    # ── 1. SD_HUMAN 正样本 ──────────────────────────────
    human_imgs = sorted(
        str(p) for p in Path(cfg['human_dir']).rglob('*')
        if p.is_file() and p.suffix.lower() in ext_lower
    )
    rng.shuffle(human_imgs)
    n  = len(human_imgs)
    t  = int(n * cfg['train_ratio'])
    v  = int(n * cfg['val_ratio'])

    pos_train = [(p, cfg['new_label']) for p in human_imgs[:t]]
    pos_val   = [(p, cfg['new_label']) for p in human_imgs[t:t+v]]
    pos_test  = [(p, cfg['new_label']) for p in human_imgs[t+v:]]
    print(f"  SD_HUMAN ({n} 张): train={len(pos_train)} | val={len(pos_val)} | test={len(pos_test)}")

    # ── 2. imagenet_hf_10k 负样本（train + val）─────────
    with open(cfg['neg_train_val_csv'], newline='', encoding='utf-8') as f:
        neg_all = [(row['path'], int(row['label'])) for row in csv.DictReader(f)]
    rng.shuffle(neg_all)
    n_neg = len(neg_all)
    t_neg = int(n_neg * cfg['train_ratio'])
    v_neg = int(n_neg * cfg['val_ratio'])

    neg_train = neg_all[:t_neg]
    neg_val   = neg_all[t_neg:t_neg+v_neg]
    print(f"  imagenet_hf_10k ({n_neg} 张): neg_train={len(neg_train)} | neg_val={len(neg_val)}")

    # ── 3. ImageNet val 负样本（test 专用，使用全部 50K）────
    # 使用完整 val 集便于直接与 ResNet50 官方 Top-1 76.1% 对比
    img_dir = Path(cfg['neg_test_img_dir'])
    with open(cfg['neg_test_labels_csv'], newline='', encoding='utf-8') as f:
        val_rows = [r for r in csv.DictReader(f)
                    if (img_dir / r['filename']).exists()]

    synsets       = sorted({r['synset'] for r in val_rows})
    synset_to_idx = {s: i for i, s in enumerate(synsets)}

    neg_test = [
        (str(img_dir / r['filename']), synset_to_idx[r['synset']])
        for r in val_rows
    ]
    print(f"  ImageNet val (test 负样本): {len(neg_test)} 张  ← 可对标 ResNet50 基线 76.1%")

    # ── 4. 组合并打乱 ────────────────────────────────────
    train_records = pos_train + neg_train
    val_records   = pos_val   + neg_val
    test_records  = pos_test  + neg_test

    rng.shuffle(train_records)
    rng.shuffle(val_records)
    rng.shuffle(test_records)

    return train_records, val_records, test_records


# ============================================================
# Dataset
# ============================================================
class RecordDataset(Dataset):
    """接受 list of (path, label) 直接构建，无需 CSV 文件。"""
    def __init__(self, records, transform):
        self.records   = records
        self.transform = transform

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        path, label = self.records[idx]
        try:
            img = Image.open(path).convert('RGB')
        except Exception as e:
            raise RuntimeError(f"无法读取图片：{path}") from e
        return self.transform(img), label


class CSVDataset(Dataset):
    """保留供 test_all.py 使用。"""
    def __init__(self, csv_path, transform):
        self.transform = transform
        self.records   = []
        with open(csv_path, newline='', encoding='utf-8') as f:
            for row in csv.DictReader(f):
                self.records.append((row['path'], int(row['label'])))

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        path, label = self.records[idx]
        try:
            img = Image.open(path).convert('RGB')
        except Exception as e:
            raise RuntimeError(f"无法读取图片：{path}") from e
        return self.transform(img), label


def get_transforms():
    train_tf = transforms.Compose([
        transforms.RandomResizedCrop(224),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(15),
        transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    val_tf = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    return train_tf, val_tf


def get_loaders(cfg):
    train_tf, val_tf = get_transforms()

    print("[数据切分]")
    train_rec, val_rec, test_rec = build_splits(cfg)

    def summarize(name, records):
        n_pos = sum(1 for _, l in records if l == cfg['new_label'])
        print(f"  {name:5s}: 共 {len(records):>6} 条 | human={n_pos} | 旧类={len(records)-n_pos}")

    for name, rec in [('train', train_rec), ('val', val_rec), ('test', test_rec)]:
        summarize(name, rec)

    train_ds = RecordDataset(train_rec, train_tf)
    val_ds   = RecordDataset(val_rec,   val_tf)
    test_ds  = RecordDataset(test_rec,  val_tf)

    train_loader = DataLoader(train_ds, batch_size=cfg['batch_size'], shuffle=True,
                              num_workers=cfg['num_workers'], pin_memory=True)
    val_loader   = DataLoader(val_ds,   batch_size=cfg['batch_size'], shuffle=False,
                              num_workers=cfg['num_workers'], pin_memory=True)
    test_loader  = DataLoader(test_ds,  batch_size=cfg['batch_size'], shuffle=False,
                              num_workers=cfg['num_workers'], pin_memory=True)

    return train_loader, val_loader, test_loader


# ============================================================
# 模型
# ============================================================
class IsolatedLoRAHead(nn.Module):
    """
    LoRA 只接新类分类头，旧类路径完全独立。

    数学表达：
        f          = Backbone_W(x)              # backbone 冻结
        logits_old = W_old · f  ∈ R^1000        # 旧类，冻结，零影响
        logits_new = B · A · f  ∈ R^num_new     # 新类，LoRA 可训练
        logits     = [logits_old; logits_new]   # concat → R^1001
    """
    def __init__(self, orig_fc, feature_dim, num_new, rank):
        super().__init__()
        self.orig_fc = orig_fc
        for p in self.orig_fc.parameters():
            p.requires_grad = False

        self.lora_A = nn.Linear(feature_dim, rank,    bias=False)
        self.lora_B = nn.Linear(rank,        num_new, bias=False)
        nn.init.kaiming_uniform_(self.lora_A.weight)
        nn.init.zeros_(self.lora_B.weight)

    def forward(self, f):
        old_logits = self.orig_fc(f)
        new_logits = self.lora_B(self.lora_A(f))
        return torch.cat([old_logits, new_logits], dim=1)


def build_model(cfg):
    model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)

    for p in model.parameters():
        p.requires_grad = False

    model.fc = IsolatedLoRAHead(
        orig_fc     = model.fc,
        feature_dim = model.fc.in_features,
        num_new     = cfg['num_new'],
        rank        = cfg['rank'],
    )

    total     = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  总参数: {total:,} | 可训练: {trainable:,} ({100*trainable/total:.3f}%)")
    return model.to(cfg['device'])


# ============================================================
# 训练 / 评估
# ============================================================
def train_one_epoch(model, loader, optimizer, device):
    model.train()
    total_loss, correct, n = 0., 0, 0

    for imgs, labels in loader:
        imgs, labels = imgs.to(device), labels.to(device)
        optimizer.zero_grad()
        logits = model(imgs)
        loss   = F.cross_entropy(logits, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * len(labels)
        correct    += (logits.argmax(1) == labels).sum().item()
        n          += len(labels)

    return total_loss / n, correct / n


@torch.no_grad()
def evaluate(model, loader, device, new_label):
    model.eval()
    new_correct, new_n = 0, 0
    old_correct, old_n = 0, 0

    for imgs, labels in loader:
        imgs, labels = imgs.to(device), labels.to(device)
        preds = model(imgs).argmax(1)

        new_mask = labels == new_label
        old_mask = ~new_mask

        if new_mask.any():
            new_correct += (preds[new_mask] == labels[new_mask]).sum().item()
            new_n       += new_mask.sum().item()
        if old_mask.any():
            old_correct += (preds[old_mask] == labels[old_mask]).sum().item()
            old_n       += old_mask.sum().item()

    new_acc = new_correct / new_n if new_n > 0 else 0.
    old_acc = old_correct / old_n if old_n > 0 else 0.
    return new_acc, old_acc


# ============================================================
# 保存 / 加载
# ============================================================
def save_ckpt(model, path, optimizer=None, scheduler=None,
              epoch=None, best_new_acc=None):
    payload = {
        'lora_A':       model.fc.lora_A.state_dict(),
        'lora_B':       model.fc.lora_B.state_dict(),
        'epoch':        epoch,
        'best_new_acc': best_new_acc,
    }
    if optimizer is not None:
        payload['optimizer'] = optimizer.state_dict()
    if scheduler is not None:
        payload['scheduler'] = scheduler.state_dict()
    torch.save(payload, path)


def load_ckpt(model, path, device, optimizer=None, scheduler=None):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model.fc.lora_A.load_state_dict(ckpt['lora_A'])
    model.fc.lora_B.load_state_dict(ckpt['lora_B'])
    if optimizer is not None and 'optimizer' in ckpt:
        optimizer.load_state_dict(ckpt['optimizer'])
    if scheduler is not None and 'scheduler' in ckpt:
        scheduler.load_state_dict(ckpt['scheduler'])
    epoch        = ckpt.get('epoch', 0)
    best_new_acc = ckpt.get('best_new_acc', 0.)
    print(f"  加载权重 ← {path}  (已训练 {epoch} epochs, best_val_new={best_new_acc:.4f})")
    return model, epoch, best_new_acc


# ============================================================
# 训练主流程
# ============================================================
def train(cfg):
    import os
    print("=" * 50)
    train_loader, val_loader, test_loader = get_loaders(cfg)

    model     = build_model(cfg)
    optimizer = torch.optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=cfg['lr'],
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=cfg['epochs'],
    )

    # ── 自动恢复上次训练 ────────────────────────────────────
    start_epoch  = 0
    best_new_acc = 0.
    if os.path.exists(cfg['save_path']):
        print(f"\n[恢复] 发现 {cfg['save_path']}，自动加载上次训练结果...")
        model, start_epoch, best_new_acc = load_ckpt(
            model, cfg['save_path'], cfg['device'], optimizer, scheduler
        )
        if start_epoch >= cfg['epochs']:
            print(f"  已训练 {start_epoch}/{cfg['epochs']} epochs，无需继续训练。")
            print("\n[测试] 直接运行测试...")
            run_test(model, test_loader, cfg)
            return model
        print(f"  从 Epoch {start_epoch + 1} 继续训练（剩余 {cfg['epochs'] - start_epoch} epochs）")
    else:
        print("\n[模型] 未找到已有权重，从头开始训练")

    # ── 训练循环 ────────────────────────────────────────────
    print("\n[训练]")
    for epoch in range(start_epoch + 1, cfg['epochs'] + 1):
        loss, train_acc = train_one_epoch(model, train_loader, optimizer, cfg['device'])
        new_acc, old_acc = evaluate(model, val_loader, cfg['device'], cfg['new_label'])
        scheduler.step()

        print(f"Epoch {epoch:02d}/{cfg['epochs']} | Loss: {loss:.4f} | Train: {train_acc:.4f} "
              f"| Val New(human): {new_acc:.4f} | Val Old: {old_acc:.4f}")

        if new_acc > best_new_acc:
            best_new_acc = new_acc
            save_ckpt(model, cfg['save_path'], optimizer, scheduler,
                      epoch=epoch, best_new_acc=best_new_acc)
            print(f"  → 保存最佳模型 new={best_new_acc:.4f} | old={old_acc:.4f}")

    print(f"\n训练完成 | 最佳 Val New Acc: {best_new_acc:.4f}")

    print("\n[测试] 加载最佳权重...")
    model, _, _ = load_ckpt(model, cfg['save_path'], cfg['device'])
    run_test(model, test_loader, cfg)
    return model


# ============================================================
# 测试主流程
# ============================================================
def run_test(model, test_loader, cfg):
    new_acc, old_acc = evaluate(model, test_loader, cfg['device'], cfg['new_label'])
    print("=" * 50)
    print(f"  Test New Class (human) Acc : {new_acc:.4f}")
    print(f"  Test Old Classes Acc       : {old_acc:.4f}")
    print("=" * 50)


# ============================================================
# 入口
# ============================================================
if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--test', action='store_true', help='只运行测试（需已有 lora_head.pth）')
    args = parser.parse_args()

    if args.test:
        print("[模式] 仅测试")
        _, _, test_loader = get_loaders(CFG)
        model = build_model(CFG)
        model, _, _ = load_ckpt(model, CFG['save_path'], CFG['device'])
        model.eval()
        run_test(model, test_loader, CFG)
    else:
        print("[模式] 从头训练 + 测试")
        train(CFG)
