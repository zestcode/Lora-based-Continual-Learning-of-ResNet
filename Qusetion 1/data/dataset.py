"""
data/dataset.py

CatAwareDataset：根据样本标签自动路由到不同的数据增强管道。
  - 猫科图片（label ∈ CAT_LABELS）→ 强增强
  - 非猫科图片                      → 基础增强
  - 评估模式（is_train=False）        → 统一标准 eval 变换
"""

from pathlib import Path

import pandas as pd
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))
from config import CAT_LABELS

# ── 标准 ImageNet 归一化参数 ──────────────────────────────────────────────────
_IMAGENET_MEAN = [0.485, 0.456, 0.406]
_IMAGENET_STD  = [0.229, 0.224, 0.225]


# ── 内置默认变换 ───────────────────────────────────────────────────────────────

def build_cat_transform() -> transforms.Compose:
    """猫科专用强增强：放大视角、颜色抖动、随机灰度。"""
    return transforms.Compose([
        transforms.RandomResizedCrop(224, scale=(0.5, 1.0), ratio=(0.75, 1.33)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.05),
        transforms.ColorJitter(brightness=0.4, contrast=0.4,
                               saturation=0.4, hue=0.1),
        transforms.RandomGrayscale(p=0.1),
        transforms.ToTensor(),
        transforms.Normalize(_IMAGENET_MEAN, _IMAGENET_STD),
    ])


def build_noncat_transform() -> transforms.Compose:
    """非猫科基础增强：仅 Resize + CenterCrop，保留原始分布特征。"""
    return transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(_IMAGENET_MEAN, _IMAGENET_STD),
    ])


def build_eval_transform() -> transforms.Compose:
    """评估/推理时统一变换。"""
    return transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(_IMAGENET_MEAN, _IMAGENET_STD),
    ])


# ── Dataset ───────────────────────────────────────────────────────────────────

class CatAwareDataset(Dataset):
    """
    从 CSV（path, label）加载图像，支持猫科/非猫科双增强路径。

    Parameters
    ----------
    csv_path : Path | str
        包含 "path" 和 "label" 列的 CSV 文件。
    base_dir : Path | str
        图片路径的根目录（CSV 中存储相对路径）。
    cat_transform : transforms.Compose | None
        猫科图片增强，None 时使用 build_cat_transform()。
    noncat_transform : transforms.Compose | None
        非猫科图片增强，None 时使用 build_noncat_transform()。
    eval_transform : transforms.Compose | None
        评估时统一变换，None 时使用 build_eval_transform()。
    is_train : bool
        True  → 按标签分流到 cat/noncat 变换。
        False → 所有样本统一使用 eval_transform。
    """

    def __init__(
        self,
        csv_path,
        base_dir,
        cat_transform=None,
        noncat_transform=None,
        eval_transform=None,
        is_train: bool = True,
    ):
        self.df       = pd.read_csv(csv_path)
        self.base_dir = Path(base_dir)
        self.is_train = is_train

        self.cat_transform    = cat_transform    or build_cat_transform()
        self.noncat_transform = noncat_transform or build_noncat_transform()
        self.eval_transform   = eval_transform   or build_eval_transform()

        # 预先计算猫科/非猫科下标（供 BalancedEpochSampler 使用）
        _cat_set          = set(CAT_LABELS)
        labels            = self.df["label"].tolist()
        self.cat_indices    = [i for i, l in enumerate(labels) if l in _cat_set]
        self.noncat_indices = [i for i, l in enumerate(labels) if l not in _cat_set]
        self._cat_set       = _cat_set   # 缓存，供 __getitem__ 快速查询

    # ── 属性 ──────────────────────────────────────────────────────────────────

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int):
        row   = self.df.iloc[idx]
        label = int(row["label"])
        path  = self.base_dir / row["path"]

        # PIL 加载，转 RGB（处理灰度/RGBA 边缘情况）
        img = Image.open(path).convert("RGB")

        if self.is_train:
            tf = self.cat_transform if label in self._cat_set else self.noncat_transform
        else:
            tf = self.eval_transform

        img = tf(img)
        return img, label

    # ── 统计信息 ───────────────────────────────────────────────────────────────

    def summary(self) -> str:
        mode = "train" if self.is_train else "eval"
        return (
            f"CatAwareDataset [{mode}] | "
            f"total={len(self.df):,} | "
            f"cat={len(self.cat_indices):,} | "
            f"non-cat={len(self.noncat_indices):,}"
        )
