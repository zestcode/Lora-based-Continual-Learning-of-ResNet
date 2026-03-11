"""
data/sampler.py

BalancedEpochSampler
--------------------
动态欠采样策略：每个 Epoch 中

    全部猫科样本（固定）       ← 始终包含所有 cat_indices
  + 3 倍数量随机非猫科样本    ← 每 epoch 从 noncat_indices 中随机抽取

cat : noncat = 1 : 3
总有效训练样本 = len(cat_indices) × 4（约 9600）

设计要点：
  - 继承 torch.utils.data.Sampler，供 DataLoader 的 sampler 参数使用。
  - 通过 set_epoch(epoch) 改变随机种子，保证各 epoch 采样不同的非猫科子集。
  - __len__ 返回固定值，与 DataLoader drop_last 逻辑配合正确。
"""

import random
from torch.utils.data import Sampler


class BalancedEpochSampler(Sampler):
    """
    Parameters
    ----------
    cat_indices : list[int]
        猫科样本在 Dataset 中的下标列表。
    noncat_indices : list[int]
        非猫科样本在 Dataset 中的下标列表。
    seed : int
        随机基础种子。实际种子 = seed + epoch，保证各 epoch 结果可复现。
    """

    def __init__(
        self,
        cat_indices: list,
        noncat_indices: list,
        seed: int = 42,
    ):
        if len(cat_indices) == 0:
            raise ValueError("cat_indices 不能为空。")
        if len(noncat_indices) == 0:
            raise ValueError("noncat_indices 不能为空。")
        if len(noncat_indices) < len(cat_indices) * 3:
            raise ValueError(
                f"非猫科样本 ({len(noncat_indices)}) 不足猫科样本 3 倍 "
                f"({len(cat_indices) * 3})，无法进行 1:3 欠采样。"
            )

        self.cat_indices    = list(cat_indices)
        self.noncat_indices = list(noncat_indices)
        self.n_cat          = len(self.cat_indices)
        self.seed           = seed
        self._epoch         = 0

    # ── 供外部调用，在每个 epoch 开始前设置 ───────────────────────────────────

    def set_epoch(self, epoch: int) -> None:
        """
        在训练循环中每个 epoch 开始前调用：
          sampler.set_epoch(epoch)
        以改变本 epoch 的非猫科采样子集。
        """
        self._epoch = epoch

    # ── Sampler 接口 ──────────────────────────────────────────────────────────

    def __len__(self) -> int:
        """每 epoch 有效样本总数 = 全猫科 + 3 倍非猫科（1:3 比例）。"""
        return self.n_cat * 4

    def __iter__(self):
        """
        生成本 epoch 的样本下标序列：
          1. 全量猫科下标
          2. 从非猫科中随机抽取 n_cat * 3 个下标（1:3 比例）
          3. 合并后随机打乱
        """
        rng = random.Random(self.seed + self._epoch)

        noncat_sample = rng.sample(self.noncat_indices, self.n_cat * 3)

        epoch_indices = self.cat_indices + noncat_sample
        rng.shuffle(epoch_indices)

        return iter(epoch_indices)

    def __repr__(self) -> str:
        return (
            f"BalancedEpochSampler("
            f"n_cat={self.n_cat}, n_noncat_per_epoch={self.n_cat * 3}, "
            f"n_noncat_pool={len(self.noncat_indices)}, "
            f"ratio=1:3, epoch={self._epoch})"
        )
