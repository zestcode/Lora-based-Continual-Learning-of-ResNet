"""
data/make_splits.py

从 imagenet_hf_10k.csv（包含 cat + non-cat 全量数据）重新生成
分层划分的训练/验证 CSV 文件。

输出：
  train_lora.csv    — 80% 猫科 + 80% 非猫科（全量训练池，含猫科≈2400 + 非猫科≈8000）
  val_lora.csv      — 物理 1:3 平衡验证集（20% 猫科 + 3 倍随机非猫科，≈600 cat + ≈1800 noncat）
  val_lora_full.csv — 完整 20%（猫科≈600 + 非猫科≈2000，用于最终报告）

运行：
  python -m data.make_splits
  # 或
  python data/make_splits.py
"""

import csv
import random
import sys
from pathlib import Path

# 允许直接运行（非 -m 模式）
sys.path.insert(0, str(Path(__file__).parent.parent))

from config import (
    BASE_DIR, HF10K_CSV, TRAIN_CSV, VAL_CSV, VAL_FULL_CSV,
    CAT_LABELS, RANDOM_SEED,
)

VAL_RATIO = 0.20


# ── 工具函数 ───────────────────────────────────────────────────────────────────

def _load_rows(csv_path: Path) -> list[tuple[str, int]]:
    """读取 (path, label) 对，兼容 label / pytorch_label 两种列名。"""
    rows: list[tuple[str, int]] = []
    with open(csv_path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        label_col = "pytorch_label" if "pytorch_label" in (reader.fieldnames or []) else "label"
        for row in reader:
            rows.append((row["path"], int(row[label_col])))
    return rows


def _write_csv(path: Path, rows: list[tuple[str, int]]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["path", "label"])
        for p, l in rows:
            writer.writerow([p, l])


# ── 主逻辑 ────────────────────────────────────────────────────────────────────

def make_splits(force: bool = False) -> None:
    """
    生成三个 CSV 文件。若文件已存在且 force=False，则跳过。

    Parameters
    ----------
    force : bool
        True 时强制重新生成，覆盖已有文件。
    """
    if not force and TRAIN_CSV.exists() and VAL_CSV.exists():
        print(f"[make_splits] 文件已存在，跳过生成。"
              f"（force=True 可强制重新生成）")
        _print_stats()
        return

    if not HF10K_CSV.exists():
        raise FileNotFoundError(
            f"找不到 {HF10K_CSV}。\n"
            "请先运行 label.py → split_data.py 生成 imagenet_hf_10k.csv。"
        )

    rng = random.Random(RANDOM_SEED)

    all_rows = _load_rows(HF10K_CSV)
    print(f"[make_splits] 读取 {HF10K_CSV.name}: {len(all_rows):,} 行")

    # ── 按 cat / non-cat 分组 ──────────────────────────────────────────────────
    cat_set     = set(CAT_LABELS)
    cat_rows    = [(p, l) for p, l in all_rows if l in cat_set]
    noncat_rows = [(p, l) for p, l in all_rows if l not in cat_set]

    print(f"  猫科:    {len(cat_rows):,} 张")
    print(f"  非猫科:  {len(noncat_rows):,} 张")

    rng.shuffle(cat_rows)
    rng.shuffle(noncat_rows)

    # ── 分层 80 / 20 划分 ─────────────────────────────────────────────────────
    n_cat_val    = max(1, int(len(cat_rows)    * VAL_RATIO))
    n_noncat_val = max(1, int(len(noncat_rows) * VAL_RATIO))

    cat_val,    cat_train    = cat_rows[:n_cat_val],       cat_rows[n_cat_val:]
    noncat_val, noncat_train = noncat_rows[:n_noncat_val], noncat_rows[n_noncat_val:]

    print(f"\n  Train → 猫科: {len(cat_train):,}  非猫科: {len(noncat_train):,}")
    print(f"  Val   → 猫科: {len(cat_val):,}   非猫科(全量): {len(noncat_val):,}")

    # ── 写 train_lora.csv ─────────────────────────────────────────────────────
    train_rows = list(cat_train) + list(noncat_train)
    rng.shuffle(train_rows)
    _write_csv(TRAIN_CSV, train_rows)
    print(f"\n  写出 {TRAIN_CSV.name}  ({len(train_rows):,} 行)")

    # ── 写 val_lora_full.csv（全量 20%，不平衡）────────────────────────────────
    val_full = list(cat_val) + list(noncat_val)
    rng.shuffle(val_full)
    _write_csv(VAL_FULL_CSV, val_full)
    print(f"  写出 {VAL_FULL_CSV.name}  ({len(val_full):,} 行，"
          f"猫科 {len(cat_val):,} + 非猫科 {len(noncat_val):,})")

    # ── 写 val_lora.csv（1:3 平衡，cat : noncat = 1 : 3）─────────────────────
    # 从非猫科 val 中随机抽取猫科 val 数量 3 倍的样本
    n_noncat_bal  = min(len(cat_val) * 3, len(noncat_val))
    noncat_bal    = rng.sample(noncat_val, n_noncat_bal)
    val_balanced  = list(cat_val) + noncat_bal
    rng.shuffle(val_balanced)
    _write_csv(VAL_CSV, val_balanced)
    print(f"  写出 {VAL_CSV.name}  ({len(val_balanced):,} 行，"
          f"猫科 {len(cat_val):,} + 非猫科 {len(noncat_bal):,}，1:3 平衡)")

    print("\n[make_splits] 完成。")


def _print_stats() -> None:
    """打印已有 CSV 的行数统计。"""
    for path in [TRAIN_CSV, VAL_CSV, VAL_FULL_CSV]:
        if path.exists():
            with open(path, encoding="utf-8") as f:
                n = sum(1 for _ in f) - 1  # 减去 header
            cat_set = set(CAT_LABELS)
            rows = _load_rows(path)
            n_cat    = sum(1 for _, l in rows if l in cat_set)
            n_noncat = len(rows) - n_cat
            print(f"  {path.name}: {len(rows):,} 行  (猫科 {n_cat:,} | 非猫科 {n_noncat:,})")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true", help="强制重新生成")
    args = parser.parse_args()
    make_splits(force=args.force)
