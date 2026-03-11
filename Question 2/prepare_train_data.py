"""
prepare_train_data.py
---------------------
从 HuggingFace 流式均匀采样 ImageNet-1k 官方数据集，无需下载完整数据。

数据源：ILSVRC/imagenet-1k（官方全分辨率，需 HuggingFace 账号并接受数据集协议）
目标：  1000 类 × 10 张 = 10,000 张

前置：
    pip install datasets Pillow huggingface_hub

    登录（二选一）：
      方式 1：命令行  huggingface-cli login
      方式 2：环境变量 set HF_TOKEN=hf_xxxxxxxxxxxx

    接受数据集协议（必须在浏览器手动同意）：
      https://huggingface.co/datasets/ILSVRC/imagenet-1k

输出：
    Data1/imagenet_hf_10k/<class_name>/0000.jpg ...  (ImageFolder 格式)
    Data1/imagenet_hf_10k.csv                        (path,label，可直接用于 Train.py)

运行：
    python prepare_train_data.py
    python prepare_train_data.py --per_class 10 --output_dir Data1/imagenet_hf_10k
"""

import argparse
import csv
import os
from collections import defaultdict
from pathlib import Path

# ============================================================
# 配置
# ============================================================
DATASET    = "ILSVRC/imagenet-1k"
PER_CLASS  = 10                        # 每类采样数，总计 1000×10 = 10,000
OUTPUT_DIR = "Data1/imagenet_hf_10k"
OUTPUT_CSV = "Data1/imagenet_hf_10k.csv"
SPLIT      = "train"


# ============================================================
# 流式采样 + 保存
# ============================================================
def stream_sample(dataset_name: str, split: str, per_class: int,
                  output_dir: str, output_csv: str):

    from datasets import load_dataset

    print(f"数据集  : {dataset_name}  split={split}")
    print(f"采样目标: 1000 类 × {per_class} 张 = {1000 * per_class:,} 张")
    print(f"输出目录: {output_dir}")
    print(f"输出CSV : {output_csv}\n")

    ds = load_dataset(dataset_name, split=split, streaming=True,
                      trust_remote_code=True)

    # 从 dataset features 获取 label_id → class_name 映射
    label_names = ds.features["label"].names   # list[str], 长度 1000
    n_classes   = len(label_names)

    collected = defaultdict(list)   # label_id -> [PIL Image, ...]
    seen      = 0

    print("开始流式采样（只下载所需数据）...")
    for sample in ds:
        label = sample["label"]

        if len(collected[label]) < per_class:
            collected[label].append(sample["image"])   # PIL Image
            seen += 1
            if seen % 500 == 0:
                done = sum(1 for v in collected.values() if len(v) >= per_class)
                print(f"  已采样 {seen:>6} 张 | 已满类别 {done:4d}/{n_classes}")

        # 所有类别都采满则立即停止
        if (len(collected) == n_classes
                and all(len(v) >= per_class for v in collected.values())):
            break

    total = sum(len(v) for v in collected.values())
    filled = sum(1 for v in collected.values() if len(v) >= per_class)
    print(f"\n采样完成：{total} 张，{filled}/{n_classes} 个类别已满")

    # ── 保存图片 ────────────────────────────────────────────
    out_path = Path(output_dir)
    records  = []

    print("保存图片到本地...")
    for label_id in sorted(collected.keys()):
        class_name = label_names[label_id]
        class_dir  = out_path / class_name
        class_dir.mkdir(parents=True, exist_ok=True)

        for i, img in enumerate(collected[label_id]):
            dst = class_dir / f"{i:04d}.jpg"
            img.convert("RGB").save(dst, "JPEG", quality=90)
            records.append((str(dst), label_id))

    # ── 保存 CSV ────────────────────────────────────────────
    os.makedirs(os.path.dirname(output_csv) or ".", exist_ok=True)
    with open(output_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["path", "label"])
        writer.writerows(records)

    print(f"保存完成：{len(records)} 条记录 → {output_csv}")
    return records


# ============================================================
# 主入口
# ============================================================
def main():
    parser = argparse.ArgumentParser(
        description="从 HuggingFace ILSVRC/imagenet-1k 流式均匀采样子集"
    )
    parser.add_argument("--dataset",    default=DATASET,
                        help=f"HuggingFace 数据集 ID（默认 {DATASET}）")
    parser.add_argument("--split",      default=SPLIT)
    parser.add_argument("--per_class",  type=int, default=PER_CLASS,
                        help=f"每类采样数（默认 {PER_CLASS}，总计 {PER_CLASS*1000} 张）")
    parser.add_argument("--output_dir", default=OUTPUT_DIR)
    parser.add_argument("--output_csv", default=OUTPUT_CSV)
    args = parser.parse_args()

    stream_sample(
        dataset_name=args.dataset,
        split=args.split,
        per_class=args.per_class,
        output_dir=args.output_dir,
        output_csv=args.output_csv,
    )


if __name__ == "__main__":
    main()
