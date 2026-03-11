"""
label.py

从 ILSVRC2012_devkit_t12 生成正确的 imagenet_val_labels.csv。

数据来源：
  data/meta.mat                              → ILSVRC2012_ID ↔ synset(WNID) ↔ class name
  data/ILSVRC2012_validation_ground_truth.txt → 每张验证图的 ILSVRC2012_ID（1-1000）

输出 imagenet_val_labels.csv 列：
  filename        : ILSVRC2012_val_00000001.JPEG ...
  ilsvrc_id       : ILSVRC 竞赛 ID（1-1000，供参考）
  synset          : WordNet ID，如 n01440764
  words           : 类别名称，如 "tench, Tinca tinca"
  pytorch_label   : PyTorch 0-indexed label（全部 synset 字典序排名）

依赖：
  pip install scipy numpy

运行：
  python label.py
"""

import csv
from pathlib import Path

import numpy as np
import scipy.io

BASE_DIR   = Path(__file__).parent
DEVKIT_DIR = BASE_DIR / "ILSVRC2012_devkit_t12"
META_MAT   = DEVKIT_DIR / "data" / "meta.mat"
GT_FILE    = DEVKIT_DIR / "data" / "ILSVRC2012_validation_ground_truth.txt"
OUT_CSV    = BASE_DIR / "imagenet_val_labels.csv"


def load_meta(meta_path: Path):
    """
    读取 meta.mat，返回
      ilsvrc_id_to_synset : {int → str}   ILSVRC2012_ID → WNID
      ilsvrc_id_to_words  : {int → str}   ILSVRC2012_ID → class name
    仅保留低级 synset（ILSVRC2012_ID 1-1000）。
    """
    mat      = scipy.io.loadmat(str(meta_path))
    synsets  = mat["synsets"]          # shape (N, 1) structured array

    ilsvrc_id_to_synset: dict[int, str] = {}
    ilsvrc_id_to_words:  dict[int, str] = {}

    for i in range(synsets.shape[0]):
        entry = synsets[i, 0]

        # scipy.io 将 MATLAB 标量字段加载为嵌套数组，需逐层解包
        ilsvrc_id = int(entry["ILSVRC2012_ID"].flat[0])

        # 只保留低级 synset（ID 1-1000）
        if ilsvrc_id > 1000:
            continue

        wnid  = str(entry["WNID"].flat[0])
        words = str(entry["words"].flat[0])

        ilsvrc_id_to_synset[ilsvrc_id] = wnid
        ilsvrc_id_to_words[ilsvrc_id]  = words

    return ilsvrc_id_to_synset, ilsvrc_id_to_words


def main():
    print(f"读取 meta.mat …")
    ilsvrc_id_to_synset, ilsvrc_id_to_words = load_meta(META_MAT)
    assert len(ilsvrc_id_to_synset) == 1000, \
        f"期望 1000 个低级 synset，实际读到 {len(ilsvrc_id_to_synset)} 个"
    print(f"  读入 {len(ilsvrc_id_to_synset)} 个低级 synset")

    # PyTorch label = synset 字典序排名（与训练集文件夹排序一致）
    all_synsets      = sorted(ilsvrc_id_to_synset.values())
    synset_to_pytorch = {s: i for i, s in enumerate(all_synsets)}
    print(f"  synset 字典序 label 映射建立完成（0-999）")

    # 验证猫科 label 是否落在 281-293
    cat_synsets = [
        "n02123045", "n02123159", "n02123394", "n02123597", "n02124075",
        "n02125311", "n02127052", "n02128385", "n02128757",
        "n02128925", "n02129165", "n02129604", "n02130308",
    ]
    print("\n猫科 synset → PyTorch label 验证:")
    for syn in cat_synsets:
        lbl = synset_to_pytorch.get(syn, "未找到")
        # 反查 words
        words = next((w for iid, (s, w) in
                      ((k, (ilsvrc_id_to_synset[k], ilsvrc_id_to_words[k]))
                       for k in ilsvrc_id_to_synset)
                      if s == syn), "?")
        print(f"  {syn}  →  {lbl:>4}   {words}")
    print()

    # 读取验证集 ground truth
    gt_ids = GT_FILE.read_text(encoding="utf-8").strip().splitlines()
    assert len(gt_ids) == 50000, f"期望 50000 行，实际 {len(gt_ids)} 行"
    print(f"读取 ground truth：{len(gt_ids)} 张图片")

    # 写 CSV
    with open(OUT_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["filename", "ilsvrc_id", "synset", "words", "pytorch_label"])

        for idx, line in enumerate(gt_ids, start=1):
            ilsvrc_id    = int(line.strip())
            filename     = f"ILSVRC2012_val_{idx:08d}.JPEG"
            synset       = ilsvrc_id_to_synset[ilsvrc_id]
            words        = ilsvrc_id_to_words[ilsvrc_id]
            pytorch_label = synset_to_pytorch[synset]
            writer.writerow([filename, ilsvrc_id, synset, words, pytorch_label])

    print(f"写出 {OUT_CSV.name}  ({len(gt_ids)} 行)")

    # 抽查几行
    print("\n前 5 行抽查:")
    with open(OUT_CSV, newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        for i, row in enumerate(reader):
            if i > 5:
                break
            print("  ", row)


if __name__ == "__main__":
    main()
