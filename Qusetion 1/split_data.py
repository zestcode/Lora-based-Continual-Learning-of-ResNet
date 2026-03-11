"""
split_data.py

步骤：
  1. 从 imagenet_val_labels.csv（由 label.py 生成）读取正确的
     synset / words / pytorch_label 映射
  2. 扫描 imagenet_hf_10k/ 和 imagenet_cat_full/，重新生成 imagenet_hf_10k.csv
  3. 对 imagenet_hf_10k.csv 随机 80/20 划分 → train.csv / val.csv
  4. 扫描 ILSVRC2012_img_val/ 生成 test.csv（全部图片）

运行：
  先执行 label.py 生成正确的 imagenet_val_labels.csv，再运行本脚本。
  python label.py
  python split_data.py
"""

import csv
import random
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

RANDOM_SEED = 42
VAL_RATIO   = 0.2

BASE_DIR    = Path(__file__).parent
HF10K_DIR   = BASE_DIR / "imagenet_hf_10k"
CAT_DIR     = BASE_DIR / "imagenet_cat_full"
VAL_LABELS  = BASE_DIR / "imagenet_val_labels.csv"
CSV_PATH    = BASE_DIR / "imagenet_hf_10k.csv"

random.seed(RANDOM_SEED)

# imagenet_cat_full 子文件夹名 → synset
CAT_NAME_TO_SYNSET: dict[str, str] = {
    "tabby, tabby cat":                                                          "n02123045",
    "tiger cat":                                                                 "n02123159",
    "Persian cat":                                                               "n02123394",
    "Siamese cat, Siamese":                                                      "n02123597",
    "Egyptian cat":                                                              "n02124075",
    "cougar, puma, catamount, mountain lion, painter, panther, Felis concolor":  "n02125311",
    "lynx, catamount":                                                           "n02127052",
    "leopard, Panthera pardus":                                                  "n02128385",
    "snow leopard, ounce, Panthera uncia":                                       "n02128757",
    "jaguar, panther, Panthera onca, Felis onca":                                "n02128925",
    "lion, king of beasts, Panthera leo":                                        "n02129165",
    "tiger, Panthera tigris":                                                    "n02129604",
    "cheetah, chetah, Acinonyx jubatus":                                         "n02130308",
}


def load_label_map(val_labels_path: Path):
    """
    读取由 label.py 生成的 imagenet_val_labels.csv，返回：
      synset_to_label : {synset → pytorch_label}
      words_to_label  : {words  → pytorch_label}
      filename_to_row : {filename → (ilsvrc_id, synset, words, pytorch_label)}
    """
    synset_to_label:  dict[str, int] = {}
    words_to_label:   dict[str, int] = {}
    filename_to_row:  dict[str, tuple] = {}

    with open(val_labels_path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            syn   = row["synset"]
            words = row["words"]
            plbl  = int(row["pytorch_label"])
            ilsvrc = int(row["ilsvrc_id"])
            fname  = row["filename"]

            synset_to_label[syn]   = plbl
            words_to_label[words]  = plbl
            filename_to_row[fname] = (ilsvrc, syn, words, plbl)

    return synset_to_label, words_to_label, filename_to_row


def write_csv(path: Path, rows: list[tuple[str, int]]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["path", "label"])
        for p, l in rows:
            writer.writerow([p, l])


def main() -> None:

    # ── 读取正确 label 映射 ────────────────────────────────────────────────────
    synset_to_label, words_to_label, filename_to_row = load_label_map(VAL_LABELS)
    print(f"label 映射读入：{len(synset_to_label)} 个 synset")

    # 顺手验证猫科 label
    print("猫科 label 验证:")
    for name, syn in sorted(CAT_NAME_TO_SYNSET.items(), key=lambda x: x[1]):
        lbl = synset_to_label.get(syn, "未找到")
        print(f"  {syn}  {lbl:>4}  {name[:50]}")
    print()

    rows: list[tuple[str, int]] = []

    # ── 步骤 1：重新生成 imagenet_hf_10k.csv ──────────────────────────────────

    # 1a. 扫描 imagenet_hf_10k/（子文件夹名 = words 类别名）
    hf10k_count = 0
    if HF10K_DIR.exists():
        for class_dir in sorted(HF10K_DIR.iterdir()):
            if not class_dir.is_dir():
                continue
            label = words_to_label.get(class_dir.name)
            if label is None:
                # 尝试通过 CAT_NAME_TO_SYNSET 查找（文件夹名可能略有不同）
                syn = CAT_NAME_TO_SYNSET.get(class_dir.name)
                if syn:
                    label = synset_to_label.get(syn)
            if label is None:
                print(f"  [警告] 未识别目录: {class_dir.name}")
                continue
            for img in sorted(class_dir.glob("*")):
                if img.suffix.lower() not in (".jpg", ".jpeg", ".png"):
                    continue
                rel = str(Path("imagenet_hf_10k") / class_dir.name / img.name)
                rows.append((rel, label))
                hf10k_count += 1
    else:
        print(f"  [警告] 目录不存在: {HF10K_DIR}")
    print(f"imagenet_hf_10k 扫描:   {hf10k_count} 张")

    # 1b. 扫描 imagenet_cat_full/
    cat_count = 0
    if CAT_DIR.exists():
        for class_dir in sorted(CAT_DIR.iterdir()):
            if not class_dir.is_dir():
                continue
            syn = CAT_NAME_TO_SYNSET.get(class_dir.name)
            if syn is None:
                print(f"  [警告] 未识别目录: {class_dir.name}")
                continue
            label = synset_to_label[syn]
            for img in sorted(class_dir.glob("*.jpg")):
                rel = str(Path("imagenet_cat_full") / class_dir.name / img.name)
                rows.append((rel, label))
                cat_count += 1
    else:
        print(f"  [警告] 目录不存在: {CAT_DIR}")
    print(f"imagenet_cat_full 扫描: {cat_count} 张")

    write_csv(CSV_PATH, rows)
    print(f"imagenet_hf_10k.csv 重新生成: {len(rows)} 行\n")

    # ── 步骤 2：80/20 划分 → train.csv / val.csv ──────────────────────────────
    shuffled = list(rows)
    random.shuffle(shuffled)
    n_val      = int(len(shuffled) * VAL_RATIO)
    val_rows   = shuffled[:n_val]
    train_rows = shuffled[n_val:]

    write_csv(BASE_DIR / "train.csv", train_rows)
    write_csv(BASE_DIR / "val.csv",   val_rows)
    print(f"train.csv: {len(train_rows)} 行（80%）")
    print(f"val.csv:   {len(val_rows)} 行（20%）")

    # ── 步骤 3：test.csv = ILSVRC2012_img_val 全部 ────────────────────────────
    test_rows: list[tuple[str, int]] = []
    for fname, (_, _, _, plbl) in sorted(filename_to_row.items()):
        rel = str(Path("ILSVRC2012_img_val") / fname)
        test_rows.append((rel, plbl))

    write_csv(BASE_DIR / "test.csv", test_rows)
    print(f"test.csv:  {len(test_rows)} 行（ILSVRC2012_img_val 全部）")

    print("\n完成。请运行 baseline_eval.py 验证基准线。")


if __name__ == "__main__":
    main()
