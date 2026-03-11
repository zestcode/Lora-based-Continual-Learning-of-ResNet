"""
prepare_data.py
---------------
负责数据清洗，生成正负样本均衡的 train / val / test 数据集。
负样本从 ImageNet val 的每个类别中均匀采样，总共 5000 张。

输入目录结构：
    data/
    ├── human/              ← 888 张 human 图片（平铺，无子目录）
    │   ├── img001.jpg
    │   └── ...
    └── imagenet_val/       ← ImageNet val set（ImageFolder 标准格式）
        ├── n01440764/
        ├── n01443537/
        └── ...

输出：
    data/
    ├── train.csv
    ├── val.csv
    └── test.csv
"""

import os
import csv
import random
from pathlib import Path
from PIL import Image

# ============================================================
# 配置
# ============================================================
CFG = {
    'human_dir':      'Data1/SD_HUMAN',
    'imagenet_dir':   'Data1/ILSVRC2012_img_val',   # 平铺的 val 图片目录
    'val_labels_csv': 'imagenet_val_labels.csv',     # read_meta_mat.py 生成的标签 CSV
    'output_dir':     'Data1/prepared',             # 输出 CSV 的目录
    'new_label':      1000,
    'train_ratio':    0.7,
    'val_ratio':      0.15,
    'neg_total':      5000,
    'seed':           42,
    'valid_exts':     {'.jpg', '.jpeg', '.png', '.bmp', '.webp'},
    'min_size':       32,
}


# ============================================================
# 工具函数
# ============================================================
def is_valid_image(path, min_size):
    try:
        with Image.open(path) as img:
            w, h = img.size
            return w >= min_size and h >= min_size
    except Exception:
        return False


def collect_images(directory, valid_exts):
    paths = []
    for root, _, files in os.walk(directory):
        for fname in files:
            if Path(fname).suffix.lower() in valid_exts:
                paths.append(os.path.join(root, fname))
    return paths


def split_indices(n, train_r, val_r, seed):
    rng = random.Random(seed)
    idx = list(range(n))
    rng.shuffle(idx)
    t = int(n * train_r)
    v = int(n * val_r)
    return idx[:t], idx[t:t+v], idx[t+v:]


def save_csv(records, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['path', 'label'])
        writer.writerows(records)
    print(f"  保存 {len(records):>6} 条 → {path}")


# ============================================================
# 均匀采样负样本
# ============================================================
def sample_neg_uniform(imagenet_dir, val_labels_csv, valid_exts, neg_total, seed):
    """
    从平铺的 ImageNet val 目录中，结合 val_labels_csv 均匀采样。

    val_labels_csv 格式（由 read_meta_mat.py 生成）：
        filename,ilsvrc_id,synset,name
        ILSVRC2012_val_00000001.JPEG,490,n02869837,...

    neg_total=5000，1000 类 → 每类采样 5 张。
    返回：
        sampled      : list of (image_path, label)
        dir_to_label : dict synset → label index（字母序）
    """
    # 读取 CSV，构建 filename → (ilsvrc_id, synset) 映射
    filename_to_info = {}
    synsets_seen = set()
    with open(val_labels_csv, newline='', encoding='utf-8') as f:
        for row in csv.DictReader(f):
            filename_to_info[row['filename']] = {
                'ilsvrc_id': int(row['ilsvrc_id']),
                'synset':    row['synset'],
            }
            synsets_seen.add(row['synset'])

    # synset 字母序 → label index（与 torchvision 预训练模型一致）
    dir_to_label = {s: i for i, s in enumerate(sorted(synsets_seen))}

    # 按 synset 分组图片
    synset_to_files = {}
    imagenet_path   = Path(imagenet_dir)
    for fname, info in filename_to_info.items():
        fpath = imagenet_path / fname
        if not fpath.exists():
            continue
        if fpath.suffix.lower() not in valid_exts:
            continue
        s = info['synset']
        synset_to_files.setdefault(s, []).append(str(fpath))

    n_classes = len(synset_to_files)
    if n_classes == 0:
        raise RuntimeError(
            f"在 {imagenet_dir} 中找不到任何图片，"
            f"请检查路径或 val_labels_csv 是否正确"
        )

    per_class = neg_total // n_classes
    remainder = neg_total - per_class * n_classes
    print(f"  共 {n_classes} 个类别，每类采样 {per_class} 张"
          f"（前 {remainder} 个类额外多采样 1 张）")

    rng     = random.Random(seed)
    sampled = []   # list of (path, label)

    for i, (synset, files) in enumerate(sorted(synset_to_files.items())):
        label = dir_to_label[synset]
        quota = per_class + (1 if i < remainder else 0)
        chosen = files if len(files) <= quota else rng.sample(files, quota)
        for p in chosen:
            sampled.append((p, label))

    print(f"  实际采样负样本：{len(sampled)} 张")
    return sampled, dir_to_label


# ============================================================
# 主流程
# ============================================================
def prepare(cfg):
    random.seed(cfg['seed'])

    # -------------------- 1. 收集正样本 --------------------
    print("[1/4] 收集 human 图片...")
    human_imgs  = collect_images(cfg['human_dir'], cfg['valid_exts'])
    valid_human = [p for p in human_imgs if is_valid_image(p, cfg['min_size'])]
    invalid     = len(human_imgs) - len(valid_human)
    print(f"  有效: {len(valid_human)} | 过滤掉: {invalid} 张（损坏/过小）")

    if len(valid_human) == 0:
        raise RuntimeError(f"human 目录下没有有效图片：{cfg['human_dir']}")

    # -------------------- 2. 均匀采样负样本 --------------------
    print(f"\n[2/4] 从 ImageNet val 均匀采样 {cfg['neg_total']} 张负样本...")
    all_neg, dir_to_label = sample_neg_uniform(
        cfg['imagenet_dir'], cfg['val_labels_csv'],
        cfg['valid_exts'], cfg['neg_total'], cfg['seed']
    )

    # -------------------- 3. 划分 human --------------------
    print("\n[3/4] 划分数据集...")
    n = len(valid_human)
    tr_idx, va_idx, te_idx = split_indices(n, cfg['train_ratio'], cfg['val_ratio'], cfg['seed'])
    pos_train = [valid_human[i] for i in tr_idx]
    pos_val   = [valid_human[i] for i in va_idx]
    pos_test  = [valid_human[i] for i in te_idx]
    print(f"  Human → train={len(pos_train)} | val={len(pos_val)} | test={len(pos_test)}")

    # 负样本同样按相同比例划分，保证三个 split 都覆盖所有类别
    neg_n = len(all_neg)
    neg_tr_idx, neg_va_idx, neg_te_idx = split_indices(
        neg_n, cfg['train_ratio'], cfg['val_ratio'], cfg['seed']
    )
    neg_train = [all_neg[i] for i in neg_tr_idx]
    neg_val   = [all_neg[i] for i in neg_va_idx]
    neg_test  = [all_neg[i] for i in neg_te_idx]
    print(f"  负样本 → train={len(neg_train)} | val={len(neg_val)} | test={len(neg_test)}")

    # -------------------- 4. 组装并保存 --------------------
    def build_records(pos_paths, neg_path_label_pairs):
        records = [(p, cfg['new_label']) for p in pos_paths]
        records += list(neg_path_label_pairs)
        random.shuffle(records)
        return records

    # 负样本已经是 (path, label) 对，直接按索引划分
    neg_tr = [all_neg[i] for i in neg_tr_idx]
    neg_va = [all_neg[i] for i in neg_va_idx]
    neg_te = [all_neg[i] for i in neg_te_idx]

    train_records = build_records(pos_train, neg_tr)
    val_records   = build_records(pos_val,   neg_va)
    test_records  = build_records(pos_test,  neg_te)

    print("\n[4/4] 保存 CSV...")
    save_csv(train_records, os.path.join(cfg['output_dir'], 'train.csv'))
    save_csv(val_records,   os.path.join(cfg['output_dir'], 'val.csv'))
    save_csv(test_records,  os.path.join(cfg['output_dir'], 'test.csv'))

    # -------------------- 摘要 --------------------
    print("\n========== 数据集摘要 ==========")
    for name, records in [('train', train_records), ('val', val_records), ('test', test_records)]:
        n_pos = sum(1 for _, l in records if l == cfg['new_label'])
        n_neg = len(records) - n_pos
        print(f"  {name:5s}: 共 {len(records):>5} 条 | human={n_pos} | 旧类={n_neg} | 比例=1:{n_neg//max(n_pos,1)}")
    print("=================================")


if __name__ == '__main__':
    prepare(CFG)