"""
read_meta_mat.py
----------------
从 ILSVRC2012_devkit_t12/data/meta.mat 读取类别信息，
并结合 ground truth 文件生成 val 图片的标签 CSV。

输出文件：
    imagenet_classes.csv       ← 完整类别映射表
    imagenet_synsets.txt       ← 按 ILSVRC_ID 顺序的 synset 列表
    imagenet_val_labels.csv    ← val 图片文件名 → 类别标签
"""

import os
import csv
import scipy.io

META_MAT    = 'ILSVRC2012_devkit_t12/data/meta.mat'
GT_FILE     = 'ILSVRC2012_devkit_t12/data/ILSVRC2012_validation_ground_truth.txt'
VAL_DIR     = 'ILSVRC2012_img_val'
OUT_CSV     = 'imagenet_classes.csv'
OUT_SYNSETS = 'imagenet_synsets.txt'
OUT_VAL_CSV = 'imagenet_val_labels.csv'


# ============================================================
# 读取 meta.mat
# ============================================================
def read_meta(mat_path):
    """
    读取 meta.mat，返回列表，每个元素：
        {'ilsvrc_id': int, 'synset': str, 'name': str}
    按 ilsvrc_id 升序排列，只保留 1~1000 的叶节点。
    """
    meta = scipy.io.loadmat(mat_path, squeeze_me=True)
    records = []
    for item in meta['synsets']:
        ilsvrc_id = int(item[0])
        synset    = str(item[1])
        name      = str(item[2])
        if 1 <= ilsvrc_id <= 1000:
            records.append({'ilsvrc_id': ilsvrc_id, 'synset': synset, 'name': name})
    records.sort(key=lambda x: x['ilsvrc_id'])
    return records


def build_mappings(records):
    """构建三种常用映射"""
    id_to_synset = {r['ilsvrc_id']: r['synset'] for r in records}
    id_to_name   = {r['ilsvrc_id']: r['name']   for r in records}
    synset_to_id = {r['synset']: r['ilsvrc_id'] for r in records}
    return id_to_synset, id_to_name, synset_to_id


# ============================================================
# 保存文件
# ============================================================
def save_csv(records, out_path):
    """保存完整类别映射表"""
    with open(out_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=['ilsvrc_id', 'synset', 'name'])
        writer.writeheader()
        writer.writerows(records)
    print(f"保存类别映射 → {out_path}")


def save_synsets(records, out_path):
    """保存 synset 列表，第 i 行对应 ilsvrc_id=i"""
    with open(out_path, 'w') as f:
        for r in records:
            f.write(r['synset'] + '\n')
    print(f"保存 synset 列表 → {out_path}")


def save_val_labels(gt_file, val_dir, id_to_synset, id_to_name, out_path):
    """
    读取 ground truth，将每张 val 图片的文件名和类别标签导出为 CSV。

    输出格式：
        filename,ilsvrc_id,synset,name
        ILSVRC2012_val_00000001.JPEG,490,n02869837,"bonnet, poke bonnet"
        ...
    """
    # 读取 ground truth
    with open(gt_file) as f:
        gt_ids = [int(line.strip()) for line in f]

    # 图片文件名按字母序排列，与 gt 一一对应
    valid_exts = {'.jpeg', '.jpg', '.JPEG'}
    img_files  = sorted([
        fname for fname in os.listdir(val_dir)
        if os.path.splitext(fname)[1] in valid_exts
    ])

    if len(img_files) != len(gt_ids):
        raise RuntimeError(
            f"图片数量 {len(img_files)} 与 ground truth 数量 {len(gt_ids)} 不一致，"
            f"请检查 VAL_DIR 是否正确"
        )

    with open(out_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['filename', 'ilsvrc_id', 'synset', 'name'])
        for fname, gt_id in zip(img_files, gt_ids):
            writer.writerow([
                fname,
                gt_id,
                id_to_synset.get(gt_id, ''),
                id_to_name.get(gt_id, ''),
            ])

    print(f"保存 val 标签   → {out_path}（共 {len(img_files)} 条）")
    print("  预览前 3 条：")
    for fname, gt_id in zip(img_files[:3], gt_ids[:3]):
        print(f"    {fname} → ID={gt_id} | {id_to_synset.get(gt_id)} | {id_to_name.get(gt_id)}")


# ============================================================
# 主函数
# ============================================================
def main():
    for path in [META_MAT, GT_FILE, VAL_DIR]:
        if not os.path.exists(path):
            raise FileNotFoundError(f"找不到：{path}")

    # 读取 meta.mat
    print("[1/4] 读取 meta.mat...")
    records = read_meta(META_MAT)
    id_to_synset, id_to_name, synset_to_id = build_mappings(records)

    # 打印预览
    print(f"  读取到 {len(records)} 个类别，前 5 条：")
    print(f"  {'ILSVRC_ID':>10} {'Synset':>12}  Name")
    print("  " + "-" * 50)
    for r in records[:5]:
        print(f"  {r['ilsvrc_id']:>10} {r['synset']:>12}  {r['name']}")

    # 保存三个文件
    print("\n[2/4] 保存类别映射 CSV...")
    save_csv(records, OUT_CSV)

    print("\n[3/4] 保存 synset 列表...")
    save_synsets(records, OUT_SYNSETS)

    print("\n[4/4] 生成 val 标签 CSV...")
    save_val_labels(GT_FILE, VAL_DIR, id_to_synset, id_to_name, OUT_VAL_CSV)

    print("\n完成。")
    return id_to_synset, id_to_name, synset_to_id


if __name__ == '__main__':
    main()