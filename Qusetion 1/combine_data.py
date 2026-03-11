"""
将 imagenet_cat-20260310T044606Z-3-001/imagenet_cat/ 里的图片
合并到 imagenet_cat_full/，同类别自动合并，编号从现有数量接续。

源目录结构:  imagenet_cat/{synset_folder}/{image}.JPEG
目标结构:    imagenet_cat_full/{class_name}/{index:05d}.jpg
"""

import shutil
from pathlib import Path

# ── synset 文件夹名 → 目标类名（imagenet_cat_full 中的文件夹名）────────────────
SYNSET_TO_CLASS: dict[str, str] = {
    "n02123045_tabby":       "tabby, tabby cat",
    "n02123159_tiger_cat":   "tiger cat",
    "n02123394_Persian_cat": "Persian cat",
    "n02123597_Siamese_cat": "Siamese cat, Siamese",
    "n02124075_Egyptian_cat":"Egyptian cat",
    "n02125311_cougar":      "cougar, puma, catamount, mountain lion, painter, panther, Felis concolor",
    "n02127052_lynx":        "lynx, catamount",
    "n02128385_leopard":     "leopard, Panthera pardus",
    "n02128757_snow_leopard":"snow leopard, ounce, Panthera uncia",
    "n02128925_jaguar":      "jaguar, panther, Panthera onca, Felis onca",
    "n02129165_lion":        "lion, king of beasts, Panthera leo",
    "n02129604_tiger":       "tiger, Panthera tigris",
    "n02130308_cheetah":     "cheetah, chetah, Acinonyx jubatus",
}

BASE_DIR   = Path(__file__).parent
SRC_ROOT   = BASE_DIR / "imagenet_cat-20260310T044606Z-3-001" / "imagenet_cat"
DST_ROOT   = BASE_DIR / "imagenet_cat_full"


def main() -> None:
    total_copied = 0

    for synset_folder, class_name in SYNSET_TO_CLASS.items():
        src_dir = SRC_ROOT / synset_folder
        dst_dir = DST_ROOT / class_name

        if not src_dir.exists():
            print(f"[跳过] 源目录不存在: {src_dir}")
            continue

        dst_dir.mkdir(parents=True, exist_ok=True)

        # 现有文件数 → 接续编号起点
        existing = len(list(dst_dir.glob("*.jpg")))

        src_images = sorted(
            f for f in src_dir.iterdir()
            if f.suffix.lower() in (".jpg", ".jpeg", ".png", ".JPEG")
        )

        copied = 0
        for i, src_file in enumerate(src_images):
            dst_file = dst_dir / f"{existing + i:05d}.jpg"
            shutil.copy2(src_file, dst_file)
            copied += 1

        total_copied += copied
        print(f"  {class_name[:45]:<45}  已有 {existing:>4} + 新增 {copied:>4} = {existing+copied:>4} 张")

    print(f"\n合计新增: {total_copied} 张")
    print(f"目标目录: {DST_ROOT}")


if __name__ == "__main__":
    main()
