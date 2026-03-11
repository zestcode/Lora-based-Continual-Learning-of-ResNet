"""
从 ILSVRC/imagenet-1k 倒序下载 parquet，提取猫科图片（标签 281-293），
每类 153 张，共 2000 张，保存到 imagenet_cat_full/。不更新 CSV。

运行前:
    huggingface-cli login
    pip install huggingface_hub pandas pyarrow pillow tqdm
"""

import io
import os
import shutil
from pathlib import Path

import pandas as pd
from huggingface_hub import hf_hub_download
from PIL import Image as PILImage
from tqdm import tqdm

# ── 配置 ──────────────────────────────────────────────────────────────────────
CAT_LABELS: dict[int, str] = {
    281: "tabby, tabby cat",
    282: "tiger cat",
    283: "Persian cat",
    284: "Siamese cat, Siamese",
    285: "Egyptian cat",
    286: "cougar, puma, catamount, mountain lion, painter, panther, Felis concolor",
    287: "lynx, catamount",
    288: "leopard, Panthera pardus",
    289: "snow leopard, ounce, Panthera uncia",
    290: "jaguar, panther, Panthera onca, Felis onca",
    291: "lion, king of beasts, Panthera leo",
    292: "tiger, Panthera tigris",
    293: "cheetah, chetah, Acinonyx jubatus",
}

TOTAL_SHARDS  = 294
MAX_PER_CLASS = 2000 // len(CAT_LABELS)   # 153 张/类

BASE_DIR   = Path(__file__).parent
OUTPUT_DIR = BASE_DIR / "imagenet_cat_full"
TMP_DIR    = BASE_DIR / "tmp_parquet"


def main() -> None:
    TMP_DIR.mkdir(parents=True, exist_ok=True)
    for class_name in CAT_LABELS.values():
        (OUTPUT_DIR / class_name).mkdir(parents=True, exist_ok=True)

    cat_label_set = set(CAT_LABELS.keys())
    counters: dict[int, int] = {lbl: 0 for lbl in cat_label_set}

    print(f"目标: 每类 {MAX_PER_CLASS} 张，共 {MAX_PER_CLASS * len(CAT_LABELS)} 张")
    print(f"倒序扫描 parquet（满足后提前停止）\n")

    for shard_idx in tqdm(range(TOTAL_SHARDS - 1, -1, -1), desc="进度", unit="shard"):

        if all(counters[lbl] >= MAX_PER_CLASS for lbl in cat_label_set):
            print(f"\n所有类已满，在 shard {shard_idx} 停止")
            break

        filename   = f"data/train-{shard_idx:05d}-of-{TOTAL_SHARDS:05d}.parquet"
        local_path = hf_hub_download(
            repo_id="ILSVRC/imagenet-1k",
            repo_type="dataset",
            filename=filename,
            local_dir=str(TMP_DIR),
        )

        df     = pd.read_parquet(local_path)
        cat_df = df[df["label"].isin(cat_label_set)]

        for _, row in cat_df.iterrows():
            lbl = int(row["label"])
            if counters[lbl] >= MAX_PER_CLASS:
                continue

            img_data = row["image"]
            if isinstance(img_data, dict):
                img = PILImage.open(io.BytesIO(img_data["bytes"]))
            elif isinstance(img_data, bytes):
                img = PILImage.open(io.BytesIO(img_data))
            else:
                img = img_data

            out_path = OUTPUT_DIR / CAT_LABELS[lbl] / f"{counters[lbl]:05d}.jpg"
            img.convert("RGB").save(out_path, format="JPEG", quality=95)
            counters[lbl] += 1

        total = sum(counters.values())
        tqdm.write(f"  shard {shard_idx:03d} | 已收集 {total}/{MAX_PER_CLASS * len(CAT_LABELS)} 张")

        os.remove(local_path)

    shutil.rmtree(TMP_DIR, ignore_errors=True)

    print("\n── 各类下载张数 ──")
    for lbl in sorted(counters):
        print(f"  {lbl}  {CAT_LABELS[lbl]:<60}  {counters[lbl]:>4} 张")
    print(f"\n合计: {sum(counters.values())} 张")
    print(f"保存至: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
