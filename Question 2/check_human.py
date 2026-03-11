"""
check_human.py
--------------
用 YOLOv8 验证误触发（FP）图片中是否真的含有人物（COCO class 0: person）。

安装依赖：
    pip install ultralytics

运行：
    python check_human.py
    python check_human.py --fp_dir results/false_positives
    python check_human.py --fp_dir results/false_positives --conf 0.25 --model yolov8s.pt
"""

import argparse
import csv
import os
from pathlib import Path

VALID_EXTS = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}
PERSON_CLS = 0   # COCO class 0 = person


def yolo_check_dir(fp_dir, yolo_model='yolov8n.pt', conf=0.25, batch_size=16):
    """
    用 YOLOv8 检测 fp_dir 下每张图片是否含人（COCO class 0）。
    返回 list of dict: [{'filename', 'has_person', 'max_conf'}, ...]
    可被 test_all.py 直接 import 调用。
    """
    try:
        from ultralytics import YOLO
    except ImportError:
        raise ImportError("未找到 ultralytics，请安装：pip install ultralytics")

    img_paths = sorted(
        p for p in Path(fp_dir).iterdir()
        if p.is_file() and p.suffix.lower() in VALID_EXTS
    )
    if not img_paths:
        return []

    model = YOLO(yolo_model)
    results_list = []

    for start in range(0, len(img_paths), batch_size):
        batch = img_paths[start:start + batch_size]
        preds = model.predict([str(p) for p in batch],
                              conf=conf, classes=[PERSON_CLS], verbose=False)
        for path, pred in zip(batch, preds):
            boxes      = pred.boxes
            has_person = False
            max_conf   = 0.0
            if boxes is not None and len(boxes) > 0:
                person_mask = boxes.cls.cpu().int() == PERSON_CLS
                if person_mask.any():
                    has_person = True
                    max_conf   = float(boxes.conf[person_mask].max().cpu())
            results_list.append({
                'filename':   path.name,
                'has_person': has_person,
                'max_conf':   round(max_conf, 4),
            })

        done = min(start + batch_size, len(img_paths))
        print(f"  YOLO [{done:>5}/{len(img_paths)}] 推理中...", end='\r')

    print()
    return results_list


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--fp_dir',  default=r'results\false_positives',
                        help='FP 图片目录（test_all.py --save_fp 的输出）')
    parser.add_argument('--model',   default='yolov8n.pt',
                        help='YOLOv8 权重（yolov8n/s/m/l/x.pt，首次运行自动下载）')
    parser.add_argument('--conf',    type=float, default=0.25,
                        help='置信度阈值（默认 0.25）')
    parser.add_argument('--batch',   type=int,   default=16)
    parser.add_argument('--out_csv', default='',
                        help='结果 CSV（默认保存到 fp_dir/yolo_check.csv）')
    args = parser.parse_args()

    if not os.path.isdir(args.fp_dir):
        print(f"错误：目录不存在 → {args.fp_dir}")
        return

    print(f"FP 目录 : {args.fp_dir}")
    print(f"模型    : {args.model}  |  conf ≥ {args.conf}")

    try:
        results_list = yolo_check_dir(args.fp_dir, args.model, args.conf, args.batch)
    except ImportError as e:
        print(e)
        return

    if not results_list:
        print(f"  {args.fp_dir}/ 中没有找到图片文件")
        return

    # ── 统计 ──────────────────────────────────────────────────
    n_total      = len(results_list)
    n_has_person = sum(1 for r in results_list if r['has_person'])
    n_no_person  = n_total - n_has_person

    print("\n" + "=" * 56)
    print(f"  YOLOv8 验证结果（conf ≥ {args.conf}）")
    print("-" * 56)
    print(f"  总 FP 图片数                   : {n_total:>6}")
    print(f"  YOLO 检出人（LoRA 可能正确）   : {n_has_person:>6}  ({100*n_has_person/n_total:.1f}%)")
    print(f"  YOLO 未检出人（真正误触发）    : {n_no_person:>6}  ({100*n_no_person/n_total:.1f}%)")
    print("=" * 56)

    # 按置信度排序
    sorted_res = sorted(results_list, key=lambda r: r['max_conf'], reverse=True)

    print("\n  Top-10 最高置信度（YOLO 最确定有人）：")
    for r in sorted_res[:10]:
        tag = "含人" if r['has_person'] else "无人"
        print(f"    [{tag}] conf={r['max_conf']:.4f}  {r['filename']}")

    print("\n  Top-10 最低置信度（最明确的误触发）：")
    for r in sorted_res[-10:]:
        tag = "含人" if r['has_person'] else "无人"
        print(f"    [{tag}] conf={r['max_conf']:.4f}  {r['filename']}")

    # ── 保存 CSV ──────────────────────────────────────────────
    out_csv = args.out_csv or os.path.join(args.fp_dir, 'yolo_check.csv')
    with open(out_csv, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=['filename', 'has_person', 'max_conf'])
        writer.writeheader()
        writer.writerows(sorted_res)
    print(f"\n  详细结果已保存 → {out_csv}")


if __name__ == '__main__':
    main()
