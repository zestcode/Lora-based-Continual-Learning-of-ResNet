"""
test_all.py
-----------
使用 Train.py 的 build_splits() test 分割评估 LoRA 模型：
  正样本：SD_HUMAN test split（label=1000）
  负样本：完整 ImageNet val 50K（label=0~999）

统计：
  - Human Recall    : TP / (TP + FN)
  - Human Precision : TP / (TP + FP)
  - Non-human acc   : 非 human 样本正确率
  - Overall acc     : 总体准确率

运行方式：
    python test_all.py
    python test_all.py --ckpt lora_head.pth --save_fp --fp_dir results/false_positives
"""

import argparse
import os
import shutil
from pathlib import Path

import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from PIL import Image

from Train import build_model, load_ckpt, build_splits, CFG


# ============================================================
# Dataset
# ============================================================
class RecordDataset(Dataset):
    """从 (path, label) 列表构建，__getitem__ 同时返回 path。"""
    def __init__(self, records, transform):
        self.records   = records
        self.transform = transform

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        path, label = self.records[idx]
        img = Image.open(path).convert('RGB')
        return self.transform(img), label, path


# ============================================================
# 评估
# ============================================================
@torch.no_grad()
def evaluate(model, loader, device, new_label: int = 1000, save_fp_dir: str = None):
    model.eval()

    if save_fp_dir:
        # 清空旧文件，避免残留
        if os.path.isdir(save_fp_dir):
            for f in Path(save_fp_dir).iterdir():
                if f.is_file() and f.suffix.lower() in {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}:
                    f.unlink()
        os.makedirs(save_fp_dir, exist_ok=True)

    human_correct,  human_total  = 0, 0
    nothum_correct, nothum_total = 0, 0
    false_positives = 0
    fp_counter      = 0

    for imgs, labels, paths in loader:
        imgs, labels = imgs.to(device), labels.to(device)
        preds = model(imgs).argmax(dim=1)

        # Human 样本（label == new_label）
        hm = labels == new_label
        if hm.any():
            human_correct += (preds[hm] == new_label).sum().item()
            human_total   += hm.sum().item()

        # 非 human 样本（label 0~999）
        nm = labels != new_label
        if nm.any():
            nm_cpu          = nm.cpu()
            preds_cpu       = preds.cpu()
            nothum_correct  += (preds[nm] != new_label).sum().item()
            false_positives += (preds[nm] == new_label).sum().item()
            nothum_total    += nm.sum().item()

            if save_fp_dir:
                nm_indices = nm_cpu.nonzero(as_tuple=True)[0].tolist()
                for local_i, global_i in enumerate(nm_indices):
                    if preds_cpu[global_i].item() == new_label:
                        src = paths[global_i]
                        dst = os.path.join(save_fp_dir,
                                           f"fp_{fp_counter:06d}_{Path(src).name}")
                        shutil.copy2(src, dst)
                        fp_counter += 1

    total   = human_total + nothum_total
    correct = human_correct + nothum_correct

    human_acc  = human_correct  / human_total  if human_total  > 0 else None
    nothum_acc = nothum_correct / nothum_total if nothum_total > 0 else None
    overall    = correct / total               if total        > 0 else None

    recall    = human_acc
    tp_fp     = human_correct + false_positives
    precision = human_correct / tp_fp if tp_fp > 0 else None

    return {
        'human_correct':   human_correct,
        'human_recall':    recall,
        'human_precision': precision,
        'human_n':         human_total,
        'false_positives': false_positives,
        'nothum_acc':      nothum_acc,
        'nothum_n':        nothum_total,
        'overall_acc':     overall,
        'total_n':         total,
    }


# ============================================================
# YOLO 修正 + 对比图
# ============================================================
def refine_test_data(res, fp_dir,
                     yolo_model='yolov8n.pt', yolo_conf=0.25, yolo_batch=16):
    """
    用 YOLOv8 验证已保存的 FP 图片，计算修正后的 Precision/Recall。

    逻辑：
      - FP 图片中 YOLO 检出人 → LoRA 可能正确（数据集标注有误/模糊）
        → 从 FP 中移除，不计入误触发
      - 修正后 FP  = 原始 FP - YOLO 检出人数
      - 修正后 Precision = TP / (TP + 修正后 FP)
      - Recall 不变（仅取决于正样本，与 FP 无关）

    返回 refined_res dict，结构与 evaluate() 返回值相同。
    """
    from check_human import yolo_check_dir

    if not os.path.isdir(fp_dir):
        raise FileNotFoundError(f"FP 目录不存在：{fp_dir}，请先用 --save_fp 保存 FP 图片")

    print(f"\n[Refine] YOLO 验证 FP 图片（{fp_dir}/）...")
    yolo_results = yolo_check_dir(fp_dir, yolo_model, yolo_conf, yolo_batch)

    n_fp_total        = len(yolo_results)
    n_yolo_human      = sum(1 for r in yolo_results if r['has_person'])
    n_true_fp         = n_fp_total - n_yolo_human

    print(f"  FP 总数           : {n_fp_total}")
    print(f"  YOLO 检出含人     : {n_yolo_human}  → 从 FP 中移除（LoRA 可能正确）")
    print(f"  修正后真实 FP     : {n_true_fp}")

    tp            = res['human_correct']
    refined_tp_fp = tp + n_true_fp
    refined_prec  = tp / refined_tp_fp if refined_tp_fp > 0 else None

    refined_res = dict(res)
    refined_res['false_positives'] = n_true_fp
    refined_res['human_precision'] = refined_prec
    # recall 不变
    return refined_res, n_yolo_human


def plot_refined_comparison(original, refined, n_yolo_human, out_path):
    """
    绘制修正前 vs 修正后的 Recall / Precision 对比柱状图。
    """
    def pct(v): return v * 100 if v is not None else 0.

    metrics   = ['Human Recall', 'Human Precision']
    orig_vals = [pct(original['human_recall']), pct(original['human_precision'])]
    ref_vals  = [pct(refined['human_recall']),  pct(refined['human_precision'])]

    x     = range(len(metrics))
    width = 0.35

    _, ax = plt.subplots(figsize=(8, 6))

    bars_orig = ax.bar([i - width/2 for i in x], orig_vals, width,
                       label='Original\n(before YOLO refinement)',
                       color='#AED6F1', edgecolor='#2471A3', linewidth=1.2)
    bars_ref  = ax.bar([i + width/2 for i in x], ref_vals,  width,
                       label='YOLO-Refined\n(FP with human removed)',
                       color='#A9DFBF', edgecolor='#1E8449', linewidth=1.2)

    for bar in bars_orig:
        v = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2, v + 0.5,
                f'{v:.2f}%', ha='center', va='bottom', fontsize=10, color='#2471A3')
    for bar in bars_ref:
        v = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2, v + 0.5,
                f'{v:.2f}%', ha='center', va='bottom', fontsize=10, color='#1E8449',
                fontweight='bold')

    # 样本数标注
    n_labels = [
        f'human n={original["human_n"]}',
        f'FP: {original["false_positives"]} → {refined["false_positives"]}\n'
        f'(YOLO removed {n_yolo_human})',
    ]
    for i, nl in enumerate(n_labels):
        ax.text(i, -0.14, nl, ha='center', fontsize=8.5, color='gray',
                transform=ax.get_xaxis_transform())

    ax.set_xticks(list(x))
    ax.set_xticklabels(metrics, fontsize=12)
    max_val = max(orig_vals + ref_vals)
    ax.set_ylim(0, min(max_val + 15, 105))
    ax.set_ylabel('Score (%)', fontsize=12)
    ax.set_title('Human Recall & Precision\nBefore vs After YOLO Refinement',
                 fontsize=13, fontweight='bold', pad=12)
    ax.legend(fontsize=10, loc='lower right')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.yaxis.grid(True, linestyle='--', alpha=0.4)
    ax.set_axisbelow(True)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  对比图 → {out_path}")


# ============================================================
# Main
# ============================================================
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--ckpt',    default=CFG['save_path'], help='LoRA checkpoint')
    parser.add_argument('--batch',   type=int, default=128)
    parser.add_argument('--workers', type=int, default=0)
    parser.add_argument('--save_fp',    action='store_true',
                        help='保存被误判为 human 的图片')
    parser.add_argument('--fp_dir',     default='fp_images',
                        help='FP 图片保存目录（默认 fp_images/）')
    parser.add_argument('--refine',     action='store_true',
                        help='用 YOLOv8 修正 FP，绘制修正前后对比图（需先 --save_fp 或同时使用）')
    parser.add_argument('--yolo_model', default='yolov8n.pt',
                        help='YOLOv8 权重（默认 yolov8n.pt）')
    parser.add_argument('--yolo_conf',  type=float, default=0.25,
                        help='YOLOv8 置信度阈值（默认 0.25）')
    parser.add_argument('--fig_dir',    default='figures',
                        help='对比图保存目录（默认 figures/）')
    args = parser.parse_args()

    if args.refine:
        args.save_fp = True   # refine 必须先有 FP 图片

    device = CFG['device']
    print(f"Device : {device}")

    # ---------- 数据 ----------
    print("\n[Step 1] 加载 test 分割（SD_HUMAN test split + ImageNet val 50K）...")
    _, _, test_records = build_splits(CFG)
    n_pos = sum(1 for _, l in test_records if l == CFG['new_label'])
    n_neg = len(test_records) - n_pos
    print(f"  test 共 {len(test_records)} 张 | human={n_pos} | 旧类={n_neg}")

    tf = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    dataset = RecordDataset(test_records, tf)
    loader  = DataLoader(dataset, batch_size=args.batch, shuffle=False,
                         num_workers=args.workers, pin_memory=(device == 'cuda'))

    # ---------- 模型 ----------
    print(f"\n[Step 2] 加载模型 ← {args.ckpt}")
    model = build_model(CFG)
    model, _, _ = load_ckpt(model, args.ckpt, device)

    # ---------- 评估 ----------
    fp_dir = args.fp_dir if args.save_fp else None
    if fp_dir:
        print(f"\n[Step 3] 推理中（FP 图片将保存至 {fp_dir}/）...")
    else:
        print("\n[Step 3] 推理中，请稍候...")
    res = evaluate(model, loader, device, CFG['new_label'], save_fp_dir=fp_dir)

    # ---------- 结果 ----------
    def fmt(v): return f"{v*100:.2f}%" if v is not None else "N/A"

    print("\n" + "=" * 58)
    print(f"  Human Recall    (TP/P,  {res['human_n']:>6} human)   : {fmt(res['human_recall'])}")
    print(f"  Human Precision (TP/P', FP={res['false_positives']})     : {fmt(res['human_precision'])}")
    print(f"  Non-human acc   ({res['nothum_n']:>6} non-human)   : {fmt(res['nothum_acc'])}")
    print(f"  Overall accuracy ({res['total_n']:>6} total)      : {fmt(res['overall_acc'])}")
    print("=" * 58)
    if fp_dir and res['false_positives'] > 0:
        print(f"\n  FP 图片已保存至 {fp_dir}/  ({res['false_positives']} 张)")

    # ---------- YOLO 修正 ----------
    if args.refine:
        os.makedirs(args.fig_dir, exist_ok=True)
        refined_res, n_yolo_human = refine_test_data(
            res, fp_dir,
            yolo_model=args.yolo_model,
            yolo_conf=args.yolo_conf,
        )

        print("\n" + "=" * 58)
        print("  修正后指标（YOLO 去除含人 FP）")
        print("-" * 58)
        print(f"  Human Recall    (不变)                    : {fmt(refined_res['human_recall'])}")
        print(f"  Human Precision (FP: {res['false_positives']} → {refined_res['false_positives']}) : {fmt(refined_res['human_precision'])}")
        print("=" * 58)

        out_path = os.path.join(args.fig_dir, 'refined_comparison.png')
        plot_refined_comparison(res, refined_res, n_yolo_human, out_path)


if __name__ == '__main__':
    main()
