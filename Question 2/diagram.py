"""
diagram.py
----------
1. 在 test 集上同时评估两个模型（单次遍历）：
     - Base ResNet50（ImageNet 预训练，1000类，无 LoRA）
     - LoRA 模型   （ResNet50 + IsolatedLoRAHead，1001类）
   统计三项指标并绘制对比柱状图。

2. 绘制网络结构示意图（ResNet50 + IsolatedLoRAHead）。

运行：
    python diagram.py
    python diagram.py --out_dir figures
"""

import argparse
import os

import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from torchvision import models

from Train import build_model, load_ckpt, get_loaders, CFG


# ============================================================
# 单次遍历同时评估两个模型
# ============================================================
@torch.no_grad()
def evaluate_both(lora_model, base_model, loader, device, new_label):
    """
    一次 DataLoader 遍历，同时计算：
      LoRA  → human_acc, old_acc, overall_acc
      Base  → old_acc（base 无法预测 human，human_acc 恒为 0）
    """
    lora_model.eval()
    base_model.eval()

    lora_hc, lora_hn = 0, 0   # human correct / total
    lora_oc, lora_on = 0, 0   # old   correct / total
    lora_fp          = 0      # old-class samples predicted as human (FP)
    base_oc, base_on = 0, 0

    for imgs, labels in loader:
        imgs, labels = imgs.to(device), labels.to(device)

        lora_preds = lora_model(imgs).argmax(dim=1)   # 1001-class
        base_preds = base_model(imgs).argmax(dim=1)   # 1000-class

        hm = labels == new_label   # human mask
        om = ~hm                   # old-class mask

        if hm.any():
            lora_hc += (lora_preds[hm] == new_label).sum().item()
            lora_hn += hm.sum().item()

        if om.any():
            lora_oc += (lora_preds[om] == labels[om]).sum().item()
            lora_fp += (lora_preds[om] == new_label).sum().item()
            lora_on += om.sum().item()
            base_oc += (base_preds[om] == labels[om]).sum().item()
            base_on += om.sum().item()

    total = lora_hn + lora_on

    lora_recall    = lora_hc / lora_hn if lora_hn > 0 else 0.
    lora_tp_fp     = lora_hc + lora_fp
    lora_precision = lora_hc / lora_tp_fp if lora_tp_fp > 0 else 0.

    lora = {
        'human_acc':       lora_recall,
        'human_recall':    lora_recall,
        'human_precision': lora_precision,
        'old_acc':         lora_oc / lora_on if lora_on > 0 else 0.,
        'overall_acc':     (lora_hc + lora_oc) / total if total > 0 else 0.,
        'human_n': lora_hn,
        'old_n':   lora_on,
        'false_positives': lora_fp,
    }
    # Base ResNet50: 输出 1000 类，永远不会预测 class 1000
    # → human_recall=0, human_precision=N/A (TP=0, FP=0)
    base = {
        'human_acc':       0.,
        'human_recall':    0.,
        'human_precision': None,   # 无法计算（分母=0）
        'old_acc':         base_oc / base_on if base_on > 0 else 0.,
        'overall_acc':     base_oc / total if total > 0 else 0.,
        'human_n': lora_hn,
        'old_n':   base_on,
        'false_positives': 0,
    }
    return lora, base


# ============================================================
# 图1：对比柱状图
# ============================================================
def plot_comparison(lora: dict, base: dict, out_path: str):
    metrics = [
        'Human Recall\n(new class)',
        'Human Precision\n(new class)',
        'Old-class Accuracy\n(ImageNet)',
        'Overall Accuracy',
    ]
    lora_vals = [
        lora['human_recall']    * 100,
        lora['human_precision'] * 100,
        lora['old_acc']         * 100,
        lora['overall_acc']     * 100,
    ]
    # Base: recall=0, precision=N/A→0 for display, old_acc, overall
    base_vals = [
        base['human_recall'] * 100,
        0.,                          # precision undefined for base (no FP, no TP)
        base['old_acc']      * 100,
        base['overall_acc']  * 100,
    ]
    baseline = 76.1   # ResNet50 官方 Top-1

    x     = range(len(metrics))
    width = 0.35

    fig, ax = plt.subplots(figsize=(13, 6))

    bars_base = ax.bar([i - width/2 for i in x], base_vals, width,
                       label='Base ResNet50\n(no LoRA)',
                       color='#AED6F1', edgecolor='#2471A3', linewidth=1.2)
    bars_lora = ax.bar([i + width/2 for i in x], lora_vals, width,
                       label='ResNet50 + LoRA\n(ours)',
                       color='#A9DFBF', edgecolor='#1E8449', linewidth=1.2)

    # 数值标签
    for idx, bar in enumerate(bars_base):
        v = bar.get_height()
        label = 'N/A' if (idx == 1 and base['human_precision'] is None) else f'{v:.2f}%'
        ax.text(bar.get_x() + bar.get_width()/2, v + 0.6,
                label, ha='center', va='bottom', fontsize=9, color='#2471A3')
    for bar in bars_lora:
        v = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2, v + 0.6,
                f'{v:.2f}%', ha='center', va='bottom', fontsize=9, color='#1E8449',
                fontweight='bold')

    # ResNet50 官方基线参考线（放在 Precision↔Old-class 间隙处，加白色背景避免重叠）
    ax.axhline(y=baseline, color='red', linestyle='--', linewidth=1.4, alpha=0.7)
    ax.text(0.8, baseline + 1.2,
            f'ResNet50 official Top-1: {baseline}%',
            color='red', fontsize=9, ha='center', va='bottom',
            bbox=dict(facecolor='white', edgecolor='red',
                      alpha=0.9, boxstyle='round,pad=0.3', linewidth=0.8))

    # 样本数标注（x轴下方）
    n_labels = [
        f'human n={lora["human_n"]}',
        f'FP(LoRA)={lora["false_positives"]}',
        f'old n={lora["old_n"]}',
        f'total n={lora["human_n"]+lora["old_n"]}',
    ]
    for i, nl in enumerate(n_labels):
        ax.text(i, -0.12, nl, ha='center', fontsize=8, color='gray',
                transform=ax.get_xaxis_transform())

    ax.set_xticks(list(x))
    ax.set_xticklabels(metrics, fontsize=10)
    max_val = max(lora_vals + base_vals)
    ax.set_ylim(0, min(max_val + 12, 105))
    ax.set_ylabel('Score (%)', fontsize=12)
    ax.set_title('Base ResNet50  vs  ResNet50 + IsolatedLoRAHead\n'
                 'Test Set Metrics Comparison',
                 fontsize=13, fontweight='bold', pad=12)
    ax.legend(fontsize=10, loc='upper right')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.yaxis.grid(True, linestyle='--', alpha=0.4)
    ax.set_axisbelow(True)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  对比图 → {out_path}")


# ============================================================
# 图2：网络结构示意图
# ============================================================
def plot_architecture(out_path: str, cfg: dict):
    fig, ax = plt.subplots(figsize=(14, 7))
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 7)
    ax.axis('off')

    def box(x, y, w, h, label, sublabel='', color='#AED6F1',
            fontsize=10, edge='#2471A3'):
        rect = mpatches.FancyBboxPatch(
            (x - w/2, y - h/2), w, h,
            boxstyle='round,pad=0.1',
            facecolor=color, edgecolor=edge, linewidth=1.5
        )
        ax.add_patch(rect)
        ax.text(x, y + (0.15 if sublabel else 0), label,
                ha='center', va='center', fontsize=fontsize, fontweight='bold')
        if sublabel:
            ax.text(x, y - 0.28, sublabel, ha='center', va='center',
                    fontsize=8, color='#555555')

    def arrow(x1, y1, x2, y2, color='#2C3E50'):
        ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle='->', color=color, lw=1.5))

    # Input
    box(1.2, 3.5, 1.8, 0.9, 'Input Image', '224×224×3',
        color='#D5F5E3', edge='#1E8449')
    arrow(2.1, 3.5, 2.8, 3.5)

    # Backbone
    box(4.0, 3.5, 2.2, 2.8, 'ResNet50 Backbone', '(Frozen ❄)',
        color='#D6EAF8', edge='#2471A3', fontsize=11)
    ax.text(4.0, 2.4, 'Conv→BN→ReLU\n× 4 stages\n(25.5M params)',
            ha='center', va='center', fontsize=8, color='#555')
    arrow(5.1, 3.5, 5.8, 3.5)

    # Feature
    box(6.5, 3.5, 1.2, 0.8, 'Feature f', '2048-dim',
        color='#FDEBD0', edge='#D35400')

    # Fork
    arrow(7.1, 3.5, 7.7, 4.8)
    arrow(7.1, 3.5, 7.7, 2.2)

    # Old FC
    box(9.0, 4.8, 2.2, 1.0, 'Original FC (Frozen ❄)', 'W_old: 2048→1000',
        color='#D6EAF8', edge='#2471A3', fontsize=9)
    arrow(10.1, 4.8, 10.8, 4.8)
    box(11.5, 4.8, 1.2, 0.8, 'Old Logits', '1000-dim',
        color='#D6EAF8', edge='#2471A3', fontsize=9)

    # LoRA path
    box(8.6, 2.2, 1.4, 0.75, 'LoRA A', '2048→rank=4',
        color='#FADBD8', edge='#C0392B', fontsize=9)
    arrow(9.3, 2.2, 9.85, 2.2)
    box(10.5, 2.2, 1.4, 0.75, 'LoRA B', 'rank=4→1',
        color='#FADBD8', edge='#C0392B', fontsize=9)
    arrow(11.2, 2.2, 11.8, 2.2)
    box(12.3, 2.2, 1.0, 0.75, 'New\nLogit', '1-dim',
        color='#FADBD8', edge='#C0392B', fontsize=9)

    # Concat
    arrow(12.1, 4.8, 12.8, 3.8)
    arrow(12.8, 2.2, 12.8, 3.2)
    box(12.8, 3.5, 1.2, 0.9, 'Concat', '1001-dim',
        color='#F9E79F', edge='#B7950B', fontsize=9)
    arrow(13.4, 3.5, 13.85, 3.5)
    ax.text(13.9, 3.5, 'Pred', ha='center', va='center', fontsize=9)

    # Legend
    patches = [
        mpatches.Patch(color='#D6EAF8', label='Frozen (no gradient)'),
        mpatches.Patch(color='#FADBD8', label='Trainable LoRA (~8K params)'),
        mpatches.Patch(color='#FDEBD0', label='Feature / intermediate'),
    ]
    ax.legend(handles=patches, loc='lower left', fontsize=9, framealpha=0.8)

    ax.set_title(
        'Network Architecture: ResNet50 + IsolatedLoRAHead\n'
        f'rank={cfg["rank"]} | new_label={cfg["new_label"]} | '
        f'total classes={cfg["num_old"]+cfg["num_new"]}',
        fontsize=12, fontweight='bold', pad=10)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  网络结构图 → {out_path}")


# ============================================================
# 主入口
# ============================================================
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--ckpt',    default=CFG['save_path'])
    parser.add_argument('--out_dir', default='figures')
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    device = CFG['device']

    # ── 1. 网络结构图 ──────────────────────────────────────
    print("[1/3] 绘制网络结构图...")
    plot_architecture(
        out_path=os.path.join(args.out_dir, 'architecture.png'),
        cfg=CFG,
    )

    # ── 2. 加载数据与两个模型 ─────────────────────────────
    print("\n[2/3] 加载数据与模型...")
    _, _, test_loader = get_loaders(CFG)

    # LoRA 模型
    lora_model = build_model(CFG)
    lora_model, ckpt_epoch, best_val = load_ckpt(lora_model, args.ckpt, device)

    # Base ResNet50（纯预训练，1000类，不修改）
    base_model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)
    base_model = base_model.to(device)
    print(f"  Base ResNet50 加载完成（1000类，无 LoRA）")

    # ── 3. 单次遍历评估两个模型 ───────────────────────────
    print("\n[3/3] 推理中（单次遍历 test set，约 50K 张）...")
    lora_metrics, base_metrics = evaluate_both(
        lora_model, base_model, test_loader, device, CFG['new_label']
    )

    # 打印结果
    def fmt(v): return f"{v*100:>10.2f}%" if v is not None else f"{'N/A':>11}"

    print("\n" + "=" * 62)
    print(f"{'Metric':<30} {'Base ResNet50':>13} {'LoRA (ours)':>13}")
    print("-" * 62)
    print(f"{'Human Recall  (TP/P)':30} {fmt(base_metrics['human_recall'])} {fmt(lora_metrics['human_recall'])}")
    print(f"{'Human Precision (TP/(TP+FP))':30} {fmt(base_metrics['human_precision'])} {fmt(lora_metrics['human_precision'])}")
    print(f"{'  └ False Positives':30} {base_metrics['false_positives']:>13} {lora_metrics['false_positives']:>13}")
    print(f"{'Old-class Accuracy':30} {fmt(base_metrics['old_acc'])} {fmt(lora_metrics['old_acc'])}")
    print(f"{'Overall Accuracy':30} {fmt(base_metrics['overall_acc'])} {fmt(lora_metrics['overall_acc'])}")
    print(f"{'ResNet50 official Top-1':30} {'76.10%':>13} {'(ref)':>13}")
    print("=" * 62)

    plot_comparison(
        lora=lora_metrics,
        base=base_metrics,
        out_path=os.path.join(args.out_dir, 'accuracy_comparison.png'),
    )

    print(f"\n所有图表已保存至 {args.out_dir}/")


if __name__ == '__main__':
    main()
