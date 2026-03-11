"""
train/metrics.py

compute_metrics(all_preds, all_labels) → dict
---------------------------------------------
纯函数，无副作用。接受 Python list 或 torch.Tensor，返回包含以下指标的字典：

  cat_acc          : Cat_Specific_Accuracy
                     在真实标签 ∈ CAT_LABELS 的样本中，预测完全正确的比例。

  noncat_acc       : Non_Cat_Accuracy
                     在真实标签 ∉ CAT_LABELS 的样本中，预测完全正确的比例。
                     衡量灾难性遗忘程度。

  projected_acc    : Projected_Overall_Accuracy
                     按真实 Test 先验分布加权的模拟总体准确率。
                     = 0.01 × cat_acc + 0.99 × noncat_acc

  cat_precision    : 猫科整体（13 类合并为二分类）预测精确率。
                     TP / (TP + FP)

  cat_recall       : 猫科整体召回率。
                     TP / (TP + FN)

  cat_f1           : 猫科 F1 分数。
                     2 × precision × recall / (precision + recall)

  overall_acc      : 整体 Top-1 准确率（不区分猫科/非猫科）。
"""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent.parent))

import torch
from config import CAT_LABELS, CAT_PRIOR, NON_CAT_PRIOR


# 预先构建不可变集合（模块级别，避免重复创建）
_CAT_SET = set(CAT_LABELS)


def compute_metrics(
    all_preds:  list | torch.Tensor,
    all_labels: list | torch.Tensor,
) -> dict:
    """
    Parameters
    ----------
    all_preds  : 模型预测类别（argmax 后），1-D，长度 N。
    all_labels : 真实标签，1-D，长度 N。

    Returns
    -------
    dict 包含上述 7 个指标（float）。若某组样本数为 0，对应指标返回 float('nan')。
    """
    # 统一转为 CPU LongTensor
    if not isinstance(all_preds, torch.Tensor):
        all_preds = torch.tensor(all_preds, dtype=torch.long)
    if not isinstance(all_labels, torch.Tensor):
        all_labels = torch.tensor(all_labels, dtype=torch.long)

    all_preds  = all_preds.cpu().long()
    all_labels = all_labels.cpu().long()

    cat_indices_t  = torch.tensor(list(_CAT_SET), dtype=torch.long)

    # ── 掩码 ─────────────────────────────────────────────────────────────────
    label_is_cat    = torch.isin(all_labels, cat_indices_t)   # GT ∈ CAT
    pred_is_cat     = torch.isin(all_preds,  cat_indices_t)   # Pred ∈ CAT
    label_is_noncat = ~label_is_cat

    correct = (all_preds == all_labels)

    # ── 主指标 ───────────────────────────────────────────────────────────────
    n_cat    = label_is_cat.sum().item()
    n_noncat = label_is_noncat.sum().item()
    n_total  = len(all_labels)

    cat_acc = (
        (correct & label_is_cat).sum().item() / n_cat
        if n_cat > 0 else float("nan")
    )
    noncat_acc = (
        (correct & label_is_noncat).sum().item() / n_noncat
        if n_noncat > 0 else float("nan")
    )
    projected_acc = (
        CAT_PRIOR * cat_acc + NON_CAT_PRIOR * noncat_acc
        if not (cat_acc != cat_acc or noncat_acc != noncat_acc)   # nan 检查
        else float("nan")
    )
    overall_acc = correct.sum().item() / n_total if n_total > 0 else float("nan")

    # ── 猫科二分类 Precision / Recall / F1 ───────────────────────────────────
    # TP: 真实是猫 & 预测是猫
    # FP: 真实不是猫 & 预测是猫
    # FN: 真实是猫 & 预测不是猫
    tp = (label_is_cat  & pred_is_cat).sum().item()
    fp = (label_is_noncat & pred_is_cat).sum().item()
    fn = (label_is_cat  & ~pred_is_cat).sum().item()

    precision = tp / (tp + fp) if (tp + fp) > 0 else float("nan")
    recall    = tp / (tp + fn) if (tp + fn) > 0 else float("nan")
    f1 = (
        2 * precision * recall / (precision + recall)
        if (precision == precision and recall == recall
            and (precision + recall) > 0)
        else float("nan")
    )

    return {
        "cat_acc":       cat_acc,
        "noncat_acc":    noncat_acc,
        "projected_acc": projected_acc,
        "cat_precision": precision,
        "cat_recall":    recall,
        "cat_f1":        f1,
        "overall_acc":   overall_acc,
        "n_cat":         n_cat,
        "n_noncat":      n_noncat,
    }


def format_metrics(metrics: dict, prefix: str = "") -> str:
    """将 metrics 字典格式化为单行易读字符串（用于 tqdm / print）。"""
    def _f(v):
        return f"{v:.4f}" if v == v else "  nan "   # nan check

    return (
        f"{prefix}"
        f"Cat={_f(metrics['cat_acc'])}  "
        f"NonCat={_f(metrics['noncat_acc'])}  "
        f"Proj={_f(metrics['projected_acc'])}  "
        f"P={_f(metrics['cat_precision'])}  "
        f"R={_f(metrics['cat_recall'])}  "
        f"F1={_f(metrics['cat_f1'])}"
    )
