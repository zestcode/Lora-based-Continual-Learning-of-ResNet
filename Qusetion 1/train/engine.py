"""
train/engine.py

训练 / 评估核心引擎，支持混合精度（AMP）。

  train_one_epoch(model, loader, criterion, optimizer, scaler, device, sampler)
      → dict  包含 loss + 全部 metrics

  evaluate(model, loader, criterion, device)
      → dict  包含 loss + 全部 metrics
"""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent.parent))

import torch
import torch.nn as nn

from config import GRAD_CLIP_NORM, DEVICE
from train.metrics import compute_metrics


def train_one_epoch(
    model:            nn.Module,
    loader,
    criterion:        nn.Module,
    optimizer:        torch.optim.Optimizer,
    scaler:           torch.amp.GradScaler,
    device:           torch.device = DEVICE,
    sampler=None,
    epoch:            int  = 0,
    verbose:          bool = True,
    teacher:          nn.Module = None,   # 教师模型（原始 ResNet50，保持 eval+no_grad）
    distill_criterion: nn.Module = None,  # DistillationLoss，teacher 存在时使用
) -> dict:
    """
    训练一个 epoch，使用 AMP + 梯度裁剪。

    Parameters
    ----------
    teacher : nn.Module | None
        冻结的原始 ResNet50 教师模型。提供时启用知识蒸馏，
        使用 distill_criterion 计算复合损失；None 时退回纯 CE。
    distill_criterion : nn.Module | None
        DistillationLoss 实例，仅当 teacher 不为 None 时生效。
    sampler : BalancedEpochSampler | None
        若提供，在本函数内调用 sampler.set_epoch(epoch)。
    verbose : bool
        True 时每隔 50 个 batch 打印一次进度。

    Returns
    -------
    dict  loss, cat_acc, noncat_acc, projected_acc,
          cat_precision, cat_recall, cat_f1, overall_acc
    """
    if sampler is not None:
        sampler.set_epoch(epoch)

    model.train()
    # 教师始终保持 eval（model.train() 不应影响它）
    if teacher is not None:
        teacher.eval()

    # 收集所有 trainable 参数，用于梯度裁剪
    trainable_params = [p for p in model.parameters() if p.requires_grad]

    total_loss  = 0.0
    all_preds   = []
    all_labels  = []
    n_batches   = 0

    for batch_idx, (images, labels) in enumerate(loader):
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        # ── 混合精度前向 ──────────────────────────────────────────────────────
        with torch.amp.autocast("cuda"):
            logits = model(images)
            if teacher is not None and distill_criterion is not None:
                # 教师推理：no_grad + autocast，不产生梯度，不占用额外显存
                with torch.no_grad():
                    teacher_logits = teacher(images)
                loss = distill_criterion(logits, teacher_logits.detach(), labels)
            else:
                loss = criterion(logits, labels)

        # ── 反向传播 + 梯度裁剪 ───────────────────────────────────────────────
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        nn.utils.clip_grad_norm_(trainable_params, max_norm=GRAD_CLIP_NORM)
        scaler.step(optimizer)
        scaler.update()

        # ── 记录 ─────────────────────────────────────────────────────────────
        bs          = labels.size(0)
        total_loss += loss.item() * bs
        preds       = logits.detach().argmax(dim=1)
        all_preds.extend(preds.cpu().tolist())
        all_labels.extend(labels.cpu().tolist())
        n_batches  += 1

        if verbose and (batch_idx + 1) % 50 == 0:
            print(f"    [Epoch {epoch} | Batch {batch_idx+1}/{len(loader)}] "
                  f"loss={loss.item():.4f}")

    avg_loss = total_loss / max(len(all_labels), 1)
    metrics  = compute_metrics(all_preds, all_labels)
    metrics["loss"] = avg_loss
    return metrics


@torch.no_grad()
def evaluate(
    model:     nn.Module,
    loader,
    criterion: nn.Module,
    device:    torch.device = DEVICE,
) -> dict:
    """
    在验证集上推理，计算 loss + 全部指标。

    使用 autocast 加速推理，但不使用 GradScaler（无反向传播）。

    Returns
    -------
    dict
        loss, cat_acc, noncat_acc, projected_acc,
        cat_precision, cat_recall, cat_f1, overall_acc
    """
    model.eval()

    total_loss = 0.0
    all_preds  = []
    all_labels = []

    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        with torch.amp.autocast("cuda"):
            logits = model(images)
            loss   = criterion(logits, labels)

        bs          = labels.size(0)
        total_loss += loss.item() * bs
        preds       = logits.argmax(dim=1)
        all_preds.extend(preds.cpu().tolist())
        all_labels.extend(labels.cpu().tolist())

    avg_loss = total_loss / max(len(all_labels), 1)
    metrics  = compute_metrics(all_preds, all_labels)
    metrics["loss"] = avg_loss
    return metrics
