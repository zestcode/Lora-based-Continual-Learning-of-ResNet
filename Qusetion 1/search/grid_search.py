"""
search/grid_search.py

run_grid_search()
-----------------
遍历 BATCH_SIZES × LEARNING_RATES 的 9 组超参组合，对每组：
  1. 重新初始化模型、优化器、调度器、GradScaler
  2. 训练 NUM_EPOCHS 个 epoch（动态欠采样 + AMP）
  3. 记录最佳 val projected_acc 时的全部指标
  4. 保存 checkpoint 到 checkpoints/bs{bs}_lr{lr:.0e}.pth

最终返回按 projected_acc 降序排列的结果列表。
"""

import time
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent.parent))

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from config import (
    BASE_DIR, TRAIN_CSV, VAL_CSV, CHECKPOINT_DIR,
    BATCH_SIZES, LEARNING_RATES, NUM_EPOCHS, NUM_WORKERS,
    WEIGHT_DECAY, DEVICE, PIN_MEMORY, RANDOM_SEED,
    DISTILL_T, DISTILL_ALPHA,
)
# 注意：BATCH_SIZES / LEARNING_RATES / NUM_EPOCHS 仅作默认值，
# run_grid_search() 的同名参数会在运行时覆盖它们。
from data.dataset import CatAwareDataset
from data.sampler import BalancedEpochSampler
from model.lora_resnet import build_lora_model, get_trainable_params
from train.engine import train_one_epoch, evaluate
from train.metrics import format_metrics
from train.distill_loss import DistillationLoss


def run_grid_search(
    verbose:       bool  = True,
    batch_sizes:   list  = None,
    learning_rates: list = None,
    num_epochs:    int   = None,
    log_dir:       Path  = None,
) -> list[dict]:
    """
    执行超参数网格搜索（或单组训练）。

    Parameters
    ----------
    verbose        : True 时打印每个 epoch 的详细指标。
    batch_sizes    : 要搜索的 batch_size 列表，None 时使用 config.BATCH_SIZES。
    learning_rates : 要搜索的 lr 列表，None 时使用 config.LEARNING_RATES。
    num_epochs     : 每组训练的 epoch 数，None 时使用 config.NUM_EPOCHS。
    log_dir        : 日志目录，若提供则每组超参写一份 {tag}_log.txt。

    Returns
    -------
    list[dict]
        每个元素对应一组超参，包含最佳指标、训练时间等，
        已按 projected_acc 降序排列。
    """
    # 运行时参数优先，None 时退回 config 默认值
    _batch_sizes    = batch_sizes    if batch_sizes    is not None else BATCH_SIZES
    _learning_rates = learning_rates if learning_rates is not None else LEARNING_RATES
    _num_epochs     = num_epochs     if num_epochs     is not None else NUM_EPOCHS

    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

    # ── 损失函数 ──────────────────────────────────────────────────────────────
    # ce_criterion : 纯 CE，用于 evaluate()（val loss 指标）
    # distill_criterion : 复合蒸馏损失，用于 train_one_epoch()
    ce_criterion      = nn.CrossEntropyLoss()
    distill_criterion = DistillationLoss(T=DISTILL_T, alpha=DISTILL_ALPHA)

    # ── 教师模型（加载一次，全程共享，始终 eval + no_grad）────────────────────
    from torchvision.models import resnet50, ResNet50_Weights
    print("加载教师模型（原始 ResNet50 IMAGENET1K_V2）...")
    teacher = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2).to(DEVICE).eval()
    for p in teacher.parameters():
        p.requires_grad = False
    print(f"  Teacher 参数: {sum(p.numel() for p in teacher.parameters()):,}  "
          f"(全部冻结，仅做前向推理)\n")

    # ── 构建 val DataLoader（固定，不随 batch_size 变化）────────────────────
    val_ds = CatAwareDataset(VAL_CSV, BASE_DIR, is_train=False)
    val_loader = DataLoader(
        val_ds,
        batch_size=128,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=PIN_MEMORY,
        persistent_workers=NUM_WORKERS > 0,
    )
    print(f"Val set: {val_ds.summary()}\n")

    # ── 超参组合循环 ──────────────────────────────────────────────────────────
    all_results: list[dict] = []
    total_combinations = len(_batch_sizes) * len(_learning_rates)
    combo_idx = 0

    for batch_size in _batch_sizes:
        # 构建训练 Dataset（每个 batch_size 共享同一 dataset 实例，节省内存）
        train_ds = CatAwareDataset(TRAIN_CSV, BASE_DIR, is_train=True)
        sampler  = BalancedEpochSampler(
            cat_indices=train_ds.cat_indices,
            noncat_indices=train_ds.noncat_indices,
            seed=RANDOM_SEED,
        )
        train_loader = DataLoader(
            train_ds,
            batch_size=batch_size,
            sampler=sampler,
            num_workers=NUM_WORKERS,
            pin_memory=PIN_MEMORY,
            drop_last=True,
            persistent_workers=NUM_WORKERS > 0,
        )
        print(f"Train sampler: {sampler}")
        print(f"Train set: {train_ds.summary()}")

        for lr in _learning_rates:
            combo_idx += 1
            tag = f"bs{batch_size}_lr{lr:.0e}"

            _print_combo_header(combo_idx, total_combinations, batch_size, lr)
            t_start = time.time()

            # ── 打开本组合的日志文件 ──────────────────────────────────────────
            log_f = None
            if log_dir is not None:
                log_dir.mkdir(parents=True, exist_ok=True)
                _lp = log_dir / f"{tag}_log.txt"
                log_f = open(_lp, "w", encoding="utf-8")
                log_f.write(f"batch_size={batch_size}  lr={lr:.1e}  epochs={_num_epochs}\n\n")
                log_f.flush()

            # ── 每次组合：重新初始化所有训练组件 ────────────────────────────
            model  = build_lora_model().to(DEVICE)
            params = get_trainable_params(model)
            optimizer = torch.optim.AdamW(
                params, lr=lr, weight_decay=WEIGHT_DECAY
            )
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=_num_epochs, eta_min=lr * 0.01
            )
            scaler = torch.amp.GradScaler("cuda")

            best_projected   = -1.0
            best_epoch       = 0
            best_metrics     = {}
            ckpt_path        = CHECKPOINT_DIR / f"{tag}.pth"
            final_ckpt_path  = CHECKPOINT_DIR / f"{tag}_final.pth"

            # ── 训练循环 ───────────────────────────────────────────────────────
            _print_epoch_header(log_f)

            for epoch in range(1, _num_epochs + 1):
                # 训练：使用蒸馏复合损失
                tr_m = train_one_epoch(
                    model, train_loader, ce_criterion, optimizer, scaler,
                    device=DEVICE, sampler=sampler, epoch=epoch, verbose=False,
                    teacher=teacher, distill_criterion=distill_criterion,
                )
                # 验证：使用标准 CE 损失（与基准线可比）
                val_m = evaluate(model, val_loader, ce_criterion, device=DEVICE)
                scheduler.step()

                # 判断是否更新最优
                flag = ""
                if val_m["projected_acc"] > best_projected:
                    best_projected = val_m["projected_acc"]
                    best_epoch     = epoch
                    best_metrics   = val_m.copy()
                    torch.save(model.state_dict(), ckpt_path)
                    flag = "  ← best"

                row = _epoch_row_str(epoch, tr_m, val_m, flag)
                if verbose:
                    print(row)
                if log_f is not None:
                    log_f.write(row + "\n")
                    log_f.flush()

            # ── 保存最终 epoch 的模型（方便与 best 对比）────────────────────
            torch.save(model.state_dict(), final_ckpt_path)

            # ── 记录本组合结果 ───────────────────────────────────────────────
            elapsed_min = (time.time() - t_start) / 60.0
            result = {
                "batch_size":     batch_size,
                "lr":             lr,
                "best_epoch":     best_epoch,
                "cat_acc":        best_metrics.get("cat_acc",       float("nan")),
                "noncat_acc":     best_metrics.get("noncat_acc",    float("nan")),
                "projected_acc":  best_metrics.get("projected_acc", float("nan")),
                "cat_precision":  best_metrics.get("cat_precision", float("nan")),
                "cat_recall":     best_metrics.get("cat_recall",    float("nan")),
                "cat_f1":         best_metrics.get("cat_f1",        float("nan")),
                "val_loss":       best_metrics.get("loss",          float("nan")),
                "train_time_min": elapsed_min,
                "ckpt":           str(ckpt_path),
                "final_ckpt":     str(final_ckpt_path),
                "log_path":       str(log_dir / f"{tag}_log.txt") if log_dir else "",
            }
            all_results.append(result)

            summary = (f"\n  ✓ 完成  best_epoch={best_epoch}  "
                       f"projected_acc={best_projected:.4f}  "
                       f"耗时 {elapsed_min:.1f} min\n"
                       f"  Best  checkpoint : {ckpt_path.name}\n"
                       f"  Final checkpoint : {final_ckpt_path.name}")
            print(summary + "\n")
            if log_f is not None:
                log_f.write(summary + "\n")
                log_f.close()
                log_f = None

    # ── 按 projected_acc 降序排列 ─────────────────────────────────────────────
    all_results.sort(key=lambda x: x["projected_acc"], reverse=True)
    return all_results


# ── 格式化打印辅助函数 ─────────────────────────────────────────────────────────

def _print_combo_header(idx, total, bs, lr):
    print("=" * 70)
    print(f"  [{idx}/{total}]  batch_size={bs}   lr={lr:.1e}")
    print("=" * 70)


def _print_epoch_header(log_f=None):
    h = (f"{'Ep':>3}  {'TrLoss':>7}  {'TrCat':>7}  {'TrProj':>7}  "
         f"{'VlLoss':>7}  {'VlCat':>7}  {'VlNCat':>7}  {'VlProj':>7}  "
         f"{'P':>6}  {'R':>6}  {'F1':>6}")
    sep = "-" * len(h)
    print(h)
    print(sep)
    if log_f is not None:
        log_f.write(h + "\n" + sep + "\n")
        log_f.flush()


def _epoch_row_str(epoch, tr_m, val_m, flag="") -> str:
    def _f(v, w=7):
        return f"{v:{w}.4f}" if v == v else f"{'nan':>{w}}"

    return (
        f"{epoch:>3}  "
        f"{_f(tr_m['loss'])}  "
        f"{_f(tr_m['cat_acc'])}  "
        f"{_f(tr_m['projected_acc'])}  "
        f"{_f(val_m['loss'])}  "
        f"{_f(val_m['cat_acc'])}  "
        f"{_f(val_m['noncat_acc'])}  "
        f"{_f(val_m['projected_acc'])}  "
        f"{_f(val_m['cat_precision'], 6)}  "
        f"{_f(val_m['cat_recall'], 6)}  "
        f"{_f(val_m['cat_f1'], 6)}"
        f"{flag}"
    )
