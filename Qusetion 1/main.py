"""
main.py
=======
端到端入口：

  1. 检查 / 生成训练所需 CSV（make_splits）
  2. 执行超参网格搜索（grid_search），同步写训练日志
  3. 在 test.csv 上对每个最优 checkpoint 与 baseline 对比，追加到日志
  4. 打印格式化 Summary 汇总表，保存 results_summary.csv

运行：
  python main.py
  python main.py --force-split     # 强制重新生成 train/val CSV
  python main.py --epochs 5        # 每组训练 5 个 epoch（快速调试）
"""

import argparse
import csv
import json
import sys
import time
from pathlib import Path

# ── Windows 兼容：必须在 import torch 之前设置 ────────────────────────────────
import config   # 触发 TORCHDYNAMO_DISABLE 和 stdout reconfigure

import torch


def parse_args():
    p = argparse.ArgumentParser(description="LoRA ResNet50 超参网格搜索")
    p.add_argument("--force-split", action="store_true",
                   help="强制重新生成 train_lora.csv / val_lora.csv")
    p.add_argument("--epochs", type=int, default=None,
                   help="覆盖 config.NUM_EPOCHS（调试用）")
    p.add_argument("--no-verbose", action="store_true",
                   help="不打印每个 epoch 的详细指标")
    p.add_argument("--bs", type=int, default=None,
                   help="单组训练：指定 batch_size（需配合 --lr）")
    p.add_argument("--lr", type=float, default=None,
                   help="单组训练：指定 learning_rate（需配合 --bs）")
    return p.parse_args()


def print_summary(results: list[dict]) -> None:
    """打印格式化汇总表，按 projected_acc 降序排列。"""
    SEP = "─" * 108
    print("\n")
    print("█" * 108)
    print("  网格搜索汇总（按 Projected_Acc 降序）")
    print("█" * 108)
    header = (
        f"{'#':>2}  {'BS':>4}  {'LR':>7}  "
        f"{'CatAcc':>8}  {'NCatAcc':>8}  {'ProjAcc':>8}  "
        f"{'Precision':>10}  {'Recall':>7}  {'F1':>7}  "
        f"{'BestEp':>7}  {'Time(m)':>8}"
    )
    print(header)
    print(SEP)

    def _f(v, w=8):
        return f"{v*100:{w}.2f}%" if v == v else f"{'--':>{w}}"

    for rank, r in enumerate(results, 1):
        print(
            f"{rank:>2}  "
            f"{r['batch_size']:>4}  "
            f"{r['lr']:>7.1e}  "
            f"{_f(r['cat_acc'])}  "
            f"{_f(r['noncat_acc'])}  "
            f"{_f(r['projected_acc'])}  "
            f"{_f(r['cat_precision'], 10)}  "
            f"{_f(r['cat_recall'], 7)}  "
            f"{_f(r['cat_f1'], 7)}  "
            f"{r['best_epoch']:>7}  "
            f"{r['train_time_min']:>8.1f}"
        )
    print(SEP)

    # 高亮最优组合
    best = results[0]
    print(f"\n  最优配置: batch_size={best['batch_size']}  lr={best['lr']:.1e}")
    print(f"    Cat_Specific_Accuracy  = {best['cat_acc']*100:.2f}%")
    print(f"    Non_Cat_Accuracy       = {best['noncat_acc']*100:.2f}%")
    print(f"    Projected_Overall_Acc  = {best['projected_acc']*100:.4f}%")
    print(f"    Precision / Recall / F1 = "
          f"{best['cat_precision']*100:.2f}% / "
          f"{best['cat_recall']*100:.2f}% / "
          f"{best['cat_f1']*100:.2f}%")
    print(f"    Checkpoint: {best['ckpt']}")


def save_results_csv(results: list[dict], path: Path) -> None:
    """将汇总结果保存为 CSV 文件。"""
    if not results:
        return
    fields = list(results[0].keys())
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(results)
    print(f"\n  结果已保存至: {path}")


# ── 测试集对比辅助 ──────────────────────────────────────────────────────────────

_CAT_NAMES = {
    281: "tabby cat",     282: "tiger cat",    283: "Persian cat",
    284: "Siamese cat",   285: "Egyptian cat",  286: "cougar",
    287: "lynx",          288: "leopard",       289: "snow leopard",
    290: "jaguar",        291: "lion",          292: "tiger",
    293: "cheetah",
}


def _append_test_comparison(
    log_path: Path,
    metrics_b: dict,
    metrics_l: dict,
    ckpt_name: str,
) -> None:
    """将测试集 baseline vs LoRA 对比追加到日志文件末尾。"""
    def pct(v, w=9):
        return f"{v*100:{w}.2f}%" if v == v else f"{'N/A':>{w}}"

    def delta(a, b, w=9):
        if a != a or b != b:
            return f"{'N/A':>{w}}"
        d = (b - a) * 100
        return f"{'+'if d>=0 else ''}{d:.2f}%".rjust(w)

    W = 72
    lines = [
        "",
        "=" * W,
        "  测试集对比（test.csv，50 000 张）",
        f"  LoRA Checkpoint : {ckpt_name}",
        "=" * W,
        f"  {'指标':<22} {'Baseline':>9} {'LoRA':>9} {'Delta':>9}",
        "─" * W,
    ]
    for name, bv, lv in [
        ("Overall_Acc",   metrics_b["overall_acc"],   metrics_l["overall_acc"]),
        ("Cat_Acc",       metrics_b["cat_acc"],        metrics_l["cat_acc"]),
        ("Non_Cat_Acc",   metrics_b["noncat_acc"],     metrics_l["noncat_acc"]),
        ("Cat_Precision", metrics_b["cat_precision"],  metrics_l["cat_precision"]),
        ("Cat_Recall",    metrics_b["cat_recall"],     metrics_l["cat_recall"]),
        ("Cat_F1",        metrics_b["cat_f1"],         metrics_l["cat_f1"]),
    ]:
        lines.append(f"  {name:<22} {pct(bv)} {pct(lv)} {delta(bv, lv)}")

    lines += [
        "─" * W,
        f"  {'Label':>5}  {'类别名称':<20}  {'Baseline':>9}  {'LoRA':>9}  {'Delta':>9}",
        "  " + "─" * 56,
    ]
    for lbl in range(281, 294):
        bv = metrics_b["per_class"][lbl]["acc"]
        lv = metrics_l["per_class"][lbl]["acc"]
        lines.append(
            f"  {lbl:>5}  {_CAT_NAMES[lbl]:<20}  "
            f"{pct(bv)}  {pct(lv)}  {delta(bv, lv)}"
        )
    lines.append("=" * W)

    mode = "a" if log_path.exists() else "w"
    with open(log_path, mode, encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def main():
    args = parse_args()

    # ── 覆盖 NUM_EPOCHS（调试模式）────────────────────────────────────────────
    if args.epochs is not None:
        config.NUM_EPOCHS = args.epochs
        print(f"[调试] NUM_EPOCHS 已覆盖为 {config.NUM_EPOCHS}")

    # ── 打印硬件信息 ──────────────────────────────────────────────────────────
    print(f"\nDevice: {config.DEVICE}")
    if config.DEVICE.type == "cuda":
        print(f"GPU:    {torch.cuda.get_device_name(0)}")
        vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
        print(f"VRAM:   {vram_gb:.1f} GB")
    print()

    # ── Step 1: 生成 / 检查 CSV 划分 ─────────────────────────────────────────
    from data.make_splits import make_splits
    print("─" * 50)
    print("Step 1 / 4  生成数据集划分")
    print("─" * 50)
    make_splits(force=args.force_split)
    print()

    # ── Step 2: 超参网格搜索 / 单组训练 ──────────────────────────────────────
    from search.grid_search import run_grid_search

    # 单组模式：--bs 和 --lr 同时指定时，只跑那一组
    single_mode = (args.bs is not None) and (args.lr is not None)
    if not single_mode and (args.bs is not None or args.lr is not None):
        raise SystemExit("错误：--bs 和 --lr 必须同时指定才能启用单组模式。")

    run_batch_sizes    = [args.bs]    if single_mode else config.BATCH_SIZES
    run_learning_rates = [args.lr]    if single_mode else config.LEARNING_RATES
    run_epochs         = config.NUM_EPOCHS

    print("─" * 50)
    print("Step 2 / 4  单组训练" if single_mode else "Step 2 / 4  超参数网格搜索")
    print(f"  组合数: {len(run_batch_sizes)} × {len(run_learning_rates)} = "
          f"{len(run_batch_sizes) * len(run_learning_rates)}")
    print(f"  Epochs: {run_epochs}")
    print("─" * 50)
    t0 = time.time()
    results = run_grid_search(
        verbose=not args.no_verbose,
        batch_sizes=run_batch_sizes,
        learning_rates=run_learning_rates,
        num_epochs=run_epochs,
        log_dir=config.CHECKPOINT_DIR,
    )
    total_min = (time.time() - t0) / 60

    # ── Step 3: 测试集评估 + 追加日志 ────────────────────────────────────────
    print("─" * 50)
    print("Step 3 / 4  测试集对比评估（Baseline vs LoRA）")
    print("─" * 50)

    from torch.utils.data import DataLoader as _DL
    from torchvision import transforms as _T
    from test_all import (
        TestDataset, build_baseline, build_lora_from_ckpt,
        run_inference, compute_metrics as compute_test_metrics,
        print_comparison, BASELINE_CACHE,
        _IMAGENET_MEAN, _IMAGENET_STD,
    )

    # 构建测试 DataLoader
    _tf = _T.Compose([
        _T.Resize(256), _T.CenterCrop(224),
        _T.ToTensor(), _T.Normalize(_IMAGENET_MEAN, _IMAGENET_STD),
    ])
    _test_ds = TestDataset(config.TEST_CSV, config.BASE_DIR, _tf)
    _test_loader = _DL(
        _test_ds, batch_size=128, shuffle=False,
        num_workers=config.NUM_WORKERS, pin_memory=config.PIN_MEMORY,
    )
    print(f"  Test set: {len(_test_ds):,} 张\n")

    # 加载或生成 baseline 缓存
    if BASELINE_CACHE.exists():
        _raw = json.loads(BASELINE_CACHE.read_text(encoding="utf-8"))
        _raw["per_class"] = {int(k): v for k, v in _raw["per_class"].items()}
        _metrics_b = _raw
        print("  Baseline: 加载自缓存\n")
    else:
        print("  Baseline: 运行推理（首次，结果将缓存）...")
        _bm = build_baseline()
        _pb, _lb = run_inference(_bm, _test_loader)
        _metrics_b = compute_test_metrics(_pb, _lb)
        BASELINE_CACHE.write_text(
            json.dumps(_metrics_b, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(f"  缓存已保存: {BASELINE_CACHE.name}\n")
        del _bm
        if config.DEVICE.type == "cuda":
            torch.cuda.empty_cache()

    # 对每个最优 checkpoint 评估并追加日志
    for _r in results:
        _tag = f"bs{_r['batch_size']}_lr{_r['lr']:.0e}"
        _ckpt = Path(_r["ckpt"])
        _log_path = config.CHECKPOINT_DIR / f"{_tag}_log.txt"

        print(f"\n── 测试 {_ckpt.name} ──")
        _lm = build_lora_from_ckpt(_ckpt)
        _pl, _ll = run_inference(_lm, _test_loader)
        _metrics_l = compute_test_metrics(_pl, _ll)
        del _lm
        if config.DEVICE.type == "cuda":
            torch.cuda.empty_cache()

        print_comparison(_metrics_b, _metrics_l, _ckpt.name)
        _append_test_comparison(_log_path, _metrics_b, _metrics_l, _ckpt.name)
        print(f"  日志已追加: {_log_path.name}")

    # ── Step 4: 汇总输出 ──────────────────────────────────────────────────────
    print("\n" + "─" * 50)
    print("Step 4 / 4  汇总结果")
    print("─" * 50)
    print_summary(results)
    save_results_csv(results, config.RESULTS_CSV)
    print(f"\n  总耗时: {total_min:.1f} min")


if __name__ == "__main__":
    # Windows 多进程安全守卫（DataLoader num_workers > 0 时必须）
    import multiprocessing
    multiprocessing.freeze_support()
    main()
