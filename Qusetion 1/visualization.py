"""
visualization.py
================
从 checkpoints/*_log.txt 中提取测试集指标，写出 test_summary.csv，
再基于测试集数据生成四张图：

  Fig 1  — Fixed Batch Size: Test Cat_Acc / Overall_Acc / Train Time vs LR
  Fig 2  — Fixed LR: Test Cat_Acc / Overall_Acc / Train Time vs Batch Size
  Fig 3  — Summary table (test set metrics, sorted by Cat_Acc)
  Fig 4  — All combos vs Baseline on test set (4 metrics)

运行：
  python visualization.py
  python visualization.py --out figures/
  python visualization.py --show        # 弹出交互窗口（需图形界面）
"""

import argparse
import csv
import json
import math
import os
import re
import sys
from pathlib import Path

os.environ["TORCHDYNAMO_DISABLE"] = "1"
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np


# ── 路径配置 ──────────────────────────────────────────────────────────────────

BASE_DIR         = Path(__file__).parent
CKPT_DIR         = BASE_DIR / "checkpoints"
VAL_CSV          = BASE_DIR / "results_summary.csv"
TEST_SUMMARY_CSV = BASE_DIR / "test_summary.csv"
BASELINE_CACHE   = CKPT_DIR / "baseline_cache.json"
DEFAULT_OUT      = BASE_DIR / "figures"


# ── test_summary.csv 的列定义 ─────────────────────────────────────────────────

TEST_FIELDS = [
    "batch_size", "lr",
    "test_cat_acc", "test_overall_acc", "test_noncat_acc",
    "test_cat_precision", "test_cat_recall", "test_cat_f1",
    "best_epoch", "train_time_min",
]


# ── 日志解析 ──────────────────────────────────────────────────────────────────

def _parse_log_test_metrics(log_path: Path) -> dict | None:
    """
    从 *_log.txt 的测试集对比段落提取 LoRA 列数值（0-1 浮点）。
    返回 {test_overall_acc, test_cat_acc, test_noncat_acc,
           test_cat_precision, test_cat_recall, test_cat_f1}，
    解析失败返回 None。
    """
    if not log_path.exists():
        return None
    text = log_path.read_text(encoding="utf-8", errors="replace")

    m = re.search(r"测试集对比.*?LoRA Checkpoint.*?\n=+\n(.*?)=+", text, re.DOTALL)
    if not m:
        return None
    section = m.group(1)

    name_to_key = {
        "Overall_Acc":   "test_overall_acc",
        "Cat_Acc":       "test_cat_acc",
        "Non_Cat_Acc":   "test_noncat_acc",
        "Cat_Precision": "test_cat_precision",
        "Cat_Recall":    "test_cat_recall",
        "Cat_F1":        "test_cat_f1",
    }
    result = {}
    for label, key in name_to_key.items():
        hit = re.search(rf"{re.escape(label)}\s+([\d.]+)%\s+([\d.]+)%", section)
        if hit:
            result[key] = float(hit.group(2)) / 100.0   # LoRA 列
    return result if result else None


# ── 构建 / 读取 test_summary.csv ─────────────────────────────────────────────

def build_test_summary(val_csv: Path, ckpt_dir: Path, out_csv: Path) -> list[dict]:
    """
    读取 val_csv（results_summary.csv）获取 best_epoch / train_time_min，
    再从各 *_log.txt 提取测试集指标，合并后写出 out_csv 并返回行列表。
    """
    # 读取 val 数据（仅需 bs/lr/best_epoch/train_time_min）
    val_rows = {}
    with open(val_csv, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            bs = int(r["batch_size"])
            lr = float(r["lr"])
            val_rows[(bs, lr)] = {
                "best_epoch":     int(float(r["best_epoch"])),
                "train_time_min": float(r["train_time_min"]),
            }

    rows = []
    missing = []
    for (bs, lr), vr in sorted(val_rows.items()):
        tag      = f"bs{bs}_lr{lr:.0e}"
        log_path = ckpt_dir / f"{tag}_log.txt"
        tm = _parse_log_test_metrics(log_path)
        if tm is None:
            missing.append(tag)
        # Ensure all test_* fields present (fill missing with nan)
        nan_defaults = {k: float("nan") for k in TEST_FIELDS if k.startswith("test_")}
        nan_defaults.update(tm or {})
        tm = nan_defaults
        row = {"batch_size": bs, "lr": lr, **tm,
               "best_epoch": vr["best_epoch"],
               "train_time_min": vr["train_time_min"]}
        rows.append(row)

    if missing:
        print(f"  [warn] 以下组合未找到测试集日志: {', '.join(missing)}")

    # 写出 CSV
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=TEST_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"  test_summary.csv 已写出: {out_csv}  ({len(rows)} 行)")
    return rows


def load_test_summary(csv_path: Path) -> list[dict]:
    """读取 test_summary.csv，数值字段转 float。"""
    rows = []
    with open(csv_path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            d = {}
            for k, v in r.items():
                try:
                    d[k] = float(v)
                except (ValueError, TypeError):
                    d[k] = v
            d["batch_size"] = int(d["batch_size"])
            rows.append(d)
    return rows


def _safe(v, default=float("nan")):
    """nan / None → default，否则原值。"""
    return default if (v != v or v is None) else v


# ── Fig 1：固定 BS，对比 LR ───────────────────────────────────────────────────

def plot_fixed_bs(test_results: list[dict], out_dir: Path, show: bool) -> None:
    batch_sizes = sorted(set(r["batch_size"] for r in test_results))
    all_lrs     = sorted(set(r["lr"]         for r in test_results))
    lr_labels   = [f"{lr:.0e}" for lr in all_lrs]
    x = np.arange(len(all_lrs))
    bar_w = 0.30

    fig, axes = plt.subplots(1, len(batch_sizes),
                              figsize=(6 * len(batch_sizes), 5), sharey=False)
    if len(batch_sizes) == 1:
        axes = [axes]
    fig.suptitle("Fig 1  Fixed Batch Size — Test Cat_Acc & Overall_Acc vs Learning Rate",
                 fontsize=13, fontweight="bold", y=1.02)

    for ax, bs in zip(axes, batch_sizes):
        sub = {r["lr"]: r for r in test_results if r["batch_size"] == bs}

        cat_vals  = [_safe(sub[lr]["test_cat_acc"])     * 100 if lr in sub else float("nan") for lr in all_lrs]
        ovr_vals  = [_safe(sub[lr]["test_overall_acc"]) * 100 if lr in sub else float("nan") for lr in all_lrs]
        time_vals = [_safe(sub[lr]["train_time_min"])         if lr in sub else float("nan") for lr in all_lrs]

        bars1 = ax.bar(x - bar_w / 2, cat_vals, bar_w, label="Cat Acc (%)",     color="#4C72B0", alpha=0.85)
        bars2 = ax.bar(x + bar_w / 2, ovr_vals, bar_w, label="Overall Acc (%)", color="#DD8452", alpha=0.85)

        for bar, v in zip(bars1, cat_vals):
            if not math.isnan(v):
                ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.3,
                        f"{v:.1f}", ha="center", va="bottom", fontsize=7, color="#4C72B0")
        for bar, v in zip(bars2, ovr_vals):
            if not math.isnan(v):
                ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.3,
                        f"{v:.1f}", ha="center", va="bottom", fontsize=7, color="#DD8452")

        ax.set_xticks(x);  ax.set_xticklabels(lr_labels, fontsize=9)
        ax.set_xlabel("Learning Rate", fontsize=10)
        ax.set_ylabel("Accuracy (%)", fontsize=10)
        ax.set_title(f"Batch Size = {bs}", fontsize=11, fontweight="bold")
        ax.legend(loc="lower right", fontsize=8)
        ax.set_ylim(0, 105)
        ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.0f%%"))
        ax.grid(axis="y", linestyle="--", alpha=0.4)

        ax2 = ax.twinx()
        valid_mask = [not math.isnan(t) for t in time_vals]
        x_v = [xi for xi, m in zip(x, valid_mask) if m]
        t_v = [t * 5 for t, m in zip(time_vals, valid_mask) if m]
        ax2.plot(x_v, t_v, "o--", color="#55A868", linewidth=1.5,
                 markersize=5, label="Train Time (min)")
        ax2.set_ylabel("Train Time (min)", fontsize=9, color="#55A868")
        ax2.tick_params(axis="y", labelcolor="#55A868")
        ax2.set_ylim(0, max(t_v) * 2 if t_v else 5)
        ax2.legend(loc="upper right", fontsize=8)

    fig.tight_layout()
    _save_or_show(fig, out_dir / "fig1_fixed_bs.png", show)


# ── Fig 2：固定 LR，对比 BS ───────────────────────────────────────────────────

def plot_fixed_lr(test_results: list[dict], out_dir: Path, show: bool) -> None:
    all_lrs     = sorted(set(r["lr"]         for r in test_results))
    batch_sizes = sorted(set(r["batch_size"] for r in test_results))
    bs_labels   = [str(bs) for bs in batch_sizes]
    x = np.arange(len(batch_sizes))
    bar_w = 0.30

    fig, axes = plt.subplots(1, len(all_lrs),
                              figsize=(4.5 * len(all_lrs), 5), sharey=False)
    if len(all_lrs) == 1:
        axes = [axes]
    fig.suptitle("Fig 2  Fixed LR — Test Cat_Acc & Overall_Acc vs Batch Size",
                 fontsize=13, fontweight="bold", y=1.02)

    for ax, lr in zip(axes, all_lrs):
        sub = {r["batch_size"]: r for r in test_results if r["lr"] == lr}

        cat_vals  = [_safe(sub[bs]["test_cat_acc"])     * 100 if bs in sub else float("nan") for bs in batch_sizes]
        ovr_vals  = [_safe(sub[bs]["test_overall_acc"]) * 100 if bs in sub else float("nan") for bs in batch_sizes]
        time_vals = [_safe(sub[bs]["train_time_min"])         if bs in sub else float("nan") for bs in batch_sizes]

        bars1 = ax.bar(x - bar_w / 2, cat_vals, bar_w, label="Cat Acc (%)",     color="#4C72B0", alpha=0.85)
        bars2 = ax.bar(x + bar_w / 2, ovr_vals, bar_w, label="Overall Acc (%)", color="#DD8452", alpha=0.85)

        for bar, v in zip(bars1, cat_vals):
            if not math.isnan(v):
                ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.3,
                        f"{v:.1f}", ha="center", va="bottom", fontsize=7, color="#4C72B0")
        for bar, v in zip(bars2, ovr_vals):
            if not math.isnan(v):
                ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.3,
                        f"{v:.1f}", ha="center", va="bottom", fontsize=7, color="#DD8452")

        ax.set_xticks(x);  ax.set_xticklabels(bs_labels, fontsize=9)
        ax.set_xlabel("Batch Size", fontsize=10)
        ax.set_ylabel("Accuracy (%)", fontsize=10)
        ax.set_title(f"LR = {lr:.0e}", fontsize=11, fontweight="bold")
        ax.legend(loc="lower right", fontsize=8)
        ax.set_ylim(0, 105)
        ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.0f%%"))
        ax.grid(axis="y", linestyle="--", alpha=0.4)

        ax2 = ax.twinx()
        valid_mask = [not math.isnan(t) for t in time_vals]
        x_v = [xi for xi, m in zip(x, valid_mask) if m]
        t_v = [t * 5 for t, m in zip(time_vals, valid_mask) if m]
        ax2.plot(x_v, t_v, "s--", color="#55A868", linewidth=1.5,
                 markersize=5, label="Train Time (min)")
        ax2.set_ylabel("Train Time (min)", fontsize=9, color="#55A868")
        ax2.tick_params(axis="y", labelcolor="#55A868")
        ax2.set_ylim(0, max(t_v) * 2 if t_v else 5)
        ax2.legend(loc="upper right", fontsize=8)

    fig.tight_layout()
    _save_or_show(fig, out_dir / "fig2_fixed_lr.png", show)


# ── Fig 3：测试集汇总表格 ─────────────────────────────────────────────────────

def plot_table(test_results: list[dict], out_dir: Path, show: bool) -> None:
    def _sort_key(r):
        v = r["test_cat_acc"]
        return -v if v == v else float("inf")

    sorted_rows = sorted(test_results, key=_sort_key)

    def _pct(v, digits=2):
        return "NaN" if v != v else f"{v * 100:.{digits}f}%"

    col_headers = [
        "#", "BS", "LR", "Best\nEpoch",
        "Test\nCat Acc", "Test\nOverall Acc", "Test\nNonCat Acc",
        "Precision", "Recall", "F1",
        "Time\n(min)",
    ]

    table_data = []
    for rank, r in enumerate(sorted_rows, 1):
        table_data.append([
            str(rank),
            str(r["batch_size"]),
            f"{r['lr']:.0e}",
            str(int(r["best_epoch"])),
            _pct(r["test_cat_acc"]),
            _pct(r["test_overall_acc"]),
            _pct(r["test_noncat_acc"]),
            _pct(r["test_cat_precision"]),
            _pct(r["test_cat_recall"]),
            _pct(r["test_cat_f1"]),
            f"{r['train_time_min']:.1f}",
        ])

    n_rows = len(table_data)
    n_cols = len(col_headers)

    fig, ax = plt.subplots(figsize=(18, max(3.0, 0.45 * (n_rows + 2))))
    ax.axis("off")

    tbl = ax.table(cellText=table_data, colLabels=col_headers,
                   loc="center", cellLoc="center")
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(9)
    tbl.scale(1.0, 1.6)

    header_color = "#2C3E50"
    for j in range(n_cols):
        cell = tbl[(0, j)]
        cell.set_facecolor(header_color)
        cell.set_text_props(color="white", fontweight="bold")

    row_colors = ["#EAF2FF", "#FFFFFF"]
    best_color = "#D5F5E3"
    nan_color  = "#FDECEA"

    for i, r in enumerate(sorted_rows, 1):
        is_nan  = (r["test_cat_acc"] != r["test_cat_acc"])
        is_best = (i == 1)
        for j in range(n_cols):
            cell = tbl[(i, j)]
            if is_nan:
                cell.set_facecolor(nan_color)
            elif is_best:
                cell.set_facecolor(best_color)
            else:
                cell.set_facecolor(row_colors[(i - 1) % 2])

    fig.suptitle(
        "Fig 3  All Hyperparameter Combinations — Test Set Metrics (sorted by Cat Acc, green=best, red=NaN)",
        fontsize=12, fontweight="bold", y=0.98,
    )
    fig.tight_layout()
    _save_or_show(fig, out_dir / "fig3_summary_table.png", show)


# ── Fig 4：所有组合 vs Baseline ───────────────────────────────────────────────

_COMPARE_METRICS = [
    ("test_cat_acc",       "cat_acc",       "Cat_Acc"),
    ("test_overall_acc",   "overall_acc",   "Overall_Acc"),
    ("test_cat_recall",    "cat_recall",    "Cat_Recall"),
    ("test_cat_f1",        "cat_f1",        "Cat_F1"),
]


def plot_vs_baseline(test_results: list[dict], out_dir: Path, show: bool) -> None:
    if not BASELINE_CACHE.exists():
        print("  [Fig 4] baseline_cache.json not found — skipping.")
        return
    baseline = json.loads(BASELINE_CACHE.read_text(encoding="utf-8"))

    def _sort_key(r):
        v = r["test_cat_acc"]
        return -v if v == v else float("inf")
    sorted_rows = sorted(test_results, key=_sort_key)
    labels = [f"bs{r['batch_size']}_lr{r['lr']:.0e}" for r in sorted_rows]

    n = len(labels)
    fig, axes = plt.subplots(2, 2, figsize=(16, max(6, n * 0.45 + 2)))
    fig.suptitle("Fig 4  All Hyperparameter Combos vs Baseline — Test Set Metrics",
                 fontsize=13, fontweight="bold")

    for ax, (test_key, base_key, title) in zip(axes.flat, _COMPARE_METRICS):
        base_val = baseline.get(base_key, float("nan")) * 100.0

        vals, colors, ylabels = [], [], []
        for tag, r in zip(labels, sorted_rows):
            v = r.get(test_key, float("nan"))
            if v != v:
                continue
            v *= 100.0
            vals.append(v)
            colors.append("#55A868" if v >= base_val else "#C44E52")
            ylabels.append(tag)

        if not vals:
            ax.set_title(title)
            ax.text(0.5, 0.5, "No test data", transform=ax.transAxes,
                    ha="center", va="center", color="gray")
            continue

        y    = np.arange(len(ylabels))
        bars = ax.barh(y, vals, color=colors, alpha=0.82, height=0.6)
        for bar, v in zip(bars, vals):
            ax.text(v + 0.05, bar.get_y() + bar.get_height() / 2,
                    f"{v:.2f}%", va="center", ha="left", fontsize=7.5)

        ax.axvline(base_val, color="#2C3E50", linewidth=1.5,
                   linestyle="--", label=f"Baseline: {base_val:.2f}%")
        ax.set_yticks(y);  ax.set_yticklabels(ylabels, fontsize=8)
        ax.set_xlabel(f"{title} (%)", fontsize=9)
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.legend(fontsize=8, loc="lower right")
        ax.invert_yaxis()

        all_v  = vals + [base_val]
        lo, hi = min(all_v), max(all_v)
        margin = max((hi - lo) * 0.15, 1.0)
        ax.set_xlim(max(0, lo - margin), hi + margin * 2)
        ax.grid(axis="x", linestyle="--", alpha=0.35)

    fig.tight_layout()
    _save_or_show(fig, out_dir / "fig4_vs_baseline.png", show)


# ── 辅助 ─────────────────────────────────────────────────────────────────────

def _save_or_show(fig: plt.Figure, path: Path, show: bool) -> None:
    if show:
        plt.show()
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=150, bbox_inches="tight")
        print(f"  saved: {path}")
    plt.close(fig)


# ── 入口 ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="LoRA test-set visualization")
    parser.add_argument("--out",  type=str, default=str(DEFAULT_OUT))
    parser.add_argument("--show", action="store_true")
    parser.add_argument("--rebuild", action="store_true",
                        help="Force rebuild test_summary.csv even if it exists")
    args = parser.parse_args()

    out_dir = Path(args.out)

    if not VAL_CSV.exists():
        raise FileNotFoundError(f"Not found: {VAL_CSV}\nRun main.py first.")

    if args.show:
        matplotlib.use("TkAgg")

    # 构建 / 加载 test_summary.csv
    if args.rebuild or not TEST_SUMMARY_CSV.exists():
        print("\nBuilding test_summary.csv from log files...")
        test_results = build_test_summary(VAL_CSV, CKPT_DIR, TEST_SUMMARY_CSV)
    else:
        print(f"\nLoading: {TEST_SUMMARY_CSV}")
        test_results = load_test_summary(TEST_SUMMARY_CSV)
    print(f"{len(test_results)} combinations loaded\n")

    out_dir.mkdir(parents=True, exist_ok=True)

    print("Generating Fig 1 (fixed BS, compare LR)...")
    plot_fixed_bs(test_results, out_dir, args.show)

    print("Generating Fig 2 (fixed LR, compare BS)...")
    plot_fixed_lr(test_results, out_dir, args.show)

    print("Generating Fig 3 (summary table — test metrics)...")
    plot_table(test_results, out_dir, args.show)

    print("Generating Fig 4 (all combos vs baseline)...")
    plot_vs_baseline(test_results, out_dir, args.show)

    print(f"\nAll figures saved to: {out_dir}/\n")


if __name__ == "__main__":
    import multiprocessing
    multiprocessing.freeze_support()
    main()
