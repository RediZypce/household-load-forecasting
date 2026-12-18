"""Draw the report figures from the saved results (figures/*.pdf and *.png).

Usage:  python src/make_figures.py      (run src/summarize.py first)
"""
import json

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

from config import FIG_DIR, HOURLY_FILE, PRED_DIR, RUNS_DIR, TABLES_DIR, TRAIN_END  # noqa: E402
from dataset import load_hourly_data, targets  # noqa: E402

INK, BODY, MUTED, GRID = "#111827", "#374151", "#6B7280", "#E5E7EB"
TEAL, AMBER, GRAY = "#0D9488", "#D97706", "#9CA3AF"     # tuned GRU, MSE variant, naive baseline
COLUMN_WIDTH = 3.45                                     # inches, one IEEE column
NO_METADATA = {"pdf": {"Creator": None, "Producer": None, "CreationDate": None},
               "png": {"Software": None}}

plt.rcParams.update({
    "font.family": "Arial", "font.size": 7.5, "axes.labelsize": 7.5, "axes.titlesize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7, "axes.edgecolor": MUTED,
    "axes.labelcolor": BODY, "xtick.color": BODY, "ytick.color": BODY, "axes.linewidth": 0.6,
    "lines.linewidth": 1.2, "legend.frameon": False, "pdf.fonttype": 42})


def style(ax, ygrid=True):
    """Quiet frame: no top/right spines, light horizontal grid."""
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(length=2, width=0.6)
    if ygrid:
        ax.grid(axis="y", color=GRID, linewidth=0.6)
        ax.set_axisbelow(True)


def save(fig, name):
    fig.savefig(FIG_DIR / f"{name}.pdf", metadata=NO_METADATA["pdf"], bbox_inches="tight")
    fig.savefig(FIG_DIR / f"{name}.png", dpi=300, metadata=NO_METADATA["png"],
                bbox_inches="tight", facecolor="white")
    plt.close(fig)


def heatmap():
    """Average kWh by weekday x hour over the training years."""
    df = pd.read_parquet(HOURLY_FILE).loc[:TRAIN_END]
    table = df.groupby([df.index.dayofweek, df.index.hour]).kwh.mean().unstack()
    cmap = LinearSegmentedColormap.from_list("teal", ["#F0FDFA", "#5EB8AC", "#0F766E", "#083D39"])
    fig, ax = plt.subplots(figsize=(COLUMN_WIDTH, 1.55))
    im = ax.imshow(table.values, aspect="auto", cmap=cmap)
    ax.set_yticks(range(7), ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"])
    ax.set_xticks(range(0, 24, 3), [f"{h:02d}:00" for h in range(0, 24, 3)])
    ax.set_xlabel("Hour of day")
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0)
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    cb.outline.set_visible(False)
    cb.ax.tick_params(length=0)
    cb.set_label("Avg. kWh per hour")
    save(fig, "fig_heatmap")


def learning_curves():
    """Default GRU: training loss keeps falling while validation MAE stalls (overfitting)."""
    with open(RUNS_DIR / "gru.json") as f:
        hist = pd.DataFrame(json.load(f)["history"])
    best = hist.val_mae.idxmin()
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(COLUMN_WIDTH, 2.3), sharex=True)
    top.plot(hist.epoch, hist.train_loss, color=INK, marker="o", markersize=2.5)
    top.set_ylabel("Train MSE\n(scaled)")
    bottom.plot(hist.epoch, hist.val_mae, color=TEAL, marker="o", markersize=2.5)
    bottom.scatter(hist.epoch[best], hist.val_mae[best], s=28, facecolor="white",
                   edgecolor=TEAL, zorder=3, linewidth=1.2)
    bottom.annotate("best epoch (weights kept)", (hist.epoch[best], hist.val_mae[best]),
                    xytext=(0.55, 0.78), textcoords="axes fraction", color=BODY, fontsize=6.5,
                    arrowprops={"arrowstyle": "-", "color": MUTED, "linewidth": 0.6})
    bottom.set_ylabel("Validation MAE\n(kWh)")
    bottom.set_xlabel("Epoch")
    for ax in (top, bottom):
        style(ax)
    fig.align_ylabels()
    save(fig, "fig_learning_curves")


def flatness(actual, preds):
    """Mean forecast per bin of the actual value: MSE forecasts are flatter than L1 ones."""
    edges = np.quantile(actual, np.linspace(0, 1, 11))
    bins = np.clip(np.digitize(actual, edges[1:-1]), 0, 9)
    x = [actual[bins == b].mean() for b in range(10)]
    fig, ax = plt.subplots(figsize=(COLUMN_WIDTH, 2.1))
    lim = max(x) * 1.05
    ax.plot([0, lim], [0, lim], color=GRAY, linewidth=0.8, linestyle="--")
    ax.text(lim * 0.70, lim * 0.80, "perfect forecast", color=MUTED, fontsize=6.5, rotation=33)
    for key, color, label in [("gru_final_mse", AMBER, "GRU trained with MSE"),
                              ("gru_final", TEAL, "GRU trained with L1")]:
        y = [preds[key][bins == b].mean() for b in range(10)]
        ax.plot(x, y, color=color, marker="o", markersize=3, label=label)
    ax.set_xlabel("Actual kWh (mean of each tenth of test hours)")
    ax.set_ylabel("Mean forecast (kWh)")
    ax.set_xlim(0, lim)
    ax.set_ylim(0, lim)
    ax.legend(loc="upper left")
    style(ax)
    save(fig, "fig_flatness")


def week(data, origins, actual, preds):
    """One test week of true day-ahead forecasts (issued at midnight), stitched day by day."""
    at_midnight = np.where(data.index[origins].hour == 0)[0]
    start = at_midnight[np.argmin(np.abs(data.index[origins[at_midnight]] - pd.Timestamp("2010-10-04")))]
    days = [start + 24 * d for d in range(7)]
    hours = np.arange(168)
    fig, ax = plt.subplots(figsize=(7.1, 1.9))
    ax.plot(hours, np.concatenate([actual[d] for d in days]), color=INK, linewidth=1.1, label="Actual")
    ax.plot(hours, np.concatenate([preds["naive_day"][d] for d in days]), color=GRAY,
            linewidth=1.0, label="Naive (same hour yesterday)")
    ax.plot(hours, np.concatenate([preds["gru_final"][d] for d in days]), color=TEAL,
            linewidth=1.4, label="Tuned GRU")
    first_day = data.index[origins[days[0]]]
    ax.set_xticks(range(0, 169, 24), [(first_day + pd.Timedelta(days=d)).strftime("%a %d %b")
                                      for d in range(8)])
    ax.set_ylabel("kWh per hour")
    ax.set_xlim(0, 168)
    ax.legend(loc="upper left", ncol=3)
    style(ax)
    save(fig, "fig_week")


def error_by_hour():
    table = pd.read_csv(TABLES_DIR / "error_by_hour_of_day.csv")
    fig, ax = plt.subplots(figsize=(COLUMN_WIDTH, 1.9))
    ax.plot(table.hour_of_day, table.naive_day, color=GRAY, marker="o", markersize=2.5,
            label="Naive (same hour yesterday)")
    ax.plot(table.hour_of_day, table.gru_final, color=TEAL, marker="o", markersize=2.5,
            label="Tuned GRU")
    ax.set_xticks(range(0, 24, 3), [f"{h:02d}:00" for h in range(0, 24, 3)])
    ax.set_xlabel("Hour of day being forecast")
    ax.set_ylabel("Test MAE (kWh)")
    ax.set_ylim(0, 0.82)
    ax.legend(loc="upper left", ncol=2)
    style(ax)
    save(fig, "fig_error_by_hour")


def main():
    FIG_DIR.mkdir(exist_ok=True)
    data = load_hourly_data()
    origins = np.load(PRED_DIR / "test_origins.npy")
    actual = targets(data, origins)
    preds = {k: np.load(PRED_DIR / f"{k}.npy") for k in ["naive_day", "gru_final_mse", "gru_final"]}
    heatmap()
    learning_curves()
    flatness(actual, preds)
    week(data, origins, actual, preds)
    error_by_hour()
    print("figures written to", FIG_DIR)


if __name__ == "__main__":
    main()
