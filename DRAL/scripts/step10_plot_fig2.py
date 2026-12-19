"""Plot AUROC and F1 for the single-cell benchmark (Fig. 2)."""
from benchmark import SCORES
from config import LINES, PROJECT
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

FIG_DIR = PROJECT / "figures"

RED = "#F17C82"
RED_TEXT = "#B83B44"
DARK_GRAY = "#555A63"
MID_GRAY = "#848A94"
LIGHT_GRAY = "#B2B7C0"
INK = "#26282B"
GRID = "#DFE1E5"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "DejaVu Sans"],
    "font.size": 8.5,
    "axes.titlesize": 9.5,
    "axes.labelsize": 8.6,
    "xtick.labelsize": 7.8,
    "ytick.labelsize": 7.8,
    "legend.fontsize": 7.8,
    "axes.linewidth": 0.75,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "svg.fonttype": "none",
})


def save_fig(fig: plt.Figure, stem: str):
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf", "svg"):
        fig.savefig(FIG_DIR / f"{stem}.{ext}", dpi=350, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  Saved {stem}.{{png,pdf,svg}}", flush=True)


METHOD_COLORS = {"DRAL": RED, "SpaRx": DARK_GRAY, "SCAD": MID_GRAY, "scDEAL": LIGHT_GRAY}
COHORT_LABELS = {
    "GSE163836": "GSE163836\nPaclitaxel\n(Breast)",
    "GSE131984": "GSE131984\nPalbociclib\n(Breast)",
    "GSE140440": "GSE140440\nDocetaxel\n(Prostate)",
}
LINE_LABELS = {"MDAMB361": "MDA-MB-361", "ZR751": "ZR-75-1"}


def plot_panel(ax, summary, detail, metric, letter, by_line):
    label = "F1 score" if metric == "F1" else "AUROC"
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=GRID, linewidth=0.6, zorder=0)
    if by_line:
        order = sorted(LINES, key=lambda cl: detail.at[("GSE298567_" + cl, "DRAL"), metric], reverse=True)
        keys = ["GSE298567_" + cl for cl in order]
        labels = [LINE_LABELS.get(cl, cl) for cl in order] + ["7-model\nMean"]
        n = int(summary.at[("GSE298567", "DRAL"), "n_eval"])
        title = f"{letter}  GSE298567 all 7 breast cancer models (palbociclib, n = {n:,})"
        table = detail
        x = np.array([0, 1, 2, 3, 4, 5, 6, 7.45])
        ax.axvspan(6.92, 7.98, color="#F6F7F9", zorder=0)
        ax.set_xlim(-0.55, 8.05)
        ax.set_xticks(x, labels, fontsize=7.3, rotation=15, ha="right", rotation_mode="anchor")
    else:
        keys = sorted(COHORT_LABELS, key=lambda acc: summary.at[(acc, "DRAL"), metric], reverse=True)
        labels = [COHORT_LABELS[acc] for acc in keys] + ["3-cohort\nMean"]
        title = f"{letter}  Multi-cancer single-cell benchmarks ({label})"
        table = summary
        x = np.array([0.0, 1.0, 2.0, 3.35])
        ax.axvspan(2.85, 3.85, color="#F6F7F9", zorder=0)
        ax.set_xlim(-0.55, 3.92)
        ax.set_xticks(x, labels, fontsize=7.4)

    width = 0.19
    for index, (method, color) in enumerate(METHOD_COLORS.items()):
        rows = [table.loc[(key, method)] for key in keys]
        if by_line:
            rows.append(summary.loc[("GSE298567", method)])
        values = np.array([row[metric] for row in rows])
        low = values - np.array([row[metric + "_low"] for row in rows])
        high = np.array([row[metric + "_high"] for row in rows]) - values
        # Show an interval for the seven-model mean and a point estimate for the three-study mean.
        if not by_line:
            values = np.append(values, values.mean())
        xpos = x + (index - 1.5) * width
        ax.bar(xpos, values, width=width * 0.88, color=color, edgecolor="none", label=method, zorder=2)
        ax.errorbar(xpos[:len(rows)], values[:len(rows)], yerr=np.vstack([low, high]),
                    fmt="none", ecolor=INK, elinewidth=0.75 if by_line else 0.85,
                    capsize=1.6 if by_line else 2.0, zorder=3)

        for i, (bx, value) in enumerate(zip(xpos, values, strict=True)):
            is_mean = i == len(keys)
            if value == 0:
                ax.text(bx, 0.018, "0", ha="center", va="bottom", fontsize=7.0, color=color)
            elif method == "DRAL" and (not by_line or value >= 0.90 or is_mean):
                upper = value + high[i] if i < len(rows) else value
                ax.text(bx, upper + (0.016 if by_line else 0.018), f"{value:.3f}",
                        ha="center", va="bottom", fontsize=7.6 if by_line and is_mean else 7.3,
                        fontweight="bold", color=RED_TEXT)

    ax.set_ylim(0.0, 1.12)
    ax.set_yticks(np.arange(0.0, 1.01, 0.2))
    ax.set_ylabel(f"{label} (95% bootstrap CI)")
    ax.tick_params(axis="x", length=0, pad=4 if by_line else 5)
    ax.set_title(title, loc="left", fontweight="bold", pad=10)


def plot_figure2():
    summary = pd.read_csv(SCORES / "summary.csv").set_index(["accession", "method"], verify_integrity=True)
    detail = pd.read_csv(SCORES / "task_metrics.csv").set_index(["task", "method"], verify_integrity=True)
    ab = ("AUROC", "A", "B")
    cd = ("F1", "C", "D")
    for stem, panels in [("Fig2_AB", [ab]), ("Fig2_CD", [cd]), ("Fig2", [ab, cd])]:
        combined = len(panels) == 2
        fig = plt.figure(figsize=(11.8, 8.6 if combined else 4.5))
        grid = gridspec.GridSpec(len(panels), 2, left=0.065, right=0.985,
                                 top=0.905 if combined else 0.81, bottom=0.075 if combined else 0.14,
                                 width_ratios=[1.0, 1.38], wspace=0.17, hspace=0.40)
        for row, (metric, left, right) in enumerate(panels):
            plot_panel(fig.add_subplot(grid[row, 0]), summary, detail, metric, left, by_line=False)
            plot_panel(fig.add_subplot(grid[row, 1]), summary, detail, metric, right, by_line=True)
        handles, labels = fig.axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.52, 0.985),
                   ncol=4, frameon=False, fontsize=8.8)
        save_fig(fig, stem)


if __name__ == "__main__":
    plot_figure2()
