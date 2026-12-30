"""Draw the five-method benchmark and component comparisons in Figure 2."""
from config import PROJECT, TASKS, require
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import Patch, Rectangle
from matplotlib.colors import to_rgb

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


METHOD_COLORS = {
    "DRAL": RED,
    "SpaRx": DARK_GRAY,
    "SCAD": MID_GRAY,
    "scDEAL": LIGHT_GRAY,
    "CSGDA": "#FAFAFB",
}
ROWS = ["Full DRAL", "Pooled ranks", "Min–max", "No ranking loss", "No diffusion"]
EXPERIMENTS = ["DRAL", "Pooled", "NoLHRT", "NoRank", "NoKNN"]
NEUTRAL = np.array(to_rgb("#F3F4F6"))


def panel(frame, group):
    subset = frame.loc[frame.accession.eq("GSE298567") == (group == "B")]
    methods = subset.pivot(index="task", columns="method", values="AUROC").sort_values(
        "DRAL", ascending=False, kind="stable"
    )
    if group == "A":
        methods = methods.loc[["GSE163836", "GSE140440_DU145", "GSE140440_PC3", "GSE131984"]]
        bars = (
            subset.groupby(["accession", "method"])
            .AUROC.mean()
            .unstack()
            .loc[["GSE163836", "GSE140440", "GSE131984"]]
        )
        tags = list(bars.index) + ["Mean"]
        labels = [task.partition("_")[0] for task in methods.index]
    else:
        bars = methods.copy()
        names = subset.drop_duplicates("task").set_index("task")["model"]
        labels = names.loc[methods.index].tolist()
        tags = labels + ["Mean"]
    avg = bars.mean()
    bars.loc["Mean"] = avg
    methods.loc["Mean"] = avg
    return bars, tags, methods, labels + ["Mean"]


def benchmark(ax, frame, tags, letter, title):
    x = np.arange(len(frame), dtype=float)
    x[-1] += 0.17
    ax.set_xlim(-0.70, x[-1] + 0.55)
    ax.axvspan(x[-1] - 0.53, x[-1] + 0.52, color="#F3F4F6", lw=0)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=GRID, lw=0.45)
    for j, method in enumerate(METHOD_COLORS):
        hatch = "////" if method == "CSGDA" else None
        edge = "#434951" if hatch else "none"
        ax.bar(
            x + (j - 2) * 0.178,
            frame[method],
            width=0.166,
            color=METHOD_COLORS[method],
            hatch=hatch,
            edgecolor=edge,
            lw=0.45,
            zorder=2,
        )
    for i, value in enumerate(frame.DRAL):
        if value >= 0.70 or i == len(frame) - 1:
            ax.text(
                x[i] - 0.35,
                value + 0.022,
                f"{value:.3f}",
                color=RED_TEXT,
                fontsize=6.6,
                ha="center",
                va="bottom",
                fontweight="bold",
            )
    ax.set_ylim(0, 1.14)
    ax.set_yticks(np.arange(6) * 0.2)
    ax.set_xticks(x, tags, fontsize=6.8, rotation=26, ha="right", rotation_mode="anchor")
    ax.tick_params(length=2, pad=2, labelsize=6.7)
    ax.set_ylabel("AUROC", fontsize=8, labelpad=2)
    ax.set_title(f"{letter}   {title}", loc="left", fontsize=8.2, weight="bold", pad=4)
    ax.get_xticklabels()[-1].set_weight("bold")


def heatmap(ax, table, labels, letter, title, show_rows):
    ax.set_title(f"{letter}   {title}", loc="left", fontsize=8.2, weight="bold", pad=4)
    mat = table[EXPERIMENTS].to_numpy().T
    n = mat.shape[1]
    for i, row in enumerate(mat):
        for j, val in enumerate(row):
            delta = val - mat[0, j]
            tone = np.array(to_rgb("#EB777E" if delta < 0 else "#858E9B"))
            f = min(1, abs(delta) / 0.20) ** 0.65
            bg = (1 - f) * NEUTRAL + f * tone
            label = "0" if abs(delta) < 1e-10 else f"{delta:+.3f}".replace("-", "−")
            if 1e-10 <= abs(delta) < 0.0005:
                label = "≈0"
            if i == 0:
                bg = to_rgb("#414750")
                label = f"{val:.3f}"
            ax.add_patch(
                Rectangle((j - 0.5, i - 0.5), 1, 1, facecolor=bg, edgecolor="white", lw=0.8)
            )
            ax.text(
                j,
                i,
                label,
                ha="center",
                va="center",
                color="white" if i == 0 else "#14171B",
                weight="bold" if i == 0 or j == n - 1 else "normal",
                fontsize=6.7,
            )
    ax.axvline(n - 1.5, color="white", lw=2)
    ax.set(xlim=(-0.5, n - 0.5), ylim=(len(mat) - 0.5, -0.5))
    ax.set_xticks(
        np.arange(n), labels, fontsize=6.7, rotation=26, ha="right", rotation_mode="anchor"
    )
    ax.set_yticks(np.arange(len(ROWS)), ROWS if show_rows else [""] * len(ROWS), fontsize=6.8)
    ax.tick_params(length=0, pad=2)
    ax.get_xticklabels()[-1].set_weight("bold")
    for side in ax.spines.values():
        side.set_visible(False)


def plot(frame):
    plt.rcParams["hatch.linewidth"] = 0.45
    fig = plt.figure(figsize=(7.35, 5.35), facecolor="white")
    a = fig.add_axes([0.094, 0.590, 0.323, 0.298])
    b = fig.add_axes([0.497, 0.590, 0.490, 0.298])
    c = fig.add_axes([0.113, 0.119, 0.311, 0.318])
    d = fig.add_axes([0.479, 0.119, 0.508, 0.318])
    left = panel(frame, "A")
    right = panel(frame, "B")
    benchmark(a, *left[:2], "A", "Three single-cell studies")
    benchmark(b, *right[:2], "B", "Seven palbociclib models (GSE298567)")
    heatmap(c, *left[2:], "C", "Change in AUROC", True)
    heatmap(d, *right[2:], "D", "Change in AUROC (GSE298567)", False)
    handles = [
        Patch(
            facecolor=METHOD_COLORS[m],
            edgecolor="#434951" if m == "CSGDA" else "none",
            hatch="////" if m == "CSGDA" else None,
            label=m,
        )
        for m in METHOD_COLORS
    ]
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.52, 1.005),
        frameon=False,
        ncol=5,
        columnspacing=2,
        fontsize=8,
        handlelength=1.7,
    )
    changes = [
        Patch(facecolor=color, label=name)
        for color, name in [
            ("#EB777E", "Lower after ablation"),
            ("#858E9B", "Higher after ablation"),
        ]
    ]
    fig.legend(
        handles=changes,
        loc="lower center",
        bbox_to_anchor=(0.54, 0.002),
        frameon=False,
        ncol=2,
        fontsize=7.1,
        handlelength=1.4,
    )
    return fig


def save_figure(frame, folder):
    folder.mkdir(parents=True, exist_ok=True)
    expected = set(METHOD_COLORS).union(EXPERIMENTS)
    tasks = frame.groupby("task")["method"].agg(set)
    require(set(tasks.index) == set(TASKS) and all(group == expected for group in tasks),
            "Incomplete Figure 2 benchmark")
    require(frame.AUROC.between(0, 1).all(), "Invalid AUROC in Figure 2 benchmark")
    fig = plot(frame)
    for ext in ["svg", "pdf", "png"]:
        fig.savefig(folder / ("Fig2." + ext), dpi=600, facecolor="white")
    plt.close(fig)


def plot_figure2():
    table = PROJECT / "experiments/review/reference_tables/benchmark.csv"
    save_figure(pd.read_csv(table), FIG_DIR)


if __name__ == "__main__":
    plot_figure2()
