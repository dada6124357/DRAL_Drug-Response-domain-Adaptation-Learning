"""Plot the leading significant Hallmark terms (Fig. 3A)."""
from step10_plot_fig2 import FIG_DIR, GRID, INK, RED, plt
from step11_hallmark_enrichment import BIOLOGY, FIG3_TASKS
from config import require
import numpy as np
import pandas as pd

# DejaVu Sans supplies superscripts and subscripts missing from Arial.
plt.rcParams["font.family"] = ["Arial", "DejaVu Sans"]


def plot_fig3a(ax, ora):
    require(set(ora.task) == set(FIG3_TASKS), "Unexpected Fig. 3A tasks. Rerun Step 11.")
    rows = ora.loc[ora.in_fig3a].sort_values(["fdr", "pathway"], ascending=[False, False])
    require(not rows.empty and rows.fdr.between(0, 0.05, inclusive="neither").all(),
            "Fig3A requires significant Hallmark results")
    y = np.arange(len(rows))
    neg_log_fdr = -np.log10(rows.fdr.to_numpy())
    ax.set_axisbelow(True)
    ax.grid(axis="x", color=GRID, linewidth=0.6, zorder=0)
    ax.barh(y, neg_log_fdr, color=RED, edgecolor="none", height=0.56, zorder=2)
    labels = []
    for row in rows.itertuples(index=False):
        sample = row.task.replace("_", " · ")
        pathway = row.pathway.replace("TNF-alpha", "TNF-α").replace("NF-kB", "NF-κB").replace("Myc ", "MYC ")
        labels.append(f"{sample} · {row.drug} ({row.direction}-{row.query_n})\n{pathway}")
    ax.set_yticks(y, labels, fontsize=8)
    ax.set_xlim(0, max(neg_log_fdr) * 1.06)
    ax.set_ylim(-0.55, len(rows) - 0.45)
    ax.set_xlabel("−log₁₀(BH FDR)", fontfamily=["Arial", "DejaVu Sans"])
    ax.set_title("A  MSigDB Hallmark enrichment", loc="left", fontweight="bold", pad=10)
    return len(rows)


def main():
    ora = pd.read_csv(BIOLOGY / "hallmark_ora_all.csv")
    fig, ax = plt.subplots(figsize=(7.1, 3.55))
    fig.subplots_adjust(left=0.375, right=0.975, top=0.90, bottom=0.175)
    shown = plot_fig3a(ax, ora)
    fig.text(0.675, 0.022, "All FDR < 0.05", ha="center", fontsize=7.5, color=INK)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf", "svg"):
        fig.savefig(FIG_DIR / f"Fig3_A.{ext}", dpi=350, facecolor="white")
    plt.close(fig)
    print("Fig3_A", shown, "pathway entries", flush=True)


if __name__ == "__main__":
    main()
