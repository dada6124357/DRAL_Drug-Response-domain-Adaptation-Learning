"""Plot single-cell enrichment and spatial contrasts (Fig. 3)."""
import config as cfg
import numpy as np
import pandas as pd
from step17_spatial_biology import BIO, OTHER, QUINTILES, SQUAMOUS_LABEL
from step10_plot_fig2 import DARK_GRAY, FIG_DIR, GRID, INK, LIGHT_GRAY, RED, RED_TEXT, plt, save_fig
from step12_plot_fig3a import plot_fig3a


def plot_program_trends(ax):
    trends = pd.read_csv(BIO / "emtab11720_program_trends.csv", index_col="program")
    n = int(trends.n_spots.iloc[0])
    mice = int(trends.n_mice.iloc[0])
    styles = [
        ("undifferentiated", "Undifferentiated progenitors", "o"),
        ("neuronal", "Neuronal-like differentiation", "s"),
        ("cell_cycle", "Cell cycle", "^"),
    ]
    x = np.arange(len(QUINTILES))
    for program, name, marker in styles:
        row = trends.loc[program]
        values = row[QUINTILES].to_numpy()
        # Highlight Q3 through Q5, with the segment from Q2 to Q3 in gray.
        ax.plot(x[:3], values[:3], marker=marker, color=DARK_GRAY, linewidth=1.8, markersize=5,
                markevery=[0, 1], label=f"{name} (median ρ = {row.median_rho:.3f})")
        ax.plot(x[2:], values[2:], marker=marker, color=RED, linewidth=1.8, markersize=5)
    ax.set_xticks(x, ["Q1\n(Low)", "Q2", "Q3", "Q4", "Q5\n(High)"])
    ax.set_xlim(-.25, 4.25)
    ax.set_ylim(0, max(.43, trends[QUINTILES].max().max() * 1.15))
    ax.set_yticks(np.arange(0, .41, .1))
    ax.set_xlabel("Within-mouse DRAL score quintile")
    ax.set_ylabel("Mean program score across mice\n(human tumor spots only)")
    ax.set_title("B  E-MTAB-11720 intra-tumor program trends", loc="left", fontweight="bold", pad=10)
    ax.legend(loc="upper left", fontsize=7.4, frameon=False, handlelength=2)
    ax.text(.97, .06, f"{mice} mice · {n:,} spots", transform=ax.transAxes,
            ha="right", fontsize=7.6, color=INK)


def plot_core_edge(ax, test):
    core = pd.read_csv(BIO / "gse208253_scc_core_vs_edge.csv", index_col="patient")
    delta = core.core_minus_edge.sort_values(ascending=False)
    cfg.require(delta.index.is_unique and len(delta) == test.patients, "SCC patients")
    ax.set_title("C  DRAL score difference (core − edge)", loc="left", weight="bold", pad=10)
    y = np.arange(len(delta))
    colors = np.where(delta > 0, RED, DARK_GRAY)
    ax.hlines(y, 0, delta, colors=colors, lw=1.9)
    ax.scatter(delta, y, s=26, c=colors, edgecolor="none", zorder=3)
    ax.set_yticks(y, delta.index)
    ax.set_ylim(len(delta)-.45, -.55)
    ax.set_xticks([0, .05, .10, .15])
    ax.set_xlim(min(delta.min(), 0), max(.15, delta.max()*1.05))
    ax.set_xlabel(f"Mean Δ = {test.mean_delta:+.3f}    ·    Paired Wilcoxon p = {test.paired_wilcoxon_p:.5f}",
                  labelpad=7, fontsize=8.2)


def plot_compartments(ax, test):
    summary = pd.read_csv(BIO / "gse208253_pathology_breakdown.csv", index_col="category")
    other = summary.drop([SQUAMOUS_LABEL, OTHER])
    classes = summary.loc[[SQUAMOUS_LABEL, OTHER, *other.index]]
    display_names = {
        SQUAMOUS_LABEL: "SCC and other squamous epithelium",
        OTHER: "All non-epithelial tissue",
        "Lymphocyte Positive Muscles": "Lymphocyte-positive muscle",
        "Lymphocyte Negative Stroma": "Lymphocyte-negative stroma",
        "Lymphocyte Positive Stroma": "Lymphocyte-positive stroma",
        "Glandular Stroma": "Glandular stroma",
        "Artery/Vein": "Artery or vein",
    }
    names = [display_names.get(name, name) for name in classes.index]
    labels = [f"{name} (n={n})" for name, n in zip(names, classes.patients, strict=True)]
    y = np.arange(len(classes))
    ax.set_title("D  DRAL scores by tissue compartment", loc="left", weight="bold", pad=10)
    ax.barh(y, classes.patient_mean, color=[RED, DARK_GRAY]+[LIGHT_GRAY]*len(other), height=.64)
    for i, mean in enumerate(classes.patient_mean):
        ax.text(mean+.014, i, f"{mean:.3f}", va="center", fontsize=7.7,
                weight="bold" if i < 2 else "normal", color=RED_TEXT if i == 0 else INK)
    ax.set_yticks(y, labels, fontsize=7.6)
    ax.axhline(1.5, ls=":", color=DARK_GRAY, lw=.8)
    ax.set_ylim(len(y)-.5, -.55)
    ax.set_xlim(0, .86)
    ax.set_xlabel(f"Top two groups: paired Wilcoxon p = {test.paired_wilcoxon_p:.5f}    ·    n = patients",
                  labelpad=7, fontsize=8.2)


def main():
    ora = pd.read_csv(BIO / "hallmark_ora_all.csv")
    fig, ((a, b), (c, d)) = plt.subplots(2, 2, figsize=(12, 7.4))
    fig.subplots_adjust(left=.182, right=.978, top=.94, bottom=.08, hspace=.47, wspace=.69)
    for ax in [b, c, d]:
        ax.set_axisbelow(True)
        ax.grid(axis="x" if ax is not b else "y", color=GRID, linewidth=.6)
    a.tick_params(axis="y", length=0, pad=5)
    plot_fig3a(a, ora)
    a.text(.5, -.245, "All FDR < 0.05", ha="center", transform=a.transAxes, fontsize=8, color=INK)
    plot_program_trends(b)
    tests = pd.read_csv(BIO / "gse208253_paired_tests.csv", index_col="panel")
    for ax in (c, d):
        ax.tick_params(axis="both", length=0, pad=5)
    plot_core_edge(c, tests.loc["Fig3C"])
    plot_compartments(d, tests.loc["Fig3D"])
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.canvas.draw()
    bounds = c.get_tightbbox(fig.canvas.get_renderer()).transformed(fig.dpi_scale_trans.inverted())
    fig.savefig(FIG_DIR / "Fig3_C.png", dpi=350, bbox_inches=bounds.padded(.1), facecolor="white")
    save_fig(fig, "Fig3")


if __name__ == "__main__":
    main()
