"""Plot histology, maps and subject-level AUROCs (Figs. 4 and 5)."""
from config import SPATIAL, SPATIAL_INFO, SPATIAL_RAW, read
from step10_plot_fig2 import (FIG_DIR, RED, RED_TEXT, INK, GRID, DARK_GRAY, LIGHT_GRAY,
                             plt, gridspec)
from matplotlib import cm, colors
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
from scipy.spatial import cKDTree
from sklearn.metrics import roc_auc_score

ANN_RED = "#c34d56"
ANN_BLUE = "#286c8e"
ANN_GRAY = "#b4b9bd"
plt.rcParams["font.family"] = ["Arial", "DejaVu Sans"]


def tissue_art(dataset, section):
    folder = SPATIAL_INFO / "tissues" / dataset.replace("-", "_") / section
    meta = read(folder / "manifest.json")
    coord = pd.read_csv(folder / "coordinates.csv").set_index("barcode", verify_integrity=True)
    image_path = SPATIAL_RAW / folder.relative_to(SPATIAL_INFO) / "histology.png"
    with Image.open(image_path) as image:
        hist = image.convert("RGB")
    return coord, hist, meta["image_coordinate_scale"]


def spot_geometry(x, y, limits):
    xy = np.column_stack((x, y))
    pitch = np.median(cKDTree(xy).query(xy, k=2)[0][:, 1])
    left, right, bottom, top = limits
    scale = 2048 / max(right - left, bottom - top)
    radius = 0.50 * pitch * scale
    xy = (xy - [left, top]) * scale
    boxes = np.column_stack((xy - radius, xy + radius)).round().astype(int).tolist()
    return (round((right - left) * scale), round((bottom - top) * scale)), boxes


def draw_spot_panel(ax, geometry, limits, rgb):
    size, boxes = geometry
    canvas = Image.new("RGB", size, "white")
    draw = ImageDraw.Draw(canvas)
    for box, col in zip(boxes, rgb, strict=True):
        draw.ellipse(box, fill=tuple(col))
    ax.imshow(canvas, extent=limits, origin="upper", interpolation="lanczos", alpha=1.0)


MARKER_LABELS = {"E-MTAB-11720": "SHH-MB\nsignature", "GSE208253": "OSCC-associated\nsignature"}


def render_three_drug_figure(
    annot: pd.DataFrame,
    dataset_key: str,
    section_specs: list[tuple[str, str]],
    tissue_labels: tuple[str, str],
    panel_b_title: str,
    out_stem: str,
):
    marker = MARKER_LABELS[dataset_key]
    drugs = ["Cisplatin", "Palbociclib", "PLX4720"]
    col_titles = ["H&E", "Tissue annotation", "Cisplatin", "Palbociclib", "PLX4720"]
    categorical = {1: ANN_RED, 0: ANN_BLUE, -1: ANN_GRAY}
    cmap = plt.get_cmap("viridis")

    fig = plt.figure(figsize=(9.2, 8.7))
    # Panel A uses the same field of view across all maps of a section.
    gs_top = gridspec.GridSpec(3, 5, left=0.04, right=0.985, top=0.935, bottom=0.395, hspace=0.09, wspace=0.05)

    for r_idx, (sec, lbl_prefix) in enumerate(section_specs):
        frame = annot.loc[annot.dataset.eq(dataset_key) & annot.section.eq(sec)].set_index("barcode")
        elig = frame.loc[frame.eligible]
        sec_auc = float(roc_auc_score(elig["truth"].to_numpy(), elig["Palbociclib"].to_numpy()))
        coord, hist, scale = tissue_art(dataset_key, sec)
        place = coord.loc[frame.index]
        x, y = place.pixel_x.to_numpy() * scale, place.pixel_y.to_numpy() * scale
        radius = 0.555 * max(np.ptp(x), np.ptp(y))
        cx, cy = (x.min() + x.max()) / 2, (y.min() + y.max()) / 2
        limits = (cx - radius, cx + radius, cy + radius, cy - radius)
        geometry = spot_geometry(x, y, limits)

        ax0 = fig.add_subplot(gs_top[r_idx, 0])
        ax0.imshow(hist, interpolation="antialiased")
        ax0.text(0.02, 0.98, lbl_prefix, va="top", ha="left", transform=ax0.transAxes, fontsize=7.2, fontweight="bold",
                 color=INK, bbox=dict(boxstyle="square,pad=0.18", fc="white", ec="none", alpha=0.88))

        ax1 = fig.add_subplot(gs_top[r_idx, 1])
        truth = frame.truth.where(frame.eligible, -1)
        t_rgb = np.rint(colors.to_rgba_array(truth.map(categorical))[:, :3] * 255).astype("uint8")
        draw_spot_panel(ax1, geometry, limits, t_rgb.tolist())

        row_axes = [ax0, ax1]
        for j, drug in enumerate(drugs):
            axd = fig.add_subplot(gs_top[r_idx, j + 2])
            draw_spot_panel(axd, geometry, limits, cmap(frame[drug].to_numpy(), bytes=True)[:, :3].tolist())
            if drug == "Palbociclib":
                axd.text(0.02, 0.98, f"AUROC {sec_auc:.3f}", va="top", ha="left", transform=axd.transAxes,
                         fontsize=7.2, fontweight="bold", color=INK,
                         bbox=dict(boxstyle="square,pad=0.18", fc="white", ec="none", alpha=0.88))
            row_axes.append(axd)

        for axc, ttl in zip(row_axes, col_titles, strict=True):
            axc.set(xlim=limits[:2], ylim=limits[2:], aspect="equal", xticks=[], yticks=[])
            axc.axis("off")
            if r_idx == 0:
                axc.set_title(ttl, fontsize=8.8, fontweight="bold", pad=5, color=INK)

    # Use a common scale for all three drugs.
    fig.text(0.018, 0.958, "A", fontsize=12, fontweight="bold", va="top", ha="left", color=INK)
    leg_a = [
        Line2D([], [], linestyle="none", marker="o", color=ANN_RED, label=tissue_labels[0], markersize=5),
        Line2D([], [], linestyle="none", marker="o", color=ANN_BLUE, label=tissue_labels[1], markersize=5),
        Line2D([], [], linestyle="none", marker="o", color=ANN_GRAY, label="Unclassified / excluded", markersize=5),
    ]
    fig.legend(handles=leg_a, loc="lower left", bbox_to_anchor=(0.04, 0.342), ncol=3, frameon=False, fontsize=7.8)
    cax = fig.add_axes([0.74, 0.353, 0.22, 0.014])
    cb = fig.colorbar(cm.ScalarMappable(norm=colors.Normalize(0, 1), cmap=cmap), cax=cax, orientation="horizontal", ticks=[0, 0.5, 1])
    cb.ax.tick_params(labelsize=7.4)
    cb.set_label("DRAL spatial score", fontsize=7.5, labelpad=2)

    # Panel B shows mean AUROC and 95% bootstrap intervals across mice or patients.
    ax_b = fig.add_axes([0.11, 0.105, 0.855, 0.185])
    ax_b.set_axisbelow(True)
    ax_b.grid(axis="y", color=GRID, linewidth=0.65, zorder=0)
    methods = ["Palbociclib", "Cisplatin", "tumor_markers", "proliferation", "PLX4720"]
    labels = ["Palbociclib", "Cisplatin", marker, "Proliferation\nmarkers", "PLX4720"]
    xb = np.arange(len(methods))
    by_patient = dataset_key == "GSE208253"
    if by_patient:
        summary = pd.read_csv(SPATIAL / "gse208253_auroc_summary.csv", index_col="method").loc[methods]
        scores = summary.patient_mean
        panel_b_title = panel_b_title.format(n=summary.patients.iloc[0])
    else:
        summary = pd.read_csv(SPATIAL / "emtab11720_auroc_summary.csv", index_col="method").loc[methods]
        scores = summary.mouse_mean
        panel_b_title = panel_b_title.format(n=summary.mice.iloc[0])
    top = summary.high95
    ax_b.axhline(.5, ls="--", color=INK, lw=.7, zorder=3)
    ax_b.errorbar(xb, scores, yerr=[scores-summary.low95, top-scores], fmt="none",
                  color=INK, lw=1, capsize=3, zorder=4)
    ax_b.tick_params(axis="both", length=0, pad=5)
    ax_b.bar(xb, scores, width=.49 if by_patient else .54, edgecolor="none",
             color=[RED, RED, DARK_GRAY, DARK_GRAY, LIGHT_GRAY], zorder=2)
    for xi, (mean, upper) in enumerate(zip(scores, top, strict=True)):
        ax_b.text(xi, upper + .028, f"{mean:.3f}", ha="center", va="bottom", fontsize=8.0,
                  fontweight="bold",
                  color=RED_TEXT if not by_patient and xi < 2 else INK)
    ax_b.set_xticks(xb, labels, fontsize=8.0)
    ax_b.set_ylim(0.0, 1.065 if by_patient else 1.14)
    ax_b.set_yticks(np.arange(0.0, 1.01, 0.2))
    ax_b.set_ylabel("AUROC (95% bootstrap CI)", fontsize=8.5)
    ax_b.set_title(panel_b_title, loc="left", fontweight="bold", fontsize=9.2, pad=7)
    fig.text(0.018, 0.317, "B", fontsize=12, fontweight="bold", va="top", ha="left", color=INK)

    leg_b = [
        Patch(facecolor=RED, label="DRAL drug models"),
        Patch(facecolor=DARK_GRAY, label="Expression-signature baselines"),
        Patch(facecolor=LIGHT_GRAY, label="Control drug"),
    ]
    fig.legend(handles=leg_b, loc="lower center", bbox_to_anchor=(0.54, 0.012), ncol=3, frameon=False, fontsize=7.8)

    for ext in ("png", "svg", "pdf"):
        fig.savefig(FIG_DIR / f"{out_stem}.{ext}", dpi=350, facecolor="white")
    plt.close(fig)
    print(out_stem, dataset_key, flush=True)


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    annot = pd.read_csv(SPATIAL / "spot_scores.csv.gz")
    render_three_drug_figure(
        annot,
        "E-MTAB-11720",
        [
            ("A1", "A1 (treated)"),
            ("C1", "C1 (control)"),
            ("D1", "D1 (control)"),
        ],
        ("Human tumor", "Mouse host"),
        "Human tumor vs mouse host   ·   Mean AUROC across {n} mice",
        "Fig4",
    )
    render_three_drug_figure(
        annot,
        "GSE208253",
        [
            ("sample_2", "Section 2"),
            ("sample_4", "Section 4"),
            ("sample_7", "Section 7"),
        ],
        ("SCC", "Other tissue"),
        "SCC vs other tissue   ·   Patient-averaged AUROC (n = {n})",
        "Fig5",
    )


if __name__ == "__main__":
    main()
