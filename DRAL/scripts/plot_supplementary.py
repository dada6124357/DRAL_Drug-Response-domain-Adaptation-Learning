"""Plot all four groups of sections for the supplementary figures."""
from step19_plot_fig4_fig5 import (
    SPATIAL, FIG_DIR, tissue_art, spot_geometry, draw_spot_panel, ANN_RED, ANN_BLUE, ANN_GRAY
)
import numpy as np
import pandas as pd
from matplotlib import pyplot as plt, colors, cm


def plot_sections(data, dataset, sections, output):
    drugs = ["Cisplatin", "Palbociclib", "PLX4720"]
    palette = {1: ANN_RED, 0: ANN_BLUE, -1: ANN_GRAY}
    fig, axes = plt.subplots(4, 5, figsize=(10, 8.9))
    fig.subplots_adjust(left=.07, right=.99, bottom=.115, top=.955, wspace=.025, hspace=.03)
    for ax, title in zip(axes[0], ["H&E", "Annotation", *drugs]):
        ax.set_title(title, fontsize=12)
    for row, section in zip(axes, sections, strict=True):
        frame = data.loc[data.dataset.eq(dataset) & data.section.eq(section)].set_index("barcode")
        coords, hist, scale = tissue_art(dataset, section)
        place = coords.loc[frame.index]
        x, y = place.pixel_x.to_numpy()*scale, place.pixel_y.to_numpy()*scale
        radius = .555 * max(np.ptp(x), np.ptp(y))
        cx, cy = (x.min()+x.max())/2, (y.min()+y.max())/2
        limits = (cx-radius, cx+radius, cy+radius, cy-radius)
        geometry = spot_geometry(x, y, limits)
        row[0].imshow(hist, interpolation="antialiased")
        label = section.replace("sample_", "S")
        row[0].text(-.04, .5, label, va="center", ha="right", transform=row[0].transAxes,
                    fontsize=13, fontweight="bold")
        rgb = colors.to_rgba_array(frame.truth.where(frame.eligible, -1).map(palette))
        draw_spot_panel(row[1], geometry, limits, np.rint(rgb[:, :3]*255).astype("uint8").tolist())
        for ax, drug in zip(row[2:], drugs, strict=True):
            rgb = plt.cm.viridis(frame[drug].to_numpy(), bytes=True)
            draw_spot_panel(ax, geometry, limits, rgb[:, :3].tolist())
        for ax in row:
            ax.set(xlim=limits[:2], ylim=limits[2:], aspect="equal")
            ax.axis("off")
    scale_ax = fig.add_axes([.32, .075, .42, .014])
    bar = fig.colorbar(cm.ScalarMappable(norm=colors.Normalize(0, 1), cmap="viridis"),
                       cax=scale_ax, orientation="horizontal")
    bar.set_label("DRAL spatial score")
    fig.savefig(output, dpi=320, facecolor="white")
    plt.close(fig)


def main():
    FIG_DIR.mkdir(exist_ok=True, parents=True)
    data = pd.read_csv(SPATIAL / "spot_scores.csv.gz")
    plot_sections(data, "E-MTAB-11720", ["A1", "B1", "C1", "D1"], FIG_DIR / "FigS1.png")
    for i in range(3):
        sections = [f"sample_{j}" for j in range(1+4*i, 5+4*i)]
        plot_sections(data, "GSE208253", sections, FIG_DIR / f"FigS{i+2}.png")


if __name__ == "__main__":
    main()
