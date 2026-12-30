"""Draw Figure 2 from the recomputed five-method benchmark and component comparisons."""

from common import ROOT, pd
from step10_plot_fig2 import save_figure


if __name__ == "__main__":
    save_figure(pd.read_csv(ROOT / "tables/benchmark.csv"), ROOT / "figures")
