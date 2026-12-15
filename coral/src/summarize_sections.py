"""Percentile intervals for mean section agreement, resampling complete sections."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd

RESULTS = Path(__file__).resolve().parents[1] / "results/spatial_response_context_final"


def summarize(folder=RESULTS):
    frame = pd.read_csv(folder / "metrics_by_section.csv").query("method == 'spatial_context'")
    rows = []
    for dataset, group in frame.groupby("dataset", sort=True):
        values = group.sort_values("section").accuracy.to_numpy()
        rng = np.random.default_rng(20261202)
        means = rng.choice(values, size=(5000,len(values)), replace=True).mean(axis=1)
        low, high = np.quantile(means, [.025,.975])
        rows.append(dict(dataset=dataset, sections=len(values), agreement=values.mean(),
                         ci_low=low,ci_high=high,replicates=5000,seed=20261202))
    pd.DataFrame(rows).to_csv(folder / "section_agreement_intervals.csv",index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=RESULTS)
    summarize(parser.parse_args().out)

