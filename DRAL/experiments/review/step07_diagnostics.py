"""Post-fit diagnostics only. Scores are always oriented toward source sensitivity."""

from itertools import product
from common import cfg, np, pd, ROOT, scorepath
from benchmark import standardize
from sklearn.metrics import roc_auc_score as auc
from scipy.stats import spearmanr
from step04_train_dral import LowRankHurdleRankTransform, NeighborhoodConsensus
from sklearn.preprocessing import MinMaxScaler

OUT = ROOT / "tables"


def spatial():
    spots = pd.read_csv(cfg.SPATIAL / "spot_scores.csv.gz")
    sections = []
    for (ds, sec), all_spots in spots.groupby(["dataset", "section"]):
        d = all_spots.loc[all_spots.eligible]
        patient = d.patient.fillna(sec).iloc[0]
        for drug in cfg.SPATIAL_SOURCES:
            expr = 2 * d[drug] - d[drug + "_local_score"]
            assert expr.between(-1e-6, 1 + 1e-6).all()
            row = {
                "dataset": ds,
                "section": sec,
                "subject": patient,
                "drug": drug,
                "consensus": auc(d.truth, d[drug + "_raw_ensemble"]),
                "local": auc(d.truth, d[drug + "_local_score"]),
                "context": auc(d.truth, expr),
                "final": auc(d.truth, d[drug]),
                "rho_palbo": spearmanr(d.Palbociclib, d[drug]).statistic,
            }
            sections.append(row)
    s = pd.DataFrame(sections)
    s.to_csv(OUT / "spatial_sections.csv", index=False)
    u = s.groupby(["dataset", "drug", "subject"], as_index=False).mean(numeric_only=True)
    u.to_csv(OUT / "spatial_subjects.csv", index=False)
    rows = []
    for (ds, drug), v in u.groupby(["dataset", "drug"]):
        diffs = v.final.to_numpy() - 0.5
        # Enumerate direction changes on independent subjects, preserving magnitudes.
        null = np.array(list(product([-1, 1], repeat=len(v)))) @ diffs / len(v)
        p = (np.abs(null) >= abs(diffs.mean()) - 1e-12).mean()
        values = v[["consensus", "local", "context", "final", "rho_palbo"]].mean().to_dict()
        rows.append(
            dict(dataset=ds, drug=drug, **values, n=len(v), above=int((diffs > 0).sum()), p=p)
        )
    summary = pd.DataFrame(rows)
    print(summary.round(5).to_string(index=False))
    summary.to_csv(OUT / "spatial_summary.csv", index=False)


def cells():
    rows = []
    for task in cfg.TASKS:
        df = pd.read_csv(cfg.INPUTS / task / "labels.csv")
        split = cfg.read(cfg.INPUTS / task / "split.json")
        ad, ev = split["target_adaptation"], split["target_evaluation"]
        assert not set(ad).intersection(ev)
        with np.load(cfg.INPUTS / task / "expression.npz") as data:
            assert not set(data["cell_ids"][ad]).intersection(data["cell_ids"][ev])
            assert np.array_equal(df.cell_id, data["cell_ids"][ev])
        y = df.truth.to_numpy()
        raw, smooth, original = [], [], []
        for seed in cfg.SEEDS:
            with (
                np.load(scorepath(task, "DRAL", seed)) as v,
                np.load(cfg.PREDICTIONS / task / f"seed_{seed}.npz") as ref,
            ):
                np.testing.assert_array_equal(df.cell_id, v["ids"])
                np.testing.assert_allclose(v["score"], ref["score"], atol=1e-6)
                raw.append(standardize(v["raw"].astype(float), v["ad_raw"].astype(float))[0])
                smooth.append(v["zscore"])
                original.append(ref["zscore"].astype(float))
                part = (v["score"] - 0.1 * v["raw"]) / 0.9
                rows.append(
                    dict(
                        task=task,
                        seed=seed,
                        source_val=v["auc"].item(),
                        raw=auc(y, raw[-1]),
                        neighbors=auc(y, part),
                        full=auc(y, smooth[-1]),
                        original=auc(y, original[-1]),
                        raw_gap=v["raw"][y == 1].mean() - v["raw"][y == 0].mean(),
                        neighbor_gap=part[y == 1].mean() - part[y == 0].mean(),
                    )
                )
        z = np.mean(original, axis=0)
        loo = [auc(y, np.delete(original, i, axis=0).mean(0)) for i in range(len(original))]
        rows.append(
            dict(
                task=task,
                seed=0,
                raw=auc(y, np.mean(raw, axis=0)),
                full=auc(y, np.mean(smooth, axis=0)),
                original=auc(y, z),
                median=auc(y, np.median(original, axis=0)),
                low_loo=min(loo),
                high_loo=max(loo),
                min_margin=z[y == 1].min() - z[y == 0].max(),
                n_pos=y.sum(),
                n_neg=len(y) - y.sum(),
                pairs=int(y.sum() * (len(y) - y.sum())),
                misordered=sum((z[y == 0] > x).sum() for x in z[y == 1]),
                ties=sum((z[y == 0] == x).sum() for x in z[y == 1]),
            )
        )
    r = pd.DataFrame(rows)
    r.to_csv(OUT / "seed_diagnostics.csv", index=False)
    print(r[r.seed == 0].dropna(axis=1, how="all").round(5).to_string(index=False))
    print(
        r[(r.seed > 0) & (r.full < 0.5)].dropna(axis=1, how="all").round(5).to_string(index=False)
    )


def scaling_diagnostic():
    """Cross fitted probabilities with each target graph, without retraining."""
    rows = []
    for line in ["MCF7", "BT474"]:
        task = "GSE298567_" + line
        folder = cfg.INPUTS / task
        split = cfg.read(folder / "split.json")
        ad, ev = split["target_adaptation"], split["target_evaluation"]
        with np.load(folder / "expression.npz") as data:
            x = data["expression_as_archived"]
            ids = data["cell_ids"][ev]
        labels = pd.read_csv(folder / "labels.csv")
        np.testing.assert_array_equal(ids, labels.cell_id)
        scalers = {"LHRT": LowRankHurdleRankTransform(10, 0.5), "MinMax": MinMaxScaler(clip=True)}
        graphs = {}
        for name, transform in scalers.items():
            transform.fit(x[ad])
            a, e = transform.transform(x[ad]), transform.transform(x[ev])
            graphs[name] = (NeighborhoodConsensus(**cfg.CONSENSUS).fit(a), a, e)
        for variant, scaling in [("DRAL", "LHRT"), ("NoLHRT", "MinMax")]:
            scores = {"Before": [], "LHRT": [], "MinMax": []}
            for seed in cfg.SEEDS:
                with np.load(scorepath(task, variant, seed)) as fit:
                    np.testing.assert_array_equal(fit["ids"], ids)
                    ap, ep = fit["ad_raw"].astype(float), fit["raw"].astype(float)
                    scores["Before"].append(standardize(ep, ap)[0])
                    for name, (graph, a, e) in graphs.items():
                        ref = graph.smooth_reference(ap)
                        z = standardize(graph.query(e, ep, ref), graph.query(a, ap, ref))[0]
                        if name == scaling:
                            np.testing.assert_allclose(z, fit["zscore"], atol=1e-6)
                        scores[name].append(z)
            for i, seed in enumerate([*cfg.SEEDS, 0]):
                row = dict(model=line, scaling=scaling, seed=seed)
                for name, values in scores.items():
                    row[name] = auc(labels.truth, values[i] if seed else np.mean(values, axis=0))
                rows.append(row)
    comparisons = pd.DataFrame(rows)
    comparisons.to_csv(OUT / "scaling_diagnostic.csv", index=False)
    print(comparisons.round(4).to_string(index=False))


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    spatial()
    cells()
    scaling_diagnostic()
