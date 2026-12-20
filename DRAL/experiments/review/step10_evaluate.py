"""Paired comparisons. Labels are first joined here, after five fixed fits."""

from common import ROOT, cfg, np, pd, scorepath
from step09_compare_models import bootstrap_weights, weighted_curves, weighted_f1, interval, metrics
from benchmark import standardize
from sklearn.metrics import f1_score, roc_auc_score
from threadpoolctl import threadpool_limits

OUT = ROOT / "tables"
METHODS = ["DRAL", "SpaRx", "SCAD", "scDEAL", "CSGDA"]
VARIANTS = ["Pooled", "NoLHRT", "NoRank", "NoKNN"]
TASKS = cfg.TASKS
LINES = [
    "SUM159",
    "FC-IBC-02",
    "BT474",
    "EDR",
    "MCF7",
    "MDA-MB-361",
    "T47D",
    "TamR",
    "ZR-75-1",
    "DU145",
    "PC3",
]
NAMES = dict(zip(TASKS, LINES, strict=True))
METRICS = ["AUROC", "AP", "F1"]


def fit_name(method):
    return "DRAL" if method == "NoKNN" else method


def data(task, method, seed, ids):
    if method == "DRAL":
        path = cfg.PREDICTIONS / task / f"seed_{seed}.npz"
    else:
        path = scorepath(task, fit_name(method), seed)
    with np.load(path) as v:
        assert np.array_equal(ids, v["ids"]) and v["seed"] == seed
        if method == "CSGDA":
            assert bool(v["masked_attention"]) and len(v["validation"]) == 100
            assert v["epoch"] == v["validation"].argmax() + 1
            np.testing.assert_allclose(standardize(v["score"], v["ad_score"])[0], v["zscore"])
        if method == "NoKNN":
            return standardize(v["raw"].astype(float), v["ad_raw"].astype(float))[0]
        return v["zscore"].astype(float)


def performance(y, z):
    assert z.shape == y.shape and np.isfinite(z).all()
    return dict(**metrics(y, z), F1=f1_score(y, z >= 0, zero_division=0))


def aggregate(frame):
    study = frame.groupby(["accession", "method"], sort=False)[METRICS].mean().reset_index()
    study["group"] = np.where(study.accession.eq("GSE298567"), "B", "A")
    return study, study.groupby(["group", "method"])[METRICS].mean().reset_index()


def single():
    runs, rows, loo, counts = [], [], [], []
    ensembles = []
    for task in TASKS:
        test = pd.read_csv(cfg.INPUTS / task / "labels.csv")
        predictions = test[["cell_id", "truth"]].assign(task=task)
        y = test.truth.to_numpy()
        assert set(y) == {0, 1} and test.cell_id.is_unique
        weights = bootstrap_weights(task, test)
        for method in METHODS + VARIANTS:
            meta = dict(accession=task.split("_")[0], task=task, model=NAMES[task], method=method)
            scores = []
            for seed in cfg.SEEDS:
                z = data(task, method, seed, test.cell_id.values)
                scores.append(z)
                runs.append(dict(**meta, seed=seed, **performance(y, z)))
            scores = np.vstack(scores)
            z = scores.mean(0)
            predictions[method] = z
            stats = performance(y, z)
            pred = z >= 0
            draws = [*weighted_curves(y, z, weights), weighted_f1(y, pred, weights)]
            pairs = int(y.sum() * (len(y) - y.sum()))
            margin = z[y == 1, None] - z[y == 0]
            err = (margin < 0).sum()
            ties = (margin == 0).sum()
            assert abs(1 - (err + 0.5 * ties) / pairs - stats["AUROC"]) < 1e-10
            rows.append(
                dict(
                    **meta,
                    n=len(y),
                    **stats,
                    **interval(draws),
                    pairs=pairs,
                    wrong=err,
                    ties=ties,
                    min_gap=margin.min(),
                )
            )
            for i, seed in enumerate(cfg.SEEDS):
                loo.append(
                    dict(
                        **meta, omitted=seed, **performance(y, np.delete(scores, i, axis=0).mean(0))
                    )
                )
            if method in METHODS[1:]:
                with np.load(scorepath(task, fit_name(method), cfg.SEEDS[0])) as a:
                    dims = (
                        [len(a[k]) for k in ("source_genes", "target_genes")]
                        if method == "scDEAL"
                        else [len(a["genes"])] * 2
                    )
                counts.append(dict(**meta, source=dims[0], target=dims[1]))
            if method == "DRAL":
                ref = pd.read_csv(cfg.OUT / "task_metrics.csv").set_index("task").loc[task]
                np.testing.assert_allclose(
                    [stats[k] for k in METRICS], [ref[k] for k in METRICS], atol=1e-10
                )
        ensembles.append(predictions)
        print(task, flush=True)
    details = pd.DataFrame(rows)
    runs = pd.DataFrame(runs)
    study, groups = aggregate(details)
    by_seed = runs.groupby(["accession", "task", "model", "method"])[METRICS].mean().reset_index()
    _, seed_groups = aggregate(by_seed)
    for name, frame in [
        ("ensemble_predictions", pd.concat(ensembles, ignore_index=True)),
        ("seed_metrics", runs),
        ("benchmark", details),
        ("by_study", study),
        ("group_metrics", groups),
        ("single_run_means", seed_groups),
        ("loo", pd.DataFrame(loo)),
        ("widths", pd.DataFrame(counts)),
    ]:
        frame.to_csv(OUT / (name + ".csv"), index=False)
    print(groups.pivot(index="method", columns="group", values="AUROC").round(4))


def sensitivity():
    previous = cfg.PROJECT / "reference" / "benchmark" / "task_metrics.csv"
    if not previous.exists():
        previous = cfg.OUT / "benchmark" / "task_metrics.csv"
    ref = pd.read_csv(previous).set_index(["task", "method"], verify_integrity=True)
    rows = []
    for task in TASKS:
        row = dict(task=task, model=NAMES[task])
        for method in ["scDEAL", "SCAD", "SpaRx"]:
            row[method] = ref.at[(task, method), "AUROC"]
        rows.append(row)
    pd.DataFrame(rows).to_csv(OUT / "alternative_settings.csv", index=False)


def spatial():
    spots = pd.read_csv(cfg.SPATIAL / "spot_scores.csv.gz")
    rows = []
    for (ds, sec), part in spots.groupby(["dataset", "section"]):
        test = part[part.eligible]
        scores = []
        for seed in cfg.SEEDS:
            with np.load(scorepath(sec, "SpaRxSpatial", seed)) as a:
                z = pd.Series(a["zscore"], index=a["ids"])
                assert z.index.is_unique and len(z) == len(part)
                scores.append(z.loc[test.barcode].values)
        rows.append(
            dict(
                dataset=ds,
                section=sec,
                subject=test.patient.fillna(sec).iat[0],
                SpaRx=roc_auc_score(test.truth, np.mean(scores, axis=0)),
                DRAL=roc_auc_score(test.truth, test.Palbociclib),
            )
        )
    section = pd.DataFrame(rows)
    subject = section.groupby(["dataset", "subject"], as_index=False).mean(numeric_only=True)
    section.to_csv(OUT / "sparx_sections.csv", index=False)
    subject.to_csv(OUT / "sparx_subjects.csv", index=False)
    print(subject.groupby("dataset")[["SpaRx", "DRAL"]].mean())


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    with threadpool_limits(limits=2):
        single()
        spatial()
        sensitivity()
