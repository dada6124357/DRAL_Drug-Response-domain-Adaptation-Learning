"""Random input scores passed through the PLX4720 spatial postprocessing pipeline."""

from common import cfg, np, pd, ROOT
from step15_train_spatial_dral import (
    adaptation_sections,
    panel_fractions,
    ResponseContext,
    reference_tails,
    local_data,
)
from spatial_graph_refinement import build_spatial_transition
from scipy import sparse
from scipy.stats import rankdata
from threadpoolctl import threadpool_limits

OUT = ROOT / "tables"
N = 200


def auc(y, mat):
    n = y.sum()
    ranks = rankdata(mat, axis=0)
    return (ranks[y].sum(axis=0) - n * (n + 1) / 2) / (n * (len(y) - n))


def analyze(ds, sections, spots, rng):
    all_profiles = {}
    fractions = {}
    local = {}
    rows = []
    for sec in sections:
        part = spots.loc[(spots.dataset == ds) & (spots.section == sec)].set_index(
            "barcode", verify_integrity=True
        )
        folder = cfg.SPATIAL / "inputs" / ds / sec
        coord = pd.read_csv(folder / "spots.csv").set_index("barcode")
        assert part.index.equals(coord.index)
        xy = coord[["pixel_y", "pixel_x"]].values
        counts = sparse.load_npz(folder / "PLX4720.npz")
        # Reconstruct the true local score as an alignment test.
        pooled, check = local_data(counts.toarray(), xy, part.PLX4720_raw_ensemble.to_numpy())
        np.testing.assert_allclose(check, part.PLX4720_local_score, atol=1e-6)
        fractions[sec] = panel_fractions(pooled)
        walk = (
            sparse.eye(len(xy), format="csr") + build_spatial_transition(xy).astype("float32")
        ) * 0.5
        z = rng.random((len(xy), N))
        for _ in range(4):
            z = walk @ z
        local[sec] = z
        # Reuse the same synthetic input for this section in every fold.
        all_profiles[sec] = [reference_tails(fractions[sec], v) for v in z.T]
    for sec in sections:
        part = spots.loc[(spots.dataset == ds) & (spots.section == sec)]
        peers = adaptation_sections(ds, sec)
        subject = part.patient.fillna(sec).iat[0]
        eligible = part.eligible.values
        y = part.truth.values[eligible].astype(bool)
        final = np.empty_like(local[sec])
        for i in range(N):
            context = ResponseContext.fit([all_profiles[p][i] for p in peers])
            final[:, i] = context.predict(fractions[sec], local[sec][:, i])
        rows.append(
            pd.DataFrame(
                dict(
                    dataset=ds,
                    section=sec,
                    subject=subject,
                    replicate=np.arange(N),
                    local=auc(y, local[sec][eligible]),
                    final=auc(y, final[eligible]),
                )
            )
        )
        print(ds, sec, round(rows[-1].final.mean(), 3), flush=True)
    return pd.concat(rows)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    rng = np.random.default_rng(42)
    spots = pd.read_csv(cfg.SPATIAL / "spot_scores.csv.gz")
    with threadpool_limits(limits=2):
        detail = pd.concat([analyze(d, s, spots, rng) for d, s in cfg.SECTIONS.items()])
    detail.to_csv(OUT / "random_spatial_sections.csv", index=False)
    units = detail.groupby(["dataset", "subject", "replicate"])[["local", "final"]].mean()
    means = units.groupby(["dataset", "replicate"]).mean()
    means.to_csv(OUT / "random_spatial_means.csv")
    print(means.groupby(level=0).agg(["mean", "min", "max"]))
    print(means.groupby(level=0).quantile([0.025, 0.975]))
