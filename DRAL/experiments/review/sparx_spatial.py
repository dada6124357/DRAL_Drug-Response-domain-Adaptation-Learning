"""Secondary, within-section transductive SpaRx analysis for palbociclib."""

import io
import h5py
from scipy.spatial import cKDTree
from common import cfg, np, pd, CACHE
from step05_sparx_graphs import mnn
from step14_prepare_spatial_sections import matrices, panel_from_h5

FOLDER = CACHE / "spatial_sparx"


def normalized(x):
    return np.log1p(1e4 * x / np.maximum(x.sum(1, keepdims=True), 1e-8)).astype("float32")


def main():
    FOLDER.mkdir(exist_ok=True)
    data = np.load(CACHE / "GSE131984_source.npz")
    tr = data["tr"]
    x = data["x"][tr]
    shared = set(data["genes"])
    for ds, sec, raw in matrices():
        with h5py.File(io.BytesIO(raw)) as h:
            feat = h["matrix/features"]
            names = feat["name"][:].astype(str)
            if ds == "E-MTAB-11720":
                names = np.char.replace(
                    names[feat["genome"][:].astype(str) == "hg38"], "hg38_", "", count=1
                )
            shared.intersection_update(names)
    ix = np.flatnonzero(np.isin(data["genes"], list(shared)))
    idx = ix[np.argsort(-x[:, ix].var(0), kind="stable")[:2000]]
    genes = data["genes"][idx]
    counts = np.exp2(x[:, idx]) - 1
    edges = mnn(counts, FOLDER)
    np.savez(
        FOLDER / "source.npz", src=normalized(counts), src_edges=edges, genes=genes, y=data["y"][tr]
    )
    for ds, sec, raw in matrices():
        table = pd.read_csv(cfg.SPATIAL / "inputs" / ds / sec / "spots.csv").set_index(
            "barcode", verify_integrity=True
        )
        with h5py.File(io.BytesIO(raw)) as h:
            m, _, measured = panel_from_h5(h, table.index, genes, ds == "E-MTAB-11720")
        assert len(measured) == len(genes)
        xy = table[["pixel_x", "pixel_y"]].values
        dest = cKDTree(xy).query(xy, k=5)[1]
        idx = np.vstack([np.repeat(dest[:, 0], 5), dest.ravel()])
        np.savez(
            FOLDER / (sec + ".npz"),
            ad=normalized(m.toarray()),
            ad_edges=idx,
            ids=table.index.to_numpy(str),
        )
        print(ds, sec, m.shape, flush=True)


if __name__ == "__main__":
    main()
