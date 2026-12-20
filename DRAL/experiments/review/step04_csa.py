"""Step 04. Learn weighted graphs from eight CancerSEA scores (Yan et al., Appendix G.1)."""

import argparse
import hashlib
import json
import time
import zipfile
from pathlib import Path

from scipy import sparse
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from torch import nn
from torch.nn import functional as F

from common import ROOT, CACHE, DEVICE, arrays, cfg, np, pd, torch

GRAPH = CACHE / "csgda"
SPLITS = ["source", "adapt", "test", "val"]


class GraphLayer(nn.Module):
    """Dense input equivalent of DeepRobust 0.2.11 GraphConvolution."""

    def __init__(self, inputs, outputs):
        super().__init__()
        bound = outputs ** -0.5
        self.weight = nn.Parameter(torch.empty(inputs, outputs).uniform_(-bound, bound))
        self.bias = nn.Parameter(torch.empty(outputs).uniform_(-bound, bound))

    def forward(self, x, adj):
        return torch.spmm(adj, torch.mm(x, self.weight)) + self.bias


class StateGCN(nn.Module):
    def __init__(self):
        super().__init__()
        self.first = GraphLayer(8, 16)
        self.second = GraphLayer(16, 8)

    def forward(self, x, adj):
        hidden = F.relu(self.first(x, adj))
        hidden = F.dropout(hidden, 0.6, training=self.training)
        return F.log_softmax(self.second(hidden, adj), dim=1)


def nonself(adj):
    return int(torch.count_nonzero(adj).item() - torch.count_nonzero(adj.diagonal()).item())


def markers_for(genes):
    symbols = pd.Index(genes).str.upper()
    programs = {}
    with zipfile.ZipFile(ROOT / "CSGDA-code" / "cellStatusCancerSEA.zip") as archive:
        for item in sorted(archive.namelist()):
            if item.endswith(".txt"):
                with archive.open(item) as stream:
                    frame = pd.read_csv(stream, sep=r"\s+")
                symbol = frame.GeneName if "GeneName" in frame else frame.iloc[:, -1]
                programs[Path(item).stem] = symbols.isin(symbol.str.strip().str.upper())
    if len(programs) != 8 or not all(mask.any() for mask in programs.values()):
        raise ValueError("Expected eight CancerSEA programs with overlapping genes")
    names = sorted(programs)
    return np.array(names), [programs[name] for name in names]


def inputs(task):
    d = arrays(task)
    tr, ad = d["tr"], d["ad"]
    sx = d["sx"]
    # Step 03 used log1p(1e4 * counts / library); convert to Appendix B's 1e5.
    tx = np.log1p(10 * np.expm1(d["x"]))
    keep = (sx[tr].std(0) > 0) & (tx[ad].std(0) > 0)
    genes = d["genes"][keep]
    states, markers = markers_for(genes)
    sx, tx = sx[:, keep], tx[:, keep]
    bulk = StandardScaler().fit(sx[tr])
    target = StandardScaler().fit(tx[ad])
    features = dict(source=bulk.transform(sx[tr]), adapt=target.transform(tx[ad]),
                    test=target.transform(tx[d["ev"]]), val=bulk.transform(sx[d["va"]]))
    scores = {key: np.column_stack([x[:, mask].mean(1) for mask in markers])
              for key, x in features.items()}
    info = dict(ids=d["ids"][d["ev"]], genes=genes, y=d["sy"][tr],
                val_y=d["sy"][d["va"]], states=states, markers=[int(m.sum()) for m in markers])
    return features, scores, info


def normalized(a, eye):
    b = a + eye
    inv = b.sum(1).rsqrt()
    return b * inv[:, None] * inv[None, :]


def initialize(x, k=15):
    z = F.normalize(x, dim=1)
    sim = z @ z.T
    sim.fill_diagonal_(-torch.inf)
    index = sim.topk(min(k, len(x) - 1), dim=1).indices
    a = torch.zeros_like(sim).scatter_(1, index, 1.)
    return torch.maximum(a, a.T)


def proximal(b, lr, beta):
    # Symmetric input: singular values are the absolute eigenvalues.
    w, v = torch.linalg.eigh(b)
    shrunk = w.sign() * (w.abs() - lr * beta).relu()
    low = (v * shrunk) @ v.T
    sparse_g = low.sign() * (low.abs() - lr * 5e-4).relu()
    return ((sparse_g + sparse_g.T) / 2).clamp_(0, 1)


def refine(values, epochs=300, phi=1.0, beta=1.5):
    """Two graph updates per GCN update. We assume unit weight for squared fidelity."""
    torch.manual_seed(42)
    x = torch.as_tensor(values, device=DEVICE)
    y = x.argmax(1)
    # As in the authors' split routine, singleton states require an unstratified split.
    index = np.arange(len(x))
    try:
        tr, va = train_test_split(index, test_size=0.2, stratify=y.cpu().numpy(), random_state=42)
    except ValueError:
        tr, va = train_test_split(index, test_size=0.2, random_state=42)
    tr, va = torch.as_tensor(tr, device=DEVICE), torch.as_tensor(va, device=DEVICE)
    gcn = StateGCN().to(DEVICE)
    opt = torch.optim.Adam(gcn.parameters(), lr=0.01, weight_decay=0.005)
    a = initialize(x)
    g = a.clone()
    eye = torch.eye(len(x), device=DEVICE)
    best, best_graph, checkpoint = -1, None, -1
    trace = {0: nonself(a)}
    for epoch in range(1, epochs + 1):
        gcn.eval()
        for _ in range(2):
            g.requires_grad_()
            h = (g + g.T) / 2
            deg = h.sum(1).clamp_min(1e-10)
            z = x * deg.rsqrt()[:, None]
            smooth = (z * (deg[:, None] * z - h @ z)).sum()
            loss_gcn = F.nll_loss(gcn(x, normalized(h, eye))[tr], y[tr])
            objective = phi * (h - a).square().sum() + 0.1 * smooth + loss_gcn
            grad, = torch.autograd.grad(objective, g)
            with torch.no_grad():
                g = proximal(g - 0.01 * grad, 0.01, beta)
        output_adj = normalized(g, eye)
        opt.zero_grad(set_to_none=True)
        gcn.train()
        F.nll_loss(gcn(x, output_adj)[tr], y[tr]).backward()
        opt.step()
        with torch.no_grad():
            gcn.eval()
            correct = int((gcn(x, output_adj)[va].argmax(1) == y[va]).sum())
            if correct > best:
                checkpoint, best, best_graph = epoch, correct, g.clone()
            if epoch in [1, 2, 5, 10, 25, 50, 100, 150, 200, 250, 300]:
                trace[epoch] = nonself(g)
    assert best_graph.isfinite().all() and g.isfinite().all()
    mat = best_graph.cpu().numpy()
    degree = np.count_nonzero(mat, axis=1) - (mat.diagonal() != 0)
    valid = dict(n=len(x), edges=nonself(best_graph), isolated=int((degree == 0).sum()),
                 above_1e4=int((np.triu(mat, 1) > 1e-4).sum()) * 2,
                 median=float(np.median(degree)), checkpoint=checkpoint,
                 validation_accuracy=best / len(va), trace=trace, beta=beta, phi=phi,
                 epochs=epochs, classes=len(y.unique()))
    return mat, valid


def build(task):
    folder = GRAPH / task
    folder.mkdir(exist_ok=True, parents=True)
    complete = folder / "complete.json"
    if complete.exists():
        return
    features, scores, info = inputs(task)
    np.savez(folder / "features.npz", **features, **info)
    np.savez(folder / "states.npz", **scores)
    del features
    result = {}
    for split in SPLITS:
        meta = folder / (split + ".json")
        target = folder / (split + ".npz")
        x = scores[split]
        sig = hashlib.sha256(x.tobytes()).hexdigest()
        if meta.exists() and target.exists():
            result[split] = json.loads(meta.read_text())
            if result[split]["input"] != sig:
                raise ValueError(f"Inputs changed for {task}/{split}. Use a fresh output directory.")
            continue
        started = time.perf_counter()
        matrix, details = refine(x)
        sparse.save_npz(target, sparse.csr_matrix(matrix))
        result[split] = dict(task=task, split=split, input=sig, **details,
                             seconds=round(time.perf_counter() - started, 2))
        temp = meta.with_suffix(".tmp")
        temp.write_text(json.dumps(result[split], indent=2))
        temp.replace(meta)
        print(task, split, "edges", details["edges"], "isolated", details["isolated"],
              "epoch", details["checkpoint"], flush=True)
    temp = complete.with_suffix(".tmp")
    temp.write_text(json.dumps(result, indent=2))
    temp.replace(complete)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("tasks", nargs="*")
    args = parser.parse_args()
    if not set(args.tasks).issubset(cfg.TASKS):
        parser.error("Unrecognized task")
    with threadpool_limits(limits=3):
        for task in args.tasks or cfg.TASKS:
            build(task)
