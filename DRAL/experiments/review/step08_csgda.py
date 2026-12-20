"""Step 08. Fit CSGDA using Appendix G.2–G.4 and select on bulk validation AUROC."""

import argparse
from contextlib import nullcontext
from copy import deepcopy
import math
import sys
import time
from types import SimpleNamespace
from unittest.mock import patch

from scipy import sparse
from sklearn.metrics import roc_auc_score
from torch import nn
from torch.nn import functional as F

from common import ROOT, RESULT, DEVICE, cfg, np, torch
from benchmark import standardize
from step04_csa import GRAPH

OUT = RESULT / "CSGDA"


class DenseGraph:
    """Pass the learned weights to the original GT blocks, preserving their graph interface."""

    def __init__(self, matrix):
        self.matrix = torch.as_tensor(matrix, device=DEVICE, dtype=torch.float32)

    def local_scope(self):
        return nullcontext()

    def adj(self):
        return self.matrix


sys.path.insert(0, str(ROOT / "CSGDA-code"))
# Import GT and its attention class together so the patch reaches the encoder instance.
with patch.dict(sys.modules, {"dgl": SimpleNamespace(DGLGraph=DenseGraph)}):
    from GT_drug import GT
    from GTLayer import SparseMHA
    from overlapLoss import loss_overlap


def weighted_attention(self, matrix, h):
    # Preserve the upstream tensor layout. Eq. 12 masks missing edges before softmax.
    def heads(layer):
        return layer(h).view(len(h), self.head_dim, self.num_heads).permute(2, 0, 1)

    q, k, v = heads(self.q_proj), heads(self.k_proj), heads(self.v_proj)
    logits = torch.bmm(q * self.head_dim**-0.5, k.transpose(1, 2))
    logits.mul_(matrix).masked_fill_(matrix == 0, -torch.inf)
    out = torch.bmm(logits.softmax(-1), v)
    return self.out_proj(out.permute(1, 2, 0).reshape(len(h), -1))


class Reverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad):
        return -grad


def classify(encoder, head, pair):
    return head(encoder(*pair)).softmax(1)[:, 1].cpu().numpy().astype(float)


@patch.object(SparseMHA, "forward", weighted_attention)
def fit(pairs, y, val_y, seed):
    torch.manual_seed(seed)
    encoder = GT(pairs["source"][1].shape[1], 1024, 256, 0.5).to(DEVICE)
    attention = [layer.MHA for block in (encoder.gc1, encoder.gc2, encoder.gc3)
                 for layer in block.layers]
    if not all(layer.forward.__func__ is weighted_attention for layer in attention):
        raise RuntimeError("CSGDA requires masked attention in all three GT blocks")
    head = nn.Linear(256, 2).to(DEVICE)
    domain = nn.Sequential(nn.Linear(256, 20), nn.ReLU(), nn.Dropout(0.1), nn.Linear(20, 2)).to(DEVICE)
    model = nn.ModuleList([encoder, head, domain])
    opt = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=5e-4, fused=DEVICE.type == "cuda")
    best = -1
    history = []
    for epoch in range(1, 101):
        model.train()
        progress = epoch / 100
        weight = 2 / (1 + math.exp(-10 * progress)) - 1
        opt.zero_grad(set_to_none=True)
        # Accumulate the two domain contributions before the single full-batch update.
        for i, side in enumerate(["source", "adapt"]):
            z = encoder(*pairs[side])
            pred = head(z)
            p = pred.softmax(1)
            if side == "source":
                loss = F.cross_entropy(pred, y) + loss_overlap(p[y == 0, 1], p[y == 1, 1], device=DEVICE)
            else:
                loss = -0.1 * progress * (p * (p + 1e-12).log()).sum(1).mean()
            domain_y = torch.full((len(z),), i, dtype=torch.long, device=DEVICE)
            adv = F.cross_entropy(domain(Reverse.apply(z)), domain_y)
            (loss + weight * adv).backward()
        opt.step()
        model.eval()
        with torch.no_grad():
            auc = roc_auc_score(val_y, classify(encoder, head, pairs["val"]))
            history.append(auc)
            # Retain the first maximum, including ties across epochs.
            if auc > best:
                best = auc
                checkpoint = deepcopy(model.state_dict())
    model.load_state_dict(checkpoint)
    with torch.no_grad():
        return classify(encoder, head, pairs["test"]), classify(encoder, head, pairs["adapt"]), history


def run(task, seeds):
    source = GRAPH / task
    if not (source / "complete.json").exists():
        raise FileNotFoundError(f"Run step04_csa.py for {task} first")
    target = OUT / task
    target.mkdir(parents=True, exist_ok=True)
    pending = []
    for seed in seeds:
        path = target / f"seed_{seed}.npz"
        if path.exists():
            with np.load(path) as saved:
                if "masked_attention" in saved and bool(saved["masked_attention"]):
                    continue
        pending.append(seed)
    if not pending:
        return
    pairs = {}
    with np.load(source / "features.npz") as d:
        ids, val_y, genes = d["ids"], d["val_y"], d["genes"]
        y = torch.as_tensor(d["y"], dtype=torch.long, device=DEVICE)
        for side in ["source", "val", "adapt", "test"]:
            a = sparse.load_npz(source / (side + ".npz")).toarray()
            assert np.all(a.sum(1) > 0) and np.allclose(a, a.T)
            pairs[side] = DenseGraph(a), torch.as_tensor(d[side], device=DEVICE)
    for seed in pending:
        start = time.perf_counter()
        ev, ad, hist = fit(pairs, y, val_y, seed)
        z, mean, sd = standardize(ev, ad)
        assert np.isfinite(z).all() and np.isfinite(hist).all()
        best_epoch = int(np.argmax(hist)) + 1
        tmp = target / f"seed_{seed}.tmp.npz"
        np.savez(
            tmp, ids=ids, genes=genes, score=ev, ad_score=ad, zscore=z, mean=mean, sd=sd,
            validation=hist, epoch=best_epoch, seed=seed, masked_attention=True,
        )
        tmp.replace(target / f"seed_{seed}.npz")
        print(task, seed, "best epoch", best_epoch, round(time.perf_counter() - start, 2), "s",
              flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("tasks", nargs="*")
    args = parser.parse_args()
    if not set(args.tasks).issubset(cfg.TASKS):
        parser.error("Unrecognized task")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.set_num_threads(2)
    for task in args.tasks or cfg.TASKS:
        run(task, cfg.SEEDS)
        torch.cuda.empty_cache()
