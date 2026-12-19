"""Train SpaRx on expression graphs and evaluate on separate cell graphs."""
import copy
import sys

from benchmark import PROTOS, SCORES, inputs, save_scores, tasks
from config import SEEDS, require
import numpy as np
import torch
from torch_geometric.data import Data
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors

sys.path.insert(0, str(PROTOS / "SpaRx"))
from SpaRx.model import TLModel
from SpaRx.utils.helper import seed_everything


def graph(mat, labels=None, k=5):
    """Build mutual-neighbor edges and self-loops in row order. Target labels are placeholders."""
    n = mat.shape[0]
    scaled = StandardScaler().fit_transform(mat)
    n_pcs = min(30, n - 1, mat.shape[1])
    pcs = PCA(n_components=n_pcs, random_state=42).fit_transform(scaled)
    norms = np.linalg.norm(pcs, axis=1, keepdims=True)
    pcs = pcs / np.maximum(norms, 1e-8)
    nn_k = min(k + 1, n)
    nbrs = NearestNeighbors(n_neighbors=nn_k, metric="euclidean").fit(pcs)
    indices = nbrs.kneighbors(pcs, return_distance=False)
    nbr_sets = [set(row.tolist()) for row in indices]
    edges_i, edges_j = [], []
    for i in range(n):
        edges_i.append(i)
        edges_j.append(i)
        for j in indices[i]:
            if j != i and i in nbr_sets[j]:
                edges_i.append(i)
                edges_j.append(int(j))
    if labels is None:
        labels = np.zeros(n, dtype=np.int64)
    return Data(x=torch.as_tensor(mat, dtype=torch.float32),
                edge_index=torch.tensor([edges_i, edges_j], dtype=torch.long),
                y=torch.as_tensor(labels, dtype=torch.long))


def fit_predict(task, source, adapt, evaluation, seed):
    # Follow the upstream TLModel and main_func.train loss criterion, keeping weights in memory.
    cfg = {
        "Name": f"SpaRx_{task}_{seed}",
        "MODEL": {"INPUT_DIM": source.x.shape[1], "Conv": "TransformerConv",
                  "NUM_HIDDENS": [512, 64], "num_classes": 2},
        "TRAIN": {"lr": 0.001, "Epochs": 200, "Save_path": str(SCORES / "SpaRx" / task),
                  "Momentum": 0.9, "Weight_decay": 5e-5, "grad_clip": 5},
        "Use_CUDA": torch.cuda.is_available(),
    }
    seed_everything(seed)
    trainer = TLModel(cfg)
    best_loss = np.inf
    best_state = None
    for epoch in range(cfg["TRAIN"]["Epochs"]):
        trainer.set_input(source, adapt)
        trainer.update_parameters()
        loss = trainer.get_current_loss()["overall_loss"].item()
        require(np.isfinite(loss), f"{task} SpaRx {seed} epoch {epoch}")
        if loss < best_loss:
            best_loss = loss
            best_state = copy.deepcopy(trainer.model.state_dict())

    trainer.model.load_state_dict(best_state)
    trainer.model.eval()

    @torch.inference_mode()
    def predict(g):
        g = g.to(trainer.device)
        logits = trainer.model(g.x, g.edge_index, g.x, g.edge_index)[0]
        return logits.softmax(1)[:, 1].cpu().numpy().astype(np.float64)

    return predict(evaluation), predict(adapt)


def run(task):
    data = inputs(task)
    train = data["tr"]
    raw = data["sx"][train]
    normalized = np.log1p(1e4 * raw / np.maximum(raw.sum(1, keepdims=True), 1e-8))
    source = graph(normalized.astype(np.float32), data["sy"][train])
    source.train_mask = list(range(len(train)))
    adapt = graph(data["x"][data["ad"]])
    evaluation = graph(data["x"][data["ev"]])
    for seed in SEEDS:
        eval_scores, adapt_scores = fit_predict(task, source, adapt, evaluation, seed)
        save_scores(task, "SpaRx", seed, data["ids"][data["ev"]], eval_scores, adapt_scores)
        print(task, "SpaRx", seed, flush=True)


if __name__ == "__main__":
    torch.set_num_threads(2)
    for task in tasks():
        run(task)
