"""SpaRx training on native anchor graphs and within-section coordinate graphs."""

import copy
import time
from common import ROOT, CACHE, cfg, np, torch, save, scorepath
from step08_train_sparx import TLModel, seed_everything, Data, require


def as_graph(data, key):
    x = torch.tensor(data[key], dtype=torch.float32)
    labels = data["y"] if key == "src" else np.zeros(len(x))
    g = Data(
        x=x,
        y=torch.tensor(labels, dtype=torch.long),
        edge_index=torch.tensor(data[key + "_edges"], dtype=torch.long),
    )
    if key == "src":
        g.train_mask = list(range(len(x)))
    return g


def fit_predict(task, source, adapt, evaluation, seed):
    cfg = {
        "Name": f"SpaRx_{task}_{seed}",
        "MODEL": {
            "INPUT_DIM": source.x.shape[1],
            "Conv": "TransformerConv",
            "NUM_HIDDENS": [512, 64],
            "num_classes": 2,
        },
        "TRAIN": {
            "lr": 0.001,
            "Epochs": 100,
            "Save_path": str(ROOT / "scores" / "SpaRx" / task),
            "Momentum": 0.9,
            "Weight_decay": 5e-5,
            "grad_clip": 5,
        },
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


def run(task, source, target, spatial=False):
    method = "SpaRxSpatial" if spatial else "SpaRx"
    src = as_graph(source, "src")
    ad = as_graph(target, "ad")
    ev = ad if spatial else as_graph(target, "ev")
    for seed in cfg.SEEDS:
        if scorepath(task, method, seed).exists():
            continue
        start = time.time()
        scores, ref = fit_predict(task, src, ad, ev, seed)
        save(task, method, seed, target["ids"], scores, ref, genes=source["genes"])
        print(task, seed, round(time.time() - start, 1), flush=True)


if __name__ == "__main__":
    for task in cfg.TASKS:
        with np.load(CACHE / "sparx" / (task + ".npz")) as data:
            run(task, data, data)
    spatial = CACHE / "spatial_sparx"
    with np.load(spatial / "source.npz") as bulk:
        for ds, sections in cfg.SECTIONS.items():
            for sec in sections:
                with np.load(spatial / (sec + ".npz")) as spots:
                    run(sec, bulk, spots, spatial=True)
