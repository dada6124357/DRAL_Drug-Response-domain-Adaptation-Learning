"""Shared settings for source, single-cell and spatial experiments."""
import json
import os
from pathlib import Path

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "2"

PROJECT = Path(__file__).resolve().parents[1]
RAW = PROJECT / "data/single_cell"
RESOURCES = PROJECT / "resources"
ANNOTATIONS = RESOURCES / "annotations"
GDSC = PROJECT / "src/GDSC"
CCLE = PROJECT / "src/CCLE"
OUT = PROJECT / "results"
ASSAYS = OUT / "assays"
BULK = OUT / "bulk"
INPUTS = OUT / "inputs"
PREDICTIONS = OUT / "predictions"

N_GENES = 3000
SPLIT_SEED = 42
CELL_SEED = 20261208
SEEDS = [11, 22, 33, 44, 55]
DRUGS = {"GSE131984": "palbociclib", "GSE163836": "paclitaxel",
         "GSE298567": "palbociclib", "GSE140440": "docetaxel"}
LINES = ("BT474", "EDR", "MCF7", "MDAMB361", "T47D", "TamR", "ZR751")
TASKS = ["GSE131984", "GSE163836"] + ["GSE298567_" + line for line in LINES]
TASKS += ["GSE140440_DU145", "GSE140440_PC3"]
# Exclude the target cell lines separately for each cohort.
EXCLUDE = {"GSE131984": {"SUM159", "SUM159PT"}, "GSE163836": {"FCIBC02", "FCIBC02PR"},
           "GSE298567": {line.upper() for line in LINES}, "GSE140440": {"DU145", "PC3"},
           "Cisplatin": set(), "PLX4720": set()}

SPATIAL_RAW = PROJECT / "data/spatial"
SPATIAL_INFO = RESOURCES / "spatial"
PATIENT_MAP = SPATIAL_INFO / "GSE208253_patients.csv"
SPATIAL = OUT / "spatial"
SECTIONS = {"E-MTAB-11720": ("A1", "B1", "C1", "D1"),
            "GSE208253": tuple(f"sample_{i}" for i in range(1, 13))}
SPATIAL_SOURCES = {"Palbociclib": "GSE131984", "Cisplatin": "Cisplatin", "PLX4720": "PLX4720"}


TRAINING = {
    "vae_steps": 100,
    "source_steps": 200,
    "transfer_steps": 200,
    "batch_size": 128,
    "learning_rate": 0.001,
    "ranking_weight": 0.25,
    "reconstruction_weight": 0.1,
    "consistency_weight": 1,
    "source_corruption_weight": 0.5,
    "mask_probability": 0.1,
    "gaussian_sd": 0.025,
    "vae_kl_weight": 0.01,
    "coral_weight": 2,
    "validate_every": 10
}
CONSENSUS = {
    "neighbors": 30,
    "components": 10,
    "neighbor_weight": 0.9,
    "restart_iterations": 10
}


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load_patients():
    """Read the section assignments from Arora et al., Supplementary Table 1."""
    import pandas as pd

    patients = pd.read_csv(PATIENT_MAP).set_index("section", verify_integrity=True).patient
    require(set(patients.index) == set(SECTIONS["GSE208253"]) and patients.notna().all()
            and patients.nunique() == 10, "GSE208253 patient map")
    return patients


def bulk_path(acc):
    return BULK / acc / "source.npz"


def spatial_bulk_path(drug):
    return SPATIAL / "bulk" / drug / "source.npz"
