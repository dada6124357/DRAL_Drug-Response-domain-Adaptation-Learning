import numpy as np


def normalize_panel_umi(counts: np.ndarray) -> np.ndarray:
    counts = np.asarray(counts, dtype=np.float32)
    totals = counts.sum(axis=1, keepdims=True)
    normalized = counts * (10_000.0 / np.maximum(totals, 1.0))
    return np.log1p(normalized).astype(np.float32)
