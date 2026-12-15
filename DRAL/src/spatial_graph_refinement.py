"""Label-free graph refinement for spatial spot-level DRAL scores."""
from __future__ import annotations

import numpy as np
from scipy import sparse
from scipy.spatial import cKDTree

from panel_normalization import normalize_panel_umi


def build_spatial_transition(
    coordinates: np.ndarray,
    max_neighbors: int = 6,
    distance_tolerance: float = 1.12,
) -> sparse.csr_matrix:
    """Build the row-normalized graph of adjacent spot centers."""
    coordinates = np.asarray(coordinates, dtype=np.float64)
    if coordinates.ndim != 2 or coordinates.shape[1] != 2:
        raise ValueError("Coordinates must have shape (n_spots, 2).")
    if len(coordinates) < 2 or not np.isfinite(coordinates).all():
        raise ValueError("At least two finite spot coordinates are required.")

    k = min(max_neighbors + 1, len(coordinates))
    distances, indices = cKDTree(coordinates).query(coordinates, k=k)
    if distances.ndim == 1:
        distances = distances[:, None]
        indices = indices[:, None]
    nearest_spacing = float(np.median(distances[:, 1]))
    if nearest_spacing <= 0:
        raise ValueError("Duplicate spot coordinates prevent graph construction.")

    rows: list[int] = []
    columns: list[int] = []
    for row in range(len(coordinates)):
        for distance, column in zip(distances[row, 1:], indices[row, 1:]):
            if distance <= nearest_spacing * distance_tolerance:
                rows.append(row)
                columns.append(int(column))
    if not rows:
        raise ValueError("No physically adjacent spots were found.")

    adjacency = sparse.csr_matrix(
        (np.ones(len(rows), dtype=np.float64), (rows, columns)),
        shape=(len(coordinates), len(coordinates)),
    )
    adjacency = adjacency.maximum(adjacency.T).tocoo()

    graph = sparse.csr_matrix(
        (np.ones_like(adjacency.data), (adjacency.row, adjacency.col)),
        shape=(len(coordinates), len(coordinates)),
    )
    row_sums = np.asarray(graph.sum(axis=1)).ravel()
    isolated = np.flatnonzero(row_sums == 0)
    if len(isolated):
        graph = graph.tolil()
        graph[isolated, isolated] = 1.0
        graph = graph.tocsr()
        row_sums = np.asarray(graph.sum(axis=1)).ravel()
    return sparse.diags(1.0 / row_sums) @ graph


def local_data(counts, coordinates, raw_probability):
    counts = np.asarray(counts, dtype=np.float32)
    if counts.ndim != 2 or len(counts) != len(raw_probability) or not np.isfinite(counts).all() or (counts < 0).any():
        raise ValueError("Panel counts must be nonnegative, finite and aligned to all in-tissue predictions.")
    if len(coordinates) != len(counts):
        raise ValueError("Coordinates and expression must contain the same number of spots.")
    neighbors = build_spatial_transition(coordinates).astype(np.float32)
    walk = (sparse.eye(len(counts), dtype=np.float32, format="csr") + neighbors) * 0.5
    pooled = counts.copy()
    probability = np.asarray(raw_probability, dtype=np.float64).copy()
    for _ in range(4):
        pooled = walk @ pooled
        probability = walk @ probability
    return normalize_panel_umi(pooled), probability
