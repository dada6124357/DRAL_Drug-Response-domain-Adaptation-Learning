"""Expression-neighborhood consensus applied only to model predictions."""
from __future__ import annotations

import numpy as np
from scipy import sparse
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors


class NeighborhoodConsensus:
    def __init__(self, neighbors: int = 30, components: int = 10,
                 neighbor_weight: float = 0.9, restart_iterations: int = 10):
        self.neighbors = neighbors
        self.components = components
        self.neighbor_weight = neighbor_weight
        self.restart_iterations = restart_iterations

    def fit(self, expression: np.ndarray):
        if len(expression) < 2:
            raise ValueError("Neighborhood consensus needs at least two spots.")
        components = min(self.components, len(expression) - 1, expression.shape[1])
        self.pca = PCA(n_components=components, svd_solver="randomized", random_state=42)
        coordinates = self.pca.fit_transform(expression)
        n_neighbors = min(self.neighbors + 1, len(expression))
        distances, indices = NearestNeighbors(n_neighbors=n_neighbors, n_jobs=1).fit(coordinates).kneighbors(coordinates)
        selected_indices, selected_distances = [], []
        for row, (row_indices, row_distances) in enumerate(zip(indices, distances)):
            keep = np.flatnonzero(row_indices != row)[:self.neighbors]
            selected_indices.append(row_indices[keep])
            selected_distances.append(row_distances[keep])
        indices = np.stack(selected_indices)
        distances = np.stack(selected_distances)
        weights = self._weights(distances)
        self.transition = sparse.csr_matrix(
            (weights.ravel(), (np.repeat(np.arange(len(expression)), indices.shape[1]), indices.ravel())),
            shape=(len(expression), len(expression)),
        )
        self.search = NearestNeighbors(n_neighbors=min(self.neighbors, len(expression)), n_jobs=1).fit(coordinates)
        self.coordinates = coordinates
        return self

    @staticmethod
    def _weights(distances: np.ndarray) -> np.ndarray:
        scale = np.maximum(np.median(distances, axis=1, keepdims=True), 1e-6)
        weights = np.exp(-0.5 * (distances / scale) ** 2)
        return weights / np.maximum(weights.sum(axis=1, keepdims=True), 1e-12)

    def smooth_scores(self, expression: np.ndarray, raw_scores: np.ndarray) -> np.ndarray:
        raw_scores = np.asarray(raw_scores, dtype=np.float64)
        if len(expression) != len(raw_scores) or len(raw_scores) != self.transition.shape[0]:
            raise ValueError("Expression rows and score rows do not match.")
        smoothed = self.smooth_reference(raw_scores)
        distances, indices = self.search.kneighbors(self.coordinates)
        neighborhood = (self._weights(distances) * smoothed[indices]).sum(axis=1)
        return np.clip((1.0 - self.neighbor_weight) * raw_scores + self.neighbor_weight * neighborhood, 0.0, 1.0)

    def smooth_reference(self, raw_scores: np.ndarray) -> np.ndarray:
        raw_scores = np.asarray(raw_scores, dtype=np.float64)
        if raw_scores.shape != (self.transition.shape[0],):
            raise ValueError("Expected one score for every adaptation sample.")
        smoothed = raw_scores.copy()
        for _ in range(self.restart_iterations):
            smoothed = ((1.0 - self.neighbor_weight) * raw_scores
                        + self.neighbor_weight * (self.transition @ smoothed))
        return smoothed

    def query(self, expression: np.ndarray, raw_scores: np.ndarray,
              smoothed_reference: np.ndarray) -> np.ndarray:
        raw_scores = np.asarray(raw_scores, dtype=np.float64)
        if len(expression) != len(raw_scores):
            raise ValueError("Expected one raw score for every query.")
        distances, indices = self.search.kneighbors(self.pca.transform(expression))
        neighborhood = (self._weights(distances) * smoothed_reference[indices]).sum(axis=1)
        return np.clip((1.0 - self.neighbor_weight) * raw_scores + self.neighbor_weight * neighborhood, 0.0, 1.0)
