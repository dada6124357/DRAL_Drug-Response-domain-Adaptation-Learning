"""Domain-wise low-rank hurdle rank transform for source and target expression."""
from __future__ import annotations

import numpy as np
from sklearn.decomposition import PCA


class LowRankHurdleRankTransform:
    def __init__(self, components: int = 10, shrinkage: float = 0.5):
        self.components = components
        self.shrinkage = shrinkage

    @staticmethod
    def _validate(values: np.ndarray) -> np.ndarray:
        values = np.asarray(values, dtype=np.float32)
        if values.ndim != 2 or not len(values) or not np.isfinite(values).all() or (values < 0).any():
            raise ValueError("Expression must be a nonempty finite nonnegative matrix.")
        return values

    def _low_rank_shrink(self, values: np.ndarray) -> np.ndarray:
        values = self._validate(values)
        if values.shape[1] != self.n_features:
            raise ValueError("Gene count differs from the fitted transform.")
        logged = np.log1p(values)
        low_rank = self.pca.inverse_transform(self.pca.transform(logged))
        return np.expm1(np.maximum((1.0 - self.shrinkage) * logged + self.shrinkage * low_rank, 0.0))

    def fit(self, values: np.ndarray):
        values = self._validate(values)
        if len(values) < 2:
            raise ValueError("The transform needs at least two rows.")
        self.n_features = values.shape[1]
        n_components = min(self.components, values.shape[1], len(values) - 1)
        self.pca = PCA(n_components=n_components, svd_solver="randomized", random_state=42)
        self.pca.fit(np.log1p(values))
        smoothed = self._low_rank_shrink(values)
        self.zero_fraction = (smoothed <= 0).mean(axis=0).astype(np.float32)
        self.knots = []
        for gene in range(self.n_features):
            positive = smoothed[smoothed[:, gene] > 0, gene]
            knot, counts = np.unique(positive, return_counts=True)
            if len(positive):
                cdf = (np.cumsum(counts) - counts / 2.0) / len(positive)
                cdf = self.zero_fraction[gene] + (1.0 - self.zero_fraction[gene]) * cdf
            else:
                cdf = np.empty(0, dtype=np.float32)
            self.knots.append((knot.astype(np.float32), np.asarray(cdf, dtype=np.float32)))
        return self

    def transform(self, values: np.ndarray) -> np.ndarray:
        smoothed = self._low_rank_shrink(values)
        result = np.zeros_like(smoothed, dtype=np.float32)
        for gene, (knots, cdf) in enumerate(self.knots):
            positive = smoothed[:, gene] > 0
            if len(knots) and positive.any():
                result[positive, gene] = np.interp(
                    smoothed[positive, gene], knots, cdf, left=cdf[0], right=cdf[-1],
                )
        return np.clip(result, 0.0, 1.0).astype(np.float32)
