"""Response-score-guided expression profiles for the spatial branch of DRAL."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.special import ndtr


def panel_fractions(log_panel_rates):
    """Convert pooled log1p counts per 10,000 to within-panel relative abundances."""
    rates = np.expm1(log_panel_rates)
    rates += 0.1
    return rates / rates.sum(axis=1, keepdims=True)


def reference_tails(fractions, local_scores):
    """One unlabeled reference section contributes a high and a low mean profile."""
    low_cut, high_cut = np.quantile(local_scores, [0.2, 0.8])
    if low_cut >= high_cut:
        raise ValueError("The reference scores must distinguish the upper and lower quintiles.")
    return fractions[local_scores >= high_cut].mean(axis=0), fractions[local_scores <= low_cut].mean(axis=0)


@dataclass
class ResponseContext:
    background: np.ndarray
    gene_weights: np.ndarray
    reference_midpoint: float

    @classmethod
    def fit(cls, reference_profiles):
        """Fit to pairs of high and low expression profiles from other sections."""
        high, low = (np.stack(group) for group in zip(*reference_profiles, strict=True))
        effects = np.log(high) - np.log(low)
        agreement = np.abs(np.sign(effects).mean(axis=0))
        weights = np.median(effects, axis=0) * agreement
        background = ((high + low) / 2).mean(axis=0)
        midpoints = (np.log1p(high / background) + np.log1p(low / background)) @ weights / 2
        return cls(background, weights, float(np.median(midpoints)))

    def predict(self, fractions, local_scores):
        """Average expression evidence and the local DRAL score, with equal weight."""
        axis = np.log1p(fractions / self.background) @ self.gene_weights
        scale = max(float(axis.std()), 1e-6)
        local_centered = (axis - np.median(axis)) / scale
        reference_centered = (axis - self.reference_midpoint) / scale
        expression_score = ndtr((local_centered + reference_centered) / 2)
        return (local_scores + expression_score) / 2
