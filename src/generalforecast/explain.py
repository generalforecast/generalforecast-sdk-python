"""Client-side General Forecast Explain helpers (ECOA / NAIC cohort disparity attribution)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class CohortDisparity:
    """Fair-lending / NAIC disparate-impact & proxy-feature attribution summary."""

    protected_count: int
    reference_count: int
    protected_favorable_rate: float
    reference_favorable_rate: float
    adverse_impact_ratio: float
    standardized_mean_difference: float
    mean_score_gap: float
    feature_disparity: dict[str, float]


def cohort_disparity(
    predictions: Sequence[float] | np.ndarray,
    attributions: Sequence[Mapping[str, float]],
    protected_mask: Sequence[bool] | np.ndarray,
    *,
    threshold: float = 0.5,
    favorable: str = "above",
) -> CohortDisparity:
    """Computes AIR, SMD, and per-feature mean attribution disparity (Delta phi_j).

    Protected attributes are evaluated strictly client-side and never sent to the model.
    """
    preds = np.asarray(predictions, dtype=np.float64)
    mask = np.asarray(protected_mask, dtype=bool)
    if preds.ndim != 1 or mask.shape != preds.shape or len(attributions) != len(preds):
        raise ValueError("predictions, attributions, and protected_mask must have the same length")
    n_prot = int(mask.sum())
    n_ref = int((~mask).sum())
    if n_prot == 0 or n_ref == 0:
        raise ValueError("both protected and reference cohorts must be non-empty")
    if favorable == "above":
        fav = preds >= threshold
    elif favorable == "below":
        fav = preds <= threshold
    else:
        raise ValueError("favorable must be 'above' or 'below'")
    prot_rate = float(fav[mask].mean())
    ref_rate = float(fav[~mask].mean())
    air = prot_rate / ref_rate if ref_rate > 0 else float("inf")
    prot_scores, ref_scores = preds[mask], preds[~mask]
    mean_gap = float(prot_scores.mean() - ref_scores.mean())
    pooled_std = float(np.sqrt(0.5 * (prot_scores.var() + ref_scores.var())))
    smd = mean_gap / pooled_std if pooled_std > 1e-12 else 0.0
    names = list(attributions[0].keys())
    feat_disp: dict[str, float] = {}
    for name in names:
        vals = np.array([float(row.get(name, 0.0)) for row in attributions], dtype=np.float64)
        feat_disp[name] = float(vals[mask].mean() - vals[~mask].mean())
    feat_disp = dict(sorted(feat_disp.items(), key=lambda kv: abs(kv[1]), reverse=True))
    return CohortDisparity(
        protected_count=n_prot,
        reference_count=n_ref,
        protected_favorable_rate=prot_rate,
        reference_favorable_rate=ref_rate,
        adverse_impact_ratio=air,
        standardized_mean_difference=smd,
        mean_score_gap=mean_gap,
        feature_disparity=feat_disp,
    )
