"""Client-side General Forecast Explain helpers (ECOA / NAIC cohort disparity attribution)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class CohortDisparity:
    """Fair-lending / NAIC disparate-impact & proxy-feature attribution summary."""

    protected_count: int
    reference_count: int
    protected_favorable_rate: float
    reference_favorable_rate: float
    adverse_impact_ratio: float | None
    standardized_mean_difference: float
    mean_score_gap: float
    feature_disparities: list[dict[str, float | str]]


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
    Uses the exact same formula as `gf_engine.explain.fairness.cohort_disparity`.
    """
    preds = np.asarray(predictions, dtype=np.float64)
    mask = np.asarray(protected_mask, dtype=bool)
    if preds.ndim != 1 or mask.shape != preds.shape or len(attributions) != len(preds):
        raise ValueError("predictions, attributions, and protected_mask must have the same length")
    if not np.all(np.isfinite(preds)):
        raise ValueError("predictions must be finite numbers")
    n_prot = int(mask.sum())
    n_ref = int((~mask).sum())
    if n_prot == 0 or n_ref == 0:
        raise ValueError("both protected and reference cohorts must contain at least one row")
    if favorable == "above":
        fav = preds >= threshold
    elif favorable == "below":
        fav = preds <= threshold
    else:
        raise ValueError("favorable must be 'above' or 'below'")
    prot_rate = float(fav[mask].mean())
    ref_rate = float(fav[~mask].mean())
    air = prot_rate / ref_rate if ref_rate > 1e-12 else None
    prot_scores, ref_scores = preds[mask], preds[~mask]
    mean_gap = float(prot_scores.mean() - ref_scores.mean())
    var_prot = float(np.var(prot_scores, ddof=1)) if n_prot > 1 else 0.0
    var_ref = float(np.var(ref_scores, ddof=1)) if n_ref > 1 else 0.0
    pooled_std = float(np.sqrt(0.5 * (var_prot + var_ref)))
    smd = mean_gap / pooled_std if pooled_std > 1e-12 else 0.0
    names = list(dict.fromkeys(k for row in attributions for k in row))
    disparities: list[dict[str, float | str]] = []
    for name in names:
        vals = np.array([float(row.get(name, 0.0)) for row in attributions], dtype=np.float64)
        p_m = float(vals[mask].mean())
        r_m = float(vals[~mask].mean())
        disparities.append(
            {
                "feature": name,
                "disparity_contribution": p_m - r_m,
                "protected_mean_attribution": p_m,
                "reference_mean_attribution": r_m,
            }
        )
    disparities.sort(key=lambda r: -abs(float(r["disparity_contribution"])))
    return CohortDisparity(
        protected_count=n_prot,
        reference_count=n_ref,
        protected_favorable_rate=prot_rate,
        reference_favorable_rate=ref_rate,
        adverse_impact_ratio=air,
        standardized_mean_difference=smd,
        mean_score_gap=mean_gap,
        feature_disparities=disparities,
    )
