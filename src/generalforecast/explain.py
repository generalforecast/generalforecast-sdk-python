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
    adverse_impact_ratio: float | None
    standardized_mean_difference: float | None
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
    raw_mask = np.asarray(protected_mask)
    if raw_mask.dtype == np.bool_:
        mask = raw_mask
    elif np.issubdtype(raw_mask.dtype, np.number):
        if not np.all(np.isfinite(raw_mask)) or not np.all(
            (raw_mask == 0) | (raw_mask == 1)
        ):
            raise ValueError(
                "protected_mask must contain only boolean or 0/1 values without NaN"
            )
        mask = raw_mask.astype(bool)
    else:
        vals_list = raw_mask.tolist()
        if any(
            v is None
            or not isinstance(v, (bool, np.bool_, int, np.integer, float, np.floating))
            or (isinstance(v, (float, np.floating)) and not np.isfinite(v))
            or v not in (0, 1, 0.0, 1.0, False, True)
            for v in vals_list
        ):
            raise ValueError(
                "protected_mask must contain only boolean values without None or NaN"
            )
        mask = np.asarray(vals_list, dtype=bool)
    if preds.ndim != 1 or mask.shape != preds.shape or len(attributions) != len(preds):
        raise ValueError(
            "predictions, attributions, and protected_mask must have the same length"
        )
    if not np.all(np.isfinite(preds)):
        raise ValueError("predictions must be finite numbers")
    n_prot = int(mask.sum())
    n_ref = int((~mask).sum())
    if n_prot == 0 or n_ref == 0:
        raise ValueError(
            "both protected and reference cohorts must contain at least one row"
        )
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
    if pooled_std > 0.0:
        smd: float | None = mean_gap / pooled_std
    elif abs(mean_gap) <= 1e-12:
        smd = 0.0
    else:
        smd = None
    names = list(dict.fromkeys(k for row in attributions for k in row))
    disparities: list[dict[str, float | str]] = []
    for name in names:
        vals = np.array(
            [float(row.get(name, 0.0)) for row in attributions], dtype=np.float64
        )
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


def export_adverse_action_notice(
    explanation: Mapping[str, Any],
    *,
    row: int = 0,
    reason_labels: Mapping[str, str] | None = None,
    max_reasons: int = 4,
    adverse_direction: str = "negative",
) -> dict[str, Any]:
    """Build an ECOA / Reg B / FCRA adverse-action notice payload from a GF-SHAP explanation.

    Ranks principal adverse factors strictly in `adverse_direction` (`"negative"` for
    approval-probability models where negative SHAP hurt the applicant, or `"positive"`
    for default/risk models where positive SHAP increased risk), so favorable factors
    never displace adverse factors.
    """
    if adverse_direction not in {"negative", "positive"}:
        raise ValueError("adverse_direction must be 'negative' or 'positive'")
    attributions_all = explanation.get("attributions") or []
    reasons_all = explanation.get("reason_codes") or []
    n_rows = max(len(attributions_all), len(reasons_all))
    if row < 0 or row >= n_rows:
        raise IndexError(
            f"row {row} is out of range for explanation with {n_rows} row(s)"
        )
    labels = reason_labels or {}
    principal: list[dict[str, Any]] = []
    if row < len(attributions_all) and isinstance(attributions_all[row], Mapping):
        row_attrs = {str(k): float(v) for k, v in attributions_all[row].items()}
        if adverse_direction == "negative":
            adverse = [(k, v) for k, v in row_attrs.items() if v < 0.0]
            adverse.sort(key=lambda kv: kv[1])
        else:
            adverse = [(k, v) for k, v in row_attrs.items() if v > 0.0]
            adverse.sort(key=lambda kv: -kv[1])
        for rank, (feat, contrib) in enumerate(adverse[:max_reasons], start=1):
            principal.append(
                {
                    "rank": rank,
                    "feature": feat,
                    "label": labels.get(feat, feat.replace("_", " ").title()),
                    "contribution": contrib,
                    "direction": adverse_direction,
                }
            )
    else:
        reasons_all = explanation.get("reason_codes") or []
        row_reasons = reasons_all[row] if row < len(reasons_all) else []
        filtered = [
            item
            for item in row_reasons
            if (
                adverse_direction == "negative"
                and float(item.get("contribution", 0.0)) < 0.0
            )
            or (
                adverse_direction == "positive"
                and float(item.get("contribution", 0.0)) > 0.0
            )
        ]
        for rank, item in enumerate(filtered[:max_reasons], start=1):
            feat = str(item.get("feature", ""))
            principal.append(
                {
                    "rank": rank,
                    "feature": feat,
                    "label": labels.get(feat, feat.replace("_", " ").title()),
                    "contribution": item.get("contribution"),
                    "direction": adverse_direction,
                }
            )
    audit = dict(explanation.get("audit") or {})
    base_values = explanation.get("base_values")
    if (
        isinstance(base_values, Sequence)
        and not isinstance(base_values, (str, bytes))
        and row < len(base_values)
    ):
        base_val = base_values[row]
    else:
        base_val = explanation.get("base_value")
    return {
        "standard": "ECOA / Reg B (12 CFR 1002.9) / FCRA (15 USC 1681m)",
        "row_index": row,
        "adverse_direction": adverse_direction,
        "base_value": base_val,
        "principal_reasons": principal,
        "audit": audit,
    }


def export_model_card_markdown(
    model_card: Mapping[str, Any],
    *,
    predictor_name: str | None = None,
) -> str:
    """Render a GF-GA2M global model card as a Fed SR 11-7 / NAIC / EU AI Act Markdown report."""
    card = (
        model_card["model_card"]
        if isinstance(model_card.get("model_card"), Mapping)
        else model_card
    )
    title = (
        f"# General Forecast Model Card: {predictor_name}"
        if predictor_name
        else "# General Forecast Model Card"
    )
    fid = card.get("fidelity") if isinstance(card.get("fidelity"), Mapping) else {}
    r2 = card.get("fidelity_r2", fid.get("r2", "n/a"))
    mae = card.get(
        "mean_abs_residual", fid.get("mean_abs_residual", fid.get("mae", "n/a"))
    )
    audit = card.get("audit") or {}
    lines = [
        title,
        "",
        "## Governance & Audit Receipt",
        f"- **Method**: `{audit.get('method', 'gf-ga2m')}`",
        f"- **Model digest**: `{audit.get('model_digest', 'n/a')}`",
        f"- **Deterministic**: `{audit.get('deterministic', True)}`",
        f"- **Surrogate fidelity ($R^2$)**: `{r2}`",
        f"- **Mean absolute residual**: `{mae}`",
        "",
        "## Global Feature Effects & Monotonicity",
        "| Feature | Kind | Importance | Monotonic | Direction |",
        "|---|---|---:|---|---|",
    ]
    global_imp = card.get("global_importance")
    main_effects = (
        card.get("main_effects")
        if isinstance(card.get("main_effects"), Mapping)
        else {}
    )
    if (
        isinstance(global_imp, Sequence)
        and not isinstance(global_imp, (str, bytes))
        and global_imp
    ):
        for item in global_imp:
            if not isinstance(item, Mapping):
                continue
            feat = str(item.get("feature", ""))
            imp_raw = item.get("importance")
            if imp_raw is None:
                imp_raw = item.get("mean_abs_effect", 0.0)
            imp = float(imp_raw)
            eff = (
                main_effects.get(feat)
                if isinstance(main_effects.get(feat), Mapping)
                else {}
            )
            direction = item.get(
                "monotonic_direction", item.get("direction", "non_monotonic")
            )
            kind = eff.get(
                "kind",
                item.get(
                    "kind",
                    "categorical" if direction == "categorical" else "numeric",
                ),
            )
            mono = item.get("monotonicity_score", item.get("monotonic", "n/a"))
            lines.append(f"| `{feat}` | {kind} | {imp:.4f} | {mono} | {direction} |")
    else:
        effects = card.get("feature_effects") or {}
        ranked = sorted(
            effects.items(),
            key=lambda kv: -float((kv[1] or {}).get("importance", 0.0)),
        )
        for feat, info in ranked:
            info = info or {}
            imp = float(info.get("importance", 0.0))
            kind = info.get("kind", "numeric")
            mono = info.get("monotonic", "n/a")
            direction = info.get("direction", "non_monotonic")
            lines.append(f"| `{feat}` | {kind} | {imp:.4f} | {mono} | {direction} |")
    interactions = card.get("pairwise_interactions") or card.get("interactions") or []
    if interactions:
        lines.extend(
            [
                "",
                "## Top Pairwise Interactions",
                "| Feature A | Feature B | Strength |",
                "|---|---|---:|",
            ]
        )
        for pair in interactions:
            fa = pair.get("feature_a") or (pair.get("features") or ["", ""])[0]
            fb = pair.get("feature_b") or (pair.get("features") or ["", ""])[1]
            strength = float(pair.get("strength", 0.0))
            lines.append(f"| `{fa}` | `{fb}` | {strength:.4f} |")
    return "\n".join(lines) + "\n"
