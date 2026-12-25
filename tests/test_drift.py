# SPDX-FileCopyrightText: General Forecast, Inc.
# SPDX-License-Identifier: MIT

"""Tests for predictor incremental KV-cache drift policy."""

import pytest

import generalforecast as gf
from generalforecast.errors import InvalidInput
from generalforecast.types import Drift, Predictor, spec_json


def test_predictor_drift_presets_and_custom_thresholds() -> None:
    for mode in ("off", "auto", "allow"):
        predictor = gf.Predictor(
            "pricing",
            context="cards",
            model="causilo-1.5",
            target="price",
            drift=mode,
        )
        assert predictor.drift == mode
        assert predictor.to_json()["drift"] == mode

    custom = gf.Predictor(
        "pricing",
        context="cards",
        model="causilo-1.5",
        target="price",
        drift=gf.Drift(max_append_ratio=0.25, max_feature_z=0.3, max_target_z=0.2),
    )
    assert custom.drift == Drift(0.25, 0.3, 0.2)
    assert custom.to_json()["drift"] == {
        "max_append_ratio": 0.25,
        "max_feature_z": 0.3,
        "max_target_z": 0.2,
    }


def test_predictor_drift_roundtrips_through_load_and_partial_spec() -> None:
    loaded_mode = Predictor._load(
        {
            "name": "pricing",
            "context": "cards",
            "model": "causilo-1.5",
            "target": "price",
            "drift": "auto",
        }
    )
    assert loaded_mode.drift == "auto"

    loaded_obj = Predictor._load(
        {
            "name": "pricing",
            "context": "cards",
            "model": "causilo-1.5",
            "target": "price",
            "drift": {
                "max_append_ratio": 0.5,
                "max_feature_z": 0.4,
                "max_target_z": 0.3,
            },
        }
    )
    assert loaded_obj.drift == Drift(0.5, 0.4, 0.3)

    assert spec_json({"drift": None}, partial=True) == {"drift": None}
    assert spec_json({"drift": "allow"}, partial=True) == {"drift": "allow"}
    assert spec_json({"drift": Drift(0.2, 0.15, 0.1)}, partial=True) == {
        "drift": {"max_append_ratio": 0.2, "max_feature_z": 0.15, "max_target_z": 0.1}
    }


def test_predictor_drift_validation() -> None:
    with pytest.raises(InvalidInput) as bad_mode:
        gf.Predictor(
            "pricing",
            context="cards",
            model="causilo-1.5",
            target="price",
            drift="fast",
        )  # type: ignore[arg-type]
    assert bad_mode.value.param == "drift"

    with pytest.raises(InvalidInput) as bad_threshold:
        gf.Drift(max_append_ratio=-0.1)
    assert bad_threshold.value.param == "drift.max_append_ratio"

    with pytest.raises(InvalidInput) as bad_field:
        Drift.of({"unknown": 0.5})
    assert bad_field.value.param == "drift.unknown"


def test_models_predict_rejects_drift_locally() -> None:
    from generalforecast import _ops

    op = _ops.model_predict(
        object(),  # type: ignore[arg-type]
        "causilo-1.5",
        context=[],
        queries=[],
        target="y",
        task=None,
        request_id=None,
        fields={"drift": "auto"},
    )
    with pytest.raises(InvalidInput) as exc:
        next(op)
    assert exc.value.param == "drift"
