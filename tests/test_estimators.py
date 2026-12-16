# SPDX-FileCopyrightText: General Forecast, Inc.
# SPDX-License-Identifier: MIT

"""The estimators: fit uploads once by digest, predict sends queries, usage adds up, scikit-learn takes them."""

import re

import numpy as np
import pandas as pd
import pytest

import generalforecast as gf

HOSTED = "Hosted, in-context: fit uploads your rows and trains nothing; predict reads them as context."


def adult(rows=120):
    return pd.DataFrame(
        {
            "age": [20 + i % 50 for i in range(rows)],
            "hours": [float(30 + i % 20) for i in range(rows)],
            "workclass": ["State-gov" if i % 3 else "Private" for i in range(rows)],
        }
    )


def income(rows=120):
    return pd.Series(["<=50K" if i % 4 else ">50K" for i in range(rows)], name="income")


def uploads(fake):
    """The snapshots sent with their bytes, not the probes that found one already there."""
    return [c for c in fake.calls_to("PUT", r".*/snapshots") if c.body]


@pytest.mark.parametrize("cls", [gf.Classifier, gf.Regressor, gf.Forecaster])
def test_every_estimator_says_what_fit_does(cls):
    assert cls.__doc__.startswith(HOSTED)
    estimator = (
        cls(target="units", time="week", horizon=4) if cls is gf.Forecaster else cls()
    )
    assert repr(estimator).endswith("  # fit uploads rows; nothing is trained")


def test_fit_uploads_once_and_each_predict_prints_and_adds_its_usage(fake, capsys):
    clf = gf.Classifier("tabicl-v2").fit(adult(), income())
    assert (
        repr(clf)
        == "Classifier(model='tabicl-v2')  # 120 context rows uploaded; nothing trained"
    )
    assert len(uploads(fake)) == 1
    labels = clf.predict(adult(250))
    assert labels.shape == (250,) and set(labels) <= {"<=50K", ">50K"}
    line = capsys.readouterr().err.strip().splitlines()[-1]
    assert re.fullmatch(
        r"Predicted 250 rows with tabicl-v2-classifier from 120 context rows: "
        r"1 call, 1,230 cells, \$0\.00056 in [\d.]+s",
        line,
    ), line
    # 120 context rows by 3 inputs and the target, fresh, then 250 queries by 3 inputs.
    assert clf.last_usage_ == gf.types.Estimate(
        calls=1, rows=250, cells=gf.types.Cells(fresh=480, queries=750), usd=0.000555,
        fresh_usd=0.00048, query_usd=0.000075,
    )  # fmt: skip
    clf.predict_proba(adult(10))
    assert clf.usage_.calls == 2 and clf.usage_.rows == 260
    assert clf.last_usage_.rows == 10
    capsys.readouterr()
    # The same rows again send nothing; the service already holds them.
    gf.Classifier("tabicl-v2", verbose=False).fit(adult(), income()).predict(adult(5))
    assert len(uploads(fake)) == 1 and capsys.readouterr().err == ""
    sent = fake.calls_to("POST", r".*/predict")[-1]
    assert sent.table.num_rows == 5 and sent.table.column_names == [
        "age",
        "hours",
        "workclass",
    ]


def test_estimate_prices_a_predict_by_its_cells(fake):
    clf = gf.Classifier(verbose=False).fit(adult(), income())
    assert clf.estimate(adult(250)) == gf.types.Estimate(
        calls=1, rows=250, cells=gf.types.Cells(fresh=480, queries=750), usd=0.000555,
        fresh_usd=0.00048, query_usd=0.000075, models=(gf.types.PricedModel("tabicl-v2"),),
    )  # fmt: skip
    big = gf.Regressor(verbose=False).fit(adult(40000), np.arange(40000.0))
    priced = big.estimate(adult(100))
    assert priced.cells == gf.types.Cells(fresh=160000, queries=300)
    assert (priced.usd, priced.fresh_usd, priced.query_usd) == (0.16003, 0.16, 0.00003)
    assert repr(priced) == "Estimate(calls=1, rows=100, usd=0.16003)"
    assert fake.calls_to("POST", r".*/estimate")[-1].payload == {
        "model": "tabicl-v2", "task": "regression", "context_rows": 40000, "queries": 100,
        "inputs": 3,
    }  # fmt: skip
    assert len(fake.calls_to("POST", r".*/predict")) == 0


def test_regressor_and_forecaster(fake):
    reg = gf.Regressor(quantiles=[0.1, 0.9], verbose=False).fit(
        adult(), np.arange(120.0)
    )
    assert reg.predict(adult(3)).tolist() == [1.5, 1.5, 1.5]
    assert reg.predict_quantiles(adult(2)).tolist() == [[0.1, 0.9], [0.1, 0.9]]
    history = pd.DataFrame(
        {"week": pd.date_range("2026-01-05", periods=20, freq="7D").repeat(2),
         "sku": ["a", "b"] * 20, "units": np.arange(40.0)}
    )  # fmt: skip
    future = pd.DataFrame(
        {
            "week": pd.date_range("2026-05-25", periods=4, freq="7D").repeat(2),
            "sku": ["a", "b"] * 4,
        }
    )
    fc = gf.Forecaster(
        target="units", time="week", series=["sku"], horizon=4, verbose=False
    ).fit(history)
    assert (
        repr(fc)
        == "Forecaster(model='chronos-2', target='units')  # 40 context rows uploaded; nothing trained"
    )
    assert fc.predict(future).tolist() == [0.5] * 8
    assert fc.forecast(future).shape == (8, 3)
    sent = fake.calls_to("POST", r".*/predict")[-1].payload
    # The task picks the catalog model; the route itself takes no task.
    assert "task" not in sent
    assert (sent["model"], sent["series"], sent["horizon"], sent.get("frequency")) == (
        "general-forecast/chronos-2",
        ["sku"],
        4,
        None,
    )
    assert fc.estimate(future).rows == 8
    sent = fake.calls_to("POST", r".*/estimate")[-1].payload
    assert (sent["task"], sent["inputs"]) == ("forecast", 2)


def test_scikit_learn_clones_tags_and_cross_validates_without_sending_rows_twice(fake):
    from sklearn.base import clone, is_classifier, is_regressor
    from sklearn.model_selection import GridSearchCV, cross_val_score

    client = gf.Client()
    clf = gf.Classifier("tabicl-v2", verbose=False, client=client)
    copy = clone(clf)
    assert copy.get_params() == clf.get_params() and copy.client is client
    assert is_classifier(clf) and is_regressor(gf.Regressor())
    assert copy.set_params(model="kumo-medium").model == "kumo-medium"
    with pytest.raises(gf.InvalidInput):
        copy.set_params(modle="x")
    scores = cross_val_score(clf, adult(), income(), cv=3)
    assert scores.shape == (3,) and np.all((0 <= scores) & (scores <= 1))
    assert len(uploads(fake)) == 3
    # The same folds again, as a grid search runs them, send no rows.
    search = GridSearchCV(clf, {"model": ["tabicl-v2", "kumo-medium"]}, cv=3).fit(
        adult(), income()
    )
    assert search.best_params_["model"] in ("tabicl-v2", "kumo-medium")
    assert len(uploads(fake)) == 4, (
        "three folds already held, and the refit on every row"
    )
    client.close()


def _forecast() -> np.ndarray:
    history = pd.DataFrame(
        {"week": pd.date_range("2026-01-05", periods=20, freq="7D").repeat(2),
         "sku": ["a", "b"] * 20, "units": np.arange(40.0)}
    )  # fmt: skip
    future = history.drop(columns="units").tail(4)
    return gf.Forecaster(target="units", time="week", series=["sku"], horizon=4,
                         verbose=False).fit(history).predict(future)  # fmt: skip


@pytest.mark.parametrize(
    "predict",
    [
        lambda: gf.models.predict(
            "tabicl-v2", context=adult().assign(income=income()), queries=adult(3),
            target="income",
        ),
        lambda: gf.Classifier("tabicl-v2", verbose=False).fit(adult(), income()).predict(adult(3)),
        _forecast,
    ],
    ids=["models.predict", "Classifier", "Forecaster"],
)  # fmt: skip
def test_every_predict_waits_for_a_prediction_accepted_for_later(fake, predict):
    # The hosted plane answers 202 with where to poll while a model warms up.
    fake.accept_predictions = 1
    assert len(predict()) > 0
    assert fake.calls_to("GET", r".*/predictions/pred-.*")


def test_queries_go_in_parts_by_bytes_and_calls_are_the_model_calls_made(fake):
    # No model bounds a call's queries (engine #180): 10,001 rows of a few
    # columns are one request, well under a part, and the service says how
    # many model calls answered it.
    clf = gf.Classifier("tabicl-v2", verbose=False).fit(adult(), income())
    assert len(clf.predict(adult(10_001))) == 10_001
    sent = fake.calls_to("POST", r".*/predict")
    assert len(sent) == 1 and sent[0].table.num_rows == 10_001
    assert clf.last_usage_.calls == 3


def test_an_estimators_precision_goes_with_each_predict_and_estimate(fake):
    clf = gf.Classifier("tabicl-v2", precision="exact", verbose=False)
    assert clf.get_params()["precision"] == "exact"
    clf.fit(adult(), income()).predict(adult(5))
    assert fake.last_prediction["precision"] == "exact"
    clf.estimate(adult(5))
    sent = fake.calls_to("POST", r".*/estimate")[-1]
    assert sent.envelope["payload"]["precision"] == "exact"


@pytest.mark.parametrize("cls", [gf.Classifier, gf.Regressor, gf.Forecaster])
def test_an_unknown_precision_is_refused_before_fit_uploads(fake, cls):
    estimator = (
        cls(target="units", time="week", horizon=4, precision="f32")
        if cls is gf.Forecaster
        else cls(precision="f32")
    )
    with pytest.raises(gf.InvalidInput) as refused:
        estimator.fit(adult(), income())
    assert refused.value.param == "precision"
    assert not uploads(fake)
