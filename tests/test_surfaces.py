# SPDX-FileCopyrightText: General Forecast, Inc.
# SPDX-License-Identifier: MIT

"""The service's newer surfaces: warnings and reads, exact selection, retries
by request id, Arrow appends, batch jobs, refusals past a limit, and the spec pin."""

import subprocess
import sys
import warnings
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq
import pytest

import generalforecast as gf
from generalforecast import _data, errors
from tests.test_cli import gf_cli

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def adult(fake):
    frame = pd.DataFrame(
        {"age": [30, 40, 50, 60], "income": ["<=50K", ">50K", "<=50K", ">50K"]}
    )
    gf.contexts.create("adult", data=frame)
    gf.predictors.create(
        "adult-income", context="adult", model="tabicl-v2", target="income"
    )
    return fake


def queries(rows: int) -> pd.DataFrame:
    return pd.DataFrame({"id": range(rows), "age": [30 + i % 40 for i in range(rows)]})


def test_an_answer_says_how_much_of_its_context_it_read_and_warns_when_fewer(adult):
    adult.read_rows = 1024
    with pytest.warns(gf.ContextWarning, match="read a stratified 1,024 of 26,048"):
        out = gf.predictors.predict("adult-income", queries(3))
    assert out.warnings == (
        (
            "mitra-2 read a stratified 1,024 of 26,048 context rows "
            "(its whole-context limit is 1,024 rows)"
        ),
    )
    reading = out.context
    assert (reading.rows, reading.read, reading.how, reading.why) == (
        26048,
        1024,
        "core",
        "whole_limit",
    )
    assert reading.truncated
    adult.read_rows = None
    with warnings.catch_warnings():
        warnings.simplefilter("error", gf.ContextWarning)
        whole = gf.predictors.predict("adult-income", queries(3))
    assert whole.warnings == () and not whole.context.truncated


def test_the_cli_prints_an_answers_warnings(monkeypatch, adult, tmp_path):
    adult.read_rows = 1024
    path = tmp_path / "q.csv"
    queries(2).to_csv(path, index=False)
    code, _, err = gf_cli(
        monkeypatch, "predictors", "predict", "adult-income", "--queries", str(path)
    )
    assert code == 0
    assert "warning: mitra-2 read a stratified 1,024 of 26,048 context rows" in err


def test_a_deploy_says_how_its_calls_will_read_fewer_rows(monkeypatch, adult):
    said = "kumo-medium reads a stratified core of 60,000 of the context's 81,413 rows"
    adult.deploy_warnings = [said]
    with pytest.warns(gf.ContextWarning, match="stratified core"):
        (deployed,) = gf.predictors.deploy(
            gf.Predictor("churn", context="adult", model="kumo-medium", target="income")
        )
    assert deployed.warnings == (said,)
    code, _, err = gf_cli(
        monkeypatch, "predictors", "update", "churn", "--model", "tabicl-v2"
    )
    assert code == 0 and f"warning: {said}" in err


def test_an_exact_selection_is_sent_alone_and_a_selection_by_key_too(adult):
    exact = gf.Selection(strategy="exact")
    assert exact.to_json() == {"strategy": "exact"}
    gf.predictors.update("adult-income", selection=exact)
    sent = adult.calls_to("POST", r".*/predictors/adult-income/update")[0].payload
    assert sent["spec"]["selection"] == {"strategy": "exact"}
    keyed = gf.Selection(core=0.5, seed=7, group_by="age")
    assert keyed.to_json() == {"core": 0.5, "group_by": "age", "seed": 7}
    gf.predictors.update("adult-income", selection=keyed)
    sent = adult.calls_to("POST", r".*/predictors/adult-income/update")[1].payload
    assert sent["spec"]["selection"] == {"core": 0.5, "group_by": "age", "seed": 7}
    for drawn in ({"core": 0.5}, {"group_by": "age"}, {"kind": "random"}):
        with pytest.raises(gf.InvalidInput) as error:
            gf.Selection(strategy="exact", **drawn)
        assert error.value.param == f"selection.{next(iter(drawn))}"
    with pytest.raises(gf.InvalidInput):
        gf.Selection(strategy="nearest")
    with pytest.raises(gf.InvalidInput):
        gf.Selection(group_by="")


def test_a_poll_that_answers_a_final_503_or_504_sends_the_part_again_under_its_id(
    adult,
):
    for status in (503, 504):
        adult.calls.clear()
        adult.accept_predictions = 2
        adult.final_failures = [status]
        out = gf.predictors.predict("adult-income", queries(2))
        assert out.rows == 2
        posts = adult.calls_to("POST", r".*/predictors/adult-income/predict")
        polls = adult.calls_to("GET", r".*/predictions/.*")
        # The stored final answer is read once, never polled again.
        assert len(posts) == 2 and len(polls) == 2
        assert len({c.headers["x-gf-request-id"] for c in posts}) == 1
        assert posts[0].envelope["request_id"] == posts[1].envelope["request_id"]
    # A part that keeps failing is sent again RESENDS times, then raised.
    adult.calls.clear()
    adult.accept_predictions = 4
    adult.final_failures = [503] * 4
    with pytest.raises(gf.Unavailable) as error:
        gf.predictors.predict("adult-income", queries(2))
    assert error.value.error_class == "capacity"
    assert len(adult.calls_to("POST", r".*/predictors/adult-income/predict")) == 4


def test_a_failed_part_keeps_the_answered_ones_and_a_resend_reuses_them(
    adult, monkeypatch
):
    monkeypatch.setattr(_data, "QUERY_PART_BYTES", 200)
    rows = queries(60)
    adult.predictions_before_faults = 2
    with pytest.raises(gf.Unavailable) as error:
        gf.predictors.predict("adult-income", rows, request_id="nightly-7")
    posts = adult.calls_to("POST", r".*/predictors/adult-income/predict")
    parts = len(_data.split(_data.table(rows)))
    assert parts > 3
    # Two parts answered; the third's fault carries no Retry-After, so it is not sent again.
    assert len(posts) == 2 + 1
    partial = error.value.partial
    assert partial.rows == sum(c.table.num_rows for c in posts[:2])
    assert 'request_id="nightly-7"' in error.value.note
    assert all(c.headers["x-gf-request-id"].startswith("nightly-7-") for c in posts)
    # The same call again is answered from the parts already answered.
    adult.predictions_before_faults = None
    answered = adult.answered
    out = gf.predictors.predict("adult-income", rows, request_id="nightly-7")
    assert out.rows == 60
    assert adult.answered - answered == parts - 2


def test_a_part_whose_contexts_the_gpu_cannot_hold_is_sent_again_in_parts_that_fit(
    adult, monkeypatch
):
    # 1,000 queries of 1,536-row contexts, of which a call holds 780: the
    # refused part goes again in parts of at most 780, and so does every
    # part after it, without a refusal of its own.
    monkeypatch.setattr(_data, "QUERY_PART_ROWS", 1_000)
    adult.queries_that_fit = 780
    rows = queries(2_000)
    out = gf.predictors.predict("adult-income", rows, request_id="fit-1")
    posts = adult.calls_to("POST", r".*/predictors/adult-income/predict")
    assert [c.table.num_rows for c in posts] == [1_000, 780, 220, 780, 220]
    assert out.rows == 2_000
    # The parts answered hold every query once, in order.
    sent = [i for c in posts[1:] for i in c.table.column("id").to_pylist()]
    assert sent == list(range(2_000))
    # Every part answered has an id of its own.
    answered = [c.headers["x-gf-request-id"] for c in posts[1:]]
    assert len(set(answered)) == 4
    # The same call again is answered from the parts already answered.
    before = adult.answered
    again = gf.predictors.predict("adult-income", rows, request_id="fit-1")
    assert again.rows == 2_000 and adult.answered == before


def test_a_part_of_which_not_one_querys_context_fits_raises(adult):
    adult.queries_that_fit = 0
    with pytest.raises(gf.InvalidInput) as error:
        gf.predictors.predict("adult-income", queries(3))
    assert error.value.reason == "context_too_large"
    assert error.value.limit == 0 and error.value.actual == 3


def test_query_parts_stay_under_the_query_rows_a_call_takes(adult):
    out = gf.predictors.predict("adult-income", pd.DataFrame({"age": [1] * 100_001}))
    posts = adult.calls_to("POST", r".*/predictors/adult-income/predict")
    assert [c.table.num_rows for c in posts] == [100_000, 1]
    assert out.rows == 100_001


def test_a_refusal_past_a_limit_renders_as_cargo_does(monkeypatch, fake):
    refused = errors.from_wire(
        {
            "code": "CapacityExceeded",
            "class": "caller",
            "message": "mitra-2 reads at most 1,048,576 context rows; this context has 1,200,000",
            "hint": "deploy a predictor on the context, which reads past it by retrieval",
            "limit": 1048576,
            "actual": 1200000,
            "unit": "rows",
            "model": "mitra-2",
            "upload_route": "POST /v1/projects/acme/contexts",
        },
        422,
        "r-1",
    )
    assert isinstance(refused, gf.CapacityExceeded) and refused.recoverable
    assert refused.bound == "limit 1,048,576 rows, actual 1,200,000 rows (mitra-2)"
    assert str(refused).splitlines() == [
        "mitra-2 reads at most 1,048,576 context rows; this context has 1,200,000",
        "note: limit 1,048,576 rows, actual 1,200,000 rows (mitra-2)",
        "help: deploy a predictor on the context, which reads past it by retrieval",
        (
            'help: upload the table with `gf.contexts.create("NAME", data=...)`, '
            "then predict with it by name"
        ),
        "request: r-1",
    ]
    body = errors.from_wire(
        {"code": "CapacityExceeded", "message": "the request body is 40.1 MiB, past the 32 MiB "
         "one request carries", "limit": 33554432, "actual": 42048307, "unit": "bytes",
         "reason": "body_too_large", "class": "caller"},
        413,
    )  # fmt: skip
    assert body.bound == "limit 32.0 MiB, actual 40.1 MiB"
    from generalforecast import _ops

    def refuse(*args, **kwargs):
        raise refused
        yield

    monkeypatch.setattr(_ops, "model_predict", refuse)
    code, _, err = gf_cli(
        monkeypatch, "models", "predict", "mitra-2", "--context", "c.csv",
        "--queries", "q.csv", "--target", "y",
    )  # fmt: skip
    assert code == 1
    assert err.splitlines() == [
        "error: mitra-2 reads at most 1,048,576 context rows; this context has 1,200,000",
        "note: limit 1,048,576 rows, actual 1,200,000 rows (mitra-2)",
        "help: deploy a predictor on the context, which reads past it by retrieval",
        (
            "help: upload the table with `gf contexts create NAME --file F`, then "
            "predict with it by name"
        ),
    ]


def test_a_batch_uploads_its_queries_once_waits_and_writes_its_results(adult, tmp_path):
    rows = queries(2500)
    batch = gf.predictors.batch("adult-income", rows, key="id")
    assert isinstance(batch, gf.Batch) and batch.state == "planning"
    sent = adult.calls_to("POST", r".*/predictors/adult-income/batches")[0].payload
    assert sent["key"] == "id" and sent["queries"]["context"].startswith("adhoc-")
    assert sent["queries"]["version"] == 1
    done = batch.wait()
    assert done.state == "done" and done.rows_done == 2500
    assert done.credits == pytest.approx(5.0)
    table = done.results()
    assert table.num_rows == 2500 and table.column("id").to_pylist()[:3] == [0, 1, 2]
    assert len(adult.calls_to("GET", r".*/batches/batch-.*/results/\d+")) == 3
    written = done.results(tmp_path / "out.parquet")
    assert pq.read_table(written).num_rows == 2500
    # The same rows again upload nothing; the same request id answers the same batch.
    again = gf.predictors.batch("adult-income", rows, key="id", request_id="b-1")
    same = gf.predictors.batch("adult-income", rows, key="id", request_id="b-1")
    assert again.id == same.id != batch.id
    assert len(adult.uploads) == 2  # the predictor's context, and the queries once
    listed = gf.predictors.batches("adult-income")
    assert [b.id for b in listed] == [again.id, batch.id]
    cancelled = listed[0].cancel()
    assert cancelled.state == "cancelled"
    with pytest.raises(gf.Conflict):
        cancelled.results()
    with pytest.raises(gf.InvalidInput) as error:
        gf.predictors.batch("adult-income", rows, key="nope")
    assert error.value.param == "key"


def test_a_batch_sends_its_precision_and_refuses_an_unknown_one_before_any_upload(
    adult,
):
    rows = queries(20)
    gf.predictors.batch("adult-income", rows, precision="exact")
    sent = adult.calls_to("POST", r".*/predictors/adult-income/batches")
    assert sent[-1].payload["precision"] == "exact"
    gf.predictors.batch("adult-income", rows)
    sent = adult.calls_to("POST", r".*/predictors/adult-income/batches")
    assert "precision" not in sent[-1].payload
    uploaded = len(adult.uploads)
    fresh = queries(30)
    with pytest.raises(gf.InvalidInput) as refused:
        gf.predictors.batch("adult-income", fresh, precision="half")
    assert refused.value.param == "precision"
    assert refused.value.hint == "precisions are fast, exact, fast_half"
    assert len(adult.uploads) == uploaded
    assert len(adult.calls_to("POST", r".*/predictors/adult-income/batches")) == 2
    # The service's experimental `fast_half` is sent as it is asked for.
    gf.predictors.batch("adult-income", fresh, precision="fast_half")
    sent = adult.calls_to("POST", r".*/predictors/adult-income/batches")
    assert sent[-1].payload["precision"] == "fast_half"


def test_a_failed_batch_raises_with_why(adult):
    adult.batch_ends = "failed"
    with pytest.raises(gf.Error) as error:
        gf.predictors.batch("adult-income", queries(10), wait=True)
    assert error.value.message.endswith("failed")
    assert error.value.note == "the predictor's context changed"
    assert not error.value.recoverable


def test_the_batch_commands(monkeypatch, adult, tmp_path):
    path = tmp_path / "queries.parquet"
    pq.write_table(_data.table(queries(1500)), path)
    out = tmp_path / "results.parquet"
    code, _, err = gf_cli(
        monkeypatch, "predictors", "batch", "adult-income", "--queries", str(path),
        "--key", "id", "--out", str(out),
    )  # fmt: skip
    assert code == 0, err
    said = {line.split()[0]: line for line in err.splitlines()}
    assert "adhoc-" in said["Uploading"] and "1,500 query rows" in said["Started"]
    assert "1,500 of 1,500 rows" in said["Scored"]
    assert said["Wrote"] == f"       Wrote 1,500 rows to {out}"
    assert pq.read_table(out).num_rows == 1500
    code, listed, _ = gf_cli(monkeypatch, "predictors", "batches", "adult-income")
    assert code == 0 and "done" in listed
    (batch,) = adult.jobs
    code, _, err = gf_cli(
        monkeypatch, "predictors", "cancel-batch", "adult-income", batch
    )
    assert code == 0 and err.split()[0] == "Scored"
    code, _, err = gf_cli(
        monkeypatch, "predictors", "batch", "adult-income", "--queries", str(path),
        "--out", "results.csv",
    )  # fmt: skip
    assert code == 2 and "is not a .parquet file" in err
    code, _, err = gf_cli(
        monkeypatch, "predictors", "batch", "adult-income", "--queries", str(path),
        "--no-wait",
    )  # fmt: skip
    assert code == 0 and "gf predictors wait-batch adult-income batch-" in err
    assert sum(line.split()[0] == "Started" for line in err.splitlines()) == 1


def test_the_spec_copy_matches_its_pin():
    done = subprocess.run(
        [sys.executable, str(ROOT / "api" / "sync.py"), "--check"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert done.returncode == 0, done.stderr


def test_a_poll_says_how_far_a_long_prediction_has_got():
    from generalforecast._ops import _waiting

    assert _waiting("starting", None) == "waiting for a GPU (cold start)"
    progress = {"phase": "encode", "percent": 42.4, "eta_seconds": 75, "position": None,
                "long_call_limit": False}  # fmt: skip
    assert _waiting("running", progress) == "encoding  42%, about 1m15s left"
    queued = {"phase": "queued", "position": 3, "percent": None, "eta_seconds": None,
              "long_call_limit": True}  # fmt: skip
    assert _waiting("running", queued) == (
        "queued behind other calls, 3 ahead  (waiting for another long call of the "
        "project to end)"
    )
