# SPDX-FileCopyrightText: General Forecast, Inc.
# SPDX-License-Identifier: MIT

import asyncio

import numpy as np
import pandas as pd
import pyarrow as pa
import pytest

import generalforecast as gf

LORA = {"type": "lora", "rank": 16}


def credit(rows=40):
    return pd.DataFrame(
        {
            "income": np.arange(rows, dtype=float),
            "defaulted": [i % 2 for i in range(rows)],
        }
    )


def snapshot(name="t", rows=40):
    return gf.snapshots.create(
        name, credit(rows), target="defaulted", task="classification"
    )


def test_stream_sends_a_small_snapshot_as_one_arrow_stream(fake):
    snap = gf.snapshots.stream(
        "credit-2026-01", credit(), target="defaulted", task="classification"
    )
    assert snap.state == "ready" and snap.rows == 40 and snap.task == "classification"
    assert [c.type for c in snap.columns] == ["number", "number"]
    assert snap.tags == ("uploaded",)
    sent = fake.calls_to("POST", r".*/snapshots")[0]
    assert sent.table is not None and sent.query == {
        "name": "credit-2026-01",
        "target": "defaulted",
        "task": "classification",
    }
    assert repr(snap) == (
        "Snapshot credit-2026-01  ready  40 rows  2 columns  "
        "classification, target defaulted  tags uploaded"
    )
    again = gf.snapshots.stream("credit-2026-01", credit())
    assert again.digest == snap.digest
    with pytest.raises(gf.Conflict):
        gf.snapshots.stream("credit-2026-01", credit(41))
    with pytest.raises(gf.InvalidInput):
        gf.snapshots.stream("x", credit(), target="defaulted")
    fake.limits["snapshot_rows"] = 10
    with gf.Client() as other, pytest.raises(gf.CapacityExceeded) as error:
        other.snapshots.stream("big", credit())
    assert error.value.hint == "gf.snapshots.create uploads it in chunks"


@pytest.mark.parametrize("signed", [True, False], ids=["signed-url", "bytes-route"])
def test_create_uploads_in_chunks(fake, signed):
    fake.chunk_bytes, fake.signed_uploads = 256, signed
    snap = gf.snapshots.create(
        "big",
        credit(),
        target="defaulted",
        task="classification",
        column_types={"income": "numerical"},
        time="income",
        tags=["x"],
    )
    assert snap.state == "ready" and snap.rows == 40
    opened = fake.calls_to("POST", r".*/snapshots")[0].payload
    assert opened["format"] == "parquet" and opened["tags"] == ["x"]
    assert opened["metadata"] == {
        "target": "defaulted",
        "task": "classification",
        "column_types": {"income": "numerical"},
        "time": "income",
    }
    if signed:
        # The bytes go to the upload URL the service gave, without the credential.
        chunks = fake.calls_to("PUT", r"/uploads/snapshots/big")
        assert all("authorization" not in c.headers for c in chunks)
    else:
        # A plane without object storage answers `url: null` and takes them itself.
        chunks = fake.calls_to("POST", r".*/snapshots/big/bytes")
        assert chunks[1].headers["content-range"].startswith("bytes 256-511/")
    assert len(chunks) > 1
    assert gf.snapshots.get(snap).name == "big"
    assert [s.name for s in gf.snapshots.list(tag="x")] == ["big"]
    assert gf.snapshots.update("big", tags=["a", "b"]).tags == ("a", "b")
    assert fake.calls_to("POST", r".*/snapshots/big/update")[0].payload == {
        "tags": ["a", "b"]
    }
    gf.snapshots.delete("big")
    assert gf.snapshots.get("big").state == "deleted"


def test_create_without_wait_returns_the_open_upload(fake):
    fake.snapshot_chunks = False
    snap = gf.snapshots.create(
        "t", credit(), target="defaulted", task="classification", wait=False
    )
    assert snap.state != "ready"
    assert not fake.calls_to("GET", r".*/snapshots/t")


def test_a_snapshot_upload_keeps_to_the_services_limits_and_plan(fake):
    fake.limits.update(chunk_bytes=300)
    fake.snapshot_chunks = False
    snapshot("big")
    chunks = fake.calls_to("PUT", r"/uploads/snapshots/big")
    assert [len(c.body) for c in chunks[:-1]] == [300] * (len(chunks) - 1)
    assert len(fake.calls_to("GET", r"/v1/auth/status")) == 1
    fake.limits["upload_rows"] = 39
    with gf.Client() as other, pytest.raises(gf.CapacityExceeded) as error:
        other.snapshots.create(
            "bigger", credit(), target="defaulted", task="classification"
        )
    assert (error.value.limit, error.value.actual) == (39, 40)
    assert "bigger" not in fake.training
    fake.plan = "starter"
    with pytest.raises(gf.PaymentRequired) as error:
        snapshot("biggest")
    assert error.value.reason == "plan_required"
    with pytest.raises(gf.PaymentRequired):
        gf.snapshots.create_synthetic("warmup", rows=100)
    # A small table still streams on the Starter plan.
    assert gf.snapshots.stream("small", credit(10)).rows == 10


def test_create_synthetic_checks_options_before_sending(fake):
    batch = gf.snapshots.create_synthetic(
        "credit-warmup",
        count=4,
        seed=0,
        task="classification",
        rows={"min": 1024, "max": 8192},
        missing={"rate": 0.05, "patterns": ["random", "censored"]},
        reject=["trivial", "unlearnable"],
        graph_nodes=16,
        columns=None,
    )
    assert batch.state == "pending" and batch.tag == "synthetic-credit-warmup"
    assert len(batch.tables) == 4
    assert batch.created and batch.origin.surface == "notebook"
    assert batch.url == f"{fake.url}/?project=acme#/fine-tunes"
    sent = fake.calls_to("POST", r".*/snapshots/synthetic")[0].payload
    assert sent["rows"] == {"min": 1024, "max": 8192} and sent["graph_nodes"] == 16
    assert sent["missing"] == {"rate": 0.05, "patterns": ["random", "censored"]}
    assert "columns" not in sent
    gf.snapshots.synthetic("credit-warmup")
    done = gf.snapshots.synthetic(batch)
    assert done.state == "done" and done.counts["ready"] == 4
    assert repr(done).startswith(
        "SyntheticBatch credit-warmup  done  4 tables  4 ready"
    )
    calls = len(fake.calls)
    with pytest.raises(gf.InvalidInput) as error:
        gf.snapshots.create_synthetic("x", rows=10)
    assert error.value.limit == 50_000
    with pytest.raises(gf.InvalidInput):
        gf.snapshots.create_synthetic("x", rows={"min": 9000, "max": 1024})
    with pytest.raises(gf.InvalidInput) as error:
        gf.snapshots.create_synthetic("x", graph_node=3)
    assert error.value.hint == "a similar name exists: `graph_nodes`"
    with pytest.raises(gf.InvalidInput):
        gf.snapshots.create_synthetic("x", categorical={"shares": 0.2})
    assert len(fake.calls) == calls


def test_a_run_takes_snapshots_tags_and_contexts(fake):
    snapshot("credit-2026-01")
    batch = gf.snapshots.create_synthetic("warmup", count=2, task="classification")
    gf.contexts.create("adult", data=credit())
    run = gf.runs.create(
        "credit-default",
        base="tabicl-v2",
        method=LORA,
        data=[
            "credit-2026-01",
            {"tag": batch.tag},
            {"context": "adult"},
            {"context": "adult", "version": 1},
        ],
        target="defaulted",
        plan={"steps": 1000, "learning_rate": 5e-5, "episode_sampling": {"rows": 1024}},
        evaluation={"holdout": 0.1},
        budget={"usd": "50"},
        tags=["nightly"],
    )
    assert run.model == "acme/credit-default@ft1" and run.version == 1
    assert run.state == "queued"
    sent = fake.calls_to("POST", r".*/runs")[0].payload
    assert sent == {
        "name": "credit-default",
        "base": "tabicl-v2",
        "method": LORA,
        "data": [
            "credit-2026-01",
            {"tag": "synthetic-warmup"},
            {"context": "adult"},
            {"context": "adult", "version": 1},
        ],
        "plan": {
            "steps": 1000,
            "learning_rate": 5e-5,
            "episode_sampling": {"rows": 1024},
        },
        "evaluation": {"holdout": 0.1},
        "budget": {"usd": "50"},
        "tags": ["nightly"],
        "target": "defaulted",
    }
    assert run.data[2].kind == "context" and run.data[2].name == "adult"
    assert run.data[2].version == 1 and run.data[0].kind == "snapshot"
    assert run.target == "defaulted"
    # The context lists the fine-tuned model made from it.
    assert gf.contexts.get("adult").fine_tunes == ("acme/credit-default@ft1",)


def test_a_run_on_a_context_names_its_target(fake):
    gf.contexts.create("adult", data=credit())
    with pytest.raises(gf.InvalidInput) as error:
        gf.runs.create(
            "credit-default",
            base="tabicl-v2",
            method=LORA,
            data=[{"context": "adult"}],
            plan={"steps": 10},
        )
    assert error.value.param == "target"
    assert not fake.calls_to("POST", r".*/runs")
    with pytest.raises(gf.InvalidInput) as error:
        gf.runs.create(
            "credit-default",
            base="tabicl-v2",
            method=LORA,
            data=[{"context": "adult"}],
            target="incme",
            plan={"steps": 10},
        )
    assert error.value.param == "target" and "incme" in error.value.message


def test_wait_passes_each_event_once_and_returns_the_published_version(fake):
    snapshot()
    run = gf.runs.create(
        "credit-default",
        base="tabicl-v2",
        method=LORA,
        data=["t"],
        plan={"steps": 1000},
    )
    seen = []
    run = gf.runs.wait(run, on_event=seen.append)
    assert run.state == "finished" and run.published.kept_step == 1000
    assert run.published.report.delta == pytest.approx(0.023)
    assert [e.kind for e in seen] == [e.kind for e in gf.runs.lineage(run).events]
    assert fake.slept[-1] == 5.0
    # Once the attempt ends its cells are charged: 1,000 steps of 1,000 rows by 13 columns.
    assert (run.cells, run.charged_cells, run.pending_cells, run.voided_cells) == (
        13_000_000,
        13_000_000,
        0,
        0,
    )
    assert run.usd == 0.26 and run.estimate is not None and run.estimate.usd == 0.26
    assert run.curve == ((500, 0.45, 0.43), (1000, 0.41, 0.398))
    assert repr(run) == (
        "credit-default@ft1  finished  step 1,000/1,000  loss 0.410  "
        "val 0.398 (base 0.421)  $0.26"
    )
    assert "<polyline" in run._repr_html_()
    second = gf.runs.create(
        "credit-default", base="tabicl-v2", method=LORA, data=["t"], plan={"steps": 10}
    )
    assert second.model.endswith("@ft2")
    assert gf.runs.get("credit-default").version == 2
    assert gf.runs.get("acme/credit-default@ft1").state == "finished"
    assert [r.version for r in gf.runs.list()] == [1, 2]
    assert fake.calls_to("GET", r".*/runs")[-1].query == {}
    found = gf.runs.list(state="queued", data_digest=second.data_digest, tag="x")
    assert fake.calls_to("GET", r".*/runs")[-1].query == {
        "state": "queued",
        "data_digest": second.data_digest,
        "tag": "x",
    }
    assert found == []
    with pytest.raises(gf.Conflict):
        gf.runs.create(
            "credit-default", base="mitra-2", method=LORA, data=["t"], plan={"steps": 1}
        )


def test_watch_yields_each_event_once_and_a_failed_run_raises(fake):
    snapshot()
    gf.runs.create("a", base="tabicl-v2", method=LORA, data=["t"], plan={"steps": 10})
    kinds = [e.kind for e in gf.runs.watch("a@ft1", poll=0.5)]
    assert kinds == [
        "created", "state", "attempt", "state", "calibration",
        "metrics", "metrics", "published", "state",
    ]  # fmt: skip
    lineage = gf.runs.lineage("a")
    assert lineage.model == "acme/a@ft1" and [e.kind for e in lineage.events] == kinds
    fake.run_ends = "failed"
    gf.runs.create("b", base="tabicl-v2", method=LORA, data=["t"], plan={"steps": 10})
    with pytest.raises(gf.Error) as error:
        gf.runs.wait("b")
    assert error.value.code == "RunFailed" and not error.value.recoverable
    assert error.value.message == "run b@ft1 failed"
    assert error.value.note == "the trainer ran out of memory"


def test_a_wait_past_its_timeout_raises_and_the_run_carries_on(fake):
    snapshot()
    gf.runs.create("a", base="tabicl-v2", method=LORA, data=["t"], plan={"steps": 10})
    with pytest.raises(gf.Timeout) as error:
        gf.runs.wait("a", timeout=0)
    assert error.value.hint == "gf.runs.wait('a@ft1') picks it up again"


def test_cancel_with_save_publishes(fake):
    snapshot()
    gf.runs.create("a", base="tabicl-v2", method=LORA, data=["t"], plan={"steps": 10})
    run = gf.runs.cancel("a", save=True)
    assert run.state == "cancelled" and run.published.kept_step == 10
    assert fake.calls_to("POST", r".*/runs/a/cancel")[0].payload == {"save": True}


def test_run_arguments_fail_locally(fake):
    calls = len(fake.calls)
    with pytest.raises(gf.InvalidInput):
        gf.runs.create("a", base="tabicl-v2", method=LORA)
    with pytest.raises(gf.InvalidInput):
        gf.runs.create("a", base="tabicl-v2", method=LORA, data=["t"])
    with pytest.raises(gf.InvalidInput):
        gf.runs.create(
            "a",
            base="tabicl-v2",
            method=LORA,
            data=["t"],
            phases=[{"name": "p", "data": ["t"], "plan": {"steps": 1}}],
            plan={"steps": 1},
        )
    with pytest.raises(gf.InvalidInput):
        gf.runs.create(
            "a", base="tabicl-v2", method="lora", data=["t"], plan={"steps": 1}
        )
    with pytest.raises(gf.InvalidInput):
        gf.runs.create(
            "a", base="tabicl-v2", method=LORA, data=[{"tags": "x"}], plan={"steps": 1}
        )
    with pytest.raises(TypeError):
        gf.runs.create("a", base="tabicl-v2", data=["t"], plan={"steps": 1})
    with pytest.raises(gf.InvalidInput):
        gf.runs.get("Not A Run")
    assert len(fake.calls) == calls
    with pytest.raises(gf.NotFound):
        gf.runs.create(
            "a", base="tabicl-v2", method=LORA, data=["nothing"], plan={"steps": 1}
        )


def test_a_curriculum_and_architecture_changes(fake):
    snapshot("s1")
    phases = [
        {
            "name": "signal",
            "data": ["s1"],
            "plan": {"steps": 400, "episode_sampling": {"rows": 1024}},
        },
        {"name": "mixed", "data": ["s1"], "plan": {"steps": 600}},
    ]
    architecture = [
        {
            "component": "attention.query_scale",
            "stages": ["icl"],
            "to": {"type": "gated_log_scale"},
        }
    ]
    gf.runs.create(
        "c",
        base="tabicl-v2",
        method={"type": "lora", "rank": 8, "input_adapter": True},
        phases=phases,
        plan={"learning_rate": 1e-4},
        architecture=architecture,
    )
    sent = fake.calls_to("POST", r".*/runs")[0].payload
    assert sent["phases"] == phases
    assert sent["method"] == {"type": "lora", "rank": 8, "input_adapter": True}
    assert sent["architecture"] == architecture
    assert sent["plan"] == {"learning_rate": 1e-4} and "data" not in sent


def test_the_async_client_fine_tunes_too(fake):
    async def go():
        async with gf.AsyncClient() as client:
            await client.snapshots.create(
                "t", credit(), target="defaulted", task="classification"
            )
            run = await client.runs.create(
                "a", base="tabicl-v2", method=LORA, data=["t"], plan={"steps": 10}
            )
            seen = []

            async def on_event(event):
                seen.append(event.kind)

            run = await client.runs.wait(run, on_event=on_event)
            events = [e async for e in client.runs.watch(run)]
            lineage = await client.runs.lineage(run)
            return run, events, seen, lineage

    run, events, seen, lineage = asyncio.run(go())
    assert run.state == "finished" and events[-2].kind == "published"
    assert seen == [e.kind for e in events] == [e.kind for e in lineage.events]


def test_create_uploads_a_parquet_file_a_batch_at_a_time(fake, tmp_path, monkeypatch):
    # A large file is never read whole, nor held as Parquet in memory: its
    # rows go to the service as the whole table's would.
    from generalforecast import _data

    frame = credit(40)
    frame["kind"] = pd.Categorical([["b", "a", None][i % 3] for i in range(40)])
    frame["note"] = [None if i % 4 else f"n{i}" for i in range(40)]
    path = tmp_path / "credit.parquet"
    frame.to_parquet(path, row_group_size=10)
    expected = _data.table_digest(_data.table(frame))

    def whole(path):
        raise AssertionError("the file was read whole")

    monkeypatch.setattr(_data, "_from_file", whole)
    monkeypatch.setattr(_data, "SPOOL_ROWS", 7)
    fake.chunk_bytes = 256
    snap = gf.snapshots.create("p", path, target="defaulted", task="classification")
    assert snap.state == "ready" and snap.rows == 40 and snap.digest == expected


def test_a_spooled_table_is_the_table_it_was_given(tmp_path):
    import pyarrow.parquet as pq

    from generalforecast import _data

    frame = credit(25)
    spooled = _data.spooled(frame)
    try:
        assert (spooled.rows, spooled.columns) == (25, 2)
        found = pq.read_table(pa.BufferReader(bytes(spooled.body)))
        assert found.equals(_data.normalized(_data.table(frame)))
    finally:
        spooled.close()
    empty = _data.spooled(frame.iloc[:0])
    try:
        assert empty.rows == 0 and len(empty.body) > 0
    finally:
        empty.close()


def weighted_cards(rows=40):
    table = credit(rows)
    table["wt"] = [1.0 + (i % 4) for i in range(rows)]
    return table


def test_a_snapshot_names_its_weight_column(fake):
    snap = gf.snapshots.stream(
        "cards",
        weighted_cards(),
        target="defaulted",
        task="classification",
        weight="wt",
    )
    sent = fake.calls_to("POST", r".*/snapshots")[0]
    assert sent.query["weight"] == "wt"
    assert snap.weight == "wt"
    gf.snapshots.create(
        "cards-2",
        weighted_cards(),
        target="defaulted",
        task="classification",
        weight="wt",
    )
    opened = fake.calls_to("POST", r".*/snapshots")[-1].payload
    assert opened["metadata"]["weight"] == "wt"


def test_a_weighted_run_sends_weighted_and_reads_its_plain_losses(fake):
    gf.snapshots.stream(
        "cards",
        weighted_cards(),
        target="defaulted",
        task="classification",
        weight="wt",
    )
    gf.runs.create(
        "cards", base="tabicl-v2", method=LORA, data=["cards"], plan={"steps": 10}
    )
    assert "weighted" not in fake.calls_to("POST", r".*/runs")[-1].payload
    run = gf.runs.create(
        "cards",
        base="tabicl-v2",
        method=LORA,
        data=["cards"],
        plan={"steps": 10},
        weighted=True,
    )
    assert run.weighted
    assert fake.calls_to("POST", r".*/runs")[-1].payload["weighted"] is True
    with pytest.raises(gf.InvalidInput) as error:
        gf.runs.create(
            "cards",
            base="tabicl-v2",
            method=LORA,
            data=["cards"],
            plan={"steps": 10},
            weighted="yes",
        )
    assert error.value.param == "weighted"


def test_a_run_lists_retained_steps_and_selects_one_for_a_predictor():
    from generalforecast.types import FineTuneRun

    model = "acme/cards@ft1"
    step = {"step": 180, "model": model + "@step180", "digest": "sha256:" + "c" * 64}
    published = {"model": model, "kept_step": 120, "digest": "sha256:" + "a" * 64}
    run = FineTuneRun._load(
        {"model": model, "published": {**published, "checkpoints": [step]}}
    )
    selected = run.checkpoint(180)
    assert run.checkpoints == run.published.checkpoints == (selected,)
    assert selected == run.published.checkpoint(180)
    assert selected.digest == step["digest"]
    predictor = gf.Predictor(
        "cards-180", context="sales", model=selected.model, target="price"
    )
    assert predictor.model == step["model"]
    for invalid in (100, True, 180.0):
        with pytest.raises(gf.InvalidInput, match="no checkpoint"):
            run.checkpoint(invalid)
    legacy = FineTuneRun._load({"model": model, "published": published})
    assert legacy.checkpoints == ()
    assert legacy.checkpoint(120).model == model
    pending = FineTuneRun._load({"model": model, "state": "running"})
    assert pending.checkpoints == ()
    with pytest.raises(gf.InvalidInput, match="no published checkpoints"):
        pending.checkpoint(180)


def test_a_weighted_runs_plain_losses_and_curve_load():
    from generalforecast import _ops
    from generalforecast.types import FineTuneRun, RunEvent

    run = FineTuneRun._load(
        {
            "model": "acme/cards@ft1",
            "state": "finished",
            "weighted": True,
            "published": {
                "model": "acme/cards@ft1",
                "kept_step": 20,
                "validation_loss": 0.40,
                "base_validation_loss": 0.45,
                "unweighted_validation_loss": 0.50,
                "base_unweighted_validation_loss": 0.52,
                "report": {
                    "data": {
                        "rows": 100,
                        "base": 0.45,
                        "kept": 0.40,
                        "gain": 0.05,
                        "ci95": [0.01, 0.09],
                        "metrics": {"base": {}, "kept": {}},
                        "unweighted": {
                            "base": 0.52,
                            "kept": 0.50,
                            "gain": 0.02,
                            "ci95": [-0.01, 0.05],
                        },
                    }
                },
            },
        }
    )
    assert run.weighted and run.validation_loss == 0.40
    assert run.unweighted_validation_loss == 0.50
    assert run.base_unweighted_validation_loss == 0.52
    report = run.published.report
    assert report.delta == pytest.approx(0.05)
    assert report.unweighted is not None and report.unweighted.delta == pytest.approx(
        0.02
    )
    assert report.unweighted.rows == 100
    events = [
        RunEvent(
            kind="metrics",
            body={
                "steps": 20,
                "loss": 0.6,
                "validation_loss": 0.4,
                "unweighted_validation_loss": 0.5,
            },
        )
    ]
    curved = _ops._curve(run, events)
    assert curved.curve == ((20, 0.6, 0.4),)
    assert curved.unweighted_curve == ((20, 0.5),)
    plain = FineTuneRun._load({"model": "acme/cards@ft1"})
    assert not plain.weighted and plain.unweighted_validation_loss is None


def test_a_budget_is_dollars_and_one_in_credits_or_gpu_hours_fails_locally(fake):
    snapshot()

    def create(budget):
        return gf.runs.create(
            "credit-default",
            base="tabicl-v2",
            method=LORA,
            data=["t"],
            plan={"steps": 10},
            budget=budget,
        )

    for budget, sent in (
        ({"usd": "50"}, {"usd": "50"}),
        ({"usd": 12.5}, {"usd": "12.5"}),
        (50, {"usd": "50"}),
        ("$7.25", {"usd": "7.25"}),
        ({"usd": "20.00"}, {"usd": "20"}),
    ):
        create(budget)
        assert fake.calls_to("POST", r".*/runs")[-1].payload["budget"] == sent
    made = len(fake.calls_to("POST", r".*/runs"))
    for budget in (
        {"credits": 500},
        {"gpu_hours": 2},
        {"usd": "50", "credits": 500},
        0,
        -5,
        "lots",
        {"usd": "nan"},
        True,
    ):
        with pytest.raises(gf.InvalidInput) as error:
            create(budget)
        assert (
            error.value.param == "budget" and "credits or GPU hours" in error.value.hint
        )
    assert len(fake.calls_to("POST", r".*/runs")) == made
