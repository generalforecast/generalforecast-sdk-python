# SPDX-FileCopyrightText: General Forecast, Inc.
# SPDX-License-Identifier: MIT

"""Uploads of any size: streamed, by the route the service gives, and resumed."""

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import generalforecast as gf
from generalforecast import _data, _ops, client
from tests.test_cli import gf_cli


def rows(count: int) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "id": range(count),
            "plan": [["free", "team", "pro"][i % 3] for i in range(count)],
            "spend": [i * 1.5 for i in range(count)],
        }
    )


def parquet_file(tmp_path, count: int = 2000):
    path = tmp_path / "accounts.parquet"
    pq.write_table(pa.Table.from_pandas(rows(count), preserve_index=False), path)
    return path


def starts(fake, pattern=r"/uploads/contexts/.*"):
    return [
        int(c.headers["content-range"].split()[1].split("-")[0])
        for c in fake.calls_to("PUT", pattern)
        if c.body
    ]


def test_a_digest_is_the_engines_whole_or_a_batch_at_a_time():
    table = pa.table(
        {
            "a": list(range(70_000)),
            "b": [None if i % 11 == 0 else f"k{i % 3}" for i in range(70_000)],
            "c": [i / 7 for i in range(70_000)],
        }
    )
    # gf_engine.tabular.table_digest of the same table, batches of 65,536 rows.
    engine = "sha256:1e60d268555ac7ea29396c58033d7d7a9120ce263bbcd1923ab3ebff23cb9d2e"
    assert _data.table_digest(table) == engine
    pieces = _data.Digest()
    for batch in table.to_batches(max_chunksize=9_999):
        pieces.add(_data.normalized(pa.Table.from_batches([batch])))
    assert pieces.finish() == engine and pieces.rows == 70_000


def test_a_parquet_file_goes_up_as_it_is_and_an_arrow_file_too(fake, tmp_path):
    path = parquet_file(tmp_path)
    ctx = gf.contexts.create("accounts", data=path)
    assert ctx.state == "ready" and ctx.rows == 2000
    sent = fake.calls_to("POST", r".*/contexts")[0].payload["data"]
    assert sent["format"] == "parquet" and sent["bytes"] == path.stat().st_size
    assert sent["digest"] == _data.table_digest(pq.read_table(path))
    assert fake.uploads["accounts"]["data"] == path.read_bytes()
    arrow = tmp_path / "accounts.arrow"
    with pa.ipc.new_file(arrow, pq.read_table(path).schema) as writer:
        writer.write_table(pq.read_table(path))
    gf.contexts.create("accounts-arrow", data=arrow)
    sent = fake.calls_to("POST", r".*/contexts")[1].payload["data"]
    assert sent["format"] == "arrow"
    assert fake.uploads["accounts-arrow"]["data"] == arrow.read_bytes()
    assert not list(tmp_path.glob(".*.gf-upload")), "a finished upload keeps no state"


def test_record_batches_go_up_a_batch_at_a_time(fake):
    table = pa.Table.from_pandas(rows(3000), preserve_index=False)
    batches = iter(table.to_batches(max_chunksize=700))
    ctx = gf.contexts.create("streamed", data=batches)
    assert ctx.rows == 3000
    sent = fake.calls_to("POST", r".*/contexts")[0].payload["data"]
    assert sent["format"] == "parquet" and sent["rows"] == 3000
    assert sent["digest"] == _data.table_digest(table)
    reader = pa.RecordBatchReader.from_batches(table.schema, table.to_batches(500))
    assert gf.contexts.upload("streamed", reader).unchanged


def test_a_small_upload_follows_the_single_route(fake, tmp_path):
    fake.chunk_bytes, fake.single_bytes = 512, 1 << 25
    path = parquet_file(tmp_path)
    gf.contexts.create("accounts", data=path)
    assert starts(fake) == [0]
    assert fake.calls_to("PUT", r"/uploads/.*")[0].headers["content-range"] == (
        f"bytes 0-{path.stat().st_size - 1}/{path.stat().st_size}"
    )


@pytest.mark.parametrize("signed", [True, False])
def test_a_failed_or_dropped_chunk_is_sent_again_from_what_is_held(fake, signed):
    fake.chunk_bytes, fake.signed_uploads = 1024, signed
    # The second chunk fails outright; the third is kept but its answer is lost.
    fake.chunk_failures = ["ok", "fail", "ok", "drop"]
    ctx = gf.contexts.create("accounts", data=rows(2000))
    assert ctx.state == "ready" and ctx.rows == 2000
    assert not fake.errors
    if signed:
        sent = starts(fake)
        assert sent[:4] == [0, 1024, 1024, 2048]
        asked = [
            c
            for c in fake.calls_to("PUT", r"/uploads/.*")
            if c.headers["content-range"].startswith("bytes */")
        ]
        assert len(asked) == 2
    else:
        chunks = fake.calls_to("POST", r".*/versions/1/bytes")
        sent = [int(c.query["offset"]) for c in chunks if c.body]
        assert sent[:4] == [0, 1024, 1024, 2048] and sent[4] == 3072
        assert sum(not c.body for c in chunks) == 2
    assert fake.slept.count(1.0) >= 2


def test_an_upload_cut_off_goes_on_from_what_the_service_holds_after_a_restart(
    fake, tmp_path
):
    fake.chunk_bytes = 1024
    path = parquet_file(tmp_path, 4000)
    total = path.stat().st_size
    assert total > 4 * 1024
    # Two chunks go up, then every chunk fails until the upload stops.
    fake.chunk_failures = ["ok", "ok"] + ["fail"] * _ops.CHUNK_TRIES
    with pytest.raises(gf.Internal) as error:
        gf.contexts.create("accounts", data=path)
    assert "stopped at byte 2,048" in error.value.note
    state = tmp_path / ".accounts.parquet.gf-upload"
    assert state.exists() and oct(state.stat().st_mode & 0o777) == "0o600"
    opened = len(fake.calls_to("POST", r".*/contexts"))
    # Another process, after a restart: it asks what is held and goes on.
    client.reset()
    with gf.Client() as again:
        ctx = again.contexts.upload("accounts", path)
    assert ctx.state == "ready" and ctx.rows == 4000
    assert len(fake.calls_to("POST", r".*/contexts")) == opened
    assert not fake.calls_to("POST", r".*/contexts/accounts/versions")
    resumed = starts(fake)[2 + _ops.CHUNK_TRIES :]
    assert resumed[0] == 2048 and resumed[-1] == (total - 1) // 1024 * 1024
    assert fake.uploads["accounts"]["data"] == path.read_bytes()
    assert not state.exists()


def test_a_session_gone_since_is_opened_again(fake, tmp_path):
    fake.chunk_bytes = 1024
    path = parquet_file(tmp_path, 4000)
    fake.chunk_failures = ["ok"] + ["fail"] * _ops.CHUNK_TRIES
    with pytest.raises(gf.Internal):
        gf.contexts.create("accounts", data=path)
    del fake.uploads["accounts"]
    fake.contexts["accounts"]["state"] = "failed"
    ctx = gf.contexts.upload("accounts", path)
    assert ctx.state == "ready" and ctx.version == 1
    assert len(fake.calls_to("POST", r".*/contexts/accounts/versions")) == 1


def test_gf_contexts_upload_shows_how_far_a_big_file_is(monkeypatch, fake, tmp_path):
    fake.chunk_bytes = 1024
    path = parquet_file(tmp_path, 4000)
    gf.contexts.create("accounts", data=rows(10))
    code, _, err = gf_cli(
        monkeypatch, "contexts", "upload", "accounts", str(path), terminal=True
    )
    assert code == 0
    assert "accounts.parquet  4,000 rows, 3 columns" in err
    assert "KiB of" in err and "%)" in err
    code, _, log = gf_cli(monkeypatch, "contexts", "upload", "accounts", str(path))
    assert code == 0 and log.count("Uploading") == 0  # unchanged: nothing sent


def test_an_upload_waits_while_another_of_its_context_finishes(fake):
    gf.contexts.create("accounts", data=rows(10))
    fake.busy["accounts"] = 2
    fake.slept.clear()
    ctx = gf.contexts.upload("accounts", rows(20))
    assert ctx.version == 2 and ctx.rows == 20
    assert len(fake.calls_to("POST", r".*/contexts/accounts/versions")) == 3
    assert fake.slept[:2] == [1.0, 2.0]
    fake.busy["accounts"] = _ops.BUSY_TRIES
    with pytest.raises(gf.Conflict) as error:
        gf.contexts.upload("accounts", rows(30))
    assert error.value.reason == "context_busy"


def test_a_first_upload_that_lost_the_race_to_create_uploads_a_version(fake):
    fake.raced.add("accounts")
    ctx = gf.contexts.upload("accounts", rows(20))
    assert ctx.state == "ready" and ctx.version == 1 and ctx.rows == 20
    created = fake.calls_to("POST", r".*/contexts")
    versions = fake.calls_to("POST", r".*/contexts/accounts/versions")
    assert len(created) == 1 and len(versions) == 2
    # An explicit create still refuses a name that is taken.
    fake.raced.add("other")
    with pytest.raises(gf.Conflict) as error:
        gf.contexts.create("other", data=rows(5))
    assert error.value.reason == "already_exists"


def test_one_client_sends_a_contexts_versions_one_at_a_time(fake):
    import threading

    fake.chunk_bytes = 256
    gf.contexts.create("accounts", data=rows(10))
    with gf.Client() as shared:
        failures = []

        def upload(count: int) -> None:
            try:
                shared.contexts.upload("accounts", rows(count))
            except gf.Error as error:  # pragma: no cover - the test fails on it
                failures.append(error)

        threads = [threading.Thread(target=upload, args=(100 + i,)) for i in range(4)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
    assert not failures and not fake.overlaps
    assert fake.contexts["accounts"]["versions"] == 5


def test_an_async_client_sends_a_contexts_versions_one_at_a_time(fake):
    import asyncio

    fake.chunk_bytes = 256

    async def main() -> None:
        async with gf.AsyncClient() as shared:
            await shared.contexts.create("accounts", data=rows(10))
            await asyncio.gather(
                *(shared.contexts.upload("accounts", rows(100 + i)) for i in range(3))
            )

    asyncio.run(main())
    assert not fake.overlaps and fake.contexts["accounts"]["versions"] == 4
