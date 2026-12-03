# SPDX-FileCopyrightText: General Forecast, Inc.
# SPDX-License-Identifier: MIT

"""Uploads go up from a file a chunk at a time, and one cut short resumes in the next process."""

from __future__ import annotations

import tracemalloc

import numpy as np
import pyarrow as pa
import pytest

import generalforecast as gf
from generalforecast import _data, _http, _ops, _uploads
from tests.test_contexts import adult


def offsets(fake, path):
    chunks = fake.calls_to("PUT", path)
    return [
        int(c.headers["content-range"].split()[1].split("-")[0])
        for c in chunks
        if c.body
    ]


def test_an_upload_cut_short_resumes_where_the_session_holds_bytes(fake, tmp_path):
    fake.chunk_bytes, fake.cut_after = 256, 3
    rows = adult(400)
    with pytest.raises(gf.Unavailable) as error:
        gf.Client(retries=0).contexts.upload("adult", rows)
    assert error.value.message.startswith("the upload of adult stopped at byte 768 of ")
    assert error.value.hint == "upload the same rows again; it resumes at byte 768"
    assert list((tmp_path / "config" / "gf" / "uploads").iterdir())
    # Another client, as another process would be, sends only the rest.
    found = gf.Client().contexts.upload("adult", rows)
    assert found.state == "ready" and found.version == 1 and found.rows == 400
    assert len(fake.calls_to("POST", r".*/contexts")) == 1
    starts = offsets(fake, r"/uploads/contexts/adult")
    assert starts[:4] == [0, 256, 512, 768] and starts.count(0) == 1
    assert not list((tmp_path / "config" / "gf" / "uploads").iterdir())


def test_other_rows_or_a_finished_upload_start_afresh(fake):
    fake.chunk_bytes, fake.cut_after = 256, 2
    with pytest.raises(gf.Unavailable):
        gf.Client(retries=0).contexts.upload("adult", adult(400))
    # Other rows are another upload: the open one is left, and a new version opened.
    found = gf.contexts.upload("adult", adult(300))
    assert found.state == "ready" and found.rows == 300
    assert offsets(fake, r"/uploads/contexts/adult").count(0) == 2


def test_a_snapshot_upload_cut_short_resumes(fake):
    fake.chunk_bytes, fake.cut_after = 256, 2
    rows, meta = adult(400), {"target": "income", "task": "classification"}
    with pytest.raises(gf.Unavailable) as error:
        gf.Client(retries=0).snapshots.create("credit", rows, **meta)
    assert "stopped at byte 512" in error.value.message
    found = gf.snapshots.create("credit", rows, **meta)
    assert found.state == "ready"
    assert len(fake.calls_to("POST", r".*/snapshots")) == 1
    starts = offsets(fake, r"/uploads/snapshots/credit")
    assert starts.count(0) == 1 and 512 in starts


def test_one_dropped_chunk_is_sent_again_without_failing(fake):
    fake.chunk_bytes, fake.cut_after = 256, 2
    found = gf.contexts.create("adult", data=adult(400))
    assert found.state == "ready" and found.rows == 400


def test_an_upload_holds_one_chunk_of_its_parquet_in_memory(monkeypatch):
    # 2.5M random floats make about 20 MiB of Parquet that does not compress.
    table = pa.table({"x": np.random.default_rng(0).random(2_500_000)})
    chunk = 1024 * 1024
    total = 0

    def answer(request):
        nonlocal total
        if request.url is None:
            upload = {"version": 1, "url": "https://store.test/u", "chunk_bytes": chunk}
            return _http.Reply(200, {"name": "big", "state": "uploading",
                                     "version": 1, "upload": upload}, {})  # fmt: skip
        _, rest = request.headers["Content-Range"].split()[1].split("-")
        last, size = rest.split("/")
        total = int(size)
        held = int(last) + 1
        if held < total:
            return _http.Reply(308, None, {"range": f"bytes=0-{held - 1}"})
        return _http.Reply(200, None, {})

    monkeypatch.setattr(_uploads, "find", lambda name: None)
    monkeypatch.setattr(_uploads, "keep", lambda name, record: None)
    op = _ops.context_upload(_ops.State(), "big", table, wait=False)
    tracemalloc.start()
    try:
        step = next(op)
        while True:
            reply = answer(step) if isinstance(step, _http.Request) else None
            del step
            step = op.send(reply)
    except StopIteration:
        pass
    finally:
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
    assert total > 16 * chunk
    assert peak < 4 * chunk, f"the upload held {peak:,} bytes at once"


def test_a_spool_reads_back_the_parquet_it_wrote():
    table = adult(50)
    with _data.Spool(pa.Table.from_pandas(table, preserve_index=False)) as spool:
        body = spool.read(0, spool.size)
        assert len(body) == spool.size
        assert spool.read(spool.size - 4, 100) == b"PAR1"
        assert _data.read_parquet(body).num_rows == 50
    assert spool.file.closed
