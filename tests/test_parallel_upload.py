from __future__ import annotations

from types import SimpleNamespace

import generalforecast as gf
from generalforecast import _http, _ops


def _make_upload(body: bytes) -> SimpleNamespace:
    return SimpleNamespace(
        label="snap-1",
        body=body,
        size=len(body),
        rows=4,
        columns=2,
        content_type="application/vnd.apache.parquet",
        format="parquet",
    )


def test_parallel_composite_upload_sends_parts_and_composes() -> None:
    body = b"0123456789abcdef" * 4
    upload = _make_upload(body)
    parts = [
        {"index": 0, "offset": 0, "size": 32, "url": "https://gcs.example/part0"},
        {"index": 1, "offset": 32, "size": 32, "url": "https://gcs.example/part1"},
    ]
    gen = _ops._send(
        "snap-1",
        upload,  # type: ignore[arg-type]
        {"parts": parts, "url": "https://gcs.example/resumable", "chunk_bytes": 64},
        0,
        lambda _off, _chunk: _http.snapshots_verify("snap-1"),
        None,
        compose=lambda count: _http.snapshots_compose("snap-1", count),
    )

    say = next(gen)
    assert isinstance(say, _ops.Say)
    step = next(gen)
    assert isinstance(step, _ops.Parallel)
    assert len(step.requests) == 2
    req0 = step.requests[0]() if callable(step.requests[0]) else step.requests[0]
    req1 = step.requests[1]() if callable(step.requests[1]) else step.requests[1]
    assert req0.url == "https://gcs.example/part0"
    assert req0.body == body[:32]
    assert req1.url == "https://gcs.example/part1"
    assert req1.body == body[32:]

    compose_req = gen.send(None)
    assert isinstance(compose_req, _http.Request)
    assert compose_req.path == "/snapshots/snap-1/compose"
    assert compose_req.payload == {"parts": 2}

    try:
        gen.send({"snapshot": {"name": "snap-1"}})
    except StopIteration as stop:
        assert stop.value == {"snapshot": {"name": "snap-1"}}
    else:
        raise AssertionError("expected StopIteration")


def test_parallel_composite_upload_falls_back_to_resumable_on_error() -> None:
    body = b"abcdef0123456789"
    upload = _make_upload(body)
    parts = [
        {"index": 0, "offset": 0, "size": 8, "url": "https://gcs.example/part0"},
        {"index": 1, "offset": 8, "size": 8, "url": "https://gcs.example/part1"},
    ]
    gen = _ops._send(
        "snap-1",
        upload,  # type: ignore[arg-type]
        {"parts": parts, "url": "https://gcs.example/resumable", "chunk_bytes": 64},
        0,
        lambda _off, _chunk: _http.snapshots_verify("snap-1"),
        None,
        compose=lambda count: _http.snapshots_compose("snap-1", count),
    )

    say = next(gen)
    assert isinstance(say, _ops.Say)
    step = next(gen)
    assert isinstance(step, _ops.Parallel)
    fallback_req = gen.throw(gf.Error("transient part upload failure"))
    assert isinstance(fallback_req, _http.Request)
    assert fallback_req.url == "https://gcs.example/resumable"
    assert fallback_req.body == body
