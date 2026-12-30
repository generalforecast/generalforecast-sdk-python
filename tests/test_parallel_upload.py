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


def test_parallel_composite_upload_streams_large_parts_past_8gib_cap() -> None:
    """Parts larger than 256 MiB stream in bounded chunks without hitting an 8 GiB cap."""

    class _VirtualBuffer:
        """Simulates a 12 GiB mmap without allocating 12 GiB in RAM."""

        def __init__(self, size: int) -> None:
            self._size = size
            self.max_slice = 0

        def __len__(self) -> int:
            return self._size

        def __getitem__(self, key: slice) -> bytes:
            start, stop, _ = key.indices(self._size)
            length = max(0, stop - start)
            self.max_slice = max(self.max_slice, length)
            return bytes([start & 0xFF]) * length

    part_size = 384 * 1024 * 1024  # 384 MiB > old 256 MiB cap (32 parts = 12 GiB)
    total_size = part_size * 32
    buf = _VirtualBuffer(total_size)
    upload = SimpleNamespace(
        label="snap-12g",
        body=buf,
        size=total_size,
        rows=10_000_000,
        columns=1_000,
        content_type="application/vnd.apache.parquet",
        format="parquet",
    )
    parts = [
        {
            "index": i,
            "offset": i * part_size,
            "size": part_size,
            "url": f"https://gcs.example/part{i}",
        }
        for i in range(32)
    ]
    gen = _ops._send(
        "snap-12g",
        upload,  # type: ignore[arg-type]
        {"parts": parts, "url": "https://gcs.example/resumable", "chunk_bytes": 64},
        0,
        lambda _off, _chunk: _http.snapshots_verify("snap-12g"),
        None,
        compose=lambda count: _http.snapshots_compose("snap-12g", count),
    )

    say = next(gen)
    assert isinstance(say, _ops.Say)
    step = next(gen)
    assert isinstance(step, _ops.Parallel)
    assert len(step.requests) == 32
    assert step.concurrency == 8

    req0 = step.requests[0]() if callable(step.requests[0]) else step.requests[0]
    assert isinstance(req0.body, _http.ByteStream)
    assert len(req0.body) == part_size
    assert req0.headers["Content-Length"] == str(part_size)
    # Streaming the first two chunks never reads more than STREAM_PART_CHUNK_BYTES at once.
    it = iter(req0.body)
    c0 = next(it)
    c1 = next(it)
    assert len(c0) == _http.STREAM_PART_CHUNK_BYTES
    assert len(c1) == _http.STREAM_PART_CHUNK_BYTES
    assert buf.max_slice == _http.STREAM_PART_CHUNK_BYTES

    # Re-iterating (e.g. on HTTP retry) yields identical bytes from the start.
    assert next(iter(req0.body)) == c0


def test_byte_stream_sync_and_async_roundtrip() -> None:
    import asyncio

    data = bytes(range(256)) * 100
    stream = _http.ByteStream(data, offset=50, size=1000, chunk_size=128)
    assert len(stream) == 1000
    assert b"".join(stream) == data[50:1050]
    # Re-iterable on retry
    assert b"".join(stream) == data[50:1050]

    async def _collect() -> bytes:
        chunks = []
        async for chunk in stream:
            chunks.append(chunk)
        return b"".join(chunks)

    assert asyncio.run(_collect()) == data[50:1050]


def test_httpx_sync_and_async_transport_stream_byte_stream() -> None:
    import asyncio

    import httpx

    payload = b"0123456789abcdef" * 64  # 1024 bytes
    stream = _http.ByteStream(payload, offset=16, size=512, chunk_size=100)
    req = _http.upload_part("https://gcs.example/part0", stream)
    seen: list[tuple[str | None, bytes]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = request.read()
        seen.append((request.headers.get("content-length"), body))
        return httpx.Response(200)

    conn = _http.Connection("https://api.example", "gf_test", "proj", "sdk")
    transport = _http.Transport(conn)
    transport._client = httpx.Client(transport=httpx.MockTransport(handler))
    try:
        reply = transport.send(req)
        assert reply.status == 200
    finally:
        transport.close()

    async def _send_async() -> None:
        atransport = _http.AsyncTransport(conn)
        atransport._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        try:
            reply = await atransport.send(req)
            assert reply.status == 200
        finally:
            await atransport.close()

    asyncio.run(_send_async())
    assert seen == [("512", payload[16:528]), ("512", payload[16:528])]
