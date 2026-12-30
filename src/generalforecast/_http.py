# SPDX-FileCopyrightText: General Forecast, Inc.
# SPDX-License-Identifier: MIT

"""The HTTP layer: every route the SDK calls, the envelope, and the transports.

This module is the one place that knows the wire. Each route in sections 3.1
to 3.9 of the surface spec is a function below returning a `Request`; the
resources build payloads and read results, nothing else. Aligning the SDK
with a new `api/openapi.yaml` means changing this file.

Choices the spec leaves open, made here:

- A product route goes unprefixed, `/v1/contexts`, as the hosted plane
  names it: the API key implies its project, and a project the caller
  names goes in `X-GF-Project` and the envelope. A server that answers an
  unprefixed route `route not found` has only the old form,
  `/v1/projects/{project}/contexts`, as `gf serve` (gf-server, which
  routes nothing outside `/v1/projects/{project}/`) and planes from before
  unprefixed routes do; the connection names the project in the path from
  then on (`Connection.project_paths`).
- A query part is an Arrow IPC stream whose schema metadata holds the
  request envelope as JSON under `gf.request`, so one body carries both.
  It asks for an Arrow answer, which carries the predictions as rows and
  the reply envelope as JSON under `gf.result`, its result without
  `predictions`; a reply may still be JSON.
- `PUT /snapshots?digest=` with an empty body asks whether the service holds
  that snapshot (200) or not (404); the same PUT with the Arrow stream
  stores it.
- A context upload declares the table's `digest` beside `format` and
  `bytes`, the engine's `table_digest` of the table, so an unchanged table
  is answered without its bytes.
- One retry rule: an answer is retried if and only if it carries
  `Retry-After`, which the service sends exactly on its capacity answers
  (busy, starting, rate limited), whatever the method, since such an answer
  did no work. A connection that fails before an answer is retried only
  for a request that may run twice (`Request.safe`). Every try of a request
  carries the same request id, in the envelope and in `X-GF-Request-ID`.
"""

from __future__ import annotations

import asyncio
import ipaddress
import json
import logging
import os
import random
import ssl
import time
from collections.abc import AsyncIterator, Iterator, Mapping
from dataclasses import dataclass, field
from email.utils import parsedate_to_datetime
from typing import TYPE_CHECKING, Any
from urllib.parse import quote, urlsplit

from generalforecast.errors import (
    CapacityExceeded,
    Error,
    InvalidInput,
    NotFound,
    Unavailable,
    from_wire,
    upload_text,
)

if TYPE_CHECKING:
    import pyarrow as pa

API_VERSION = "gf/v1"
AUTH_STATUS = "/v1/auth/status"
DEFAULT_URL = "https://app.generalforecast.com"
ARROW = "application/vnd.apache.arrow.stream"
OCTETS = "application/octet-stream"
PARQUET = "application/vnd.apache.parquet"
MAX_RETRY_AFTER = 60.0
# The most rows one page of a context's or a run's rows holds (the contract's
# `limit` maximum).
PAGE_ROWS = 1000
MAX_REPLY_BYTES = 512 * 1024 * 1024
# The most bytes one request to the service carries (`limits.transport.bytes`):
# past it the hosted service's edge answers 413 with a page of its own before
# the service reads it, so the SDK sends nothing larger, and a table that
# large goes as an upload in resumable chunks.
MAX_BODY_BYTES = 32 * 1024 * 1024
# Where a table past what one request carries is uploaded instead.
UPLOAD_ROUTE = "POST /v1/contexts"

LOG = logging.getLogger("generalforecast.http")


# Chunk size for streaming large parallel composite upload parts off disk
# without materializing multi-hundred-MiB or multi-GiB parts in client RAM.
STREAM_PART_CHUNK_BYTES = 8 * 1024 * 1024


class ByteStream:
    """Re-iterable slice stream over a buffer or mmap for bounded-RAM HTTP uploads.

    Implements both sync (`__iter__`) and async (`__aiter__`) iteration so
    `httpx.Client` and `httpx.AsyncClient` stream multi-GiB composite parts
    directly from disk in bounded chunks without copying the whole part into RAM.
    """

    def __init__(
        self,
        source: Any,
        offset: int,
        size: int,
        chunk_size: int = STREAM_PART_CHUNK_BYTES,
    ) -> None:
        """Creates a re-iterable stream over `source[offset : offset + size]`."""
        self.source = source
        self.offset = offset
        self.size = size
        self.chunk_size = max(1, chunk_size)

    def __len__(self) -> int:
        """Total bytes this stream yields."""
        return self.size

    def iter_sync(self) -> Iterator[bytes]:
        """Yields bounded `bytes` chunks from `offset` to `offset + size`."""
        pos = self.offset
        end = self.offset + self.size
        while pos < end:
            nxt = min(pos + self.chunk_size, end)
            yield bytes(self.source[pos:nxt])
            pos = nxt

    async def iter_async(self) -> AsyncIterator[bytes]:
        """Yields bounded `bytes` chunks asynchronously for `httpx.AsyncClient`."""
        pos = self.offset
        end = self.offset + self.size
        while pos < end:
            nxt = min(pos + self.chunk_size, end)
            yield bytes(self.source[pos:nxt])
            pos = nxt

    def __iter__(self) -> Iterator[bytes]:
        """Yields bounded `bytes` chunks from `offset` to `offset + size`."""
        return self.iter_sync()

    def __aiter__(self) -> AsyncIterator[bytes]:
        """Yields bounded `bytes` chunks asynchronously."""
        return self.iter_async()


@dataclass(frozen=True)
class Request:
    """One HTTP request, before the connection's project and credential are added.

    `path` is a product route's under `/v1` when `scoped`, under
    `/v1/projects/{project}` on a server that has only that form, else
    from the server's root; `url` instead sends to another origin (a
    signed upload URL) with no credential. `payload` goes in the envelope, or as plain
    JSON when `envelope` is false; `arrow` sends a table with the envelope
    in its schema metadata; `body` sends bytes as they are.

    `request_id` is the id every try carries, a fresh one when None; a
    prediction sends a part again under its own to attach to it. With
    `retry_answers` false a capacity answer is not retried here, for a
    caller that sends something else instead, as a poll's final answer is
    followed by sending the prediction again. `raw` keeps a reply's bytes
    as they are, for a download.
    """

    method: str
    path: str
    kind: str = "project"
    name: str = "project"
    payload: Any = None
    params: Mapping[str, Any] = field(default_factory=dict)
    scoped: bool = True
    envelope: bool = True
    arrow: Any = None
    body: bytes | ByteStream | None = None
    content_type: str | None = None
    headers: Mapping[str, str] = field(default_factory=dict)
    url: str | None = None
    retry: bool | None = None
    respond_async: bool = False
    accept: frozenset[int] = frozenset()
    request_id: str | None = None
    retry_answers: bool = True
    raw: bool = False

    @property
    def safe(self) -> bool:
        """Whether a try whose connection failed, and so may have run, may be sent again."""
        if self.retry is not None:
            return self.retry
        return self.method in ("GET", "PUT", "DELETE")


@dataclass(frozen=True)
class Reply:
    """A successful answer: its status, the result, and its headers; a download's bytes as `content`."""

    status: int
    result: Any
    headers: Mapping[str, str]
    request_id: str | None = None
    table: Any = None
    content: bytes | None = None


def _segment(value: str) -> str:
    return quote(str(value), safe="@")


def _query(**params: Any) -> dict[str, Any]:
    return {key: value for key, value in params.items() if value is not None}


# The resource kind an envelope names for the caller's identity and its
# organization's routes (`auth`, `organization`): the spec's `ResourceKind`
# has no `organization`, and the plane binds these routes to this kind.
IDENTITY = "workspace"


def auth_status() -> Request:
    """Who the credential acts for, in which organization, and the sizes the service takes data in."""
    return Request("GET", AUTH_STATUS, IDENTITY, "auth", scoped=False)


def organization_plan() -> Request:
    """The organization's plan, its limits and usage, and this month's spend in dollars."""
    return Request(
        "GET", "/v1/organization/plan", IDENTITY, "organization", scoped=False
    )


def auth_logout() -> Request:
    """Revokes the key making the call."""
    return Request(
        "POST", "/v1/auth/logout", IDENTITY, "auth", payload={}, scoped=False
    )


def device_login_start(machine: str, client: str) -> Request:
    """Starts a device login (section 3.6)."""
    return Request(
        "POST",
        "/v1/device-logins",
        payload={"machine": machine, "client": client},
        scoped=False,
        envelope=False,
        retry=False,
    )


def device_login_token(device_code: str) -> Request:
    """Redeems an approved device login, once."""
    return Request(
        "POST",
        "/v1/device-logins/token",
        payload={"device_code": device_code},
        scoped=False,
        envelope=False,
        retry=False,
    )


def contexts_create(payload: Mapping[str, Any]) -> Request:
    """Creates a context from one origin (3.1)."""
    return Request("POST", "/contexts", "context", payload["name"], payload=payload)


def contexts_version(name: str, payload: Mapping[str, Any]) -> Request:
    """Opens an upload of a new version of a snapshot context."""
    return Request(
        "POST", f"/contexts/{_segment(name)}/versions", "context", name, payload=payload
    )


def contexts_bytes(name: str, version: int, offset: int, chunk: bytes) -> Request:
    """Sends one chunk of an upload when the service gave no signed URL."""
    return Request(
        "POST",
        f"/contexts/{_segment(name)}/versions/{version}/bytes",
        "context",
        name,
        params={"offset": offset},
        body=chunk,
        content_type=OCTETS,
        retry=True,
    )


def contexts_compose(name: str, version: int, parts: int) -> Request:
    """Composes parallel-uploaded GCS parts into a context version's snapshot object."""
    return Request(
        "POST",
        f"/contexts/{_segment(name)}/versions/{version}/compose",
        "context",
        name,
        payload={"parts": parts},
        retry=True,
    )


def upload_part(url: str, chunk: bytes | ByteStream) -> Request:
    """Sends one parallel composite upload part to a signed V4 PUT URL."""
    headers = (
        {"Content-Length": str(len(chunk))} if isinstance(chunk, ByteStream) else {}
    )
    return Request(
        "PUT",
        "",
        url=url,
        body=chunk,
        content_type=OCTETS,
        headers=headers,
        envelope=False,
        retry=True,
    )


def upload_chunk(url: str, chunk: bytes, offset: int, total: int) -> Request:
    """Sends one chunk to a signed resumable upload URL, without a credential.

    The session answers 308 while it waits for more, its `Range` saying
    which bytes it holds, and 200 or 201 once it holds them all.
    """
    end = offset + len(chunk) - 1
    return Request(
        "PUT",
        "",
        url=url,
        body=chunk,
        content_type=OCTETS,
        headers={"Content-Range": f"bytes {offset}-{end}/{total}"},
        envelope=False,
        accept=frozenset({308}),
    )


def upload_status(url: str, total: int) -> Request:
    """Asks a signed resumable upload URL how many bytes it holds, sending none.

    The session answers 308, its `Range` saying the bytes it holds, while
    it waits for more; 200 or 201 once it holds them all; 404 or 410 once
    it is gone.
    """
    return Request(
        "PUT",
        "",
        url=url,
        body=b"",
        content_type=OCTETS,
        headers={"Content-Range": f"bytes */{total}"},
        envelope=False,
        accept=frozenset({308}),
    )


def contexts_refresh(name: str) -> Request:
    """Imports a new version of a source snapshot context."""
    return Request(
        "POST", f"/contexts/{_segment(name)}/refresh", "context", name, payload={}
    )


def contexts_write(name: str, verb: str, payload: Mapping[str, Any]) -> Request:
    """Appends rows to, or labels rows of, an API-fed live context."""
    return Request(
        "POST",
        f"/contexts/{_segment(name)}/{verb}",
        "context",
        name,
        payload=payload,
        retry="write_id" in payload,
    )


def contexts_append_arrow(
    name: str, payload: Mapping[str, Any], rows: pa.Table
) -> Request:
    """Appends rows sent as an Arrow stream, the envelope in its metadata; safe again under its `write_id`."""
    return Request(
        "POST",
        f"/contexts/{_segment(name)}/append",
        "context",
        name,
        payload=payload,
        arrow=rows,
        retry=True,
        headers={"Accept": "application/json"},
    )


def contexts_get(name: str, version: int | None = None) -> Request:
    """Reads a context, or one of its versions."""
    return Request(
        "GET",
        f"/contexts/{_segment(name)}",
        "context",
        name,
        params=_query(version=version),
    )


def contexts_list() -> Request:
    """Lists the project's contexts."""
    return Request("GET", "/contexts", "context", "contexts")


def contexts_rows(
    name: str, *, limit: int, version: int | None, after: str | None = None
) -> Request:
    """Reads a page of a context's rows, at most `PAGE_ROWS` of them."""
    return Request(
        "GET",
        f"/contexts/{_segment(name)}/rows",
        "context",
        name,
        params=_query(limit=min(limit, PAGE_ROWS), version=version, after=after),
    )


def contexts_delete(name: str) -> Request:
    """Deletes a context; 409 while a predictor serves it."""
    return Request(
        "POST", f"/contexts/{_segment(name)}/delete", "context", name, payload={}
    )


def snapshot_probe(digest: str) -> Request:
    """Asks whether the service holds the snapshot with this digest."""
    return Request(
        "PUT",
        "/snapshots",
        "snapshot",
        "snapshots",
        params={"digest": digest},
        body=b"",
        content_type=ARROW,
    )


def snapshot_put(digest: str, body: bytes) -> Request:
    """Stores an Arrow snapshot under its digest; storing it again changes nothing."""
    return Request(
        "PUT",
        "/snapshots",
        "snapshot",
        "snapshots",
        params={"digest": digest},
        body=body,
        content_type=ARROW,
    )


def experiments_create(payload: Mapping[str, Any]) -> Request:
    """Creates an experiment and starts run 1, or with `dry_run` estimates it."""
    return Request(
        "POST",
        "/experiments",
        "experiment",
        payload.get("name") or "experiments",
        payload=payload,
        retry=bool(payload.get("dry_run")),
    )


def experiments_list(
    context: str | None = None, after: str | None = None, limit: int = 100
) -> Request:
    """Lists experiments, optionally on one context."""
    return Request(
        "GET",
        "/experiments",
        "experiment",
        "experiments",
        params=_query(context=context, after=after, limit=limit),
    )


def experiments_get(name: str, run: int | None = None) -> Request:
    """Reads an experiment with its latest run, or run `run`."""
    return Request(
        "GET",
        f"/experiments/{_segment(name)}",
        "experiment",
        name,
        params=_query(run=run),
    )


def experiments_update(name: str, payload: Mapping[str, Any]) -> Request:
    """Changes an experiment's setup; earlier runs become stale."""
    return Request(
        "POST",
        f"/experiments/{_segment(name)}/update",
        "experiment",
        name,
        payload=payload,
    )


def experiments_run(name: str, payload: Mapping[str, Any]) -> Request:
    """Starts a run of an experiment."""
    return Request(
        "POST",
        f"/experiments/{_segment(name)}/runs",
        "experiment",
        name,
        payload=payload,
    )


def experiments_cancel(name: str, run: int) -> Request:
    """Cancels a run."""
    return Request(
        "POST",
        f"/experiments/{_segment(name)}/runs/{run}/cancel",
        "experiment",
        name,
        payload={},
        retry=True,
    )


def experiments_rows(
    name: str, run: int, *, model: str | None, after: str | None
) -> Request:
    """Reads a page of a run's held-out predictions, `PAGE_ROWS` of them."""
    return Request(
        "GET",
        f"/experiments/{_segment(name)}/runs/{run}/rows",
        "experiment",
        name,
        params=_query(model=model, after=after, limit=PAGE_ROWS),
    )


def experiments_slices(name: str, run: int, *, model: str | None) -> Request:
    """Reads a run's error by slice."""
    return Request(
        "GET",
        f"/experiments/{_segment(name)}/runs/{run}/slices",
        "experiment",
        name,
        params=_query(model=model),
    )


def experiments_delete(name: str) -> Request:
    """Deletes an experiment and its runs."""
    return Request(
        "POST",
        f"/experiments/{_segment(name)}/delete",
        "experiment",
        name,
        payload={},
    )


def predictors_create(payload: Mapping[str, Any]) -> Request:
    """Creates a predictor from a spec and deploys it (3.3)."""
    return Request("POST", "/predictors", "predictor", payload["name"], payload=payload)


def predictors_update(name: str, payload: Mapping[str, Any]) -> Request:
    """Makes a revision from a partial spec and deploys it."""
    return Request(
        "POST",
        f"/predictors/{_segment(name)}/update",
        "predictor",
        name,
        payload=payload,
    )


def predictors_deploy(name: str, payload: Mapping[str, Any]) -> Request:
    """Creates, revises or leaves a predictor as the spec says; idempotent."""
    return Request(
        "POST",
        f"/predictors/{_segment(name)}/deploy",
        "predictor",
        name,
        payload=payload,
        retry=True,
    )


def predictors_get(name: str) -> Request:
    """Reads a predictor."""
    return Request("GET", f"/predictors/{_segment(name)}", "predictor", name)


def predictors_list() -> Request:
    """Lists predictors."""
    return Request("GET", "/predictors", "predictor", "predictors")


def predictors_revisions(name: str) -> Request:
    """Lists a predictor's revisions."""
    return Request("GET", f"/predictors/{_segment(name)}/revisions", "predictor", name)


def predictors_environment(name: str, env: str) -> Request:
    """Reads one environment of a predictor."""
    return Request(
        "GET",
        f"/predictors/{_segment(name)}/environments/{_segment(env)}",
        "predictor",
        name,
    )


def predictors_move(
    name: str, env: str, verb: str, payload: Mapping[str, Any]
) -> Request:
    """Promotes or rolls back an environment."""
    return Request(
        "POST",
        f"/predictors/{_segment(name)}/environments/{_segment(env)}/{verb}",
        "predictor",
        name,
        payload=payload,
        retry=True,
    )


def predictors_logs(name: str, env: str, params: Mapping[str, Any]) -> Request:
    """Reads a page of an environment's logs."""
    return Request(
        "GET",
        f"/predictors/{_segment(name)}/environments/{_segment(env)}/logs",
        "predictor",
        name,
        params=_query(**params),
    )


def predictors_delete(name: str) -> Request:
    """Deletes a predictor and its revisions."""
    return Request(
        "POST", f"/predictors/{_segment(name)}/delete", "predictor", name, payload={}
    )


def predictors_predict(
    name: str, env: str, payload: Mapping[str, Any], queries: pa.Table
) -> Request:
    """Scores one part of the queries with a predictor's `env` environment."""
    return Request(
        "POST",
        f"/predictors/{_segment(name)}/predict",
        "predictor",
        name,
        payload=payload,
        params={"env": env},
        arrow=queries,
        retry=True,
        respond_async=True,
    )


def predictors_explain(
    name: str, env: str, payload: Mapping[str, Any], queries: pa.Table
) -> Request:
    """Scores and explains one part of the queries with a predictor's `env` environment."""
    return Request(
        "POST",
        f"/predictors/{_segment(name)}/explain",
        "predictor",
        name,
        payload=payload,
        params={"env": env},
        arrow=queries,
        retry=True,
        respond_async=True,
    )


def predictors_model_card(
    name: str, env: str, payload: Mapping[str, Any]
) -> Request:
    """Builds a GF-GA2M global model card for a predictor's `env` environment."""
    return Request(
        "POST",
        f"/predictors/{_segment(name)}/model-card",
        "predictor",
        name,
        payload=payload,
        params={"env": env},
        retry=True,
    )


def predictors_batch(name: str, payload: Mapping[str, Any]) -> Request:
    """Starts a batch job of a predictor's queries; the same request id again answers the batch it made."""
    return Request(
        "POST",
        f"/predictors/{_segment(name)}/batches",
        "predictor",
        name,
        payload=payload,
        retry=True,
    )


def predictors_batches(name: str) -> Request:
    """Lists a predictor's batches, newest first."""
    return Request("GET", f"/predictors/{_segment(name)}/batches", "predictor", name)


def predictors_batch_get(name: str, batch: str) -> Request:
    """Reads a batch: its state, progress, cost, errors and results."""
    return Request(
        "GET",
        f"/predictors/{_segment(name)}/batches/{_segment(batch)}",
        "predictor",
        name,
    )


def predictors_batch_cancel(name: str, batch: str) -> Request:
    """Cancels a batch's chunks still to be answered; cancelling an ended batch changes nothing."""
    return Request(
        "POST",
        f"/predictors/{_segment(name)}/batches/{_segment(batch)}/cancel",
        "predictor",
        name,
        payload={},
        retry=True,
    )


def batch_results(url: str) -> Request:
    """Downloads one Parquet part of a done batch's answers: a service path with the credential, else as it is."""
    if url.startswith("/"):
        return Request("GET", url, "predictor", "batch", scoped=False, raw=True)
    return Request("GET", "", url=url, envelope=False, raw=True)


def predict(payload: Mapping[str, Any], queries: pa.Table) -> Request:
    """Scores one part of the queries with a model and a context by reference."""
    return Request(
        "POST",
        "/predict",
        "predictor",
        "ad-hoc",
        payload=payload,
        arrow=queries,
        retry=True,
        respond_async=True,
    )


# The seconds a poll asks the service to hold it until the prediction is
# answered (`Prefer: wait`), so the answer comes as it lands rather than at
# the next poll; under the client's timeout and the service's own limit.
POLL_WAIT_SECONDS = 25


def prediction_get(location: str) -> Request:
    """Polls a prediction the service accepted to answer later, waiting up to POLL_WAIT_SECONDS for it."""
    prediction = location.rstrip("/").rsplit("/", 1)[-1]
    return Request(
        "GET",
        f"/predictions/{_segment(prediction)}",
        "prediction",
        prediction,
        headers={"Prefer": f"wait={POLL_WAIT_SECONDS}"},
        retry_answers=False,
    )


def estimate(payload: Mapping[str, Any]) -> Request:
    """Prices calls without making them (3.4)."""
    return Request(
        "POST", "/estimate", "estimate", "estimate", payload=payload, retry=True
    )


def snapshots_open(payload: Mapping[str, Any]) -> Request:
    """Opens a resumable Parquet upload of a training snapshot (3.8b)."""
    return Request(
        "POST", "/snapshots", "snapshot", payload["name"], payload=payload, retry=True
    )


def snapshots_compose(name: str, parts: int) -> Request:
    """Composes parallel-uploaded GCS parts into the final snapshot and verifies it."""
    return Request(
        "POST",
        f"/snapshots/{_segment(name)}/compose",
        "snapshot",
        name,
        payload={"parts": parts},
        retry=True,
    )


def snapshots_bytes(name: str, chunk: bytes, offset: int, total: int) -> Request:
    """Sends one chunk of a snapshot's upload when the service gave no signed URL."""
    end = offset + len(chunk) - 1
    return Request(
        "POST",
        f"/snapshots/{_segment(name)}/bytes",
        "snapshot",
        name,
        body=chunk,
        content_type=OCTETS,
        headers={"Content-Range": f"bytes {offset}-{end}/{total}"},
        retry=True,
    )


def snapshots_stream(name: str, metadata: Mapping[str, str], body: bytes) -> Request:
    """Sends a small training snapshot as one Arrow stream, ready at once."""
    return Request(
        "POST",
        "/snapshots",
        "snapshot",
        name,
        params={"name": name, **metadata},
        body=body,
        content_type=ARROW,
        retry=True,
    )


def snapshots_get(name: str) -> Request:
    """Reads a training snapshot."""
    return Request("GET", f"/snapshots/{_segment(name)}", "snapshot", name)


def snapshots_list(tag: str | None) -> Request:
    """Lists training snapshots, or those carrying a tag."""
    return Request("GET", "/snapshots", "snapshot", "snapshots", params=_query(tag=tag))


def snapshots_tag(name: str, tags: list[str]) -> Request:
    """Replaces a snapshot's tags."""
    return Request(
        "POST",
        f"/snapshots/{_segment(name)}/update",
        "snapshot",
        name,
        payload={"tags": tags},
        retry=True,
    )


def snapshots_delete(name: str) -> Request:
    """Deletes a training snapshot; its name stays taken."""
    return Request(
        "POST", f"/snapshots/{_segment(name)}/delete", "snapshot", name, payload={}
    )


def synthetic_create(payload: Mapping[str, Any]) -> Request:
    """Generates a synthetic batch; the same batch again returns it."""
    return Request(
        "POST",
        "/snapshots/synthetic",
        "snapshot",
        payload["name"],
        payload=payload,
        retry=True,
    )


def synthetic_get(name: str) -> Request:
    """Reads a synthetic batch and its tables' states."""
    return Request("GET", f"/snapshots/synthetic/{_segment(name)}", "snapshot", name)


def runs_create(payload: Mapping[str, Any]) -> Request:
    """Starts a run of the fine-tune's next version; retried under its request id."""
    return Request("POST", "/runs", "run", payload["name"], payload=payload, retry=True)


def runs_list(params: Mapping[str, Any]) -> Request:
    """Lists runs by state, data digest or tag."""
    return Request("GET", "/runs", "run", "runs", params=_query(**params))


def runs_get(run: str) -> Request:
    """Reads a run, `NAME@ftN`, or a name's latest run."""
    return Request("GET", f"/runs/{_segment(run)}", "run", run)


def runs_lineage(run: str) -> Request:
    """Reads every event of a run, oldest first."""
    return Request("GET", f"/runs/{_segment(run)}/lineage", "run", run)


def runs_cancel(run: str, save: bool) -> Request:
    """Cancels a run; with `save` it publishes what it trained."""
    return Request(
        "POST",
        f"/runs/{_segment(run)}/cancel",
        "run",
        run,
        payload={"save": True} if save else {},
        retry=True,
    )


def sources_list() -> Request:
    """Lists sources."""
    return Request("GET", "/sources", "source", "sources")


def sources_get(name: str) -> Request:
    """Reads a source."""
    return Request("GET", f"/sources/{_segment(name)}", "source", name)


def sources_create(payload: Mapping[str, Any]) -> Request:
    """Connects a source; its secret is stored as `source-<name>`."""
    return Request("POST", "/sources", "source", payload["name"], payload=payload)


def sources_action(name: str, verb: str, payload: Mapping[str, Any]) -> Request:
    """Tests, previews or deletes a source."""
    return Request(
        "POST",
        f"/sources/{_segment(name)}/{verb}",
        "source",
        name,
        payload=payload,
        retry=verb in ("test", "preview"),
    )


def sources_tables(name: str, prefix: str | None) -> Request:
    """Lists a source's tables."""
    return Request(
        "GET",
        f"/sources/{_segment(name)}/tables",
        "source",
        name,
        params=_query(prefix=prefix),
    )


def keys_list() -> Request:
    """Lists the project's keys."""
    return Request("GET", "/keys", "api-key", "keys")


def keys_create(payload: Mapping[str, Any]) -> Request:
    """Creates a key; its token is in this reply only."""
    return Request("POST", "/keys", "api-key", "new", payload=payload)


def keys_action(key: str, verb: str) -> Request:
    """Rotates, revokes or deletes a key."""
    return Request(
        "POST", f"/keys/{_segment(key)}/{verb}", "api-key", key, payload={"id": key}
    )


def models_list(task: str | None, all: bool) -> Request:
    """Lists catalog models and the project's published fine-tune versions."""
    return Request(
        "GET",
        "/models",
        "model",
        "models",
        params=_query(task=task, all="true" if all else None),
    )


def models_get(name: str, task: str | None) -> Request:
    """Reads one model by short name or full id.

    The service reads a catalog model by its name without the owner, and
    refuses a path that holds an escaped `/`, so a full id goes without
    `general-forecast/`.
    """
    return Request(
        "GET",
        f"/models/{quote(name.removeprefix('general-forecast/'), safe='@')}",
        "model",
        name,
        params=_query(task=task),
    )


def _loopback(host: str) -> bool:
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def server(url: str) -> str:
    """A server URL checked: HTTPS, or HTTP on loopback only, with no path.

    Raises:
        InvalidInput: For any other URL, so a credential never goes in clear.
    """
    parts = urlsplit(url.strip())
    if parts.scheme not in ("https", "http") or not parts.hostname:
        raise InvalidInput(f"`{url}` is not a server URL", hint="pass https://host")
    if parts.scheme == "http" and not _loopback(parts.hostname):
        raise InvalidInput(
            f"`{url}` is plain HTTP", hint="use https://; plain HTTP is for localhost"
        )
    if parts.username or parts.password or parts.query or parts.fragment:
        raise InvalidInput(f"`{url}` must not carry credentials, a query or fragment")
    return f"{parts.scheme}://{parts.netloc}{parts.path.rstrip('/')}"


def ssl_context(trust_env: bool) -> ssl.SSLContext:
    """The trust store: the system's CA bundle and certifi's, plus any named in the environment.

    With `trust_env`, `SSL_CERT_FILE`, `REQUESTS_CA_BUNDLE` and
    `CURL_CA_BUNDLE` add their bundles, so a corporate proxy's CA works.
    """
    import certifi

    context = ssl.create_default_context()
    context.load_verify_locations(certifi.where())
    if trust_env:
        for name in ("SSL_CERT_FILE", "REQUESTS_CA_BUNDLE", "CURL_CA_BUNDLE"):
            path = os.environ.get(name)
            if path and os.path.isfile(path):
                context.load_verify_locations(path)
        directory = os.environ.get("SSL_CERT_DIR")
        if directory and os.path.isdir(directory):
            context.load_verify_locations(capath=directory)
    return context


def request_id() -> str:
    """A fresh request id."""
    return "r-" + os.urandom(16).hex()


def no_project() -> InvalidInput:
    """The refusal of a route that names its project in its path when none was named or learned."""
    return InvalidInput(
        "no project chosen",
        hint="this server names a project in each route, as gf serve does: "
        "pass project= or set GF_PROJECT",
    )


def unrouted(error: Error) -> bool:
    """Whether a refusal says the server has no such route, not that a resource is missing.

    gf-server (`gf serve`) and the plane both answer an unknown path 404
    `NotFound` with the message `route not found`.
    """
    return isinstance(error, NotFound) and error.message == "route not found"


@dataclass
class Connection:
    """Where requests go and what they carry: server, credential, project, origin.

    `project` is the project named (`project=`, `GF_PROJECT` or the
    login's), which goes in `X-GF-Project` and the envelope; None leaves it
    to the key, which implies its own. `project_paths` names it in every
    product route's path instead, for a server that has only that form.
    """

    url: str
    token: str | None
    project: str | None
    origin: str
    timeout: float = 40.0
    retries: int = 3
    trust_env: bool = True
    user_agent: str = "generalforecast-python"
    project_paths: bool = False

    def chosen(self) -> str:
        """The project a route's path names, on a server whose routes name one.

        Raises:
            InvalidInput: When no project was chosen.
        """
        if not self.project:
            raise no_project()
        return self.project

    def contexts_route(self) -> str:
        """Where a table too large for one request is uploaded instead, as this connection names it."""
        if self.project_paths:
            return f"POST /v1/projects/{self.project or '{project}'}/contexts"
        return UPLOAD_ROUTE

    def fall_back(self, request: Request, error: Error) -> bool:
        """Whether to send a product route again with its project in its path.

        True once, when the server answered the unprefixed route that it
        has no such route, as `gf serve` and planes from before unprefixed
        routes do; every product route names its project from then on.
        """
        if not request.scoped or request.url is not None or self.project_paths:
            return False
        if not unrouted(error):
            return False
        LOG.debug("%s has no unprefixed routes; naming the project in each", self.url)
        self.project_paths = True
        return True

    def prepare(
        self, request: Request, rid: str
    ) -> tuple[
        str, str, dict[str, str], bytes | ByteStream | None, dict[str, Any] | None
    ]:
        """The method, URL, headers, body and query of one try.

        The query is None when the request adds none: httpx replaces a URL's
        whole query string with `params`, even an empty one, which would drop
        the session from a signed upload URL.
        """
        headers = {
            "Accept": f"{PARQUET}, application/json"
            if request.raw
            else f"{ARROW}, application/json"
            if request.arrow is not None
            else "application/json",
            "User-Agent": self.user_agent,
            "X-GF-Origin": self.origin,
            "X-GF-Request-ID": rid,
        }
        headers.update(request.headers)
        if request.url is not None:
            url = request.url
            authorize = False
        elif request.scoped and self.project_paths:
            url = f"{self.url}/v1/projects/{_segment(self.chosen())}{request.path}"
            authorize = True
        elif request.scoped:
            url = f"{self.url}/v1{request.path}"
            authorize = True
        else:
            url = self.url + request.path
            authorize = True
        if authorize and self.token:
            headers["Authorization"] = "Bearer " + self.token
        if authorize and self.project:
            headers["X-GF-Project"] = self.project
        if request.respond_async:
            headers["Prefer"] = "respond-async"
        body: bytes | ByteStream | None = None
        if request.arrow is not None:
            from generalforecast import _data

            envelope = self.envelope(request, rid)
            body = _data.stream(request.arrow, {"gf.request": json.dumps(envelope)})
            headers["Content-Type"] = ARROW
        elif request.body is not None:
            body = request.body
            headers["Content-Type"] = request.content_type or OCTETS
        elif request.payload is not None:
            value = self.envelope(request, rid) if request.envelope else request.payload
            body = json.dumps(value, allow_nan=False, separators=(",", ":")).encode()
            headers["Content-Type"] = "application/json"
        if request.url is None and body is not None and len(body) > MAX_BODY_BYTES:
            raise body_too_large(len(body), rid, self.contexts_route())
        return request.method, url, headers, body, dict(request.params) or None

    def envelope(self, request: Request, rid: str) -> dict[str, Any]:
        """The `gf/v1` envelope around a request's payload.

        It names the project when one was named; without one the hosted
        plane takes the key's, as the spec's envelope allows.
        """
        found: dict[str, Any] = {"api_version": API_VERSION}
        if self.project:
            found["project"] = self.project
        return found | {
            "request_id": rid,
            "resource": {"kind": request.kind, "name": request.name},
            "payload": request.payload if request.payload is not None else {},
        }


def body_too_large(
    size: int | None, rid: str | None, route: str = UPLOAD_ROUTE
) -> CapacityExceeded:
    """The refusal of a request body past `MAX_BODY_BYTES`, of `size` bytes where known: what the service's front end refuses before the service reads it, with where the table goes instead in `route`."""
    sent = f"; this one is {_mib(size)}" if size else ""
    return CapacityExceeded(
        f"a request body is at most 32 MiB{sent}",
        hint=f"{upload_text(route, cli=False)}; or send fewer rows a call",
        reason="body_too_large",
        request_id=rid,
        status=413,
        limit=MAX_BODY_BYTES,
        actual=size or None,
        unit="bytes",
        upload_route=route,
        error_class="caller",
    )


def _mib(size: int) -> str:
    return f"{size / (1024 * 1024):.1f} MiB"


def front_end(headers: Mapping[str, str]) -> bool:
    """Whether an answer came from General Forecast's own front end, Google's, rather than a proxy between: its `server` says Google (`Google Frontend`, as Cloud Run's and the load balancer's 413 say it, or `gfe`), or its `via` does (`1.1 google`, the load balancer's)."""
    server = headers.get("server", "").lower()
    via = headers.get("via", "").lower()
    return "google" in server or "gfe" in server or "google" in via


def proxy_refused(size: int | None, rid: str | None) -> CapacityExceeded:
    """A 413 a proxy between the client and the service answered, which holds a body of `size` bytes to a limit of its own."""
    sent = f" of {_mib(size)}" if size else ""
    return CapacityExceeded(
        f"a proxy between this client and the service refused a request body{sent} "
        "(413), before the service saw it",
        hint="raise the proxy's body limit, or reach the service without it "
        "(HTTPS_PROXY); a large table goes as an upload in resumable chunks",
        reason="body_too_large",
        request_id=rid,
        status=413,
        actual=size or None,
        unit="bytes" if size else None,
        error_class="caller",
    )


def interpret(
    status: int,
    headers: Mapping[str, str],
    content: bytes,
    rid: str,
    sent: int | None = None,
) -> Reply:
    """A successful reply's result, or the error the reply names.

    Raises:
        Error: Of the category the error's code, or else the status, names.
    """
    kind = headers.get("content-type", "").split(";")[0].strip()
    if kind == ARROW and status < 300:
        from generalforecast import _data

        table = _data.read_stream(content)
        meta = (table.schema.metadata or {}).get(b"gf.result")
        envelope = json.loads(meta) if meta else {}
        if not isinstance(envelope, Mapping):
            envelope = {}
        echoed = envelope.get("request_id")
        return Reply(
            status,
            envelope.get("result") or {},
            headers,
            echoed if isinstance(echoed, str) else rid,
            table.replace_schema_metadata(None),
        )
    value: Any = None
    if content:
        try:
            value = json.loads(content)
        except ValueError:
            value = None
    if status == 413 and not (isinstance(value, Mapping) and "error" in value):
        # A page of the front end's own for a body past what one request
        # carries, which the service never saw, said as the service would;
        # any other is a proxy's, whose limit is its own. `sent` is the
        # body's bytes, where known.
        if front_end(headers):
            raise body_too_large(sent, rid)
        raise proxy_refused(sent, rid)
    if status >= 300 or (isinstance(value, Mapping) and "error" in value):
        error = value.get("error") if isinstance(value, Mapping) else None
        if status < 400 and not error:
            raise Unavailable(
                f"the server answered {status}, a redirect this client does not follow",
                hint="check GF_URL",
                status=status,
                request_id=rid,
            )
        echoed = value.get("request_id") if isinstance(value, Mapping) else None
        raise from_wire(error, status if status >= 400 else 500, echoed or rid)
    if isinstance(value, Mapping) and "result" in value and "api_version" in value:
        return Reply(status, value["result"], headers, value.get("request_id") or rid)
    return Reply(status, value, headers, rid)


def retry_after(headers: Mapping[str, str]) -> float | None:
    """The seconds an answer's `Retry-After` asks to wait, at most MAX_RETRY_AFTER; None without one.

    The service sends it exactly on its capacity answers, so it is also
    what says an answer may pass when its request is sent again.
    """
    raw = headers.get("retry-after", "").strip()
    if not raw:
        return None
    try:
        seconds = float(raw)
    except ValueError:
        try:
            seconds = parsedate_to_datetime(raw).timestamp() - time.time()
        except (TypeError, ValueError, IndexError, OverflowError):
            return None
    return min(max(seconds, 0.0), MAX_RETRY_AFTER)


def backoff(attempt: int) -> float:
    """The wait before trying a lost connection again: doubling from half a second, at most 8, jittered."""
    return min(0.5 * 2**attempt, 8.0) * (0.5 + random.random() / 2)


def refused(error: Error, headers: Mapping[str, str]) -> Error:
    """An error with the answer's `Retry-After` kept on it."""
    error.retry_after = retry_after(headers)
    return error


def _unreachable(error: Exception, url: str, rid: str) -> Error:
    host = urlsplit(url).netloc
    return Unavailable(
        f"could not reach {host}: {type(error).__name__}",
        hint="check the network, HTTPS_PROXY, and GF_URL; then try again",
        request_id=rid,
    )


def answer(
    request: Request,
    status: int,
    headers: Any,
    content: bytes,
    rid: str,
    sent: int | None = None,
) -> Reply:
    """A reply as a request takes it: a status it accepts as it is, a download's bytes, or `interpret`'s.

    Raises:
        Error: As `interpret`, with the answer's `Retry-After` kept on it.
    """
    if status in request.accept:
        return Reply(status, None, headers, rid)
    if request.raw and status < 300:
        return Reply(status, None, headers, rid, content=content)
    try:
        return interpret(status, headers, content, rid, sent)
    except Error as error:
        raise refused(error, headers) from None


def wait_before_retry(
    request: Request, attempt: int, retries: int, status: int, headers: Any
) -> float | None:
    """The seconds to wait before sending a refused request again, or None to answer now.

    An answer is retried if and only if it carries `Retry-After`.
    """
    if attempt >= retries or status < 400 or not request.retry_answers:
        return None
    return retry_after(headers)


class Transport:
    """Sends requests in the calling thread, retrying what the service says to retry."""

    def __init__(self, connection: Connection) -> None:
        """Opens an HTTP client that honours HTTPS_PROXY unless `trust_env` is false."""
        import httpx

        self.connection = connection
        self.closed = False
        self._client = httpx.Client(
            timeout=connection.timeout,
            verify=ssl_context(connection.trust_env),
            trust_env=connection.trust_env,
            follow_redirects=False,
        )
        self.sleep = time.sleep

    def close(self) -> None:
        """Closes the connection pool."""
        self.closed = True
        self._client.close()

    def send(self, request: Request) -> Reply:
        """Sends one request: again after a capacity answer, or a lost connection when it may run twice."""
        import httpx

        if self.closed:
            raise InvalidInput("this client is closed")
        rid = request.request_id or request_id()
        retries = self.connection.retries
        attempt = 0
        while True:
            method, url, headers, body, params = self.connection.prepare(request, rid)
            content = body.iter_sync() if isinstance(body, ByteStream) else body
            try:
                response = self._client.request(
                    method, url, headers=headers, content=content, params=params
                )
            except httpx.TransportError as error:
                LOG.debug("%s %s failed: %s", method, url, error)
                if request.safe and attempt < retries:
                    self.sleep(backoff(attempt))
                    attempt += 1
                    continue
                raise _unreachable(error, url, rid) from None
            LOG.debug("%s %s %s %s", method, url, response.status_code, rid)
            wait = wait_before_retry(
                request, attempt, retries, response.status_code, response.headers
            )
            if wait is not None:
                self.sleep(wait)
                attempt += 1
                continue
            return answer(
                request,
                response.status_code,
                response.headers,
                response.content,
                rid,
                None if body is None else len(body),
            )


class AsyncTransport:
    """Sends requests on an event loop, retrying what the service says to retry."""

    def __init__(self, connection: Connection) -> None:
        """Opens an async HTTP client that honours HTTPS_PROXY unless `trust_env` is false."""
        import httpx

        self.connection = connection
        self.closed = False
        self._client = httpx.AsyncClient(
            timeout=connection.timeout,
            verify=ssl_context(connection.trust_env),
            trust_env=connection.trust_env,
            follow_redirects=False,
        )
        self.sleep = asyncio.sleep

    async def close(self) -> None:
        """Closes the connection pool."""
        self.closed = True
        await self._client.aclose()

    async def send(self, request: Request) -> Reply:
        """Sends one request: again after a capacity answer, or a lost connection when it may run twice."""
        import httpx

        if self.closed:
            raise InvalidInput("this client is closed")
        rid = request.request_id or request_id()
        retries = self.connection.retries
        attempt = 0
        while True:
            method, url, headers, body, params = self.connection.prepare(request, rid)
            content = body.iter_async() if isinstance(body, ByteStream) else body
            try:
                response = await self._client.request(
                    method, url, headers=headers, content=content, params=params
                )
            except httpx.TransportError as error:
                if request.safe and attempt < retries:
                    await self.sleep(backoff(attempt))
                    attempt += 1
                    continue
                raise _unreachable(error, url, rid) from None
            wait = wait_before_retry(
                request, attempt, retries, response.status_code, response.headers
            )
            if wait is not None:
                await self.sleep(wait)
                attempt += 1
                continue
            return answer(
                request,
                response.status_code,
                response.headers,
                response.content,
                rid,
                None if body is None else len(body),
            )
