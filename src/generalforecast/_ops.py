# SPDX-FileCopyrightText: General Forecast, Inc.
# SPDX-License-Identifier: MIT

"""Every operation, once, as a generator both clients drive.

An operation yields `_http.Request`s and gets their `Reply`s back, yields
`Sleep` to wait, `Exclusive` to hold a key against the client's other runs, `Say` to update the progress line, `Reached` to mark a
step done (the CLI prints a line for it), `Emit` to hand an item to an
iterator and `Notify` to call a caller's callback; it returns the result. `Client` runs the steps in the calling thread and `AsyncClient`
awaits them, so the two behave alike.
"""

from __future__ import annotations

import difflib
import json
import math
import os
import re
import socket
import time
import warnings
from collections.abc import Callable, Generator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import date, datetime, timedelta
from typing import Any

from generalforecast import _data, _http, _uploads
from generalforecast.errors import (
    AmbiguousReference,
    Conflict,
    ContextWarning,
    Error,
    InvalidInput,
    NotFound,
    Timeout,
    Unauthorized,
    Unavailable,
    Unsupported,
    failed,
)
from generalforecast.types import (
    COLUMN_TYPES,
    NAME,
    PRECISIONS,
    PREDICTOR_FIELDS,
    SOURCE_KINDS,
    STANDARD_PERMISSIONS,
    TASKS,
    Batch,
    Cells,
    Context,
    ContextUse,
    Deploy,
    Environment,
    EnvironmentFailure,
    Estimate,
    Experiment,
    FineTuneRun,
    Holdout,
    Key,
    Limits,
    Lineage,
    LogEntry,
    Logs,
    Me,
    Model,
    NewKey,
    Organization,
    Plan,
    Predictions,
    Predictor,
    PredictorInfo,
    Revision,
    Run,
    RunEvent,
    Selection,
    Slice,
    Snapshot,
    Source,
    SourceList,
    SourceTables,
    SyntheticBatch,
    Timing,
    TrainedOn,
    UploadLimits,
    WriteReceipt,
    instant,
    load,
    loads,
    ref_of,
    spec_json,
)


@dataclass(frozen=True)
class Parallel:
    """Execute independent HTTP requests concurrently (e.g. GCS composite upload parts)."""

    requests: tuple[_http.Request | Callable[[], _http.Request], ...]
    concurrency: int = 8


@dataclass(frozen=True)
class Sleep:
    """Wait this many seconds."""

    seconds: float


@dataclass(frozen=True)
class Say:
    """Show this on the progress line, or clear it with None.

    The text starts with its verb, `Running run 1 ...`. `log` is what a
    log that keeps one line per verb shows instead, when the text changes
    as the work goes on.
    """

    text: str | None
    log: str | None = None


@dataclass(frozen=True)
class Reached:
    """A step of the operation is done, such as an experiment created before its run is waited for."""

    value: Any


@dataclass(frozen=True)
class Emit:
    """Hand this item to the caller's iterator."""

    item: Any


@dataclass(frozen=True)
class Exclusive:
    """Take `key` for this run alone, waiting while another run of the client holds it; with `release`, let it go.

    A run lets go of what it holds when it ends, however it ends.
    """

    key: str
    release: bool = False


@dataclass(frozen=True)
class Notify:
    """Call the caller's callback with this value."""

    callback: Callable[[Any], Any]
    value: Any


@dataclass
class State:
    """What a client remembers between calls: snapshots it knows the service holds, and the sizes it takes data in."""

    snapshots: set[str] = field(default_factory=set)
    limits: UploadLimits | None = None
    # The server and project requests go to, which an upload's kept session names.
    where: Callable[[], str] = lambda: ""


Op = Generator[Any, Any, Any]

UNSET: Any = type("Unset", (), {"__repr__": lambda self: "UNSET"})()
"""Marks an argument left out, so `None` can mean clear."""

POLL_FIRST = 1.0
POLL_MAX = 5.0


def _poll(attempt: int, poll: float | None = None, scale: float = 1.0) -> float:
    """Seconds before the next check: `poll`, or from 1s rising to 5s, times `scale`, when it is None."""
    if poll is not None:
        return poll
    return min(POLL_FIRST * 1.5**attempt, POLL_MAX) * scale


def name_of(value: Any, what: str) -> str:
    """The name a reference stands for, without a pinned version."""
    return split_ref(value, what)[0]


def split_ref(value: Any, what: str = "context") -> tuple[str, int | None]:
    """A reference's name and pinned version: `"adult@2"` is `("adult", 2)`."""
    if isinstance(value, Context):
        return value.name, value.version
    text = ref_of(value, what)
    name, sep, version = text.partition("@")
    if not sep:
        return name, None
    if not version.isdigit():
        raise InvalidInput(
            f"`{text}` pins no version",
            hint=f'write "{name}@2" for version 2, or "{name}" for the latest',
            param=what,
        )
    return name, int(version)


def _checked_name(name: str, what: str) -> str:
    if not isinstance(name, str) or not NAME.match(name):
        raise InvalidInput(
            f"`{name}` is not a {what} name",
            hint="start with a letter, then lowercase letters, digits and hyphens, at most 64",
            param="name",
        )
    return name


def _duration(value: str | timedelta | None, what: str) -> float | None:
    if value is None:
        return None
    if isinstance(value, timedelta):
        return value.total_seconds()
    found = re.fullmatch(r"\s*(\d+(?:\.\d+)?)\s*([smhd])\s*", str(value))
    if found is None:
        raise InvalidInput(
            f"`{value}` is not a duration", hint="write 30s, 15m, 1h or 90d", param=what
        )
    unit = {"s": 1, "m": 60, "h": 3600, "d": 86400}[found[2]]
    return float(found[1]) * unit


def _jsonable(value: Any) -> Any:
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    if isinstance(value, timedelta):
        return value.total_seconds()
    if isinstance(value, bytes):
        return value.decode("utf-8", "replace")
    if isinstance(value, Mapping):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if hasattr(value, "item") and not isinstance(value, (str, int, float, bool)):
        return _jsonable(value.item())
    return value


def _suggest(word: str, options: Sequence[str]) -> str | None:
    close = difflib.get_close_matches(word, list(options), n=1)
    return f"a similar name exists: `{close[0]}`" if close else None


def _machine() -> str:
    return (socket.gethostname().split(".")[0] or "unknown").lower()[:48]


def _not_done(what: str, timeout: float | None, hint: str) -> Timeout:
    shown = f" after {timeout:g}s" if timeout is not None else ""
    return Timeout(f"{what} is still going{shown}", hint=hint)


def _checked_poll(poll: float | None) -> float | None:
    """A wait's `poll`, checked before the wait starts."""
    if poll is not None and (
        isinstance(poll, bool)
        or not isinstance(poll, (int, float))
        or not 0 < poll <= 3600
    ):
        raise InvalidInput(
            "poll is the seconds between checks, more than 0 and at most 3600",
            param="poll",
        )
    return poll


def _deadline(timeout: float | None, poll: float | None = None) -> float | None:
    """When a wait gives up; checks its `poll` before the wait starts."""
    _checked_poll(poll)
    return None if timeout is None else time.monotonic() + timeout


def _past(deadline: float | None) -> bool:
    return deadline is not None and time.monotonic() >= deadline


def whoami(server: str, plan: bool = False) -> Op:
    """Who the credential acts for; with `plan`, its organization's plan beside, where the server has plans."""
    reply = yield _http.auth_status()
    me = me_of(reply.result or {}, server)
    if not plan:
        return me
    try:
        found = yield from organization_plan()
    except (NotFound, Unsupported, Unauthorized):
        # A server from before plans answers 404, `gf serve` 501, and a key
        # without the organization's permission 403: who it acts for still reads.
        return me
    return replace(me, plan=found)


def organization_plan() -> Op:
    """The organization's plan, its limits and what is used of them, and this month's spend."""
    reply = yield _http.organization_plan()
    return load(Plan, reply.result or {})


def upload_limits(state: State) -> Op:
    """The sizes the service takes data in, as `auth.status` says them; asked once a client."""
    if state.limits is None:
        reply = yield _http.auth_status()
        state.limits = load(UploadLimits, reply.result["limits"])
    return state.limits


def organization_of(result: Mapping[str, Any]) -> Organization | None:
    """The organization an auth status or a device login's token names.

    `organization`, `{id, name}` (or `display_name`, as gfi#1009 first
    named it); from a plane before it, its old name `workspace`.
    """
    found = (
        result["organization"] if "organization" in result else result.get("workspace")
    )
    if not isinstance(found, Mapping) or not found.get("id"):
        return None
    name = found.get("name") or found.get("display_name") or found["id"]
    return Organization(str(found["id"]), str(name))


def me_of(result: Mapping[str, Any], server: str, expires: Any = None) -> Me:
    """A `Me` from an auth status or a device login's token reply."""
    principal = result.get("principal") or {}
    key = result.get("key") or {}
    project = result.get("project") or key.get("project") or principal.get("project")
    found = load(Key, key) if key else None
    token_expires = instant(expires) if expires is not None else None
    if token_expires is None and key.get("ephemeral"):
        token_expires = found.expires if found else None
    url = result.get("url") or (
        f"{server}/?project={project}" if project else server + "/"
    )
    limits = result.get("limits")
    return Me(
        email=result.get("email"),
        organization=organization_of(result),
        project=project,
        key=found,
        token_expires=token_expires,
        url=url,
        trains=result.get("trains"),
        limits=load(UploadLimits, limits) if isinstance(limits, Mapping) else None,
    )


def device_login(client: str) -> Op:
    """Runs the device flow (3.6) for a `"cli"` or `"notebook"` client; returns the token reply.

    Reaches the grant, with `verification_uri`, `verification_uri_complete`
    and `user_code`, before it waits, so the caller can show them.

    Raises:
        Timeout: When the code expires before it is approved.
        Unauthorized: When the login is denied in the browser.
    """
    reply = yield _http.device_login_start(_machine(), client)
    grant = reply.result or {}
    for key in ("device_code", "user_code", "verification_uri"):
        if not isinstance(grant.get(key), str):
            raise InvalidInput("the server's device login is incomplete")
    yield Reached(grant)
    interval = float(grant.get("interval") or 5)
    deadline = time.monotonic() + float(grant.get("expires_in") or 600)
    expired = Timeout(
        "the login code expired", hint="run gf.login() again, or pass key="
    )
    while True:
        if time.monotonic() >= deadline:
            raise expired
        yield Say("Waiting for approval")
        yield Sleep(interval)
        try:
            reply = yield _http.device_login_token(grant["device_code"])
        except Error as error:
            if error.reason == "authorization_pending":
                continue
            if error.reason == "slow_down":
                interval = min(interval + 5, 60)
                continue
            if error.reason == "expired_token":
                raise expired from None
            raise
        return reply.result or {}


def _source_payload(source: Any, table: str | None, sql: str | None) -> dict[str, Any]:
    if (table is None) == (sql is None):
        raise InvalidInput(
            "a context from a source reads one table= or one sql=",
            hint='pass table="dataset.table" or sql="select ..."',
        )
    out = {"source": name_of(source, "source")}
    out["table" if table is not None else "sql"] = table if table is not None else sql
    return out


def _types(columns: Mapping[str, str], what: str) -> dict[str, str]:
    out = {}
    for column, kind in columns.items():
        if kind not in COLUMN_TYPES:
            raise InvalidInput(
                f"`{kind}` is not a column type for `{column}`",
                hint="types are " + ", ".join(COLUMN_TYPES),
                param=what,
            )
        out[str(column)] = kind
    return out


def context_create(
    state: State,
    name: str,
    *,
    data: Any = None,
    source: Any = None,
    table: str | None = None,
    sql: str | None = None,
    live: bool = False,
    columns: Mapping[str, str] | None = None,
    targets: Sequence[str] = (),
    id: str | None = None,
    time: str | None = None,
    freshness: str | timedelta = "15m",
    wait: bool = True,
    poll: float | None = None,
) -> Op:
    """Creates a context from exactly one origin (1.2)."""
    _checked_name(name, "context")
    if isinstance(targets, str):
        targets = [targets]
    if data is not None and source is not None:
        raise InvalidInput(
            "a context has one origin: pass data= or source=, not both",
            hint="upload the rows with data=, or import them with source=",
        )
    if source is not None:
        if columns is not None or targets:
            raise InvalidInput(
                "columns= and targets= are for live contexts fed through the API",
                hint="a source's columns come from its table",
            )
        payload: dict[str, Any] = {
            "name": name,
            "kind": "live" if live else "snapshot",
            "source": _source_payload(source, table, sql),
            "id": id,
            "time": time,
        }
        if live:
            seconds = _duration(freshness, "freshness") or 0
            if not 60 <= seconds <= 86400:
                raise InvalidInput("freshness is between 1m and 24h", param="freshness")
            payload["freshness_seconds"] = seconds
        reply = yield _http.contexts_create(payload)
        found = load(Context, reply.result)
        verb = "Reading" if live else "Importing"
        return (yield from _settle(found, wait, verb, poll))
    if table is not None or sql is not None:
        raise InvalidInput(
            "table= and sql= read from a source", hint="pass source= with them"
        )
    if live:
        rows = _data.table(data) if data is not None else None
        if columns is None and rows is None:
            raise InvalidInput(
                "a live context fed through the API declares its columns",
                hint='pass columns={"plan": "category", ...}, or data= to infer them',
            )
        declared = (
            _types(columns, "columns")
            if columns is not None
            else _data.column_types(rows)  # type: ignore[arg-type]
        )
        for target in targets:
            if target not in declared:
                raise InvalidInput(
                    f"the target `{target}` is not one of the columns", param="targets"
                )
        reply = yield _http.contexts_create(
            {
                "name": name,
                "kind": "live",
                "columns": declared,
                "id": id,
                "time": time,
                "targets": list(targets),
            }
        )
        found = load(Context, reply.result)
        if rows is not None and rows.num_rows:
            yield from _append(state, name, rows, None)
            reply = yield _http.contexts_get(name)
            found = load(Context, reply.result)
        return found
    if data is None:
        raise InvalidInput(
            "a context needs an origin",
            hint="pass data= to upload rows, source= with table= or sql= to "
            "import them, or live=True with columns=",
        )
    if targets:
        raise InvalidInput("targets= is for live contexts fed through the API")
    payload: dict[str, Any] = {"name": name, "kind": "snapshot", "id": id, "time": time}
    if columns is not None:
        payload["columns"] = _types(columns, "columns")

    def opened(spec: dict[str, Any]) -> Op:
        return (
            yield from _opening(
                name, lambda: _http.contexts_create({**payload, "data": spec})
            )
        )

    return (yield from _one_upload(state, name, data, opened, wait, poll))


# How many times an upload is opened while another upload of its context is
# finishing (409 `context_busy`), waiting as a failed chunk does between.
BUSY_TRIES = 8


def _opening(name: str, request: Callable[[], _http.Request]) -> Op:
    """Sends the request that opens an upload; again, after a wait, while another upload of the context is finishing.

    Raises:
        Conflict: `context_busy` still after BUSY_TRIES tries, or any other conflict.
    """
    tries = 0
    while True:
        try:
            return (yield request())
        except Conflict as error:
            tries += 1
            if error.reason != "context_busy" or tries >= BUSY_TRIES:
                raise
            yield Say(f"Waiting for another upload of {name} to finish")
            yield Sleep(_chunk_wait(tries))


def _one_upload(
    state: State,
    name: str,
    data: Any,
    opened: Callable[[dict[str, Any]], Op],
    wait: bool,
    poll: float | None,
) -> Op:
    """Uploads a version and waits for it, holding the context against the client's other uploads of it.

    The service takes one upload of a context at a time: another one sent
    while it is open is refused (`context_busy`) or replaces it. So one
    client sends a context's versions one at a time: another thread's or
    task's upload of it waits until this one is ready.
    """
    key = f"context {name}"
    yield Exclusive(key)
    try:
        found = yield from _uploaded(state, name, data, opened)
        found = yield from _settle(found, wait, poll=poll)
    except Error:
        yield Exclusive(key, release=True)
        raise
    yield Exclusive(key, release=True)
    return found


# How many times in a row a chunk may fail, or add nothing to what the
# service holds, before the upload stops; the waits between double from a
# second to CHUNK_WAIT_MOST, about five minutes in all.
CHUNK_TRIES = 10
CHUNK_WAIT_MOST = 60.0


def _chunk_wait(failures: int) -> float:
    return min(2.0 ** (failures - 1), CHUNK_WAIT_MOST)


def _uploaded(
    state: State,
    name: str,
    data: Any,
    opened: Callable[[dict[str, Any]], Op],
) -> Op:
    """Uploads rows as a context's version: opens the upload, unless an earlier run's session goes on, and sends its bytes.

    `opened` opens the upload from its announcement and returns the reply.
    Rows equal to the latest version's send no bytes (`unchanged`).
    """
    upload = _uploads.prepare(data)
    upload.label = upload.file or name
    try:
        return (yield from _upload_version(state, name, upload, opened))
    finally:
        upload.close()


def _upload_version(
    state: State,
    name: str,
    upload: _uploads.Upload,
    opened: Callable[[dict[str, Any]], Op],
) -> Op:
    where = state.where()
    target = _uploads.saved(upload, where, name)
    held = 0
    if target is not None:
        found_held = yield from _ask_held(name, target, upload.size, quiet=True)
        if found_held is None:
            _uploads.forget(upload)
            target = None
        else:
            held = found_held
            yield Say(
                f"Resuming {upload.label}  {_data.size(held)} of "
                f"{_data.size(upload.size)} held",
                log=f"Resuming {upload.label}",
            )
    if target is None:
        reply = yield from opened(upload.announcement())
        found = load(Context, reply.result)
        opening = reply.result.get("upload") if reply.result else None
        if found.unchanged or not isinstance(opening, Mapping):
            return found
        # Chunks of the size the upload names, else the service's own: never
        # the whole file in one request.
        chunk = opening.get("chunk_bytes")
        if not chunk:
            chunk = (yield from upload_limits(state)).chunk_bytes
        target = {
            "version": int(opening.get("version") or found.version or 1),
            "url": opening.get("url"),
            "chunk_bytes": int(chunk),
            "route": opening.get("route") or "resumable",
        }
        if opening.get("parts"):
            target["parts"] = opening["parts"]
        _uploads.save(upload, where, name, target)
    sent = yield from _send(
        name,
        upload,
        target,
        held,
        _plane_chunk(name, target),
        lambda: _ask_held(name, target, upload.size),
        compose=lambda count: _http.contexts_compose(
            name, int(target["version"]), count
        ),
    )
    if isinstance(sent, Mapping) and sent.get("state") == "ready":
        _uploads.forget(upload)
        return load(Context, sent)
    reply = yield _http.contexts_get(name)
    found = load(Context, reply.result)
    if not sent and found.version != target["version"]:
        # The session ended before the service said it held every byte, and
        # no version came of it.
        _uploads.forget(upload)
        raise Unavailable(
            f"the upload of {name} ended before every byte arrived",
            hint="run it again",
        )
    _uploads.forget(upload)
    return replace(found, state="uploading" if found.state == "ready" else found.state)


def _plane_chunk(
    name: str, target: Mapping[str, Any]
) -> Callable[[int, bytes], _http.Request]:
    version = int(target["version"])
    return lambda offset, piece: _http.contexts_bytes(name, version, offset, piece)


def _ask_held(
    name: str, target: Mapping[str, Any], total: int, *, quiet: bool = False
) -> Op:
    """The bytes the service holds of an open upload; None when its session is gone, or, with `quiet`, cannot be asked."""
    url = target.get("url")
    try:
        if url:
            reply = yield _http.upload_status(url, total)
        else:
            reply = yield _plane_chunk(name, target)(0, b"")
    except Error as error:
        if quiet or error.status in (404, 410):
            return None
        raise
    return _held(reply, total)


def _held(reply: _http.Reply, total: int) -> int:
    """The bytes of an upload the service holds once it answered a chunk.

    A resumable session's 308 says them in its `Range`, `bytes=0-<last>`, and
    holds none without one; the plane's bytes route answers `received`; a
    session's 200 or 201 holds them all.
    """
    if reply.status == 308:
        found = re.fullmatch(r"bytes=0-(\d+)", reply.headers.get("range", "").strip())
        return int(found[1]) + 1 if found else 0
    received = (reply.result or {}).get("received")
    return received if isinstance(received, int) else total


def _retried(error: Error) -> bool:
    """Whether a chunk's failure may pass when it is sent again: a lost connection, a 5xx, 408 or 429, or a refusal saying what is held."""
    status = error.status
    return (
        status is None
        or status >= 500
        or status in (408, 429)
        or isinstance(error.actual, int)
    )


def _send(
    name: str,
    upload: _uploads.Upload,
    target: Mapping[str, Any],
    held: int,
    plane: Callable[[int, bytes], _http.Request],
    ask: Callable[[], Op] | None,
    compose: Callable[[int], _http.Request] | None = None,
) -> Op:
    """Sends an upload's bytes from `held` on, by the route the service gave.

    When the service supplies signed parallel composite upload `parts` and
    `compose` is given (and `held == 0`), uploads all parts concurrently via
    `Parallel` and triggers server-side GCS compose + fast verification.
    Falls back seamlessly to sequential resumable upload if parallel upload
    is unavailable or fails.
    """
    url = target.get("url")
    total = upload.size
    chunk = total if target.get("route") == "single" else int(target["chunk_bytes"])
    offset, failures = held, 0
    first = (
        f"Uploading {upload.label}  {upload.rows:,} rows, {upload.columns:,} columns, "
        f"{_data.size(total)}"
    )
    yield Say(first, log=first)
    parts = target.get("parts")
    max_part = (
        max((int(part["size"]) for part in parts), default=0)
        if isinstance(parts, list) and parts
        else 0
    )
    if (
        held == 0
        and compose is not None
        and isinstance(parts, list)
        and len(parts) >= 2
        and max_part > 0
    ):
        reqs = tuple(
            (
                lambda u=part["url"], o=int(part["offset"]), s=int(part["size"]): (
                    _http.upload_part(
                        u,
                        _http.ByteStream(upload.body, o, s)
                        if s > _http.STREAM_PART_CHUNK_BYTES
                        else bytes(upload.body[o : o + s]),
                    )
                )
            )
            for part in parts
        )
        concurrency = max(1, min(8, len(reqs)))
        try:
            yield Parallel(reqs, concurrency=concurrency)
        except Error:
            # Fall back to single-stream resumable upload URL if parallel part upload fails.
            if not url:
                raise
        else:
            # Do not fall back to the if_generation_match=0 resumable URL after compose:
            # compose may have already created the target object in GCS, so re-uploading
            # the entire file would fail with 412 Precondition Failed on the final chunk.
            reply = yield compose(len(reqs))
            return getattr(reply, "result", reply)
    while offset < total:
        if offset:
            yield Say(
                f"Uploading {upload.label}  {_data.size(offset)} of {_data.size(total)} "
                f"({100 * offset // total}%)",
                log=first,
            )
        piece = bytes(upload.body[offset : offset + chunk])
        try:
            reply = yield (
                _http.upload_chunk(url, piece, offset, total)
                if url
                else plane(offset, piece)
            )
            now = _held(reply, total)
        except Error as error:
            if not _retried(error) or failures + 1 >= CHUNK_TRIES:
                stopped = (
                    f"the upload of {name} stopped at byte {offset:,} of {total:,}"
                )
                error.note = f"{error.note}; {stopped}" if error.note else stopped
                raise
            failures += 1
            yield Sleep(_chunk_wait(failures))
            now = offset
            if isinstance(error.actual, int) and error.status and error.status < 500:
                now = error.actual
            elif ask is not None:
                try:
                    asked = yield from ask()
                except Error:
                    continue
                if asked is None:
                    return False
                now = asked
            offset = min(now, total)
            continue
        if now <= offset:
            failures += 1
            if failures >= CHUNK_TRIES:
                raise Unavailable(
                    f"the upload of {name} stopped at byte {offset:,} of {total:,}",
                    hint="run it again to go on from there",
                )
            yield Sleep(_chunk_wait(failures))
        else:
            failures = 0
        offset = min(now, total)
    return True


def _settle(
    found: Context, wait: bool, verb: str = "Importing", poll: float | None = None
) -> Op:
    """Polls a context until it is ready, every `poll` seconds, or raises when it failed.

    While the service imports it, the progress line says `verb` (`Importing`,
    `Refreshing`, or `Reading` for a live context's first read) and the rows
    read so far.
    """
    _checked_poll(poll)
    if not wait:
        return found
    attempt = 0
    while found.state not in ("ready", "failed"):
        if found.state == "importing" and found.source is not None:
            text = f"{verb} {found.name} from {found.source.source}"
            read = f"  {found.rows:,} rows" if found.rows else ""
            yield Say(text + read, log=text)
        else:
            yield Say(f"Verifying {found.name}")
        yield Sleep(_poll(attempt, poll))
        attempt += 1
        reply = yield _http.contexts_get(found.name)
        unchanged = found.unchanged
        found = load(Context, reply.result)
        if unchanged:
            found = replace(found, unchanged=True)
    if found.state == "failed":
        raise failed(f"context {found.name} failed", found.error, code="ContextFailed")
    return found


def context_upload(
    state: State,
    context: Any,
    data: Any,
    *,
    wait: bool = True,
    poll: float | None = None,
) -> Op:
    """Uploads a new version of a snapshot context, unless its rows are unchanged.

    A context of that name that does not exist yet is created from the
    rows, as version 1, so one call serves a first run and every later one.
    The rows go up as `_uploads.prepare` makes them, by the route the
    service gives, and an upload of a file cut off before goes on from what
    the service holds.
    """
    name = name_of(context, "context")

    def opened(spec: dict[str, Any]) -> Op:
        def version() -> _http.Request:
            return _http.contexts_version(name, {"data": spec})

        def create() -> _http.Request:
            return _http.contexts_create(
                {"name": name, "kind": "snapshot", "data": spec}
            )

        try:
            return (yield from _opening(name, version))
        except NotFound:
            _checked_name(name, "context")
        try:
            return (yield from _opening(name, create))
        except Conflict as error:
            # Another first upload created it meanwhile: this one is a version.
            if error.reason != "already_exists":
                raise
        return (yield from _opening(name, version))

    return (yield from _one_upload(state, name, data, opened, wait, poll))


def context_refresh(
    context: Any, *, wait: bool = True, poll: float | None = None
) -> Op:
    """Imports a new version of a source snapshot context."""
    name = name_of(context, "context")
    reply = yield _http.contexts_refresh(name)
    return (yield from _settle(load(Context, reply.result), wait, "Refreshing", poll))


JSON_PART_VALUES = 60_000
# The room a write's envelope takes in its request body beside its items.
ENVELOPE_BYTES = 4096
# The rows or labels one write to a live context carries at most, as the contract has it.
WRITE_ITEMS = 10_000


def json_parts(
    items: list[Any], max_bytes: int, most: int | None = None
) -> list[list[Any]]:
    """Items in parts of at most `max_bytes` and the JSON values bound (3.10), and at most `most` a part."""
    parts: list[list[Any]] = []
    current: list[Any] = []
    size = values = 0
    for item in items:
        encoded = len(json.dumps(item, separators=(",", ":")))
        count = len(item) + 1 if isinstance(item, Mapping) else 1
        full = most is not None and len(current) == most
        if current and (
            full or size + encoded > max_bytes or values + count > JSON_PART_VALUES
        ):
            parts.append(current)
            current, size, values = [], 0, 0
        current.append(item)
        size += encoded + 1
        values += count
    if current or not parts:
        parts.append(current)
    return parts


def _write(
    state: State,
    name: str,
    verb: str,
    items: list[Any],
    key: str | None,
    extra: Mapping[str, Any],
) -> Op:
    field_name = "rows" if verb == "append" else "labels"
    if not items:
        raise InvalidInput(f"there are no {field_name} to {verb}", param="data")
    base = key or f"{verb}-{os.urandom(8).hex()}"
    limits = yield from upload_limits(state)
    parts = json_parts(items, limits.request_bytes - ENVELOPE_BYTES, WRITE_ITEMS)
    total = sequence = 0
    for index, part in enumerate(parts):
        write_id = base if len(parts) == 1 else f"{base}-{index + 1}"
        reply = yield _http.contexts_write(
            name, verb, {"write_id": write_id, **extra, field_name: part}
        )
        result = reply.result or {}
        total += int(result.get("rows") or len(part))
        sequence = int(result.get("sequence") or sequence)
    return WriteReceipt(name, total, base, sequence)


def _append(state: State, name: str, data: Any, key: str | None) -> Op:
    """Appends rows as Arrow streams of at most WRITE_ITEMS rows and one request's bytes each.

    Each part is a write of its own id, `key` or a fresh one, numbered
    when there are several, so sending a part again adds its rows once.
    """
    rows = _data.normalized(_data.table(data))
    if not rows.num_rows:
        raise InvalidInput("there are no rows to append", param="data")
    base = key or f"append-{os.urandom(8).hex()}"
    limits = yield from upload_limits(state)
    parts = _data.split(
        rows, max_bytes=limits.snapshot_bytes - ENVELOPE_BYTES, max_rows=WRITE_ITEMS
    )
    total = sequence = 0
    for index, part in enumerate(parts):
        write_id = base if len(parts) == 1 else f"{base}-{index + 1}"
        if len(parts) > 1:
            yield Say(f"Appending to {name}  part {index + 1} of {len(parts)}")
        reply = yield _http.contexts_append_arrow(name, {"write_id": write_id}, part)
        result = reply.result or {}
        total += int(result.get("rows") or part.num_rows)
        sequence = int(result.get("sequence") or sequence)
    return WriteReceipt(name, total, base, sequence)


def context_append(
    state: State, context: Any, data: Any, *, idempotency_key: str | None = None
) -> Op:
    """Appends rows to an API-fed live context, sent as Arrow."""
    name = name_of(context, "context")
    return (yield from _append(state, name, data, idempotency_key))


def context_label(
    state: State,
    context: Any,
    data: Any,
    *,
    target: str,
    idempotency_key: str | None = None,
) -> Op:
    """Fills `target` for rows already in a live context, matched by its id column."""
    name = name_of(context, "context")
    reply = yield _http.contexts_get(name)
    found = load(Context, reply.result)
    if not found.id:
        raise InvalidInput(
            f"the context {name} declares no id column, so rows cannot be labeled",
            hint="create it with id= naming the column rows are matched on",
        )
    rows = _data.table(data)
    for column in (found.id, target):
        if column not in rows.column_names:
            raise InvalidInput(f"the labels have no column `{column}`", param="data")
    labels = [
        {"id": _jsonable(i), "value": _jsonable(v)}
        for i, v in zip(
            rows.column(found.id).to_pylist(),
            rows.column(target).to_pylist(),
            strict=True,
        )
    ]
    return (
        yield from _write(
            state, name, "label", labels, idempotency_key, {"target": target}
        )
    )


def context_get(context: Any, *, version: int | None = None) -> Op:
    """Reads a context, its latest version or the one pinned."""
    name, pinned = split_ref(context)
    reply = yield _http.contexts_get(name, version if version is not None else pinned)
    return load(Context, reply.result)


def context_list() -> Op:
    """Lists the project's contexts."""
    reply = yield _http.contexts_list()
    return loads(Context, (reply.result or {}).get("contexts"))


def context_rows(context: Any, *, limit: int = 20, version: int | None = None) -> Op:
    """The first `limit` rows of a context."""
    name, pinned = split_ref(context)
    version = version if version is not None else pinned
    columns: Any = None
    rows: list[Any] = []
    after = None
    while len(rows) < limit:
        reply = yield _http.contexts_rows(
            name, limit=limit - len(rows), version=version, after=after
        )
        result = reply.result or {}
        columns = columns or result.get("columns")
        rows += list(result.get("rows") or ())
        after = result.get("next")
        if not after or not result.get("rows"):
            break
    return _data.frame(columns, rows[:limit])


def context_delete(context: Any) -> Op:
    """Deletes a context."""
    yield _http.contexts_delete(name_of(context, "context"))


def holdout_json(holdout: Any, time: str | None) -> dict[str, Any] | None:
    """An experiment's holdout as its setup sends it; left out, the last 20% by time when `time` is set."""
    if holdout is None:
        return {"kind": "time", "fraction": 0.2} if time else None
    if isinstance(holdout, str):
        holdout = Holdout.parse(holdout)
    if not isinstance(holdout, Holdout):
        raise InvalidInput('holdout is a string such as "20%" or a gf.Holdout')
    return holdout.to_json()


def _names(value: Any, what: str) -> list[str] | None:
    if value is None:
        return None
    if isinstance(value, str):
        raise InvalidInput(
            f"`{what}` is a list, not one string", hint=f'write {what}=["{value}"]'
        )
    return [str(item) for item in value]


def _task(task: str | None) -> str | None:
    if task is not None and task not in TASKS:
        raise InvalidInput(
            f"`{task}` is not a task",
            hint="tasks are " + ", ".join(TASKS),
            param="task",
        )
    return task


def precision_json(precision: str) -> dict[str, str]:
    """A prediction payload's `precision`: none for `fast`, the service's default."""
    if precision not in PRECISIONS:
        raise InvalidInput(
            f"`{precision}` is not a precision",
            hint="precisions are " + ", ".join(PRECISIONS),
            param="precision",
        )
    return {} if precision == "fast" else {"precision": precision}


def selection_json(selection: Any) -> dict[str, Any]:
    """A call's or a batch's `selection`, read in place of the predictor's; none when None.

    A selection given replaces the predictor's whole, so `gf.Selection()`
    is sent as `{}`, every field the service's default.
    """
    if selection is None:
        return {}
    return {"selection": Selection.of(selection).to_json()}


def setup(values: Mapping[str, Any], *, partial: bool = False) -> dict[str, Any]:
    """An experiment's setup payload from `create`'s or `update`'s arguments.

    A field left out, or None, is not sent: an update changes only the
    fields given, and the contract has no way to clear one. `context` pins
    its version when it names one (`"adult@2"`).
    """
    out: dict[str, Any] = {}
    for key, value in values.items():
        if value is UNSET or (value is None and key != "holdout"):
            continue
        if key == "context":
            name, version = split_ref(value)
            out["context"] = name
            if version is not None:
                out["version"] = version
            continue
        if key == "holdout":
            value = holdout_json(value, None if partial else values.get("time"))
        elif key in ("inputs", "exclude"):
            value = _names(value, key)
        elif key == "types":
            value = _types(value, "types")
        elif key == "task":
            value = _task(value)
        if value is None or (key == "exclude" and value == [] and not partial):
            continue
        out[key] = value
    return out


def experiment_create(
    values: Mapping[str, Any],
    models: Any,
    wait: bool,
    timeout: float | None,
    poll: float | None = None,
    precision: str = "fast",
) -> Op:
    """Creates an experiment and starts run 1, its models' calls at `precision`."""
    chosen = precision_json(precision)
    if values.get("name") is not None:
        _checked_name(values["name"], "experiment")
    payload = setup(values)
    if models is not None:
        payload["models"] = _names(models, "models")
    payload.update(chosen)
    reply = yield _http.experiments_create(payload)
    found = load(Experiment, reply.result)
    yield Reached(found)
    if not wait or found.run is None:
        return found
    return (
        yield from experiment_wait(
            found.name, run=found.run.number, timeout=timeout, poll=poll
        )
    )


def experiment_estimate(
    values: Mapping[str, Any], models: Any, precision: str = "fast"
) -> Op:
    """Prices an experiment's run 1 at `precision` without starting it."""
    chosen = precision_json(precision)
    payload = setup(values)
    if models is not None:
        payload["models"] = _names(models, "models")
    payload.update(chosen)
    payload["dry_run"] = True
    reply = yield _http.experiments_create(payload)
    result = reply.result or {}
    estimate = load(Estimate, result.get("estimate") or result)
    warnings = tuple(str(w) for w in result.get("warnings") or ())
    return replace(estimate, warnings=warnings) if warnings else estimate


def experiment_run(
    experiment: Any,
    models: Any,
    wait: bool,
    timeout: float | None,
    poll: float | None = None,
    precision: str = "fast",
) -> Op:
    """Starts another run of an experiment, its models' calls at `precision`."""
    name = name_of(experiment, "experiment")
    payload: dict[str, Any] = precision_json(precision)
    if models is not None:
        payload["models"] = _names(models, "models")
    reply = yield _http.experiments_run(name, payload)
    run = load(Run, reply.result)
    if wait:
        return (
            yield from experiment_wait(name, run=run.number, timeout=timeout, poll=poll)
        )
    return (yield from experiment_get(name, run=run.number))


def experiment_update(experiment: Any, values: Mapping[str, Any]) -> Op:
    """Changes only the given setup fields."""
    payload = setup(values, partial=True)
    if not payload:
        raise InvalidInput("update changes at least one field")
    reply = yield _http.experiments_update(name_of(experiment, "experiment"), payload)
    return load(Experiment, reply.result)


def experiment_get(experiment: Any, *, run: int | None = None) -> Op:
    """Reads an experiment with its latest run, or run `run`."""
    reply = yield _http.experiments_get(name_of(experiment, "experiment"), run)
    return load(Experiment, reply.result)


def experiment_list(context: Any = None) -> Op:
    """Lists experiments, every page."""
    name = name_of(context, "context") if context is not None else None
    found: list[Experiment] = []
    after = None
    while True:
        reply = yield _http.experiments_list(name, after)
        result = reply.result or {}
        found += loads(Experiment, result.get("experiments"))
        after = result.get("next")
        if not after:
            return found


def _progress(name: str, run: Run) -> Say:
    """`Running run 1 of adult-income  2 of 3 models finished`; a log keeps `... 3 models`."""
    total = len(run.leaderboard) or len(run.models)
    finished = sum(1 for e in run.leaderboard if e.state in ("finished", "failed"))
    verb = "Queued" if run.state == "queued" else "Running"
    head = f"{verb} run {run.number} of {name}"
    models = f"{total} model" if total == 1 else f"{total} models"
    if run.state == "queued":
        return Say(f"{head}  {models}")
    return Say(f"{head}  {finished} of {models} finished", log=f"{head}  {models}")


def experiment_wait(
    experiment: Any,
    *,
    run: int | None = None,
    timeout: float | None = None,
    poll: float | None = None,
) -> Op:
    """Polls until the run ends, every `poll` seconds; raises when it failed."""
    name = name_of(experiment, "experiment")
    deadline = _deadline(timeout, poll)
    attempt = 0
    while True:
        found = yield from experiment_get(name, run=run)
        current = found.run
        if current is None:
            return found
        if current.done:
            if current.state == "failed":
                raise failed(
                    f"run {current.number} of {name} failed",
                    current.error,
                    code="RunFailed",
                )
            return found
        if _past(deadline):
            raise _not_done(
                f"run {current.number} of {name}",
                timeout,
                f"gf.experiments.wait({name!r}) picks it up again",
            )
        yield _progress(name, current)
        yield Sleep(_poll(attempt, poll))
        attempt += 1
        run = current.number


def _run_number(name: str, run: int | None) -> Op:
    if run is not None:
        return run
    found = yield from experiment_get(name)
    if found.run is None:
        raise NotFound(f"the experiment {name} has no runs")
    return found.run.number


def experiment_cancel(experiment: Any, *, run: int | None = None) -> Op:
    """Cancels a run and returns the experiment with it."""
    name = name_of(experiment, "experiment")
    number = yield from _run_number(name, run)
    yield _http.experiments_cancel(name, number)
    return (yield from experiment_get(name, run=number))


def experiment_predictions(
    experiment: Any, *, run: int | None, model: str | None
) -> Op:
    """Every held-out prediction of a run, one row per held-out row and model."""
    name = name_of(experiment, "experiment")
    number = yield from _run_number(name, run)
    columns: Any = None
    rows: list[Any] = []
    after = None
    while True:
        reply = yield _http.experiments_rows(name, number, model=model, after=after)
        result = reply.result or {}
        columns = columns or result.get("columns")
        rows += list(result.get("rows") or result.get("predictions") or ())
        after = result.get("next")
        if not after:
            return _data.frame(columns, rows)


def experiment_slices(experiment: Any, *, run: int | None, model: str | None) -> Op:
    """A run's error by slice, worst first as the service orders it."""
    name = name_of(experiment, "experiment")
    number = yield from _run_number(name, run)
    reply = yield _http.experiments_slices(name, number, model=model)
    return loads(Slice, (reply.result or {}).get("slices"))


def experiment_delete(experiment: Any) -> Op:
    """Deletes an experiment and its runs."""
    yield _http.experiments_delete(name_of(experiment, "experiment"))


def predictor_spec(name: str, values: Mapping[str, Any]) -> Predictor:
    """A `Predictor` from keyword arguments, naming any argument it does not take."""
    for key in values:
        if key not in PREDICTOR_FIELDS:
            raise InvalidInput(
                f"gf.Predictor() has no argument `{key}`",
                hint=_suggest(key, PREDICTOR_FIELDS),
                param=key,
            )
    try:
        return Predictor(name, **values)
    except TypeError as error:
        raise InvalidInput(f"gf.Predictor(): {error}") from None


def _env_arg(env: str) -> str:
    return "" if env == "production" else f", env={env!r}"


def _env_wait(
    name: str,
    env: str,
    revision: int | None,
    timeout: float | None,
    poll: float | None = None,
) -> Op:
    deadline = _deadline(timeout, poll)
    attempt = 0
    while True:
        reply = yield _http.predictors_environment(name, env)
        found = load(Environment, {"name": env, **(reply.result or {})})
        current = revision is None or found.revision == revision
        if current and found.state == "ready":
            return found
        if current and found.state in ("failed", "stopped"):
            failure = found.error or EnvironmentFailure()
            hint = f"see gf.predictors.logs({name!r}{_env_arg(env)}, level='error')"
            if failure.serving_revision:
                hint = f"{env} still serves revision {failure.serving_revision}; {hint}"
            raise failed(
                f"{name} revision {found.revision} failed to start in {env}",
                failure.message,
                code="DeployFailed",
                request_id=failure.request_id,
                hint=hint,
            )
        if _past(deadline):
            raise _not_done(
                f"deploying {name} to {env}",
                timeout,
                f"gf.predictors.get({name!r}) shows its environments",
            )
        shown = revision if revision is not None else found.revision
        text = f"Deploying {name} revision {shown} to {env}"
        yield Say(f"{text}  starting a replica", log=text)
        yield Sleep(_poll(attempt, poll))
        attempt += 1


def _deployed(
    deploy: Deploy, wait: bool, timeout: float | None, poll: float | None = None
) -> Op:
    yield Reached(deploy)
    warn(deploy.warnings)
    if not wait or deploy.action == "unchanged":
        return deploy
    number = deploy.revision.number if deploy.revision else None
    env = yield from _env_wait(deploy.predictor, deploy.env, number, timeout, poll)
    return replace(deploy, environment=env)


def predictor_create(
    name: str,
    env: str,
    wait: bool,
    timeout: float,
    values: Mapping[str, Any],
    poll: float | None = None,
) -> Op:
    """Creates a predictor from its fields and deploys it to `env`."""
    spec = predictor_spec(name, values)
    reply = yield _http.predictors_create(
        {"name": name, "spec": spec.to_json(), "env": env}
    )
    yield from _deployed(_deploy_of(reply.result, name, env), wait, timeout, poll)
    return (yield from predictor_get(name))


def _deploy_of(result: Any, name: str, env: str) -> Deploy:
    result = dict(result or {})
    result.setdefault("predictor", name)
    result.setdefault("env", env)
    revision = result.get("revision")
    if isinstance(revision, Mapping) and isinstance(revision.get("spec"), Mapping):
        revision = dict(revision)
        revision["spec"] = {"name": name, **revision["spec"]}
        result["revision"] = revision
    return load(Deploy, result)


def predictor_update(
    predictor: Any,
    env: str,
    wait: bool,
    timeout: float,
    values: Mapping[str, Any],
    poll: float | None = None,
) -> Op:
    """Makes a revision of the given fields over the serving spec and deploys it."""
    name = name_of(predictor, "predictor")
    if not values:
        raise InvalidInput("update changes at least one field")
    spec = spec_json(values, partial=True)
    reply = yield _http.predictors_update(name, {"spec": spec, "env": env})
    yield from _deployed(_deploy_of(reply.result, name, env), wait, timeout, poll)
    return (yield from predictor_get(name))


def predictor_deploy(
    specs: Sequence[Predictor],
    env: str,
    dry_run: bool,
    wait: bool,
    timeout: float,
    poll: float | None = None,
) -> Op:
    """Deploys each spec in order, idempotently; one that fails stops the rest."""
    seen: set[str] = set()
    for spec in specs:
        if not isinstance(spec, Predictor):
            raise InvalidInput("deploy takes gf.Predictor specs", param="specs")
        if spec.name in seen:
            raise InvalidInput(f"the predictor {spec.name} is named twice")
        seen.add(spec.name)
    out: list[Deploy] = []
    for spec in specs:
        reply = yield _http.predictors_deploy(
            spec.name, {"spec": spec.to_json(), "env": env, "dry_run": dry_run}
        )
        deploy = _deploy_of(reply.result, spec.name, env)
        if not dry_run:
            deploy = yield from _deployed(deploy, wait, timeout, poll)
        out.append(deploy)
    return out


def predictor_get(predictor: Any) -> Op:
    """Reads a predictor."""
    reply = yield _http.predictors_get(name_of(predictor, "predictor"))
    return load(PredictorInfo, reply.result)


def predictor_list() -> Op:
    """Lists predictors."""
    reply = yield _http.predictors_list()
    return loads(PredictorInfo, (reply.result or {}).get("predictors"))


def predictor_revisions(predictor: Any) -> Op:
    """Lists a predictor's revisions, newest first as the service orders them."""
    name = name_of(predictor, "predictor")
    reply = yield _http.predictors_revisions(name)
    out = []
    for item in (reply.result or {}).get("revisions") or ():
        item = dict(item)
        if isinstance(item.get("spec"), Mapping):
            item["spec"] = {"name": name, **item["spec"]}
        out.append(load(Revision, item))
    return out


WAITING = {
    "queued": "waiting for a GPU",
    "starting": "waiting for a GPU (cold start)",
    "running": "predicting",
}
PHASES = {
    "queued": "queued behind other calls",
    "loading": "loading the model",
    "fit": "fitting",
    "encode": "encoding",
    "decode": "predicting",
}


def _waiting(state: str, progress: Any) -> str:
    """What an accepted prediction is doing: its state, or the phase its progress says, how far and how long it has left."""
    if not isinstance(progress, Mapping) or not progress.get("phase"):
        return WAITING.get(state, state)
    from generalforecast.term import duration

    phase = str(progress["phase"])
    text = PHASES.get(phase, phase)
    position = progress.get("position")
    if phase == "queued" and isinstance(position, int):
        text += f", {position:,} ahead"
    percent = progress.get("percent")
    if isinstance(percent, (int, float)):
        text += f"  {percent:.0f}%"
    eta = progress.get("eta_seconds")
    if isinstance(eta, (int, float)) and eta > 0:
        text += f", about {duration(eta)} left"
    if progress.get("long_call_limit"):
        text += "  (waiting for another long call of the project to end)"
    return text


# How many times a prediction part is sent again, under its request id, after
# a poll's final answer says sending it again may pass: one with Retry-After,
# or a 503 or 504 (the service restarted, or the part ran past its deadline).
# The service attaches a part still running to its earlier try, and starts
# afresh only one whose final answer was such a failure.
RESENDS = 3
RESEND_STATUSES = (503, 504)


def warn(texts: Sequence[str]) -> None:
    """Raises each of an answer's warnings as a `ContextWarning`."""
    for text in texts:
        warnings.warn(text, ContextWarning, stacklevel=4)


class _Resend(Exception):
    """A poll's final answer after which the part is sent again."""

    def __init__(self, error: Error) -> None:
        super().__init__(error.message)
        self.error = error


def _answered(request: _http.Request, label: str, log: str) -> Op:
    """Sends a prediction part and follows a 202 until it is answered.

    Every try carries the part's one request id. A poll's final answer
    that may pass when sent again sends the part again, at most RESENDS
    times, rather than polling the answer the service keeps.
    """
    if request.request_id is None:
        request = replace(request, request_id=_http.request_id())
    resends = 0
    while True:
        try:
            return (yield from _followed(request, label, log))
        except _Resend as resend:
            error = resend.error
            if resends >= RESENDS:
                raise error from None
            resends += 1
            yield Say(f"{label}  sending again after {error.code}", log=log)
            wait = error.retry_after
            yield Sleep(wait if wait is not None else _poll(resends))


def _followed(request: _http.Request, label: str, log: str) -> Op:
    """Sends a part once and polls it until it is answered.

    The service's Retry-After counts from when it answered; a call or poll
    that waited on the service for that long already polls again at once.

    Raises:
        _Resend: For a poll's final answer after which the part may pass.
    """
    began = time.monotonic()
    reply = yield request
    while reply.status == 202:
        took = time.monotonic() - began
        status = reply.result or {}
        state = str(status.get("state") or "starting")
        yield Say(f"{label}  {_waiting(state, status.get('progress'))}", log=log)
        wait = status.get("retry_after") or reply.headers.get("retry-after") or 1
        left = min(max(float(wait), 0.0), 30.0) - took
        if left > 0:
            yield Sleep(left)
        location = reply.headers.get("location") or str(status.get("id") or "")
        if not location:
            raise InvalidInput("the service accepted a prediction without saying where")
        began = time.monotonic()
        try:
            reply = yield _http.prediction_get(location)
        except Error as error:
            if error.retry_after is not None or error.status in RESEND_STATUSES:
                raise _Resend(error) from None
            raise
    return reply


PREDICTION_KEYS = ("label", "value", "probabilities", "quantiles", "skipped")


def _id_name(row: Mapping[str, Any]) -> str | None:
    for key in row:
        if key not in PREDICTION_KEYS:
            return key
    return None


def prediction_table(rows: Sequence[Mapping[str, Any]]) -> Any:
    """Prediction rows as a table: `id`, `label`, `p_<class>`, `value`, `q_<level>`, and `skipped`.

    Every row has every column: a skipped query's row holds its id, nulls
    and why in `skipped`, which is null on the rows answered.
    """
    import pyarrow as pa

    out: list[dict[str, Any]] = []
    for row in rows:
        item: dict[str, Any] = {}
        key = _id_name(row)
        if key is not None:
            item["id"] = row[key]
        if "label" in row:
            item["label"] = row["label"]
        for cls, p in (row.get("probabilities") or {}).items():
            item[f"p_{cls}"] = p
        if "value" in row:
            item["value"] = row["value"]
        for level, v in (row.get("quantiles") or {}).items():
            item[f"q_{level}"] = v
        if "skipped" in row:
            item["skipped"] = row["skipped"]
        out.append(item)
    columns = list(dict.fromkeys(k for item in out for k in item if k != "skipped"))
    if any("skipped" in item for item in out):
        columns.append("skipped")
    return pa.Table.from_pylist([{k: item.get(k) for k in columns} for item in out])


def predictions_of(reply: _http.Reply) -> Predictions:
    """A prediction reply, JSON or Arrow, as `Predictions`."""
    result = dict(reply.result or {})
    table = (
        reply.table
        if reply.table is not None
        else prediction_table(result.get("predictions") or ())
    )
    usage = result.get("usage") or {}

    def used(key: str, default: Any) -> Any:
        return usage.get(key, result.get(key, default))

    context = result.get("context")
    timing = result.get("timing")
    cells = usage.get("cells")
    return Predictions(
        predictor=result.get("predictor"),
        revision=result.get("revision"),
        environment=result.get("environment"),
        model=str(result.get("model") or ""),
        task=result.get("task"),
        rows=int(used("rows", table.num_rows)),
        usd=float(used("usd", 0.0)),
        request_id=reply.request_id,
        table=table,
        cells=load(Cells, cells) if isinstance(cells, Mapping) else Cells(),
        fresh_usd=float(usage.get("fresh_usd") or 0.0),
        cached_usd=float(usage.get("cached_usd") or 0.0),
        query_usd=float(usage.get("query_usd") or 0.0),
        timing=load(Timing, timing) if isinstance(timing, Mapping) else None,
        context=load(ContextUse, context) if isinstance(context, Mapping) else None,
        notes=tuple(str(n) for n in result.get("notes") or ()),
        calls=int(used("calls", 0)),
        warnings=tuple(str(w) for w in result.get("warnings") or ()),
        explanation=result.get("explanation"),
    )


def _merge_explanations(parts: Sequence[Predictions]) -> Mapping[str, Any] | None:
    """Concatenates per-row explanation arrays across multi-part prediction chunks."""
    explanations = [p.explanation for p in parts if p.explanation is not None]
    if not explanations:
        return None
    if len(explanations) == 1:
        return explanations[0]
    first = dict(explanations[0])
    row_keys = (
        "attributions",
        "predictions",
        "base_values",
        "explained_classes",
        "group_attributions",
        "reason_codes",
        "interactions",
        "context_attributions",
        "counterfactuals",
    )
    for key in row_keys:
        if any(key in ex and ex[key] is not None for ex in explanations):
            merged: list[Any] = []
            for ex in explanations:
                merged.extend(ex.get(key) or ())
            first[key] = merged
    audits = [
        ex["audit"] for ex in explanations if isinstance(ex.get("audit"), Mapping)
    ]
    if audits:
        merged_audit = dict(audits[0])
        merged_audit["completeness_error"] = max(
            float(a.get("completeness_error", 0.0)) for a in audits
        )
        merged_audit["replay_ok"] = all(bool(a.get("replay_ok", True)) for a in audits)
        merged_audit["coalitions"] = max(int(a.get("coalitions", 0)) for a in audits)
        first["audit"] = merged_audit
    return first


def combined(parts: Sequence[Predictions]) -> Predictions:
    """The parts of one prediction, in order, as one."""
    import pyarrow as pa

    if len(parts) == 1:
        return parts[0]
    first = parts[0]
    timings = [p.timing for p in parts if p.timing is not None]
    return replace(
        first,
        rows=sum(p.rows for p in parts),
        usd=round(sum(p.usd for p in parts), 9),
        table=pa.concat_tables([p.table for p in parts], promote_options="permissive"),
        cells=sum((p.cells for p in parts), Cells()),
        fresh_usd=round(sum(p.fresh_usd for p in parts), 9),
        cached_usd=round(sum(p.cached_usd for p in parts), 9),
        query_usd=round(sum(p.query_usd for p in parts), 9),
        timing=Timing(
            calls=sum(t.calls for t in timings),
            queued_seconds=sum(t.queued_seconds for t in timings),
            cold_start_seconds=sum(t.cold_start_seconds for t in timings),
            compute_seconds=sum(t.compute_seconds for t in timings),
            compile_seconds=sum(t.compile_seconds for t in timings),
        )
        if timings
        else None,
        notes=tuple(dict.fromkeys(n for p in parts for n in p.notes)),
        calls=sum(p.calls for p in parts),
        warnings=tuple(dict.fromkeys(w for p in parts for w in p.warnings)),
        explanation=_merge_explanations(parts),
    )


def call_id(value: str | None) -> str:
    """A call's request id: the one given, checked as the service checks one, or a fresh one."""
    if value is None:
        return _http.request_id()
    if not (
        isinstance(value, str)
        and 0 < len(value) <= 64
        and all(33 <= ord(c) <= 126 for c in value)
    ):
        raise InvalidInput(
            f"invalid request id `{value}`: expected up to 64 printable ASCII characters",
            param="request_id",
        )
    return value


def _part_id(call: str, index: int, request: _http.Request) -> str:
    """A part's request id: the call's, its number, and a digest of what it sends.

    Sending the call again with its request id sends each part under the
    same id, so the service answers a part it already answered from what it
    kept (an hour) and bills it once; a part whose queries or fields
    changed gets another id.
    """
    import hashlib

    digest = hashlib.sha256(
        json.dumps(request.payload, sort_keys=True, default=str).encode()
    )
    if request.arrow is not None:
        digest.update(_data.stream(request.arrow))
    return f"{call}-{index + 1}-{digest.hexdigest()[:16]}"


def _scored(
    queries: Any,
    request: Callable[[Any], _http.Request],
    what: str,
    series: Sequence[str] = (),
    request_id: str | None = None,
) -> Op:
    """Sends the queries in parts; the progress line says `Predicting N rows {what}`.

    A part that fails after its retries raises with the parts answered
    before it as the error's `partial`; the same call sent again with the
    error's `request_id` is answered from them.
    """
    call = call_id(request_id)
    rows = _data.table(queries, what="queries")
    parts = _data.split(rows, series=series)
    label = f"Predicting {rows.num_rows:,} rows {what}"
    answers: list[Predictions] = []
    for index, part in enumerate(parts):
        shown = (
            label if len(parts) == 1 else f"{label}  part {index + 1} of {len(parts)}"
        )
        yield Say(shown, log=label)
        sent = request(part)
        sent = replace(sent, request_id=_part_id(call, index, sent))
        try:
            reply = yield from _answered(sent, shown, label)
        except Error as error:
            raise _unanswered(error, call, answers, len(parts)) from None
        answers.append(predictions_of(reply))
    found = combined(answers)
    warn(found.warnings)
    return found


def _unanswered(
    error: Error, call: str, answers: Sequence[Predictions], parts: int
) -> Error:
    """A part's error, keeping the parts answered before it and the call's request id."""
    if parts == 1:
        return error
    error.partial = combined(answers) if answers else None
    done = sum(p.rows for p in answers)
    answered = (
        f"{len(answers)} of {parts} parts were answered ({done:,} rows); send the "
        f'call again with request_id="{call}" to reuse them'
    )
    error.note = f"{error.note}; {answered}" if error.note else answered
    return error


def predictor_predict(
    predictor: Any,
    queries: Any,
    *,
    env: str,
    as_of: Any,
    request_id: str | None = None,
    precision: str = "fast",
    selection: Any = None,
    explain: bool | Mapping[str, Any] | None = None,
) -> Op:
    """Scores queries with a predictor, in parts by bytes and rows; `selection` reads its context for this call."""
    name = name_of(predictor, "predictor")
    payload: dict[str, Any] = {**precision_json(precision), **selection_json(selection)}
    if as_of is not None:
        payload["as_of"] = (
            as_of.isoformat() if isinstance(as_of, datetime) else str(as_of)
        )
    if explain is not None and explain is not False:
        payload["explain"] = {} if explain is True else dict(explain)
    return (
        yield from _scored(
            queries,
            lambda part: _http.predictors_predict(name, env, payload, part),
            f"with {name} in {env}",
            request_id=request_id,
        )
    )


def predictor_explain(
    predictor: Any,
    queries: Any,
    *,
    env: str,
    as_of: Any = None,
    request_id: str | None = None,
    precision: str = "fast",
    explain: Mapping[str, Any] | None = None,
) -> Op:
    """Scores and explains queries via `/predictors/{name}/explain`."""
    name = name_of(predictor, "predictor")
    payload: dict[str, Any] = {**precision_json(precision)}
    if as_of is not None:
        payload["as_of"] = (
            as_of.isoformat() if isinstance(as_of, datetime) else str(as_of)
        )
    if explain:
        payload["explain"] = dict(explain)
    return (
        yield from _scored(
            queries,
            lambda part: _http.predictors_explain(name, env, payload, part),
            f"explaining with {name} in {env}",
            request_id=request_id,
        )
    )


def predictor_model_card(
    predictor: Any,
    *,
    env: str = "production",
    target: str | None = None,
    class_label: Any = None,
    quantile: float | None = None,
    n_knots: int = 11,
    max_eval_rows: int = 128,
    as_of: Any = None,
) -> Op:
    """Builds a GF-GA2M global model card via `/predictors/{name}/model-card`."""
    name = name_of(predictor, "predictor")
    payload: dict[str, Any] = {"n_knots": n_knots, "max_eval_rows": max_eval_rows}
    if target is not None:
        payload["target"] = target
    if class_label is not None:
        payload["class_label"] = class_label
    if quantile is not None:
        payload["quantile"] = quantile
    if as_of is not None:
        payload["as_of"] = (
            as_of.isoformat() if isinstance(as_of, datetime) else str(as_of)
        )
    reply = yield _http.predictors_model_card(name, env, payload)
    return reply.result or {}


def predictor_move(
    predictor: Any,
    env: str,
    verb: str,
    payload: Mapping[str, Any],
    wait: bool,
    poll: float | None = None,
) -> Op:
    """Promotes or rolls back an environment, then waits for it."""
    name = name_of(predictor, "predictor")
    reply = yield _http.predictors_move(name, env, verb, payload)
    found = load(Environment, {"name": env, **(reply.result or {})})
    if not wait:
        return found
    return (yield from _env_wait(name, env, found.revision, None, poll))


def predictor_logs(predictor: Any, env: str, params: Mapping[str, Any]) -> Op:
    """Reads a page of an environment's logs."""
    query = {
        key: value.isoformat() if isinstance(value, datetime) else value
        for key, value in params.items()
    }
    if query.get("level") not in (None, "info", "warn", "error"):
        raise InvalidInput("level is info, warn or error", param="level")
    reply = yield _http.predictors_logs(name_of(predictor, "predictor"), env, query)
    result = reply.result or {}
    return Logs(
        tuple(loads(LogEntry, result.get("logs"))),
        result.get("next"),
        result.get("previous"),
    )


def predictor_delete(predictor: Any) -> Op:
    """Deletes a predictor."""
    yield _http.predictors_delete(name_of(predictor, "predictor"))


def _batch_queries(state: State, queries: Any, key: str | None) -> Op:
    """What a batch's `queries` names: a training snapshot, a context's version, or rows uploaded as a context.

    Rows (a frame, an Arrow table or a file) go up in resumable chunks as
    the context `adhoc-<digest>`, as a call's large context does, and the
    batch names that version; the same rows again send nothing.
    """
    if isinstance(queries, Snapshot):
        return {"snapshot": queries.name}
    if isinstance(queries, Context):
        ref: dict[str, Any] = {"context": queries.name}
        if queries.version:
            ref["version"] = queries.version
        return ref
    if isinstance(queries, Mapping) and (
        queries.keys() == {"snapshot"}
        or queries.keys() in ({"context"}, {"context", "version"})
    ):
        return dict(queries)
    rows = _data.normalized(_data.table(queries, what="queries"))
    if key is not None and key not in rows.column_names:
        raise InvalidInput(
            f"the queries have no column `{key}`",
            hint="name the column that holds each query's id, or leave key out "
            "to key the results by row number",
            param="key",
        )
    name = adhoc_name(_data.table_digest(rows))
    found = yield from context_upload(state, name, rows)
    return {"context": found.name, "version": found.version}


def _batch_of(reply: _http.Reply) -> Batch:
    found = load(Batch, reply.result or {})
    return replace(found, request_id=reply.request_id)


def predictor_batch(
    state: State,
    predictor: Any,
    queries: Any,
    *,
    key: str | None,
    env: str,
    precision: str,
    wait: bool,
    timeout: float | None,
    poll: float | None,
    request_id: str | None,
    selection: Any = None,
) -> Op:
    """Starts a batch job of a predictor's queries; with `wait`, until it ends."""
    name = name_of(predictor, "predictor")
    # Refused before anything is sent, the queries' upload included.
    chosen = {**precision_json(precision), **selection_json(selection)}
    payload: dict[str, Any] = {
        "queries": (yield from _batch_queries(state, queries, key))
    }
    if key is not None:
        payload["key"] = key
    if env != "production":
        payload["env"] = env
    payload.update(chosen)
    request = _http.predictors_batch(name, payload)
    reply = yield replace(request, request_id=call_id(request_id))
    found = _batch_of(reply)
    yield Reached(found)
    if not wait:
        return found
    return (yield from batch_wait(found, timeout=timeout, poll=poll))


def batch_get(predictor: Any, batch: Any) -> Op:
    """Reads a batch of a predictor's."""
    name = name_of(predictor, "predictor")
    reply = yield _http.predictors_batch_get(name, _batch_id(batch))
    return _batch_of(reply)


def _batch_id(batch: Any) -> str:
    found = batch.id if isinstance(batch, Batch) else batch
    if not isinstance(found, str) or not found:
        raise InvalidInput(
            "a batch is its id, `batch-...`, or the Batch", param="batch"
        )
    return found


def batch_list(predictor: Any) -> Op:
    """A predictor's batches still kept, newest first."""
    reply = yield _http.predictors_batches(name_of(predictor, "predictor"))
    return [load(Batch, item) for item in (reply.result or {}).get("batches") or ()]


def batch_cancel(predictor: Any, batch: Any) -> Op:
    """Cancels a batch's chunks still to be answered."""
    name = name_of(predictor, "predictor")
    reply = yield _http.predictors_batch_cancel(name, _batch_id(batch))
    return _batch_of(reply)


def _batch_progress(found: Batch) -> Say:
    chunks = (
        f"  {found.chunks_done:,} of {found.chunks:,} chunks" if found.chunks else ""
    )
    text = f"Scoring {found.predictor} batch {found.id}  {found.state}"
    rows = f"  {found.rows_done:,} of {found.rows:,} rows" if found.rows else ""
    return Say(text + rows + chunks, log=f"Scoring {found.predictor} batch {found.id}")


def batch_wait(
    batch: Any,
    *,
    predictor: Any = None,
    timeout: float | None = None,
    poll: float | None = None,
) -> Op:
    """Polls a batch until it ends, every `poll` seconds; raises when it failed."""
    found = (
        batch if isinstance(batch, Batch) else (yield from batch_get(predictor, batch))
    )
    deadline = _deadline(timeout, poll)
    attempt = 0
    while not found.done:
        if _past(deadline):
            raise _not_done(
                f"batch {found.id} of {found.predictor}",
                timeout,
                f"gf.predictors.wait_batch({found.predictor!r}, {found.id!r}) picks it up again",
            )
        yield _batch_progress(found)
        yield Sleep(_poll(attempt, poll, scale=3.0))
        attempt += 1
        found = yield from batch_get(found.predictor, found.id)
    if found.state == "failed":
        raise failed(
            f"batch {found.id} of {found.predictor} failed",
            found.error,
            code="BatchFailed",
            hint=f"{found.rows_done:,} of {found.rows:,} rows were answered and metered",
        )
    return found


def batch_results(batch: Any, path: Any = None, *, predictor: Any = None) -> Op:
    """A done batch's answers, its parts in order: one Arrow table, or written to a Parquet file at `path`.

    Raises:
        Conflict: For a batch that is not done.
    """
    import pyarrow as pa

    found = (
        batch if isinstance(batch, Batch) else (yield from batch_get(predictor, batch))
    )
    if found.state != "done":
        raise Conflict(
            f"batch {found.id} is {found.state}; its results come once it is done",
            hint=f"gf.predictors.wait_batch({found.predictor!r}, {found.id!r}) waits for it",
        )
    tables = []
    writer = None
    target = None if path is None else os.fspath(os.path.expanduser(path))
    try:
        for index, part in enumerate(found.parts):
            yield Say(
                f"Downloading {found.id}  part {index + 1} of {len(found.parts)}",
                log=f"Downloading {found.id}",
            )
            reply = yield _http.batch_results(part.url)
            table = _data.read_parquet(reply.content or b"")
            if target is None:
                tables.append(table)
                continue
            import pyarrow.parquet as pq

            if writer is None:
                writer = pq.ParquetWriter(target, table.schema, compression="zstd")
            writer.write_table(table.cast(writer.schema))
    finally:
        if writer is not None:
            writer.close()
    if target is not None:
        if writer is None:
            raise InvalidInput(f"batch {found.id} has no result parts to write")
        from pathlib import Path

        return Path(target)
    if not tables:
        return pa.table({})
    return pa.concat_tables(tables, promote_options="permissive")


def snapshot(state: State, data: Any, *, what: str = "context") -> Op:
    """Puts a table where a call reads it by digest; returns the digest and its rows.

    The route follows the sizes the service publishes (`auth.status`'s
    `limits`): a table within one request's `snapshot_rows` and
    `snapshot_bytes` goes as one Arrow snapshot named by its digest; a
    larger one is uploaded in resumable chunks as the context
    `adhoc-<digest>` (`ADHOC`), whose version's digest the call names. A
    table the service already holds is not sent again.
    """
    rows = _data.normalized(_data.table(data, what=what))
    digest = _data.table_digest(rows)
    if digest in state.snapshots:
        return digest, rows.num_rows
    body = _data.stream(rows)
    limits = yield from upload_limits(state)
    if rows.num_rows <= limits.snapshot_rows and len(body) <= limits.snapshot_bytes:
        try:
            yield _http.snapshot_probe(digest)
        except NotFound:
            yield Say(
                f"Uploading the {what}  {rows.num_rows:,} rows, {_data.size(len(body))}"
            )
            yield _http.snapshot_put(digest, body)
    else:
        _data.check_table(
            what,
            rows.num_rows,
            len(body),
            (limits.upload_rows, limits.upload_bytes),
            holds="upload",
            hint="sample or aggregate it first, or deploy a predictor on a stored context",
            param=what,
        )
        found = yield from context_upload(state, adhoc_name(digest), rows)
        digest = found.digest or digest
    state.snapshots.add(digest)
    return digest, rows.num_rows


ADHOC = "adhoc-"


def adhoc_name(digest: str) -> str:
    """The context a call's large table is uploaded as: `adhoc-` and the start of its digest."""
    return ADHOC + digest.removeprefix("sha256:")[:16]


def model_predict(
    state: State,
    model: str,
    *,
    context: Any,
    queries: Any,
    target: str,
    task: str | None,
    fields: Mapping[str, Any],
    request_id: str | None = None,
    precision: str = "fast",
    explain: bool | Mapping[str, Any] | None = None,
) -> Op:
    """Scores queries with a model, its context sent once and named by digest (`snapshot`)."""
    # Refused before anything is sent, the context's upload included.
    chosen = precision_json(precision)
    for key in fields:
        if key not in PREDICTOR_FIELDS or key in (
            "context",
            "model",
            "target",
            "task",
            "drift",
        ):
            raise InvalidInput(
                f"models.predict() has no argument `{key}`",
                hint=_suggest(
                    key,
                    tuple(
                        f
                        for f in PREDICTOR_FIELDS
                        if f not in ("context", "model", "target", "task", "drift")
                    ),
                ),
                param=key,
            )
    if fields.get("selection") is not None:
        fields = {**fields, "selection": Selection.of(fields["selection"])}
    if isinstance(context, Context):
        if not context.digest:
            raise InvalidInput(
                f"the context {context.name} has no snapshot digest", param="context"
            )
        digest, rows = context.digest, context.rows or 0
    else:
        digest, rows = yield from snapshot(state, context)
    # The route takes no task: the service picks a short name's task from the
    # target column. A task the caller names picks the catalog model instead.
    if task:
        model = (yield from model_get(model, task)).id
    payload = {
        "model": model,
        "target": target,
        "context": {"snapshot": digest},
        **spec_json(fields, partial=False),
        **chosen,
    }
    if explain is not None and explain is not False:
        payload["explain"] = dict(explain) if isinstance(explain, Mapping) else True
    series = tuple(fields.get("series") or ())
    return (
        yield from _scored(
            queries,
            lambda part: _http.predict(payload, part),
            f"with {model}  {rows:,} context rows",
            series,
            request_id,
        )
    )


def model_of(data: Mapping[str, Any]) -> Model:
    """A `Model` from a catalog entry, whichever route sent it."""
    full = str(data.get("id") or data.get("name") or data.get("model") or "")
    resolved = str(data.get("model") or "")
    digest = data.get("digest")
    if digest is None and "@sha256:" in resolved:
        digest = "sha256:" + resolved.split("@sha256:", 1)[1]
    full = full.split("@sha256:", 1)[0]
    short = data.get("short") or full.split("/")[-1]
    kind = data.get("kind") or ("fine-tune" if "@ft" in full else "catalog")
    trained = data.get("trained_on")
    limits = data.get("limits")
    derived = data.get("derived") or {}
    return Model(
        id=full,
        short=str(short),
        task=data.get("task"),
        family=data.get("family") or (str(short) if data.get("short") else None),
        kind=kind,
        base=data.get("base") or derived.get("base"),
        trained_on=load(TrainedOn, trained) if isinstance(trained, Mapping) else None,
        hostable=bool(data.get("hostable", True)),
        digest=digest,
        architecture=dict(data.get("architecture") or {}),
        limits=load(Limits, limits) if isinstance(limits, Mapping) else None,
    )


def model_list(task: str | None, all: bool) -> Op:
    """Lists models."""
    reply = yield _http.models_list(_task(task), all)
    return [model_of(m) for m in (reply.result or {}).get("models") or ()]


def model_get(model: str, task: str | None) -> Op:
    """Reads one model."""
    reply = yield _http.models_get(model, _task(task))
    return model_of(reply.result or {})


CONFIG_KEYS: dict[str, tuple[str, ...]] = {
    "bigquery": ("project", "dataset"),
    "gcs": ("bucket", "prefix"),
    "snowflake": ("account", "warehouse", "database", "role"),
    "databricks": ("host", "warehouse", "client_id"),
    "s3": ("role_arn", "region", "bucket", "prefix"),
    "postgres": ("host", "port", "database", "user", "tls"),
}


def source_create(
    name: str, kind: str, secret: str | None, config: Mapping[str, Any]
) -> Op:
    """Connects a source, checking its config keys for its kind (3.8)."""
    _checked_name(name, "source")
    if kind not in SOURCE_KINDS:
        raise InvalidInput(
            f"`{kind}` is not a source kind",
            hint="kinds are " + ", ".join(SOURCE_KINDS),
            param="kind",
        )
    allowed = CONFIG_KEYS[kind]
    for key in config:
        if key not in allowed:
            raise InvalidInput(
                f"a {kind} source has no setting `{key}`",
                hint=_suggest(key, allowed) or "its settings are " + ", ".join(allowed),
                param=key,
            )
    payload: dict[str, Any] = {
        "name": name,
        "kind": kind,
        "config": {k: str(v) for k, v in config.items()},
    }
    if secret is not None:
        payload["secret"] = secret
    reply = yield _http.sources_create(payload)
    return load(Source, reply.result)


def source_get(source: Any) -> Op:
    """Reads a source."""
    reply = yield _http.sources_get(name_of(source, "source"))
    return load(Source, reply.result)


def source_list() -> Op:
    """Lists sources, and whether the service connects any."""
    reply = yield _http.sources_list()
    result = reply.result or {}
    return SourceList(
        loads(Source, result.get("sources")),
        available=result.get("available") is not False,
    )


def source_test(source: Any) -> Op:
    """Tests a source's connection now."""
    reply = yield _http.sources_action(name_of(source, "source"), "test", {})
    return load(Source, reply.result)


def source_tables(source: Any, prefix: str | None) -> Op:
    """Lists a source's tables."""
    reply = yield _http.sources_tables(name_of(source, "source"), prefix)
    return load(SourceTables, reply.result or {})


def source_preview(source: Any, table: str | None, sql: str | None) -> Op:
    """Twenty rows of a source's table or query.

    The plane answers `columns` as `{name, type, mode}`, `rows` as the
    table's row count and the rows themselves in `sample`, each in column
    order; a reply that holds no `sample` has its rows in `rows`.
    """
    if (table is None) == (sql is None):
        raise InvalidInput("preview reads one table= or one sql=")
    payload = {"table": table} if table is not None else {"sql": sql}
    reply = yield _http.sources_action(name_of(source, "source"), "preview", payload)
    result = reply.result or {}
    rows = result.get("sample")
    if rows is None and isinstance(result.get("rows"), list):
        rows = result["rows"]
    return _data.frame(result.get("columns"), rows)


def source_delete(source: Any) -> Op:
    """Deletes a source."""
    yield _http.sources_action(name_of(source, "source"), "delete", {})


KEY_ID = re.compile(r"^key[-_][0-9A-Za-z]+$")


def key_id(key: Any) -> Op:
    """A key's id from its id, its name or the key itself."""
    if isinstance(key, Key):
        return key.id
    if not isinstance(key, str) or not key:
        raise InvalidInput("a key is its id, its name or a gf.Key", param="key")
    if KEY_ID.match(key):
        return key
    found = yield from key_list()
    matches = [k for k in found if k.name == key]
    if not matches:
        raise NotFound(
            f"no key named `{key}`",
            hint=_suggest(key, [k.name for k in found]) or "gf.keys.list() shows them",
        )
    if len(matches) > 1:
        raise AmbiguousReference(
            f"{len(matches)} keys are named `{key}`", hint="pass the key's id instead"
        )
    return matches[0].id


def key_list() -> Op:
    """Lists the project's keys."""
    reply = yield _http.keys_list()
    return loads(Key, (reply.result or {}).get("keys"))


def _new_key(result: Mapping[str, Any]) -> NewKey:
    token = result.get("token")
    if not isinstance(token, str):
        raise InvalidInput("the service sent a new key without its token")
    return NewKey(load(Key, result), token)


def key_create(
    name: str, permissions: Sequence[str], expires: str | timedelta | None
) -> Op:
    """Creates a key; `expires=None` never expires."""
    _checked_name(name, "key")
    if isinstance(permissions, str):
        permissions = [permissions]
    payload = {
        "name": name,
        "permissions": list(permissions or STANDARD_PERMISSIONS),
        "expires_in": _duration(expires, "expires"),
    }
    reply = yield _http.keys_create(payload)
    return _new_key(reply.result or {})


def key_action(key: Any, verb: str) -> Op:
    """Rotates, revokes or deletes a key."""
    found = yield from key_id(key)
    reply = yield _http.keys_action(found, verb)
    if verb == "rotate":
        return _new_key(reply.result or {})
    if verb == "revoke":
        # The reply says only that it is revoked; the key reads as the list shows it.
        keys = yield from key_list()
        return next((k for k in keys if k.id == found), Key(found, state="revoked"))
    return None


def estimate_of(result: Mapping[str, Any]) -> Estimate:
    """An `Estimate` from the service's price: dollars, and the cells they are for."""
    return load(Estimate, result)


def predict_estimate(
    model: str,
    task: str | None,
    context_rows: int,
    queries: int,
    inputs: int | None = None,
    precision: str = "fast",
) -> Op:
    """Prices a prediction without making it (3.4), in dollars and cells.

    `inputs` is the context's input columns, which with its rows and its
    target give its cells, and with the queries' rows theirs; left out, the
    service takes 32.
    """
    chosen = precision_json(precision)
    payload: dict[str, Any] = {
        "model": model,
        "context_rows": context_rows,
        "queries": queries,
        **chosen,
    }
    if inputs is not None:
        payload["inputs"] = inputs
    if task:
        payload["task"] = _task(task)
    reply = yield _http.estimate(payload)
    return estimate_of(reply.result or {})


UPLOAD_DONE = ("ready", "rejected", "expired")


def _metadata(metadata: Mapping[str, Any]) -> dict[str, Any]:
    """A snapshot's training metadata as given, `target` and `task` together."""
    meta = {k: v for k, v in metadata.items() if v is not None}
    if "task" in meta:
        _task(meta["task"])
    if ("target" in meta) != ("task" in meta):
        raise InvalidInput(
            "a snapshot's training metadata names target= and task= together",
            param="target" if "target" not in meta else "task",
        )
    return meta


def snapshot_create(
    state: State,
    name: str,
    data: Any,
    metadata: Mapping[str, Any],
    tags: Sequence[str] | None,
    wait: bool,
) -> Op:
    """Uploads a training snapshot as Parquet in chunks; with `wait`, until the service has verified it.

    Raises:
        CapacityExceeded: Before anything is sent, for a table past what one upload holds.
        InvalidInput: For an upload the service rejected.
    """
    _checked_name(name, "snapshot")
    meta = _metadata(metadata)
    # Written to a file a batch at a time and sent from it: a large table is
    # never in memory as rows and as Parquet at once.
    spooled = _data.spooled(data)
    try:
        return (yield from _snapshot_upload(state, name, spooled, meta, tags, wait))
    finally:
        spooled.close()


def _snapshot_upload(
    state: State,
    name: str,
    spooled: _data.Spooled,
    meta: dict[str, Any],
    tags: Sequence[str] | None,
    wait: bool,
) -> Op:
    """Sends a spooled snapshot's Parquet in chunks (`snapshot_create`)."""
    limits = yield from upload_limits(state)
    parquet = spooled.body
    _data.check_table(
        "snapshot",
        spooled.rows,
        len(parquet),
        (limits.upload_rows, limits.upload_bytes),
        holds="upload",
        hint="split it into snapshots and train on them together",
        param="data",
    )
    payload: dict[str, Any] = {
        "name": name,
        "bytes": len(parquet),
        "format": "parquet",
        "metadata": meta,
    }
    if tags:
        payload["tags"] = list(tags)
    reply = yield _http.snapshots_open(payload)
    opened = reply.result or {}
    upload = _uploads.Upload(
        body=parquet,
        size=len(parquet),
        format="parquet",
        digest=spooled.digest,
        rows=spooled.rows,
        columns=spooled.columns,
        file=None,
        label=name,
    )
    target = {
        "url": opened.get("url"),
        "parts": opened.get("parts"),
        "chunk_bytes": opened.get("chunk_bytes") or limits.chunk_bytes,
        "route": opened.get("route") or "resumable",
    }
    composed = yield from _send(
        name,
        upload,
        target,
        0,
        lambda offset, piece: _http.snapshots_bytes(name, piece, offset, len(parquet)),
        (lambda: _ask_held(name, target, len(parquet))) if target["url"] else None,
        compose=lambda count: _http.snapshots_compose(name, count),
    )
    composed_data = (
        composed["snapshot"]
        if isinstance(composed, Mapping)
        and isinstance(composed.get("snapshot"), Mapping)
        else composed
    )
    found = load(
        Snapshot,
        composed_data
        if isinstance(composed_data, Mapping) and "name" in composed_data
        else opened,
    )
    attempt = 0
    while wait and found.state not in UPLOAD_DONE:
        yield Say(f"Verifying {name}")
        yield Sleep(_poll(attempt))
        attempt += 1
        reply = yield _http.snapshots_get(name)
        found = load(Snapshot, reply.result)
    if found.state in ("rejected", "expired"):
        raise InvalidInput(
            f"snapshot {name} was {found.state}"
            + (f": {found.error}" if found.error else "")
        )
    return found


def snapshot_stream(
    state: State, name: str, data: Any, metadata: Mapping[str, Any]
) -> Op:
    """Sends a small training snapshot as one Arrow stream, ready at once.

    Raises:
        CapacityExceeded: Before anything is sent, for a table past what one stream holds.
    """
    _checked_name(name, "snapshot")
    meta = _metadata(metadata)
    rows = _data.normalized(_data.table(data))
    body = _data.stream(rows)
    limits = yield from upload_limits(state)
    _data.check_table(
        "snapshot",
        rows.num_rows,
        len(body),
        (limits.snapshot_rows, limits.snapshot_bytes),
        holds="stream",
        hint="gf.snapshots.create uploads it in chunks",
        param="data",
    )
    yield Say(f"Uploading {name}  {rows.num_rows:,} rows, {_data.size(len(body))}")
    reply = yield _http.snapshots_stream(name, meta, body)
    return load(Snapshot, reply.result)


def snapshot_get(snapshot: Any) -> Op:
    """Reads a training snapshot, a deleted one included."""
    reply = yield _http.snapshots_get(name_of(snapshot, "snapshot"))
    return load(Snapshot, reply.result)


def snapshot_list(tag: str | None) -> Op:
    """Lists training snapshots, or those carrying `tag`."""
    reply = yield _http.snapshots_list(tag)
    return loads(Snapshot, (reply.result or {}).get("snapshots"))


def snapshot_update(snapshot: Any, tags: Sequence[str]) -> Op:
    """Replaces a snapshot's tags."""
    if isinstance(tags, str):
        tags = [tags]
    reply = yield _http.snapshots_tag(name_of(snapshot, "snapshot"), list(tags))
    return load(Snapshot, reply.result)


def snapshot_delete(snapshot: Any) -> Op:
    """Deletes a training snapshot."""
    yield _http.snapshots_delete(name_of(snapshot, "snapshot"))


SYNTHETIC_BOUNDS: dict[str, tuple[type, float, float]] = {
    "rows": (int, 64, 50_000),
    "columns": (int, 2, 100),
    "classes": (int, 2, 10),
    "graph_nodes": (int, 2, 64),
    "irrelevant_columns": (float, 0, 0.9),
    "high_cardinality_columns": (int, 0, 3),
}
SYNTHETIC_GROUPS: dict[str, tuple[str, ...]] = {
    "categorical": ("share", "max_categories"),
    "correlated_columns": ("share", "groups", "strength"),
    "coarsened_columns": ("share", "levels"),
    "missing": ("rate", "patterns"),
    "target": ("noise", "label_noise", "imbalance", "heavy_tail"),
}
SYNTHETIC_LISTS = ("functions",)
SYNTHETIC_TASKS = ("classification", "regression")
REJECT = ("trivial", "unlearnable")


def _bounded(key: str, value: Any) -> Any:
    """A number in its bounds, or a range of two, `{"min": a, "max": b}`."""
    kind, low, high = SYNTHETIC_BOUNDS[key]
    if isinstance(value, Mapping):
        if set(value) != {"min", "max"}:
            raise InvalidInput(
                f'`{key}` as a range is {{"min": a, "max": b}}', param=key
            )
        ends = {end: _bounded(key, value[end]) for end in ("min", "max")}
        if ends["min"] > ends["max"]:
            raise InvalidInput(f"`{key}`'s min is past its max", param=key)
        return ends
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise InvalidInput(
            f'`{key}` is a number or a range, {{"min": a, "max": b}}', param=key
        )
    if kind is int and int(value) != value:
        raise InvalidInput(f"`{key}` is a whole number", param=key)
    if not low <= value <= high:
        raise InvalidInput(
            f"`{key}` {value:g} is outside {low:g} to {high:g}",
            param=key,
            limit=high,
            actual=value,
        )
    return kind(value)


def _synthetic_option(key: str, value: Any) -> Any:
    if key == "task":
        if value not in SYNTHETIC_TASKS:
            raise InvalidInput(
                "a synthetic batch is for classification or regression", param="task"
            )
        return value
    if key == "reject":
        for item in value:
            if item not in REJECT:
                raise InvalidInput(
                    f"`{item}` is not a reject rule", hint="trivial or unlearnable"
                )
        return list(value)
    if key in SYNTHETIC_BOUNDS:
        return _bounded(key, value)
    if key in SYNTHETIC_LISTS:
        return list(value)
    if not isinstance(value, Mapping):
        raise InvalidInput(f"`{key}` is a dict of settings", param=key)
    for inner in value:
        if inner not in SYNTHETIC_GROUPS[key]:
            raise InvalidInput(
                f"`{key}` has no setting `{inner}`",
                hint="its settings are " + ", ".join(SYNTHETIC_GROUPS[key]),
                param=key,
            )
    return dict(value)


def synthetic_options(options: Mapping[str, Any]) -> dict[str, Any]:
    """The generator's options as given, each checked against the service's bounds; None leaves one out."""
    known = ("task", "reject", *SYNTHETIC_BOUNDS, *SYNTHETIC_GROUPS, *SYNTHETIC_LISTS)
    for key in options:
        if key not in known:
            raise InvalidInput(
                f"the generator has no setting `{key}`",
                hint=_suggest(key, known) or "settings are " + ", ".join(sorted(known)),
                param=key,
            )
    return {
        key: _synthetic_option(key, value)
        for key, value in options.items()
        if value is not None
    }


def synthetic_create(
    name: str,
    *,
    count: int,
    seed: int | None,
    schema_from: Any,
    tags: Sequence[str] | None,
    options: Mapping[str, Any],
) -> Op:
    """Generates a synthetic batch of `count` tables."""
    _checked_name(name, "batch")
    if isinstance(count, bool) or not isinstance(count, int) or not 1 <= count <= 64:
        raise InvalidInput(
            "count is 1 to 64 tables", param="count", limit=64, actual=count
        )
    payload: dict[str, Any] = {"name": name, **synthetic_options(options)}
    if count != 1:
        payload["count"] = count
    if seed is not None:
        payload["seed"] = seed
    if schema_from is not None:
        payload["schema_from"] = name_of(schema_from, "snapshot")
    if tags:
        payload["tags"] = list(tags)
    reply = yield _http.synthetic_create(payload)
    return load(SyntheticBatch, reply.result)


def synthetic_get(batch: Any) -> Op:
    """Reads a synthetic batch and its tables' states."""
    reply = yield _http.synthetic_get(name_of(batch, "batch"))
    return load(SyntheticBatch, reply.result)


RUN_REF = re.compile(
    r"^(?:[a-z][a-z0-9-]{0,62}/)?([a-z][a-z0-9-]{0,62}(?:@ft[1-9]\d*)?)$"
)


def run_segment(run: Any) -> str:
    """A run's path segment: `NAME@ftN`, or `NAME` for its latest run."""
    if isinstance(run, FineTuneRun):
        run = run.model
    found = RUN_REF.match(run) if isinstance(run, str) else None
    if found is None:
        raise InvalidInput(
            f"`{run}` is not a run",
            hint="a run is NAME@ftN, or NAME for its latest run",
            param="run",
        )
    return found[1]


def _data_item(item: Any) -> bool:
    """Whether `item` is a run's data item: a snapshot's name, `{"tag": T}`, or `{"context": NAME}` with its `version` if pinned."""
    if isinstance(item, str):
        return bool(item)
    if not isinstance(item, Mapping):
        return False
    if set(item) == {"tag"}:
        return isinstance(item["tag"], str)
    return set(item) in ({"context"}, {"context", "version"}) and isinstance(
        item["context"], str
    )


def _data_items(items: Any, param: str) -> list[Any]:
    """A run's or a phase's data, checked, as the run takes it."""
    if isinstance(items, (str, Mapping)):
        items = [items]
    items = list(items or ())
    if not items or not all(_data_item(item) for item in items):
        raise InvalidInput(
            'data holds snapshot names, {"tag": T} and {"context": NAME, "version": N}',
            param=param,
        )
    return [item if isinstance(item, str) else dict(item) for item in items]


def budget_json(budget: Any) -> dict[str, str]:
    """A run's budget as the service takes it, `{"usd": "50"}`: dollars, from `{"usd": 50}`, `"$50"` or `50`.

    Raises:
        InvalidInput: For a budget that is not a positive number of
            dollars, such as one in credits or GPU hours, which the
            service no longer takes.
    """
    import decimal

    value = budget.get("usd") if isinstance(budget, Mapping) else budget
    if isinstance(budget, Mapping) and set(budget) != {"usd"}:
        value = None
    try:
        if isinstance(value, bool) or not isinstance(
            value, (int, float, str, decimal.Decimal)
        ):
            raise decimal.InvalidOperation
        amount = decimal.Decimal(str(value).strip().removeprefix("$"))
        if not amount.is_finite() or amount <= 0:
            raise decimal.InvalidOperation
    except decimal.InvalidOperation:
        raise InvalidInput(
            'a budget is a positive number of dollars, {"usd": "50"}',
            hint='pass budget={"usd": "50"}; budgets in credits or GPU hours are gone',
            param="budget",
        ) from None
    return {"usd": format(amount.normalize(), "f")}


def run_spec(
    name: str,
    *,
    base: str,
    method: Mapping[str, Any],
    data: Sequence[Any] | None = None,
    target: str | None = None,
    plan: Mapping[str, Any] | None = None,
    phases: Sequence[Mapping[str, Any]] | None = None,
    architecture: Sequence[Mapping[str, Any]] | None = None,
    evaluation: Mapping[str, Any] | None = None,
    budget: Mapping[str, Any] | float | str | None = None,
    seed: int | None = None,
    tags: Sequence[str] | None = None,
    weighted: bool = False,
) -> dict[str, Any]:
    """A run's `POST /runs` payload, leaving out the settings not given; nothing is sent.

    A run trains on `data`, which needs a `plan`, or on `phases`, whose
    `plan` is optional; `data` beside `phases`, or neither, is refused. A
    `budget` is dollars, sent as `{"usd": "50"}` (`budget_json`).
    """
    _checked_name(name, "fine-tune")
    if not isinstance(base, str) or not base:
        raise InvalidInput("a run needs base=, the model it trains from", param="base")
    if target is not None and (
        not isinstance(target, str) or not 1 <= len(target) <= 512
    ):
        raise InvalidInput(
            "target is a column name, 1 to 512 characters", param="target"
        )
    if (data is None) == (phases is None):
        raise InvalidInput(
            "a run takes data= or phases=, one of them",
            hint="data= trains on tables; phases= trains a curriculum",
        )
    if data is not None and plan is None:
        raise InvalidInput(
            "a run on data= needs plan=, with its steps",
            hint='pass plan={"steps": 200}',
            param="plan",
        )
    settings = {
        "method": method,
        "plan": plan,
        "evaluation": evaluation,
    }
    for key, value in settings.items():
        if value is not None and not isinstance(value, Mapping):
            raise InvalidInput(f"{key} is a dict of settings", param=key)
    payload: dict[str, Any] = {"name": name, "base": base, "method": dict(method)}
    if data is not None:
        payload["data"] = _data_items(data, "data")
    else:
        phases = list(phases or ())
        if not 1 <= len(phases) <= 16 or not all(
            isinstance(phase, Mapping) for phase in phases
        ):
            raise InvalidInput(
                'a curriculum is 1 to 16 phases, each {"name", "data", "plan"}',
                param="phases",
            )
        payload["phases"] = [
            {**phase, "data": _data_items(phase.get("data"), "phases")}
            for phase in phases
        ]
    rest = {
        "plan": plan,
        "architecture": architecture,
        "evaluation": evaluation,
        "budget": None if budget is None else budget_json(budget),
        "seed": seed,
        "tags": tags,
        "target": target,
    }
    payload.update({key: value for key, value in rest.items() if value is not None})
    if not isinstance(weighted, bool):
        raise InvalidInput("weighted is True or False", param="weighted")
    if weighted:
        payload["weighted"] = True
    if target is None and any(
        isinstance(item, dict) and "context" in item for item in _run_items(payload)
    ):
        raise InvalidInput(
            "a run on a context names the column it trains to predict",
            hint="pass target=, as an experiment on the context does",
            param="target",
        )
    return payload


def run_create(payload: Mapping[str, Any]) -> Op:
    """Starts the run that publishes the fine-tune's next version."""
    reply = yield _http.runs_create(payload)
    return load(FineTuneRun, reply.result)


def _run_items(payload: Mapping[str, Any]) -> list[Any]:
    """A run payload's data items, its phases' included."""
    items = list(payload.get("data") or ())
    for phase in payload.get("phases") or ():
        items += phase["data"]
    return items


def _curve(run: FineTuneRun, events: Sequence[RunEvent]) -> FineTuneRun:
    points, plain = [], []
    for event in events:
        body = event.body
        step = body.get("step", body.get("steps"))
        if (
            event.kind == "metrics"
            and step is not None
            and body.get("loss") is not None
        ):
            points.append((int(step), float(body["loss"]), body.get("validation_loss")))
            if "unweighted_validation_loss" in body:
                plain.append((int(step), body["unweighted_validation_loss"]))
    if not points:
        return run
    return replace(run, curve=tuple(points), unweighted_curve=tuple(plain))


def _lineage(segment: str) -> Op:
    reply = yield _http.runs_lineage(segment)
    return load(Lineage, reply.result or {})


def run_get(run: Any) -> Op:
    """A run, with its loss curve."""
    segment = run_segment(run)
    reply = yield _http.runs_get(segment)
    found = load(FineTuneRun, reply.result)
    lineage = yield from _lineage(run_segment(found.model) if found.model else segment)
    return _curve(found, lineage.events)


def run_list(params: Mapping[str, Any]) -> Op:
    """Lists runs, only those in a state, over a data digest or carrying a tag when given."""
    if params.get("state") is not None and params["state"] not in FINE_TUNE_STATES_WIRE:
        raise InvalidInput(f"`{params['state']}` is not a run state", param="state")
    reply = yield _http.runs_list(params)
    return loads(FineTuneRun, (reply.result or {}).get("runs"))


FINE_TUNE_STATES_WIRE = (
    "queued",
    "setting_up",
    "training",
    "preempted",
    "running",
    "finished",
    "cancelling",
    "cancelled",
    "failed",
)


def _follow(
    run: Any,
    timeout: float | None,
    poll: float,
    each: Callable[[RunEvent], Any] | None,
) -> Op:
    """Polls a run until it ends and returns it; `each` makes the step for each lineage event, once.

    A name follows the run that was its latest when it began.
    """
    segment = run_segment(run)
    deadline = _deadline(timeout, poll)
    seen = 0
    while True:
        reply = yield _http.runs_get(segment)
        found = load(FineTuneRun, reply.result)
        if found.model:
            segment = run_segment(found.model)
        lineage = None
        if each is not None:
            lineage = yield from _lineage(segment)
            for event in lineage.events[seen:]:
                yield each(event)
            seen = max(seen, len(lineage.events))
        if found.done:
            lineage = lineage or (yield from _lineage(segment))
            return _curve(found, lineage.events)
        if _past(deadline):
            raise _not_done(
                f"run {segment}",
                timeout,
                f"gf.runs.wait({segment!r}) picks it up again",
            )
        if each is None:
            from generalforecast import _render

            text, log = _render.run_progress(found)
            yield Say(text, log=log)
        yield Sleep(poll)


def run_wait(
    run: Any,
    timeout: float | None,
    poll: float,
    on_event: Callable[[RunEvent], Any] | None,
) -> Op:
    """Polls a run until it ends, passing each lineage event to `on_event`; raises when it failed."""
    each = None if on_event is None else (lambda event: Notify(on_event, event))
    found = yield from _follow(run, timeout, poll, each)
    if found.state == "failed":
        raise failed(
            f"run {run_segment(found.model or run)} failed",
            found.error,
            code="RunFailed",
        )
    return found


def run_watch(run: Any, timeout: float | None, poll: float) -> Op:
    """Emits each of a run's lineage events once, oldest first, until it ends."""
    yield from _follow(run, timeout, poll, Emit)


def run_lineage(run: Any) -> Op:
    """Every change to a run, oldest first."""
    return (yield from _lineage(run_segment(run)))


def run_cancel(run: Any, save: bool) -> Op:
    """Cancels a run; with `save`, one that is training publishes what it has."""
    segment = run_segment(run)
    reply = yield _http.runs_cancel(segment, bool(save))
    return load(FineTuneRun, reply.result)
