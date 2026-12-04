# SPDX-FileCopyrightText: General Forecast, Inc.
# SPDX-License-Identifier: MIT

"""Every operation, once, as a generator both clients drive.

An operation yields `_http.Request`s and gets their `Reply`s back, yields
`Sleep` to wait, `Say` to update the progress line, `Reached` to mark a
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
from collections.abc import Callable, Generator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import date, datetime, timedelta
from typing import Any

from generalforecast import _data, _http, _uploads
from generalforecast.errors import (
    AmbiguousReference,
    Conflict,
    Error,
    Internal,
    InvalidInput,
    ModelNotReady,
    NotFound,
    Timeout,
    Unavailable,
    failed,
)
from generalforecast.types import (
    COLUMN_TYPES,
    NAME,
    PREDICTOR_FIELDS,
    SOURCE_KINDS,
    STANDARD_PERMISSIONS,
    TASKS,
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
    LargeContext,
    Limits,
    Lineage,
    LogEntry,
    Logs,
    Me,
    Model,
    NewKey,
    Predictions,
    Predictor,
    PredictorInfo,
    Revision,
    Run,
    RunEvent,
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
class Notify:
    """Call the caller's callback with this value."""

    callback: Callable[[Any], Any]
    value: Any


@dataclass
class State:
    """What a client remembers between calls: snapshots it knows the service holds, and the sizes it takes data in.

    `scope` names where the client sends (its server, its credential and
    any project named), so an upload left open is resumed only where it was
    opened.
    """

    snapshots: set[str] = field(default_factory=set)
    limits: UploadLimits | None = None
    scope: str = ""


Op = Generator[Any, Any, Any]

UNSET: Any = type("Unset", (), {"__repr__": lambda self: "UNSET"})()
"""Marks an argument left out, so `None` can mean clear."""

POLL_FIRST = 1.0
POLL_MAX = 5.0

# What waits are timed with; a test puts a clock of its own here.
clock: Callable[[], float] = time.monotonic

# How long each kind of wait lasts when its caller gives no timeout. Past
# it the wait raises `Timeout` and the work carries on on the service.
UPLOAD_TIMEOUT = 1800.0  # verifying an upload, or an import: 30m
DEPLOY_TIMEOUT = 600.0  # a revision starting in an environment: 10m
EXPERIMENT_TIMEOUT = (
    7200.0  # an experiment's run: 2h; the plane stops one after 30m of predicting
)
FINE_TUNE_TIMEOUT = 86400.0  # a fine-tuning run: 24h
PREDICTION_TIMEOUT = (
    1800.0  # a prediction answered later: 30m; the plane gives up after 20m
)
# How long work that should be moving may show no change before a wait
# says the service may be stuck, well before its timeout.
UPLOAD_STALL = 900.0
RUN_STALL = 1800.0
# How long a wait rides out a service that does not answer, or answers with
# a 5xx, before it raises that failure: past a restart or a rollout. Each
# check has already been retried for up to a minute by the transport.
OUTAGE_SECONDS = 300.0


def _poll(attempt: int, poll: float | None = None) -> float:
    """Seconds before the next check: `poll`, or from 1s rising to 5s when it is None."""
    if poll is not None:
        return poll
    return min(POLL_FIRST * 1.5**attempt, POLL_MAX)


@dataclass(frozen=True)
class Waiting:
    """What one wait waits for, and when it gives up.

    `what` names the work in messages (`context adult`, `run 1 of
    adult-income`) and `hint` says what to do once the wait gave up, such
    as the call that picks it up again.
    `timeout` is the caller's, in seconds or a duration such as `"30m"`,
    and `default` stands in when it is None. `stall` is how long work in a
    state that should move may show no change before the wait says the
    service may be stuck; None never says so. `poll` is the caller's
    seconds between checks.
    """

    what: str
    hint: str
    timeout: float | str | timedelta | None
    default: float | None
    stall: float | None = None
    poll: float | None = None


@dataclass(frozen=True)
class Pending:
    """What a wait's check returns while the work is still going.

    `say` is the progress line and `state` the work's state, as messages
    name it (`uploading`). `marker` is anything that changes as the work
    moves; None for a state that may rightly sit still, such as queued
    behind other work, which the stall detector then leaves alone. `poll`
    is the seconds before the next check when the check knows better (a
    device login's interval, a prediction's Retry-After); `request_id` is
    the check's, for a stall's message. `what` and `hint` stand in for the
    wait's when the check learned more than the wait knew as it began,
    such as a run's number.
    """

    say: Say | None
    state: str
    marker: Any = None
    poll: float | None = None
    request_id: str | None = None
    what: str | None = None
    hint: str | None = None


@dataclass(frozen=True)
class _Lost:
    """A check whose request failed in a way that may pass: no answer, or a 5xx."""

    error: Error


def transient(error: Error) -> bool:
    """Whether a check that failed this way may pass when made again: the service unreachable or failing, not refusing."""
    return isinstance(error, (Unavailable, Internal, ModelNotReady)) and (
        error.status is None or error.status >= 500
    )


def _span(seconds: float) -> str:
    """`90s`, `15m`, `2h`, `1h30m`."""
    total = round(seconds)
    if total < 120 and total % 60:
        return f"{total}s"
    hours, minutes = divmod(round(total / 60), 60)
    if not hours:
        return f"{minutes}m"
    return f"{hours}h{minutes:02d}m" if minutes else f"{hours}h"


def _limit(
    timeout: float | str | timedelta | None, default: float | None
) -> float | None:
    """A wait's timeout in seconds, the default when it is None; checked before the wait starts."""
    if timeout is None:
        return default
    if isinstance(timeout, (str, timedelta)):
        return _duration(timeout, "timeout")
    if (
        isinstance(timeout, bool)
        or not isinstance(timeout, (int, float))
        or timeout < 0
    ):
        raise InvalidInput(
            "timeout is the seconds to wait, 0 or more, or a duration such as 30m",
            param="timeout",
        )
    return float(timeout)


def _check_once(check: Callable[[], Op]) -> Op:
    """Runs one check; a request of it that fails in a way that may pass ends it, returning `_Lost`.

    Any other failure of a request is the check's to handle, and anything
    the check raises itself, such as a run that failed, is raised.
    """
    op = check()
    sent: Any = None
    thrown: Error | None = None
    while True:
        try:
            step = op.send(sent) if thrown is None else op.throw(thrown)
        except StopIteration as stop:
            return stop.value
        sent, thrown = None, None
        if not isinstance(step, _http.Request):
            sent = yield step
            continue
        try:
            sent = yield step
        except Error as error:
            if not transient(error):
                thrown = error
                continue
            op.close()
            return _Lost(error)


def wait_for(waiting: Waiting, check: Callable[[], Op]) -> Op:
    """Makes `check` until it returns anything but `Pending`, and returns that.

    Every wait goes through here, so each has a deadline, says when the
    work it waits for shows no change for too long, and rides out an
    outage: a check whose request fails with no answer or a 5xx is made
    again until the failures have lasted OUTAGE_SECONDS, the progress line
    saying so meanwhile.

    Raises:
        Timeout: Past the deadline, or when the work stalled; it carries on.
        Error: What `check` raised, or the failure an outage ended with.
    """
    _checked_poll(waiting.poll)
    limit = _limit(waiting.timeout, waiting.default)
    began = clock()
    deadline = None if limit is None else began + limit
    attempt = 0
    marker: Any = None
    moved = began
    lost_since: float | None = None
    shown: Say | None = None
    while True:
        found = yield from _check_once(check)
        now = clock()
        if isinstance(found, _Lost):
            lost_since = now if lost_since is None else lost_since
            past = deadline is not None and now >= deadline
            if past or now - lost_since >= OUTAGE_SECONDS:
                raise found.error
            text = shown.text if shown is not None and shown.text else None
            head = text or f"Waiting for {waiting.what}"
            yield Say(f"{head}  the service is not answering, retrying")
            yield Sleep(_poll(attempt, waiting.poll))
            attempt += 1
            continue
        lost_since = None
        if not isinstance(found, Pending):
            return found
        what, hint = found.what or waiting.what, found.hint or waiting.hint
        if found.marker is None or found.marker != marker:
            marker, moved = found.marker, now
        elif waiting.stall is not None and now - moved >= waiting.stall:
            raise Timeout(
                f"{what} has been {found.state} for {_span(waiting.stall)}; "
                "the service may be stuck",
                hint=f"{hint}; if it stays {found.state}, contact support "
                "with the request id",
                request_id=found.request_id,
            )
        if deadline is not None and now >= deadline:
            raise Timeout(
                f"{what} is still {found.state} after {_span(limit or 0)}",
                hint=hint,
            )
        if found.say is not None:
            shown = found.say
            yield found.say
        seconds = found.poll if found.poll is not None else _poll(attempt, waiting.poll)
        if seconds > 0:
            yield Sleep(seconds)
        attempt += 1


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


def whoami(server: str) -> Op:
    """Who the credential acts for."""
    reply = yield _http.auth_status()
    return me_of(reply.result or {}, server)


def logout(server: str) -> Op:
    """Revokes the key making the call.

    `auth/logout` is a route outside the organization's, whose envelope the
    service reads before the key, so it names the key's project, which an
    auth status says.
    """
    me = yield from whoami(server)
    yield _http.auth_logout(me.project)


def upload_limits(state: State) -> Op:
    """The sizes the service takes data in, as `auth.status` says them; asked once a client."""
    if state.limits is None:
        reply = yield _http.auth_status()
        state.limits = load(UploadLimits, reply.result["limits"])
    return state.limits


def me_of(result: Mapping[str, Any], server: str, expires: Any = None) -> Me:
    """A `Me` from an auth status or a device login's token reply."""
    principal = result.get("principal") or {}
    key = result.get("key") or {}
    # The service still calls the key's organization its workspace.
    organization = result.get("organization") or result.get("workspace")
    if isinstance(organization, Mapping):
        organization = organization.get("display_name") or organization.get("id")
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
        organization=organization,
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
            raise Internal(
                "the service's device login is incomplete",
                note=f"it gave no {key}",
                request_id=reply.request_id,
            )
    yield Reached(grant)
    interval = float(grant.get("interval") or 5)
    expired = Timeout(
        "the login code expired", hint="run gf.login() again, or pass key="
    )
    approval = Pending(Say("Waiting for approval"), "waiting for approval")
    asked = False

    def check() -> Op:
        nonlocal interval, asked
        if not asked:
            asked = True
            return replace(approval, poll=interval)
        try:
            reply = yield _http.device_login_token(grant["device_code"])
        except Error as error:
            if error.reason == "authorization_pending":
                return replace(approval, poll=interval)
            if error.reason == "slow_down":
                interval = min(interval + 5, 60)
                return replace(approval, poll=interval)
            if error.reason == "expired_token":
                raise expired from None
            raise
        return reply.result or {}

    waiting = Waiting(
        "the login", "run gf.login() again", float(grant.get("expires_in") or 600), None
    )
    try:
        return (yield from wait_for(waiting, check))
    except Timeout:
        raise expired from None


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


def _upload_spec(rows: Any, spool: _data.Spool, data: Any) -> dict[str, Any]:
    """An upload's announcement; its digest is the service's, so unchanged rows send no bytes."""
    return {
        "format": "parquet",
        "bytes": spool.size,
        "file": _data.file_name(data),
        "digest": _data.table_digest(rows),
        "rows": rows.num_rows,
    }


# The chunk size an upload uses when the service names none.
CHUNK_BYTES = 8 * 1024 * 1024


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
    timeout: float | str | timedelta | None = None,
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
        return (yield from _settle(found, wait, verb, poll, timeout))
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
            yield from _write(state, name, "append", _records(rows), None, {})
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
    rows = _data.normalized(_data.table(data))
    with _data.Spool(rows) as spool:
        spec = _upload_spec(rows, spool, data)
        shown = _uploading(_data.file_name(data) or name, rows, spool)
        del rows  # The table can go while the bytes go up from the file.
        key = _uploads.key(state.scope, f"context {name}", spec["digest"], spool.size)
        found = yield from _context_resumed(name, key, spool, shown)
        if found is None:
            payload = {
                "name": name,
                "kind": "snapshot",
                "data": spec,
                "id": id,
                "time": time,
            }
            if columns is not None:
                payload["columns"] = _types(columns, "columns")
            reply = yield _http.contexts_create(payload)
            found = yield from _upload(name, reply.result, spool, shown, key)
    return (yield from _settle(found, wait, poll=poll, timeout=timeout))


def _uploading(label: str, rows: Any, spool: _data.Spool) -> str:
    """`Uploading adult.csv  32,561 rows, 15 columns, 1.1 MiB`."""
    return (
        f"Uploading {label}  {rows.num_rows:,} rows, {rows.num_columns:,} columns, "
        f"{_data.size(spool.size)}"
    )


def _upload(
    name: str, result: Mapping[str, Any], spool: _data.Spool, shown: str, key: str
) -> Op:
    """Sends an opened upload's bytes, to a signed URL or the bytes route."""
    found = load(Context, result)
    upload = result.get("upload")
    if found.unchanged or not isinstance(upload, Mapping):
        return found
    version = int(upload.get("version") or found.version or 1)
    yield Say(shown)
    yield from _chunks(
        name,
        spool,
        upload,
        int(upload.get("chunk_bytes") or CHUNK_BYTES),
        lambda offset, piece: _http.contexts_bytes(name, version, offset, piece),
        key=key,
    )
    return replace(found, state="uploading" if found.state == "ready" else found.state)


def _resumable(key: str, total: int, still_open: Callable[[], Op]) -> Op:
    """The upload kept open under `key` and the bytes its session holds, or None to start afresh.

    `still_open` asks the service whether the upload it was opened for is
    still waiting for its bytes. Anything else (the record gone or too old,
    the service done with the upload, the session expired) starts afresh.
    """
    record = _uploads.find(key)
    if record is None:
        return None
    try:
        waiting = yield from still_open()
        reply = yield _http.upload_status(record["url"], total) if waiting else None
    except (NotFound, Conflict, InvalidInput):
        reply = None
    if reply is None:
        _uploads.forget(key)
        return None
    return record, _held(reply, total)


def _context_resumed(name: str, key: str, spool: _data.Spool, shown: str) -> Op:
    """Finishes an upload of these rows that an earlier call left open, or returns None."""

    def still_open() -> Op:
        reply = yield _http.contexts_get(name)
        return load(Context, reply.result).state == "uploading"

    found = yield from _resumable(key, spool.size, still_open)
    if found is None:
        return None
    record, held = found
    yield Say(f"{shown}, resuming at {_data.size(held)}")
    yield from _chunks(
        name, spool, record, int(record.get("chunk_bytes") or CHUNK_BYTES), None,
        start=held, key=key,
    )  # fmt: skip
    reply = yield _http.contexts_get(name)
    return load(Context, reply.result)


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


def _chunks(
    name: str,
    spool: _data.Spool,
    upload: Mapping[str, Any],
    chunk: int,
    plane: Callable[[int, bytes], _http.Request] | None,
    *,
    start: int = 0,
    key: str,
) -> Op:
    """Sends an upload's bytes from `start` in `chunk`-byte chunks, each from where the service holds them to.

    The chunks are read from the spool as they go, to the upload's signed
    `url`, or to the plane's bytes route (`plane`) when the service gave
    none. While a signed upload is open it is kept under `key`, so a later
    call with the same rows resumes it.

    Raises:
        Unavailable: When a chunk added nothing to what the service holds,
            or the service stopped answering, saying where it stopped.
    """
    url = upload.get("url")
    total, offset = spool.size, start
    if url:
        _uploads.keep(
            key, {"url": url, "version": upload.get("version"), "chunk_bytes": chunk}
        )
    while offset < total:
        piece = spool.read(offset, chunk)
        try:
            reply = yield (
                _http.upload_chunk(url, piece, offset, total)
                if url or plane is None
                else plane(offset, piece)
            )
        except Unavailable as error:
            raise _stopped(name, offset, total, bool(url), error) from None
        held = _held(reply, total)
        if held <= offset:
            raise _stopped(name, offset, total, bool(url), None)
        offset = held
    _uploads.forget(key)


def _stopped(
    name: str, offset: int, total: int, resumable: bool, cause: Error | None
) -> Unavailable:
    """An upload that stopped part way, saying where and whether sending the same rows again resumes it."""
    return Unavailable(
        f"the upload of {name} stopped at byte {offset:,} of {total:,}",
        note=cause.message if cause is not None else None,
        hint=f"upload the same rows again; it resumes at byte {offset:,}"
        if resumable
        else "upload the same rows again",
        request_id=cause.request_id if cause is not None else None,
    )


def _settle(
    found: Context,
    wait: bool,
    verb: str = "Importing",
    poll: float | None = None,
    timeout: float | str | timedelta | None = None,
) -> Op:
    """Polls a context until it is ready, every `poll` seconds, or raises when it failed.

    While the service imports it, the progress line says `verb` (`Importing`,
    `Refreshing`, or `Reading` for a live context's first read) and the rows
    read so far. Left out, `timeout` is UPLOAD_TIMEOUT.
    """
    waiting = Waiting(
        f"context {found.name}",
        f"gf.contexts.get({found.name!r}) shows its state",
        timeout,
        UPLOAD_TIMEOUT,
        UPLOAD_STALL,
        poll,
    )
    _limit(timeout, None)
    _checked_poll(poll)
    if not wait:
        return found
    unchanged = found.unchanged
    current: Context | None = found
    request_id = None

    def check() -> Op:
        nonlocal current, request_id
        context = current
        current = None
        if context is None:
            reply = yield _http.contexts_get(found.name)
            context, request_id = load(Context, reply.result), reply.request_id
            if unchanged:
                context = replace(context, unchanged=True)
        if context.state == "failed":
            raise failed(
                f"context {context.name} failed", context.error, code="ContextFailed"
            )
        if context.state == "ready":
            return context
        if context.state == "importing" and context.source is not None:
            text = f"{verb} {context.name} from {context.source.source}"
            read = f"  {context.rows:,} rows" if context.rows else ""
            say = Say(text + read, log=text)
        else:
            say = Say(f"Verifying {context.name}")
        marker = (context.state, context.version, context.rows, context.updated)
        return Pending(say, context.state, marker, request_id=request_id)

    return (yield from wait_for(waiting, check))


def context_upload(
    state: State,
    context: Any,
    data: Any,
    *,
    wait: bool = True,
    poll: float | None = None,
    timeout: float | str | timedelta | None = None,
) -> Op:
    """Uploads a new version of a snapshot context, unless its rows are unchanged.

    A context of that name that does not exist yet is created from the
    rows, as version 1, so one call serves a first run and every later one.
    """
    name = name_of(context, "context")
    rows = _data.normalized(_data.table(data))
    with _data.Spool(rows) as spool:
        spec = _upload_spec(rows, spool, data)
        shown = _uploading(_data.file_name(data) or name, rows, spool)
        del rows  # The table can go while the bytes go up from the file.
        key = _uploads.key(state.scope, f"context {name}", spec["digest"], spool.size)
        found = yield from _context_resumed(name, key, spool, shown)
        if found is None:
            try:
                reply = yield _http.contexts_version(name, {"data": spec})
            except NotFound:
                _checked_name(name, "context")
                reply = yield _http.contexts_create(
                    {"name": name, "kind": "snapshot", "data": spec}
                )
            found = yield from _upload(name, reply.result, spool, shown, key)
    return (yield from _settle(found, wait, poll=poll, timeout=timeout))


def context_refresh(
    context: Any,
    *,
    wait: bool = True,
    poll: float | None = None,
    timeout: float | str | timedelta | None = None,
) -> Op:
    """Imports a new version of a source snapshot context."""
    name = name_of(context, "context")
    reply = yield _http.contexts_refresh(name)
    found = load(Context, reply.result)
    return (yield from _settle(found, wait, "Refreshing", poll, timeout))


def _records(rows: Any) -> list[dict[str, Any]]:
    return [_jsonable(row) for row in rows.to_pylist()]


JSON_PART_VALUES = 60_000
# The room a write's envelope takes in its request body beside its items.
ENVELOPE_BYTES = 4096
# The rows or labels one write to a live context carries at most, as the contract has it.
WRITE_ITEMS = 100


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


def context_append(
    state: State, context: Any, data: Any, *, idempotency_key: str | None = None
) -> Op:
    """Appends rows to an API-fed live context."""
    name = name_of(context, "context")
    rows = _records(_data.table(data))
    return (yield from _write(state, name, "append", rows, idempotency_key, {}))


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
    """Lists the organization's contexts."""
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
) -> Op:
    """Creates an experiment and starts run 1."""
    if values.get("name") is not None:
        _checked_name(values["name"], "experiment")
    payload = setup(values)
    if models is not None:
        payload["models"] = _names(models, "models")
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


def experiment_estimate(values: Mapping[str, Any], models: Any) -> Op:
    """Prices an experiment's run 1 without starting it."""
    payload = setup(values)
    if models is not None:
        payload["models"] = _names(models, "models")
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
) -> Op:
    """Starts another run of an experiment."""
    name = name_of(experiment, "experiment")
    payload: dict[str, Any] = {}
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
    timeout: float | str | timedelta | None = None,
    poll: float | None = None,
) -> Op:
    """Polls until the run ends, every `poll` seconds; raises when it failed.

    Left out, `timeout` is EXPERIMENT_TIMEOUT.
    """
    name = name_of(experiment, "experiment")
    number = run

    def check() -> Op:
        nonlocal number
        reply = yield _http.experiments_get(name, number)
        found = load(Experiment, reply.result)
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
        number = current.number
        models = tuple((entry.model, entry.state) for entry in current.leaderboard)
        marker = (
            None
            if current.state == "queued"
            else (current.state, models, current.rows, current.credits)
        )
        return Pending(
            _progress(name, current),
            current.state,
            marker,
            request_id=reply.request_id,
            what=f"run {current.number} of {name}",
        )

    waiting = Waiting(
        f"the latest run of {name}" if run is None else f"run {run} of {name}",
        f"gf.experiments.wait({name!r}) picks it up again",
        timeout,
        EXPERIMENT_TIMEOUT,
        RUN_STALL,
        poll,
    )
    return (yield from wait_for(waiting, check))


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
    timeout: float | str | timedelta | None,
    poll: float | None = None,
) -> Op:
    """Polls an environment until it serves `revision`; left out, `timeout` is DEPLOY_TIMEOUT."""

    def check() -> Op:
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
        shown = revision if revision is not None else found.revision
        text = f"Deploying {name} revision {shown} to {env}"
        say = Say(f"{text}  starting a replica", log=text)
        marker = (found.state, found.revision, found.generation)
        return Pending(say, found.state, marker, request_id=reply.request_id)

    waiting = Waiting(
        f"{name} revision {revision} in {env}"
        if revision is not None
        else f"{name} in {env}",
        f"gf.predictors.get({name!r}) shows its environments",
        timeout,
        DEPLOY_TIMEOUT,
        poll=poll,
    )
    return (yield from wait_for(waiting, check))


def _deployed(
    deploy: Deploy, wait: bool, timeout: float | None, poll: float | None = None
) -> Op:
    yield Reached(deploy)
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


def _answered(request: _http.Request, label: str, log: str) -> Op:
    """Sends a prediction part and follows a 202 until it is answered.

    The service's Retry-After counts from when it answered; a call or poll
    that waited on the service for that long already polls again at once.
    """
    began = clock()
    reply = yield request
    if reply.status != 202:
        return reply
    latest: _http.Reply | None = reply

    def check() -> Op:
        nonlocal latest, began
        if latest is None:
            began = clock()
            latest = yield _http.prediction_get(location)
        answer, latest = latest, None
        if answer.status != 202:
            return answer
        took = clock() - began
        status = answer.result or {}
        state = str(status.get("state") or "starting")
        asked = status.get("retry_after") or answer.headers.get("retry-after") or 1
        return Pending(
            Say(f"{label}  {WAITING.get(state, state)}", log=log),
            state,
            poll=max(min(max(float(asked), 0.0), 30.0) - took, 0.0),
            request_id=answer.request_id,
        )

    first = reply.result or {}
    location = reply.headers.get("location") or str(first.get("id") or "")
    if not location:
        raise Internal(
            "the service accepted a prediction without saying where",
            request_id=reply.request_id,
        )
    waiting = Waiting(
        "the prediction",
        "call it again; the service gives up on a prediction it has not "
        "answered in 20 minutes",
        None,
        PREDICTION_TIMEOUT,
    )
    return (yield from wait_for(waiting, check))


def _id_name(row: Mapping[str, Any]) -> str | None:
    for key in row:
        if key not in ("label", "value", "probabilities", "quantiles"):
            return key
    return None


def prediction_table(rows: Sequence[Mapping[str, Any]]) -> Any:
    """Prediction rows as a table: `id`, `label`, `p_<class>`, `value`, `q_<level>`."""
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
        out.append(item)
    return pa.Table.from_pylist(out)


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
    gpu = used("gpu_seconds", None)
    return Predictions(
        predictor=result.get("predictor"),
        revision=result.get("revision"),
        environment=result.get("environment"),
        model=str(result.get("model") or ""),
        task=result.get("task"),
        rows=int(used("rows", table.num_rows)),
        credits=float(used("credits", 0.0)),
        usd=float(used("usd", 0.0)),
        request_id=reply.request_id,
        table=table,
        gpu_seconds=float(gpu) if gpu is not None else None,
        timing=load(Timing, timing) if isinstance(timing, Mapping) else None,
        context=load(ContextUse, context) if isinstance(context, Mapping) else None,
        notes=tuple(str(n) for n in result.get("notes") or ()),
        calls=int(used("calls", 0)),
    )


def combined(parts: Sequence[Predictions]) -> Predictions:
    """The parts of one prediction, in order, as one."""
    import pyarrow as pa

    if len(parts) == 1:
        return parts[0]
    first = parts[0]
    gpu = [p.gpu_seconds for p in parts if p.gpu_seconds is not None]
    timings = [p.timing for p in parts if p.timing is not None]
    return replace(
        first,
        rows=sum(p.rows for p in parts),
        credits=round(sum(p.credits for p in parts), 6),
        usd=round(sum(p.usd for p in parts), 9),
        table=pa.concat_tables([p.table for p in parts], promote_options="permissive"),
        gpu_seconds=sum(gpu) if gpu else None,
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
    )


def _scored(
    queries: Any,
    request: Callable[[Any], _http.Request],
    what: str,
    series: Sequence[str] = (),
) -> Op:
    """Sends the queries in parts; the progress line says `Predicting N rows {what}`."""
    rows = _data.table(queries, what="queries")
    parts = _data.split(rows, series=series)
    label = f"Predicting {rows.num_rows:,} rows {what}"
    answers = []
    for index, part in enumerate(parts):
        shown = (
            label if len(parts) == 1 else f"{label}  part {index + 1} of {len(parts)}"
        )
        yield Say(shown, log=label)
        reply = yield from _answered(request(part), shown, label)
        answers.append(predictions_of(reply))
    return combined(answers)


def predictor_predict(predictor: Any, queries: Any, *, env: str, as_of: Any) -> Op:
    """Scores queries with a predictor, in parts by bytes."""
    name = name_of(predictor, "predictor")
    payload: dict[str, Any] = {}
    if as_of is not None:
        payload["as_of"] = (
            as_of.isoformat() if isinstance(as_of, datetime) else str(as_of)
        )
    return (
        yield from _scored(
            queries,
            lambda part: _http.predictors_predict(name, env, payload, part),
            f"with {name} in {env}",
        )
    )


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


def snapshot(state: State, data: Any, *, what: str = "context") -> Op:
    """Uploads a table once as an Arrow snapshot named by its digest; returns the digest.

    Refuses a table past the service's snapshot limits before sending it.
    """
    rows = _data.normalized(_data.table(data, what=what))
    digest = _data.table_digest(rows)
    if digest in state.snapshots:
        return digest, rows.num_rows
    body = _data.stream(rows)
    limits = yield from upload_limits(state)
    _data.check_table(
        what,
        rows.num_rows,
        len(body),
        (limits.snapshot_rows, limits.snapshot_bytes),
        holds="snapshot",
        hint='store it as a context, `gf.contexts.create("name", data=rows)`, which '
        "uploads in chunks, and pass that context instead",
        param=what,
    )
    try:
        yield _http.snapshot_probe(digest)
    except NotFound:
        yield Say(
            f"Uploading the {what}  {rows.num_rows:,} rows, {_data.size(len(body))}"
        )
        yield _http.snapshot_put(digest, body)
    state.snapshots.add(digest)
    return digest, rows.num_rows


def model_predict(
    state: State,
    model: str,
    *,
    context: Any,
    queries: Any,
    target: str,
    task: str | None,
    fields: Mapping[str, Any],
) -> Op:
    """Scores queries with a model, its context sent once by digest."""
    for key in fields:
        if key not in PREDICTOR_FIELDS or key in ("context", "model", "target", "task"):
            raise InvalidInput(
                f"models.predict() has no argument `{key}`",
                hint=_suggest(key, PREDICTOR_FIELDS),
                param=key,
            )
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
    }
    series = tuple(fields.get("series") or ())
    return (
        yield from _scored(
            queries,
            lambda part: _http.predict(payload, part),
            f"with {model}  {rows:,} context rows",
            series,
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
    """Twenty rows of a source's table or query."""
    if (table is None) == (sql is None):
        raise InvalidInput("preview reads one table= or one sql=")
    payload = {"table": table} if table is not None else {"sql": sql}
    reply = yield _http.sources_action(name_of(source, "source"), "preview", payload)
    result = reply.result or {}
    return _data.frame(result.get("columns"), result.get("rows"))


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
    """Lists the organization's keys."""
    reply = yield _http.keys_list()
    return loads(Key, (reply.result or {}).get("keys"))


def _new_key(result: Mapping[str, Any]) -> NewKey:
    token = result.get("token")
    if not isinstance(token, str):
        raise Internal("the service sent a new key without its token")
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
    """An `Estimate` with its large-context line, when the price has one."""
    estimate = load(Estimate, result)
    large = result.get("large_context")
    if isinstance(large, Mapping):
        estimate = replace(estimate, large_context=load(LargeContext, large))
    return estimate


def predict_estimate(
    model: str,
    task: str | None,
    context_rows: int,
    queries: int,
    inputs: int | None = None,
) -> Op:
    """Prices a prediction without making it (3.4), the large-context line included.

    `inputs` is the context's input columns, which with its rows place it
    against the large-context line; left out, the service takes 32.
    """
    payload: dict[str, Any] = {
        "model": model,
        "context_rows": context_rows,
        "queries": queries,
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
    timeout: float | str | timedelta | None = None,
) -> Op:
    """Uploads a training snapshot as Parquet in chunks; with `wait`, until the service has verified it.

    Left out, `timeout` is UPLOAD_TIMEOUT.

    Raises:
        CapacityExceeded: Before anything is sent, for a table past what one upload holds.
        InvalidInput: For an upload the service rejected.
    """
    _checked_name(name, "snapshot")
    meta = _metadata(metadata)
    rows = _data.normalized(_data.table(data))
    limits = yield from upload_limits(state)
    with _data.Spool(rows) as spool:
        total = spool.size
        _data.check_table(
            "snapshot",
            rows.num_rows,
            total,
            (limits.upload_rows, limits.upload_bytes),
            holds="upload",
            hint="split it into snapshots and train on them together",
            param="data",
        )
        shown = f"Uploading {name}  {rows.num_rows:,} rows, {_data.size(total)}"
        what = f"snapshot {name} {json.dumps(meta, sort_keys=True)} {tags}"
        key = _uploads.key(state.scope, what, _data.table_digest(rows), total)
        del rows  # The table can go while the bytes go up from the file.

        def still_open() -> Op:
            reply = yield _http.snapshots_get(name)
            return load(Snapshot, reply.result).state not in UPLOAD_DONE

        resumed = yield from _resumable(key, total, still_open)
        current: Snapshot | None = None
        request_id = None
        if resumed is not None:
            opened, held = resumed
            yield Say(f"{shown}, resuming at {_data.size(held)}")
        else:
            payload: dict[str, Any] = {
                "name": name,
                "bytes": total,
                "format": "parquet",
                "metadata": meta,
            }
            if tags:
                payload["tags"] = list(tags)
            reply = yield _http.snapshots_open(payload)
            opened, held = reply.result or {}, 0
            current, request_id = load(Snapshot, opened), reply.request_id
            yield Say(shown)
        yield from _chunks(
            name,
            spool,
            opened,
            int(opened.get("chunk_bytes") or limits.chunk_bytes),
            lambda offset, piece: _http.snapshots_bytes(name, piece, offset, total),
            start=held,
            key=key,
        )

    def check() -> Op:
        nonlocal current, request_id
        found = current
        current = None
        if found is None:
            answer = yield _http.snapshots_get(name)
            found, request_id = load(Snapshot, answer.result), answer.request_id
        if found.state in ("rejected", "expired"):
            raise InvalidInput(
                f"snapshot {name} was {found.state}"
                + (f": {found.error}" if found.error else "")
            )
        if not wait or found.state in UPLOAD_DONE:
            return found
        say = Say(f"Verifying {name}")
        return Pending(say, found.state, (found.state,), request_id=request_id)

    waiting = Waiting(
        f"snapshot {name}",
        f"gf.snapshots.get({name!r}) shows its state",
        timeout,
        UPLOAD_TIMEOUT,
        UPLOAD_STALL,
    )
    return (yield from wait_for(waiting, check))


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
    budget: Mapping[str, Any] | None = None,
    seed: int | None = None,
    tags: Sequence[str] | None = None,
) -> dict[str, Any]:
    """A run's `POST /runs` payload, leaving out the settings not given; nothing is sent.

    A run trains on `data`, which needs a `plan`, or on `phases`, whose
    `plan` is optional; `data` beside `phases`, or neither, is refused.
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
        "budget": budget,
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
        "budget": budget,
        "seed": seed,
        "tags": tags,
        "target": target,
    }
    payload.update({key: value for key, value in rest.items() if value is not None})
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
    points = []
    for event in events:
        body = event.body
        step = body.get("step", body.get("steps"))
        if (
            event.kind == "metrics"
            and step is not None
            and body.get("loss") is not None
        ):
            points.append((int(step), float(body["loss"]), body.get("validation_loss")))
    return replace(run, curve=tuple(points)) if points else run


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
    timeout: float | str | timedelta | None,
    poll: float,
    each: Callable[[RunEvent], Any] | None,
) -> Op:
    """Polls a run until it ends and returns it; `each` makes the step for each lineage event, once.

    A name follows the run that was its latest when it began. Left out,
    `timeout` is FINE_TUNE_TIMEOUT.
    """
    segment = run_segment(run)
    seen = 0

    def check() -> Op:
        nonlocal segment, seen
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
        say = None
        if each is None:
            from generalforecast import _render

            text, log = _render.run_progress(found)
            say = Say(text, log=log)
        # A run queued, or waiting for a GPU, may rightly sit still.
        moving = found.state != "queued" and found.waiting is None
        marker = (
            (found.state, found.phase, found.step, found.attempt, found.seconds)
            if moving
            else None
        )
        return Pending(
            say,
            found.state,
            marker,
            request_id=reply.request_id,
            what=f"run {segment}",
            hint=f"gf.runs.wait({segment!r}) picks it up again",
        )

    waiting = Waiting(
        f"run {segment}",
        f"gf.runs.wait({segment!r}) picks it up again",
        timeout,
        FINE_TUNE_TIMEOUT,
        RUN_STALL,
        poll,
    )
    return (yield from wait_for(waiting, check))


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
