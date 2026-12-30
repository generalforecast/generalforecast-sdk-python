# SPDX-FileCopyrightText: General Forecast, Inc.
# SPDX-License-Identifier: MIT

"""A fake General Forecast service, built from the contract's examples.

It serves the routes of `api/openapi.yaml` over real HTTP on loopback,
keeps its resources in memory, and records every request, so tests drive
the SDK end to end. Its canned answers (the catalog, a leaderboard, auth
status, logs, slices) are the contract's examples, and every request the
SDK sends and every reply the fake gives is checked against the route's
schemas (`tests/contract.py`): a test fails when they part ways.
"""

from __future__ import annotations

import hashlib
import json
import re
import threading
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import parse_qsl, urlsplit

import pyarrow as pa

from generalforecast import _data
from tests import contract

TOKEN = "gf_test_0123456789abcdefghijklmnopqrstuv"
CONSOLE = "https://app.generalforecast.com"
NOW = "2026-11-21T09:12:04Z"
EPOCH = 1795252324.0  # NOW, in Unix seconds
DAY = 86400.0
ARROW = "application/vnd.apache.arrow.stream"

ORIGIN = contract.example("contexts.get")["origin"]
LEADERBOARD = contract.example("experiments.get")["run"]["leaderboard"]
# The times of the surface spec's leaderboard sample.
for _entry, _seconds in zip(LEADERBOARD, (38.2, 51.0, 44.0), strict=False):
    _entry["seconds"] = _seconds
# The recommended sets of section 3.5, run when an experiment names no models.
RECOMMENDED = {
    "classification": ["kumo-medium", "tabicl-v2", "mitra-2", "kumo-small"],
    "regression": ["kumo-medium", "tabicl-v2", "mitra-2", "kumo-small"],
    "forecast": ["chronos-2", "timestral-209m"],
}


def digest(text: str) -> str:
    """A well-formed digest standing for `text`."""
    return "sha256:" + hashlib.sha256(text.encode()).hexdigest()


def origin(surface: str = "notebook") -> dict[str, Any]:
    """Where a resource was made, as the contract writes it."""
    return {
        **ORIGIN,
        "surface": surface,
        "notebook": ORIGIN["notebook"] if surface == "notebook" else None,
    }


def model(
    full: str,
    short: str,
    task: str,
    *,
    family: str | None = None,
    context_rows: int = 10_000_000,
    inputs: int = 10_000,
) -> dict[str, Any]:
    """A catalog entry as the plane serves one, shaped as the contract's `models.list` example.

    `limits` are the model's own, the engine catalog's `limits` of it, with
    no count of queries, and the plane names no warm shapes.
    """
    entry = contract.example("models.list")["models"][0]
    pinned = digest(full)
    accept_cells = min(10_000_000_000, 10_000_000 * inputs)
    whole_cells = min(accept_cells, context_rows * inputs)
    limits = {
        **entry["limits"],
        "context_rows": context_rows,
        "inputs": inputs,
        "accept": {
            **entry["limits"]["accept"],
            "columns": inputs,
            "cells": accept_cells,
        },
        "whole": {"rows": context_rows, "cells": whole_cells},
    }
    entry.update(
        model=f"{full}@{pinned}", name=full, short=short, task=task, family=family or short,
        repository=full, limits=limits, warm_shapes=[],
    )  # fmt: skip
    entry["artifact"] = {**entry["artifact"], "repository": full, "digest": pinned}
    if task != "classification":
        entry["trained_on"] = None
    return entry


CATALOG = [
    model("general-forecast/tabicl-v2-classifier", "tabicl-v2", "classification", family="tabicl"),
    model("general-forecast/tabicl-v2-regressor", "tabicl-v2", "regression", family="tabicl"),
    model("general-forecast/kumo-tabular-medium-classifier", "kumo-medium", "classification",
          family="kumo"),
    model("general-forecast/kumo-tabular-medium-regressor", "kumo-medium", "regression",
          family="kumo"),
    model("general-forecast/kumo-tabular-small-classifier", "kumo-small", "classification",
          family="kumo"),
    model("general-forecast/kumo-tabular-small-regressor", "kumo-small", "regression",
          family="kumo"),
    model("general-forecast/kumo-tabular-large-classifier", "kumo-large", "classification",
          family="kumo"),
    model("general-forecast/mitra-2-classifier", "mitra-2", "classification", context_rows=1024, inputs=64),
    model("general-forecast/mitra-2-regressor", "mitra-2", "regression", context_rows=1024, inputs=64),
    model("general-forecast/chronos-2", "chronos-2", "forecast", inputs=8),
    model("general-forecast/timestral-209m", "timestral-209m", "forecast", inputs=8),
]  # fmt: skip


# The most queries one model call decodes here, about where the engine's
# worker splits a large batch (`gf_engine.pieces`).
CALL_QUERIES = 4096


def model_calls(queries: int) -> int:
    """The model calls `queries` queries decode in, one at the least, as `timing.calls` counts them."""
    return max(1, -(-queries // CALL_QUERIES))


# The contract's price book's rates for tabicl-v2, USD per million cells,
# which the fake prices every model at: a context's cells fresh and cached,
# the queries' cells, and a fine-tune's training cells.
RATES = {"fresh": 1.00, "cached": 0.05, "queries": 0.10, "train": 0.020}


def priced(
    rows: int,
    *,
    fresh: int = 0,
    cached: int = 0,
    queries: int = 0,
    calls: int | None = None,
) -> dict[str, Any]:
    """A usage or an estimate in dollars, as pricing v2 writes one: the cells, then what each kind cost."""
    parts = {
        kind: round(cells * RATES[kind] / 1e6, 6)
        for kind, cells in (("fresh", fresh), ("cached", cached), ("queries", queries))
    }
    return {
        "calls": model_calls(rows) if calls is None else calls, "rows": rows, "precision": "fast",
        "cells": {"fresh": fresh, "cached": cached, "queries": queries},
        "models": [{"model": "tabicl-v2", "members": 1}],
        "usd": round(sum(parts.values()), 6), "fresh_usd": parts["fresh"],
        "cached_usd": parts["cached"], "query_usd": parts["queries"], "price_book": 0,
    }  # fmt: skip


def plan_of(fake: Fake) -> dict[str, Any]:
    """The organization's plan as `GET /v1/organization/plan` answers it: the contract's terms for `fake.plan`."""
    terms = {
        "starter": ("Starter", 30.0, {"seats": 3, "deployed_predictors": 1, "context_cells": 50000,
                                      "concurrent_requests": 8, "fine_tuning_runs": 0,
                                      "experiment_runs": 40, "experiments": 2000, "open_uploads": 2,
                                      "storage_bytes": 10000000000}),
        "premium": ("Premium", 200.0, {"seats": 25, "deployed_predictors": 5,
                                       "context_cells": 1000000, "concurrent_requests": 32,
                                       "fine_tuning_runs": 10, "experiment_runs": 40,
                                       "experiments": 2000, "open_uploads": 8,
                                       "storage_bytes": 1000000000000}),
        "enterprise": ("Enterprise", 400.0, {"seats": None, "deployed_predictors": 100,
                                             "context_cells": 128000000, "concurrent_requests": 1024,
                                             "fine_tuning_runs": 40, "experiment_runs": 160,
                                             "experiments": 2000, "open_uploads": 32,
                                             "storage_bytes": 2000000000000}),
    }  # fmt: skip
    name, included, limits = terms[fake.plan]
    paid = fake.plan != "starter"
    return {
        "plan": fake.plan, "plan_name": name, "period": "2026-11",
        "included_usd": included, "spent_usd": fake.spent_usd,
        "available_usd": None if fake.plan == "enterprise" else round(included - fake.spent_usd, 6),
        "entitlements": {"limits": limits, "features": {
            "training": paid, "retrieval": paid, "licensed_models": fake.plan == "enterprise",
            "audit_logs": fake.plan == "enterprise", "hipaa": fake.plan == "enterprise",
            "priority": {"starter": "standard", "premium": "prioritized"}.get(fake.plan, "dedicated"),
            "support": "private" if fake.plan == "enterprise" else "community"}},
        "used": {"seats": 2, "deployed_predictors": len(fake.predictors), "concurrent_requests": 0,
                 "storage_bytes": 1288490188, "open_uploads": 0},
        "upgrade_url": f"{CONSOLE}/#/settings/billing",
    }  # fmt: skip


# The permissions an API key may not hold, as `auth.status` marks them, and
# `operators:read`, which only a signed-in browser session uses.
NOT_KEY_GRANTABLE = {
    p["name"]
    for p in contract.example("auth.status")["permission_inventory"]
    if not p["key_grantable"]
} | {"operators:read"}


def entry(full: str) -> dict[str, Any]:
    """A catalog entry by full id or short name; classification for a short name with several."""
    return next(m for m in CATALOG if full in (m["name"], m["short"]))


def error_class(status: int, code: str, reason: str | None) -> str:
    """Who acts on an error, as the contract's `x-reasons` table says: capacity, fault or caller."""
    if status == 503 or reason in ("rate_limited", "concurrency_limit_reached"):
        return "capacity"
    if status >= 500 and status != 501:
        return "fault"
    return "caller"


class Refusal(Exception):
    """An error reply; a capacity answer carries Retry-After, and no other does."""

    def __init__(self, status: int, code: str, message: str, **extra: Any) -> None:
        super().__init__(message)
        given = {k: v for k, v in extra.items() if v is not None}
        given.setdefault("class", error_class(status, code, given.get("reason")))
        self.status, self.body = status, {"code": code, "message": message, **given}


@dataclass
class Call:
    """One request as the fake saw it.

    `path` is as sent; `routed` is the route it was answered as, an
    unprefixed product route under the fake's project as the plane rewrites
    one (`gfi.http.routes.implied`).
    """

    method: str
    path: str
    query: dict[str, str]
    headers: dict[str, str]
    payload: Any = None
    body: bytes = b""
    table: pa.Table | None = None
    envelope: dict[str, Any] | None = None
    routed: str = ""


@dataclass
class Fake:
    """The service's state; tests read and change it directly."""

    url: str = ""
    project: str = "acme"
    calls: list[Call] = field(default_factory=list)
    contexts: dict[str, dict[str, Any]] = field(default_factory=dict)
    uploads: dict[str, dict[str, Any]] = field(default_factory=dict)
    snapshots: dict[str, pa.Table] = field(default_factory=dict)
    experiments: dict[str, dict[str, Any]] = field(default_factory=dict)
    predictors: dict[str, dict[str, Any]] = field(default_factory=dict)
    sources: dict[str, dict[str, Any]] = field(default_factory=dict)
    keys: dict[str, dict[str, Any]] = field(default_factory=dict)
    writes: list[dict[str, Any]] = field(default_factory=list)
    chunk_bytes: int = 4096
    # False opens a snapshot upload naming no chunk size, so the client sends
    # chunks of the service's `limits.chunk_bytes`.
    snapshot_chunks: bool = True
    # The same for a context's resumable upload.
    context_chunks: bool = True
    # Contexts and snapshots upload to a signed object-store URL, query string
    # and all, as the hosted service's do; False answers `url: null`, as a
    # plane without object storage does, and takes the chunks at the bytes routes.
    signed_uploads: bool = True
    # Bytes at the end of every chunk a signed upload session does not keep,
    # answering 308 with a `Range` that says what it holds.
    chunk_loss: int = 0
    # An upload of up to this many bytes goes in one request (`route: single`).
    single_bytes: int = 0
    # How the next chunks fail, one an entry: `fail` keeps none of the chunk,
    # `drop` keeps it and fails the answer, as a dropped connection does.
    chunk_failures: list[str] = field(default_factory=list)
    chunks_kept: int = 0
    # How many times an upload of a context is refused while another of it finishes.
    busy: dict[str, int] = field(default_factory=dict)
    # Contexts another client creates just before this one's create arrives.
    raced: set[str] = field(default_factory=set)
    # The contexts an upload was opened of while another of theirs was still open.
    overlaps: list[str] = field(default_factory=list)
    polls_until_done: int = 2
    accept_predictions: int = 0
    # The final answers, as statuses, that polls of accepted predictions get
    # instead of their predictions, one an accepted prediction.
    final_failures: list[int] = field(default_factory=list)
    # Each prediction's request id and its stored final answer, as the plane
    # keeps them: a POST under a kept request id is replayed, unless its final
    # answer is one a client retries, which starts it afresh.
    kept: dict[str, tuple[int, Any, dict[str, str]]] = field(default_factory=dict)
    # Fewer context rows than the context holds that each prediction reads, with a warning.
    read_rows: int | None = None
    # More of the `context` every prediction answers with, and more `warnings`.
    context_fields: dict[str, Any] = field(default_factory=dict)
    # Queries, by row number, that every prediction skips, and why: as
    # `no_earlier_rows` (`selection.before`) or `no_key_rows` (`unkeyed: skip`).
    skip_rows: dict[int, str] = field(default_factory=dict)
    answer_warnings: list[str] = field(default_factory=list)
    # Batch jobs by id; a batch is planned, runs, and ends as `batch_ends` says
    # after `polls_until_done` reads, its results in parts of `batch_part_rows`.
    jobs: dict[str, dict[str, Any]] = field(default_factory=dict)
    batch_ends: str = "done"
    # What a deploy says its revision's calls will read fewer of.
    deploy_warnings: list[str] = field(default_factory=list)
    batch_part_rows: int = 1000
    # After this many prediction parts answered, every prediction answers a
    # 504 fault, as a pool that stopped answering does.
    predictions_before_faults: int | None = None
    answered: int = 0
    # False answers `available: false` to `sources.list`, as a plane that connects no sources.
    sources_available: bool = True
    # The sizes `auth.status` says the service takes data in, which it refuses past.
    limits: dict[str, int] = field(
        default_factory=lambda: contract.example("auth.status")["limits"]
    )
    # Whether the service fine-tunes, as `auth.status` says.
    trains: bool = True
    # The organization's plan: on `starter`, fine-tuning's resumable uploads,
    # synthetic batches and runs are refused with 402 `plan_required`.
    plan: str = "premium"
    # What the month has spent, as the plan says it.
    spent_usd: float = 12.5
    # False answers the plan route 404, as a server from before plans does.
    plans: bool = True
    # False answers an unprefixed product route (`/v1/contexts`) 404 `route
    # not found`, as gf serve and planes from before gfi#1009 do, which take
    # only `/v1/projects/{project}/contexts`. True holds the SDK to the
    # unprefixed routes: a project route it sends is an error, being deprecated.
    unprefixed: bool = True
    # False answers `auth/status` 404 `route not found`, as gf serve does.
    status_route: bool = True
    # The organization `auth.status` and a device login's token name, and
    # whether they name it as `organization`, as gfi#1009 does, beside its old
    # name `workspace`; False names it `workspace` alone, as a plane before.
    organization: dict[str, str] = field(
        default_factory=lambda: {"id": "ws-acme", "display_name": "Acme Analytics"}
    )
    names_organization: bool = True
    # True refuses predictions with 402 `spend_limit_reached`, the month's usage used up.
    spend_exhausted: bool = False
    # The plan's limits the fake counts, by key, past which it answers 402 `plan_limit_reached`.
    plan_limits: dict[str, int] = field(default_factory=dict)
    # The predictor revisions whose context a call has encoded, so later calls read it cached.
    encoded: set[str] = field(default_factory=set)
    # How many times a handler answers 503, a capacity answer, before it answers.
    fail: dict[str, int] = field(default_factory=dict)
    # How many times a handler answers 504, a fault, before it answers.
    faults: dict[str, int] = field(default_factory=dict)
    # The reasons of the 429s a handler answers, one a call, before it answers.
    throttle: dict[str, list[str]] = field(default_factory=dict)
    pending_logins: int = 1
    deploy_ends: str = "ready"
    training: dict[str, dict[str, Any]] = field(default_factory=dict)
    batches: dict[str, dict[str, Any]] = field(default_factory=dict)
    runs: dict[str, list[dict[str, Any]]] = field(default_factory=dict)
    run_ends: str = "finished"
    errors: list[str] = field(default_factory=list)
    # The key the tests call with never expires, as a key made with `expires=None`.
    key: dict[str, Any] = field(default_factory=lambda: {
        "id": "key-0f1e2d3c4b5a69788796", "name": "notebook-maya-mbp", "expires_at": None})  # fmt: skip
    catalog: list[dict[str, Any]] = field(default_factory=lambda: list(CATALOG))
    log_entries: list[dict[str, Any]] = field(
        default_factory=lambda: contract.example("environments.logs")["logs"]
    )
    source_errors: dict[str, dict[str, Any]] = field(default_factory=dict)
    # Every console page the fake linked to, fetched once it stops.
    links: set[str] = field(default_factory=set)

    def calls_to(self, method: str, pattern: str) -> list[Call]:
        """The calls whose path matches `pattern`."""
        return [
            c
            for c in self.calls
            if c.method == method and re.fullmatch(pattern, c.path)
        ]

    def link(self, part: str = "") -> str:
        """A console page, as the plane links one: the project in the query, the page in the fragment."""
        found = f"{self.url}/?project={self.project}" + (f"#/{part}" if part else "")
        self.links.add(found)
        return found

    def context_json(self, name: str, version: int | None = None) -> dict[str, Any]:
        ctx = self.contexts[name]
        out = {k: v for k, v in ctx.items() if not k.startswith("_")}
        if version is not None:
            found = [v for v in ctx["_versions"] if v["version"] == version]
            if not found:
                raise Refusal(
                    404, "NotFound", f"context {name} has no version {version}"
                )
            out.update(found[0])
        return out

    def handle(self, call: Call) -> tuple[int, Any, dict[str, str]]:
        for method, pattern, handler in ROUTES:
            if call.method != method:
                continue
            found = re.fullmatch(pattern, call.routed or call.path)
            if found:
                key = handler.__name__
                if self.fail.get(key):
                    self.fail[key] -= 1
                    raise Refusal(503, "Unavailable", "the service is busy")
                if self.faults.get(key):
                    self.faults[key] -= 1
                    raise Refusal(
                        504, "Unavailable", "the control plane did not answer in time"
                    )
                if self.throttle.get(key):
                    reason = self.throttle[key].pop(0)
                    standing = {
                        "rate_limited": {},
                        "concurrency_limit_reached": {
                            "param": "concurrent_requests",
                            "limit": 8,
                            "actual": 9,
                            "unit": "items",
                        },
                    }.get(reason, {"limit": 1, "actual": 1})
                    raise Refusal(429, "CapacityExceeded", f"refused: {reason}", reason=reason,
                                  **standing)  # fmt: skip
                return handler(self, call, *found.groups())
        raise Refusal(404, "NotFound", f"no route {call.method} {call.path}")


def budget_of(budget: Any) -> None:
    """Refuses a budget the plane refuses: anything but `{"usd": "50"}`, a positive decimal string."""
    if budget is None:
        return
    usd = budget.get("usd") if isinstance(budget, dict) and len(budget) == 1 else None
    if (
        not isinstance(usd, str)
        or not re.fullmatch(r"[0-9]+(\.[0-9]+)?", usd)
        or float(usd) <= 0
    ):
        raise Refusal(422, "ValidationError", 'budget is {"usd": "50"}, a positive number of dollars',
                      param="budget")  # fmt: skip


def ok(
    result: Any, status: int = 200, **headers: str
) -> tuple[int, Any, dict[str, str]]:
    return status, result, headers


def _named(count: int) -> list[dict[str, Any]]:
    return [
        {"name": f"c{i}", "type": "number", "missing": 0, "distinct": None}
        for i in range(count)
    ]


def _columns(table: pa.Table) -> list[dict[str, Any]]:
    out = []
    for name in table.column_names:
        column = table.column(name)
        kind = column.type
        type_ = (
            "number" if pa.types.is_integer(kind) or pa.types.is_floating(kind)
            else "boolean" if pa.types.is_boolean(kind) else "category"
        )  # fmt: skip
        out.append({"name": name, "type": type_, "missing": column.null_count,
                    "distinct": len(set(column.to_pylist()))})  # fmt: skip
    return out


def identified(fake: Fake, reply: dict[str, Any]) -> dict[str, Any]:
    """A reply naming the fake's organization: as `organization` and its old name `workspace`, or `workspace` alone."""
    reply = {**reply, "workspace": dict(fake.organization)}
    reply.pop("organization", None)
    if fake.names_organization:
        reply["organization"] = dict(fake.organization)
    return reply


def auth_status(fake: Fake, call: Call) -> Any:
    if not fake.status_route:
        raise Refusal(404, "NotFound", "route not found")
    status = contract.example("auth.status")
    status.update(
        principal={"kind": "api-key", "id": fake.key["id"], "project": fake.project},
        key={**fake.key, "project": fake.project}, email="maya@acme.com", machine="maya-mbp",
        url=fake.link(), trains=fake.trains, limits=fake.limits,
    )  # fmt: skip
    return ok(identified(fake, status))


def auth_logout(fake: Fake, call: Call) -> Any:
    return ok({"revoked": fake.key["id"]})


def organization_plan(fake: Fake, call: Call) -> Any:
    if not fake.plans:
        raise Refusal(404, "NotFound", f"no route {call.method} {call.path}")
    return ok(plan_of(fake))


def device_start(fake: Fake, call: Call) -> Any:
    assert call.payload["client"] in ("cli", "notebook")
    fake.login = dict(call.payload)  # type: ignore[attr-defined]
    grant = contract.example("device.start")
    grant.update(
        user_code="WXHG-PTRB",
        verification_uri=f"{fake.url}/device",
        verification_uri_complete=f"{fake.url}/device?code=WXHG-PTRB",
    )
    fake.links |= {grant["verification_uri"], grant["verification_uri_complete"]}
    return ok(grant)


def device_token(fake: Fake, call: Call) -> Any:
    if fake.pending_logins > 0:
        fake.pending_logins -= 1
        raise Refusal(400, "Unauthorized", "waiting for browser approval",
                      reason="authorization_pending")  # fmt: skip
    login = fake.login  # type: ignore[attr-defined]
    notebook = login["client"] == "notebook"
    expires = 1795295640.0 if notebook else 1803029524.0
    token = contract.example("device.token")
    token.update(
        access_token=TOKEN, expires_at=expires, project=fake.project,
        key={"id": "key-0f1e2d3c4b5a69788796", "name": f"{login['client']}-{login['machine']}",
             "project": fake.project, "expires_at": expires, "ephemeral": notebook},
        email="maya@acme.com", url=fake.link(),
    )  # fmt: skip
    return ok(identified(fake, token))


def _new_context(fake: Fake, payload: dict[str, Any], state: str) -> dict[str, Any]:
    name = payload["name"]
    source = payload.get("source")
    ctx = {
        "name": name, "kind": payload["kind"], "state": state, "version": None, "versions": 0,
        "digest": None, "rows": None, "columns": [], "id": payload.get("id"),
        "time": payload.get("time"),
        "source": {"kind": "bigquery", "table": None, "sql": None, **source} if source else None,
        "freshness_seconds": payload.get("freshness_seconds"), "read_at": None, "error": None,
        "predictors": [], "experiments": [], "fine_tunes": [], "origin": origin(),
        "created": NOW, "updated": NOW,
        "url": fake.link(f"data/contexts/{name}"), "_versions": [], "_rows": [],
    }  # fmt: skip
    if payload.get("columns"):
        ctx["columns"] = [{"name": k, "type": v, "missing": 0, "distinct": None}
                          for k, v in payload["columns"].items()]  # fmt: skip
    fake.contexts[name] = ctx
    return ctx


def _open_upload(fake: Fake, name: str, data: dict[str, Any]) -> Any:
    ctx = fake.contexts[name]
    if ctx["digest"] == data.get("digest"):
        return ok({**fake.context_json(name), "unchanged": True})
    version = ctx["versions"] + 1
    open_ = fake.uploads.get(name)
    if open_ is not None and not open_.get("done"):
        fake.overlaps.append(name)
    fake.uploads[name] = {"version": version, "bytes": data["bytes"], "data": b"",
                          "digest": data.get("digest"), "format": data["format"]}  # fmt: skip
    ctx["state"] = "uploading"
    ctx["file"] = data.get("file")
    out = fake.context_json(name)
    url = (
        f"{fake.url}{_signed(f'/uploads/contexts/{name}', name, version)}"
        if fake.signed_uploads
        else None
    )
    single = data["bytes"] <= fake.single_bytes
    out["upload"] = {"version": version, "url": url, "route": "single" if single else "resumable",
                     "chunk_bytes": data["bytes"] if single else fake.chunk_bytes}  # fmt: skip
    if not single and not fake.context_chunks:
        del out["upload"]["chunk_bytes"]
    return ok(out)


def _signed(path: str, name: str, version: int) -> str:
    """An upload URL as an object store signs one: the session rides in its query."""
    return f"{path}?uploadType=resumable&upload_id={_signed_session(name, version)}"


def _signed_session(name: str, version: int) -> str:
    return f"{name}-{version}"


def contexts_create(fake: Fake, call: Call) -> Any:
    payload = call.payload
    if payload["name"] in fake.raced:
        # Another client's first upload created it a moment before.
        fake.raced.discard(payload["name"])
        _new_context(fake, {"name": payload["name"], "kind": "snapshot"}, "ready")
    if payload["name"] in fake.contexts:
        raise Refusal(409, "Conflict", f"a context named {payload['name']} exists",
                      reason="already_exists")  # fmt: skip
    if payload.get("data"):
        _new_context(fake, payload, "uploading")
        return _open_upload(fake, payload["name"], payload["data"])
    if payload.get("source"):
        ctx = _new_context(fake, payload, "importing")
        ctx["_polls"] = fake.polls_until_done
        if payload["kind"] == "snapshot":
            ctx["_final"] = {"version": 1, "versions": 1, "digest": digest("customers@1"), "rows": 48210,
                             "columns": _named(9)}  # fmt: skip
        else:
            ctx["_final"] = {"rows": 12804, "columns": _named(11), "read_at": NOW}
        return ok(fake.context_json(payload["name"]))
    ctx = _new_context(fake, payload, "ready")
    ctx["rows"] = 0
    return ok(fake.context_json(payload["name"]))


def _busy(fake: Fake, name: str) -> None:
    """Refuses an upload while another of the context is finishing, as `busy` says, as the plane does (409 `context_busy`)."""
    if fake.busy.get(name):
        fake.busy[name] -= 1
        raise Refusal(409, "Conflict", f"context {name} took another upload as version 2 at the same time",
                      reason="context_busy", hint="send one upload of a context at a time")  # fmt: skip


def contexts_version(fake: Fake, call: Call, name: str) -> Any:
    if name not in fake.contexts:
        raise Refusal(404, "NotFound", f"no context {name}")
    _busy(fake, name)
    return _open_upload(fake, name, call.payload["data"])


def contexts_bytes(fake: Fake, call: Call, name: str, version: str) -> Any:
    """A chunk at `offset` of a version's upload, as the plane's bytes route takes one.

    No bytes answers what is held; a chunk sent again is taken as the first
    time; one past what is held is refused with what is held as `actual`.
    """
    upload = fake.uploads.get(name)
    if upload is None or int(version) != upload["version"] or upload.get("done"):
        raise Refusal(404, "NotFound", f"context {name} has no upload of version {version} open",
                      param="version")  # fmt: skip
    held, offset = len(upload["data"]), int(call.query["offset"])
    if not call.body:
        return ok({"received": held})
    _failing(fake)
    if offset > held:
        raise Refusal(409, "Conflict", f"the upload of {name} holds {held:,} bytes, not {offset:,}",
                      reason="upload_offset", actual=held,
                      hint=f"send the bytes from byte {held:,}")  # fmt: skip
    return ok({"received": _receive(fake, name, call.body, offset)})


def _failing(fake: Fake) -> None:
    """Fails a chunk as `chunk_failures` says: `ok` takes it, `fail` keeps none of it, `drop` keeps it and fails the answer, as a dropped connection does."""
    taken = fake.chunk_failures and fake.chunk_failures[0] in ("ok", "fail")
    if taken and fake.chunk_failures.pop(0) == "fail":
        raise Refusal(500, "Internal", "the upload session failed")


def _dropped(fake: Fake) -> None:
    if fake.chunk_failures and fake.chunk_failures[0] == "drop":
        fake.chunk_failures.pop(0)
        raise Refusal(500, "Internal", "the connection was reset")


def _content_range(call: Call) -> tuple[int, int]:
    """A chunk's first byte and the upload's total, from its `Content-Range: bytes first-last/total`."""
    found = re.fullmatch(
        r"bytes (\d+)-(\d+)/(\d+)", call.headers.get("content-range", "")
    )
    assert found and int(found[2]) - int(found[1]) + 1 == len(call.body), (
        "Content-Range names the chunk"
    )
    return int(found[1]), int(found[3])


def _session(fake: Fake, call: Call, session: str) -> tuple[int, bytes] | None:
    """A chunk sent to a signed resumable session: its first byte and what the session keeps of it, all but `chunk_loss` bytes.

    None for a `bytes */total` request of no bytes, which asks what is held.
    """
    assert call.query == {"uploadType": "resumable", "upload_id": session}, (
        "a signed upload URL keeps its query string"
    )
    assert "authorization" not in call.headers, "an upload URL carries no credential"
    if re.fullmatch(r"bytes \*/\d+", call.headers.get("content-range", "")):
        assert not call.body, "a status request sends no bytes"
        return None
    _failing(fake)
    start, _ = _content_range(call)
    return start, call.body[: max(1, len(call.body) - fake.chunk_loss)]


def _resumed(held: int, total: int) -> Any:
    """A session's answer: 308 with the bytes it holds while it waits for more, 200 once it holds them all."""
    if held < total:
        return 308, None, {"Range": f"bytes=0-{held - 1}"} if held else {}
    return ok(None)


def contexts_signed_upload(fake: Fake, call: Call, name: str) -> Any:
    """A chunk sent to a context's signed upload URL, the object store's and not an API route."""
    upload = fake.uploads.get(name)
    if upload is None:
        raise Refusal(410, "NotFound", "the upload session is gone")
    sent = _session(fake, call, _signed_session(name, upload["version"]))
    held = len(upload["data"])
    if sent is not None and sent[0] <= held and not upload.get("done"):
        held = _receive(fake, name, sent[1], sent[0])
    return _resumed(held, upload["bytes"])


def _receive(fake: Fake, name: str, chunk: bytes, offset: int) -> int:
    """Puts a chunk at `offset` of a context's open upload, verifying the version on its last byte as the plane does.

    A chunk sent again is taken as the first time. The plane hashes the
    table it was sent (`table_digest`), whatever digest the upload
    announced, reads Parquet or Arrow as it is uploaded, and drops a
    version whose rows are the latest's. A dropped connection (`drop`)
    keeps the chunk and fails the answer.
    """
    upload = fake.uploads[name]
    upload["data"] = upload["data"][:offset] + chunk
    fake.chunks_kept += 1
    if len(upload["data"]) == upload["bytes"]:
        upload["done"] = True
        table = _read_upload(upload["format"], upload["data"])
        found = _data.table_digest(table)
        if upload["digest"] != found:
            fake.errors.append(f"context {name}: the upload announced {upload['digest']}, its table is {found}")  # fmt: skip
        ctx = fake.contexts[name]
        if found == ctx["digest"]:
            ctx.update(state="ready")
            _dropped(fake)
            return len(upload["data"])
        ctx.update(state="verifying", version=upload["version"], versions=upload["version"],
                   digest=found, rows=table.num_rows, columns=_columns(table),
                   updated=NOW, _polls=1)  # fmt: skip
        ctx["_versions"].append({"version": upload["version"], "digest": found,
                                 "rows": table.num_rows})  # fmt: skip
        ctx["_rows"] = table.to_pylist()
        # A context's version is a snapshot of the project's, named by its digest.
        fake.snapshots[found] = table
    _dropped(fake)
    return len(upload["data"])


def _read_upload(kind: str, body: bytes) -> pa.Table:
    """An upload's table, from the format it was announced in."""
    if kind == "arrow":
        source = pa.BufferReader(body)
        try:
            return pa.ipc.open_file(source).read_all()
        except pa.ArrowInvalid:
            return pa.ipc.open_stream(pa.BufferReader(body)).read_all()
    assert kind == "parquet", f"the fake reads no {kind} upload"
    return _data.read_parquet(body)


def contexts_get(fake: Fake, call: Call, name: str) -> Any:
    if name not in fake.contexts:
        raise Refusal(404, "NotFound", f"no context named `{name}`")
    ctx = fake.contexts[name]
    if ctx.get("_polls"):
        ctx["_polls"] -= 1
        if ctx["state"] == "importing":
            ctx["rows"] = 31200 if ctx["_polls"] else ctx["_final"]["rows"]
        if not ctx["_polls"]:
            ctx.update(ctx.pop("_final", {}), state="ready")
    version = call.query.get("version")
    return ok(fake.context_json(name, int(version) if version else None))


def contexts_list(fake: Fake, call: Call) -> Any:
    return ok({"contexts": [fake.context_json(n) for n in fake.contexts]})


def contexts_refresh(fake: Fake, call: Call, name: str) -> Any:
    ctx = fake.contexts[name]
    version = (ctx["version"] or 0) + 1
    ctx["state"], ctx["_polls"] = "importing", fake.polls_until_done
    ctx["_final"] = {
        "version": version,
        "versions": version,
        "digest": digest(f"{name}@{version}"),
        "rows": 48377,
    }
    return ok(fake.context_json(name))


def contexts_rows(fake: Fake, call: Call, name: str) -> Any:
    ctx = fake.contexts[name]
    limit = int(call.query.get("limit", 20))
    start = int(call.query.get("after", 0))
    names = [c["name"] for c in ctx["columns"]]
    rows = [
        {n: r.get(n) for n in names}
        for r in ctx["_rows"][start : start + min(limit, 3)]
    ]
    after = start + len(rows)
    return ok({"columns": ctx["columns"], "rows": rows,
               "next": str(after) if after < len(ctx["_rows"]) else None})  # fmt: skip


# The most rows or labels one write takes, as the contract has it.
WRITE_ITEMS = 10_000


def contexts_write(fake: Fake, call: Call, name: str, verb: str) -> Any:
    payload = dict(call.payload)
    if call.table is not None:
        assert verb == "append", "only an append takes Arrow"
        payload["rows"] = call.table.to_pylist()
        payload["arrow"] = True
    fake.writes.append({"context": name, "verb": verb, **payload})
    items = payload.get("rows") or payload.get("labels") or []
    if len(items) > WRITE_ITEMS:
        raise Refusal(422, "CapacityExceeded", f"a write takes at most {WRITE_ITEMS:,} rows; this has {len(items):,}",
                      limit=WRITE_ITEMS, actual=len(items), unit="rows")  # fmt: skip
    return ok({"context": name, "write_id": call.payload["write_id"], "operation": verb,
               "rows": len(items), "sequence": 1900 + len(fake.writes),
               "accepted_at": 1761400100.0, "durably_accepted": True})  # fmt: skip


def contexts_delete(fake: Fake, call: Call, name: str) -> Any:
    if fake.contexts[name]["predictors"]:
        raise Refusal(409, "Conflict", f"the predictor {fake.contexts[name]['predictors'][0]} serves {name}",
                      reason="context_in_use")  # fmt: skip
    del fake.contexts[name]
    return ok({"name": name, "deleted": True})


def _streamed(fake: Fake, call: Call) -> pa.Table:
    """A streamed snapshot's table, refused past `snapshot_rows` or `snapshot_bytes` as the plane's storage does."""
    table = _data.read_stream(call.body)
    if (
        len(call.body) > fake.limits["snapshot_bytes"]
        or table.num_rows > fake.limits["snapshot_rows"]
    ):
        raise Refusal(
            422, "CapacityExceeded", "snapshot exceeds the decoded row or byte limit"
        )
    return table


def _plan_required(fake: Fake) -> None:
    """Refuses fine-tuning, its resumable uploads and synthetic batches on the Starter plan, as the plane does."""
    if fake.plan == "starter":
        raise Refusal(
            402,
            "PaymentRequired",
            "the Starter plan does not include fine-tuning; upgrade to Premium to fine-tune models",
            reason="plan_required",
            param="training",
        )


def _plan_limit(fake: Fake, param: str, actual: int, hint: str) -> None:
    """Refuses what would take a counted plan limit past `fake.plan_limits`, as the plane does."""
    limit = fake.plan_limits.get(param)
    if limit is not None and actual > limit:
        words = param.replace("_", " ")
        words = words[:-1] if limit == 1 and words.endswith("s") else words
        unit = {"context_cells": "cells", "storage_bytes": "bytes"}.get(param, "items")
        raise Refusal(402, "PaymentRequired", f"the {fake.plan.capitalize()} plan allows "
                      f"{limit} {words}", reason="plan_limit_reached", param=param,
                      limit=limit, actual=actual, unit=unit, hint=hint)  # fmt: skip


def snapshots_put(fake: Fake, call: Call) -> Any:
    digest = call.query["digest"]
    if not call.body:
        if digest not in fake.snapshots:
            raise Refusal(404, "NotFound", f"no snapshot {digest}")
        return ok({"digest": digest, "rows": fake.snapshots[digest].num_rows})
    table = _streamed(fake, call)
    found = _data.table_digest(table)
    if found != digest:
        fake.errors.append(
            f"PUT /snapshots?digest={digest} sent a table whose digest is {found}"
        )
        raise Refusal(422, "ValidationError", f"the table's digest is {found}, not {digest}",
                      param="digest")  # fmt: skip
    fake.snapshots[digest] = table
    return ok({"digest": digest, "rows": table.num_rows}, 201)


# What each finished entry's calls read and cost: $0.013, the contract's example's.
ENTRY_CELLS = {"fresh": 12000, "cached": 0, "queries": 10000}
NO_CELLS = {"fresh": 0, "cached": 0, "queries": 0}


def _entries(models: list[str]) -> list[dict[str, Any]]:
    """Finished leaderboard entries for these models, the contract's example where it has one."""
    known = {e["short"]: e for e in LEADERBOARD}
    out = []
    for name in models:
        found = entry(name)
        base = known.get(found["short"]) or dict(LEADERBOARD[-1], score=0.9)
        out.append(dict(base, model=found["name"], short=found["short"],
                        usd=priced(0, **ENTRY_CELLS)["usd"], cells=dict(ENTRY_CELLS)))  # fmt: skip
    return out


def finished(count: int) -> dict[str, Any]:
    """What a finished run of `count` models read and cost, its entries added up."""
    cells = {kind: n * count for kind, n in ENTRY_CELLS.items()}
    return {"rows": 6513 * count, "usd": priced(0, **cells)["usd"], "cells": cells}


def _run(
    fake: Fake,
    experiment: str,
    number: int,
    models: list[str],
    state: str,
    precision: str = "fast",
) -> dict[str, Any]:
    return {
        "experiment": experiment, "number": number, "state": state, "stale": False,
        "models": [entry(m)["name"] for m in models], "metric": "auroc", "lower_is_better": False,
        "held_rows": 6513, "context_rows": 26048, "repeats": 1, "precision": precision,
        "leaderboard": [dict(e, state="queued", score=None, interval=None, usd=0.0, cells=NO_CELLS)
                        for e in _entries(models)],
        "rows": 0, "usd": 0.0, "cells": NO_CELLS, "created": NOW, "started": None, "finished": None,
        "origin": origin(), "error": None, "url": fake.link(f"experiments/{experiment}?run={number}"),
        "_polls": fake.polls_until_done,
    }  # fmt: skip


def _experiment_json(fake: Fake, name: str, number: int | None) -> dict[str, Any]:
    exp = fake.experiments[name]
    runs = exp["_runs"]
    out = {k: v for k, v in exp.items() if not k.startswith("_")}
    run = runs[(number or len(runs)) - 1] if runs else None
    if run is not None and run["state"] in ("queued", "running"):
        run["_polls"] -= 1
        if run["_polls"] <= 0:
            count = len(run["leaderboard"])
            run.update(state="finished", leaderboard=_entries(run["models"]), **finished(count),
                       started="2026-11-21T09:10:52Z", finished=NOW)  # fmt: skip
        else:
            run["state"] = "running"
            if len(run["leaderboard"]) > 1:
                run["leaderboard"][0] = _entries(run["models"])[0]
    out["run"] = (
        {k: v for k, v in run.items() if not k.startswith("_")} if run else None
    )
    out["runs"] = [{"number": r["number"], "state": r["state"], "models": r["models"],
                    "best": r.get("_best", "tabicl-v2"), "score": r.get("_score", 0.931),
                    "origin": origin(), "created": NOW} for r in runs]  # fmt: skip
    return out


def experiments_create(fake: Fake, call: Call) -> Any:
    payload = dict(call.payload)
    context = payload["context"]
    if context not in fake.contexts:
        raise Refusal(404, "NotFound", f"no context named `{context}`")
    columns = [c["name"] for c in fake.contexts[context]["columns"]]
    if columns and payload["target"] not in columns:
        raise Refusal(422, "ValidationError", f"the context {context} has no column `{payload['target']}`",
                      hint="a similar column exists: `income`", param="target")  # fmt: skip
    task = payload.get("task") or "classification"
    models = payload.pop("models", None) or RECOMMENDED[task]
    # A run's, not the setup's: the setup a dry run answers holds none.
    precision = payload.pop("precision", "fast")
    if payload.pop("dry_run", False):
        estimate = priced(19539, fresh=36000, queries=31000, calls=6)
        return ok(
            {"setup": payload, "estimate": {**estimate, "warnings": []}, "warnings": []}
        )
    name = payload.get("name") or f"{context}-{payload['target']}"
    fake.experiments[name] = {
        "name": name, "title": payload.get("title") or "", "context": context,
        "context_version": payload.get("version") or fake.contexts[context]["version"],
        "target": payload["target"], "task": task,
        "id": payload.get("id"), "time": payload.get("time"), "inputs": payload.get("inputs") or [],
        "types": payload.get("types") or {}, "sql": payload.get("sql"),
        "holdout": payload.get("holdout") or {"kind": "random", "fraction": 0.2},
        "metric": "auroc", "origin": origin(), "created": NOW, "updated": NOW,
        "url": fake.link(f"experiments/{name}"),
        "_runs": [_run(fake, name, 1, models, "queued", precision)],
        "_setup": payload,
    }  # fmt: skip
    out = _experiment_json(fake, name, 1)
    return ok(out)


def experiments_get(fake: Fake, call: Call, name: str) -> Any:
    if name not in fake.experiments:
        raise Refusal(404, "NotFound", f"no experiment named `{name}`")
    run = call.query.get("run")
    return ok(_experiment_json(fake, name, int(run) if run else None))


def experiments_list(fake: Fake, call: Call) -> Any:
    names = [n for n, e in fake.experiments.items()
             if not call.query.get("context") or e["context"] == call.query["context"]]  # fmt: skip
    start = int(call.query.get("after", 0))
    page = names[start : start + 1]
    found = []
    for n in page:
        item = _experiment_json(fake, n, None)
        if item["run"]:
            item["run"]["leaderboard"] = []
        found.append(item)
    after = start + 1
    return ok(
        {"experiments": found, "next": str(after) if after < len(names) else None}
    )


def experiments_update(fake: Fake, call: Call, name: str) -> Any:
    exp = fake.experiments[name]
    exp["_updates"] = [*exp.get("_updates", []), call.payload]
    for key, value in call.payload.items():
        if key in exp:
            exp[key] = value
    for run in exp["_runs"]:
        run["stale"] = True
    return ok(_experiment_json(fake, name, None))


def experiments_run(fake: Fake, call: Call, name: str) -> Any:
    exp = fake.experiments[name]
    models = call.payload.get("models") or ["tabicl-v2"]
    run = _run(fake, name, len(exp["_runs"]) + 1, models, "queued",
               call.payload.get("precision", "fast"))  # fmt: skip
    exp["_runs"].append(run)
    return ok({k: v for k, v in run.items() if not k.startswith("_")})


def experiments_cancel(fake: Fake, call: Call, name: str, number: str) -> Any:
    run = fake.experiments[name]["_runs"][int(number) - 1]
    cells = {"fresh": 4000, "cached": 0, "queries": 0}
    run.update(state="cancelled", _polls=0, usd=priced(0, **cells)["usd"], cells=cells)
    run["leaderboard"] = [e if e["state"] == "finished" else dict(e, state="cancelled")
                          for e in run["leaderboard"]]  # fmt: skip
    return ok({k: v for k, v in run.items() if not k.startswith("_")})


def experiments_rows(fake: Fake, call: Call, name: str, number: str) -> Any:
    after = int(call.query.get("after", 0))
    held = contract.example("experiments.rows")
    held["rows"] = [dict(held["rows"][0], row=after + i) for i in range(2)]
    held["model"] = entry(call.query.get("model") or "tabicl-v2")["name"]
    held["next"] = "2" if after == 0 else None
    return ok(held)


def experiments_slices(fake: Fake, call: Call, name: str, number: str) -> Any:
    found = contract.example("experiments.slices")
    found["slices"].append({"column": "education", "value": "HS-grad", "rows": 2096,
                            "score": 0.902, "delta": -0.029})  # fmt: skip
    return ok(found)


def experiments_delete(fake: Fake, call: Call, name: str) -> Any:
    del fake.experiments[name]
    return ok({"name": name, "deleted": True})


def _resolved(fake: Fake, spec: dict[str, Any]) -> dict[str, Any]:
    found = next(
        (m for m in fake.catalog if spec["model"] in (m["short"], m["name"])), None
    )
    if found is None:
        raise Refusal(404, "NotFound", f"no model named `{spec['model']}`", param="spec.model",
                      hint="a similar model exists: `kumo-medium`; `gf models list` shows them all")  # fmt: skip
    name, _, pinned = str(spec["context"]).partition("@")
    ctx = fake.contexts.get(name)
    if ctx is None:
        raise Refusal(404, "NotFound", f"no context named `{name}`")
    return {"model": found["name"], "short": found["short"],
            "model_digest": found["artifact"]["digest"],
            "base_digest": (found.get("derived") or {}).get("base_digest"),
            "task": spec.get("task") or found["task"],
            "context": name, "context_version": int(pinned) if pinned else ctx["version"],
            "context_digest": ctx["digest"],
            "context_rows": ctx["rows"] if ctx["kind"] == "snapshot" else None,
            "inputs": [c["name"] for c in ctx["columns"] if c["name"] != spec["target"]],
            "types": {}}  # fmt: skip


def _deploy(
    fake: Fake, name: str, spec: dict[str, Any], env: str, dry_run: bool, create: bool
) -> Any:
    resolved = _resolved(fake, spec)
    existing = fake.predictors.get(name)
    if existing is None:
        action, number = "created", 1
        changes = _changes(None, spec, resolved)
    else:
        serving = existing["environments"].get(env, {}).get("revision")
        current = existing["_revisions"][serving - 1] if serving else None
        if current is not None and current["resolved"] == resolved:
            return ok({"predictor": name, "env": env, "action": "unchanged", "changes": [],
                       "revision": current, "environment": _shown(existing["environments"][env])})  # fmt: skip
        action, number = "updated", len(existing["_revisions"]) + 1
        changes = _changes(current, spec, resolved)
    revision = {"predictor": name, "number": number, "status": "pending" if dry_run else "building",
                "lock_digest": digest(json.dumps({"spec": spec, "resolved": resolved}, sort_keys=True)),
                "spec": spec, "resolved": resolved, "origin": origin(), "created": NOW}  # fmt: skip
    environment = {"name": env, "revision": number, "state": "starting", "generation": number,
                   "resolved": resolved, "calls_today": 0, "p50_seconds": None, "updated": NOW,
                   "url": fake.link(f"predictors/{name}"), "_polls": fake.polls_until_done,
                   "_final": fake.deploy_ends}  # fmt: skip
    if not dry_run:
        if existing is None:
            existing = fake.predictors[name] = {
                "name": name, "_revisions": [], "environments": {}, "created": NOW,
                "url": fake.link(f"predictors/{name}"), "origin": origin(),
            }  # fmt: skip
            ctx = fake.contexts[resolved["context"]]
            ctx["predictors"] = [*ctx["predictors"], name]
        existing["_revisions"].append(revision)
        previous = existing["environments"].get(env)
        environment["_previous"] = previous["revision"] if previous else None
        existing["environments"][env] = environment
    if dry_run:
        environment = (existing or {}).get("environments", {}).get(env)
    return ok({"predictor": name, "env": env, "action": action, "changes": changes,
               "warnings": list(fake.deploy_warnings),
               "revision": revision, "environment": _shown(environment) if environment else None})  # fmt: skip


def _shown(item: dict[str, Any]) -> dict[str, Any]:
    """A stored resource without the fake's own bookkeeping."""
    return {k: v for k, v in item.items() if not k.startswith("_")}


def _changes(
    current: dict[str, Any] | None, spec: dict[str, Any], resolved: dict[str, Any]
) -> list[dict[str, Any]]:
    """What a spec changes, as the contract's example writes it: the model by short name, the context pinned."""
    before = dict(current["spec"]) if current else {}
    after = dict(spec)
    if current:
        was = current["resolved"]
        before.update(
            model=was["short"], context=f"{was['context']}@{was['context_version']}"
        )
    after.update(
        model=resolved["short"],
        context=f"{resolved['context']}@{resolved['context_version']}",
    )
    keys = dict.fromkeys(["model", "context", "target", *before, *after])
    return [{"field": k, "before": None if before.get(k) is None else _text(before[k]),
             "after": None if after.get(k) is None else _text(after[k])}
            for k in keys if before.get(k) != after.get(k)]  # fmt: skip


def _text(value: Any) -> str:
    return ", ".join(map(str, value)) if isinstance(value, list) else str(value)


def predictors_create(fake: Fake, call: Call) -> Any:
    name = call.payload["name"]
    if name in fake.predictors:
        raise Refusal(
            409, "Conflict", f"a predictor named {name} exists", reason="already_exists"
        )
    _plan_limit(fake, "deployed_predictors", len(fake.predictors) + 1,
                "delete a predictor to deploy another, or move to a larger plan")  # fmt: skip
    return _deploy(fake, name, call.payload["spec"], call.payload["env"], False, True)


def predictors_deploy(fake: Fake, call: Call, name: str) -> Any:
    p = call.payload
    return _deploy(fake, name, p["spec"], p["env"], bool(p.get("dry_run")), False)


def predictors_update(fake: Fake, call: Call, name: str) -> Any:
    existing = fake.predictors[name]
    env = call.payload["env"]
    serving = existing["environments"][env]["revision"]
    spec = dict(existing["_revisions"][serving - 1]["spec"])
    for key, value in call.payload["spec"].items():
        if value is None:
            spec.pop(key, None)
        else:
            spec[key] = value
    return _deploy(fake, name, spec, env, False, False)


def _predictor_json(fake: Fake, name: str) -> dict[str, Any]:
    p = fake.predictors[name]
    production = p["environments"].get("production") or next(
        iter(p["environments"].values())
    )
    revision = p["_revisions"][production["revision"] - 1]
    envs = {k: _shown(v) for k, v in p["environments"].items()}
    return {"name": name, "spec": revision["spec"], "revision": revision["number"],
            "environments": envs, "origin": p["origin"], "created": NOW, "url": p["url"],
            "resolved": revision["resolved"]}  # fmt: skip


def predictors_get(fake: Fake, call: Call, name: str) -> Any:
    if name not in fake.predictors:
        raise Refusal(404, "NotFound", f"no predictor named `{name}`")
    return ok(_predictor_json(fake, name))


def predictors_list(fake: Fake, call: Call) -> Any:
    return ok({"predictors": [_predictor_json(fake, n) for n in fake.predictors]})


def predictors_revisions(fake: Fake, call: Call, name: str) -> Any:
    return ok({"revisions": list(reversed(fake.predictors[name]["_revisions"]))})


def predictors_environment(fake: Fake, call: Call, name: str, env: str) -> Any:
    environment = fake.predictors[name]["environments"][env]
    if environment.get("_polls"):
        environment["_polls"] -= 1
        if not environment["_polls"]:
            environment["state"] = environment.get("_final", "ready")
            revisions = fake.predictors[name]["_revisions"]
            revision = revisions[environment["revision"] - 1]
            if revision["status"] == "building":
                revision["status"] = (
                    "ready" if environment["state"] == "ready" else "failed"
                )
            if environment["state"] == "failed":
                environment["error"] = {
                    "message": "the replica exited loading the model",
                    "request_id": "r-8f2c41d0",
                    "serving_revision": environment.get("_previous"),
                }
    return ok(_shown(environment))


def predictors_move(fake: Fake, call: Call, name: str, env: str, verb: str) -> Any:
    p = fake.predictors[name]
    target = p["environments"].get(env)
    if call.payload.get("revision"):
        number = call.payload["revision"]
    elif verb == "promote":
        number = p["environments"][call.payload["from_env"]]["revision"]
    else:
        number = target["_previous"]
    p["environments"][env] = {
        "name": env, "revision": number, "state": "starting",
        "generation": (target or {}).get("generation", 0) + 1,
        "resolved": p["_revisions"][number - 1]["resolved"], "calls_today": 0,
        "p50_seconds": None, "updated": NOW, "url": p["url"], "_polls": 1,
        "_previous": (target or {}).get("revision"),
    }  # fmt: skip
    return ok(_shown(p["environments"][env]))


def predictors_logs(fake: Fake, call: Call, name: str, env: str) -> Any:
    limit = int(call.query.get("limit", 100))
    entries = fake.log_entries[:limit]
    return ok(
        {
            "logs": entries,
            "next": entries[-1]["id"] if entries else None,
            "previous": None,
        }
    )


def predictors_delete(fake: Fake, call: Call, name: str) -> Any:
    del fake.predictors[name]
    return ok({"name": name, "deleted": True})


def _answer(fake: Fake, call: Call, predictor: str | None) -> Any:
    assert call.table is not None, "queries arrive as Arrow"
    assert call.envelope is not None and call.envelope["api_version"] == "gf/v1"
    if (
        fake.predictions_before_faults is not None
        and fake.answered >= fake.predictions_before_faults
    ):
        raise Refusal(
            504,
            "Unavailable",
            "hosted inference did not answer in time",
            reason="timeout",
        )
    fake.answered += 1
    if fake.spend_exhausted:
        raise Refusal(402, "PaymentRequired", "this month's included usage and its overage are used up",
                      reason="spend_limit_reached")  # fmt: skip
    if fake.accept_predictions > 0:
        fake.accept_predictions -= 1
        return ok({"id": "pred-0123456789abcdef01234567", "state": "starting", "created": 1795252324.0,
                   "retry_after": 1}, 202,
                  Location="/v1/predictions/pred-0123456789abcdef01234567")  # fmt: skip
    rows = call.table.num_rows
    payload = call.envelope["payload"]
    classes = ["<=50K", ">50K"]
    snapshot = fake.snapshots.get((payload.get("context") or {}).get("snapshot"))
    if snapshot is not None and payload.get("target") in snapshot.column_names:
        classes = sorted(
            {str(v) for v in snapshot.column(payload["target"]).to_pylist()}
        )
    share = 1 / len(classes)
    predictions = [{"id": i, "label": classes[0],
                    "probabilities": {c: share for c in classes}} for i in range(rows)]  # fmt: skip
    # The model decides the task, as gf-server's does; a short name is a classifier's here.
    task = next(
        (m["task"] for m in fake.catalog if m["name"] == payload.get("model")),
        "classification",
    )
    if task == "regression":
        predictions = [{"value": 1.5, "quantiles": {str(q): q for q in payload.get("quantiles", [])}}
                       for _ in range(rows)]  # fmt: skip
    if task == "forecast":
        predictions = [{"value": 2.0, "quantiles": {f"{q:g}": q for q in payload.get("quantiles", [])}}
                       for _ in range(rows)]  # fmt: skip
    for index, why in fake.skip_rows.items():
        if index < rows:
            predictions[index] = {"id": index, "skipped": why}
    fake.last_prediction = payload  # type: ignore[attr-defined]
    held = (payload.get("context") or {}).get("snapshot")
    context = {"source": "snapshot", "name": None, "version": None,
               "digest": held or digest(str(predictor)), "rows": 26048, "as_of": None,
               "read": fake.read_rows or 26048, "how": "core" if fake.read_rows else "whole",
               "why": "whole_limit" if fake.read_rows else None}  # fmt: skip
    if "selection" in payload:
        context.update(_selection_read(payload["selection"], rows))
    context.update(fake.context_fields)
    skipped = [w for i, w in fake.skip_rows.items() if i < rows]
    if skipped.count("no_earlier_rows"):
        context["window"] = {**context.get("window", {"before": "time"}),
                             "skipped": skipped.count("no_earlier_rows")}  # fmt: skip
    if skipped.count("no_key_rows"):
        context["key"] = {**context.get("key", {"columns": ["store"], "read": "nearest"}),
                          "skipped": skipped.count("no_key_rows")}  # fmt: skip
    return ok({
        "model": f"{CATALOG[0]['name']}@{CATALOG[0]['artifact']['digest']}", "task": "classification",
        "predictor": predictor, "revision": 1 if predictor else None,
        "environment": call.query.get("env", "production") if predictor else None,
        "precision": "fast",
        "context": context,
        "usage": _usage_of(fake, call, predictor, snapshot, rows),
        "timing": {"calls": model_calls(rows), "queued_seconds": 0.1, "cold_start_seconds": 0.0,
                   "compile_seconds": 0.0, "compute_seconds": 0.4},
        "notes": [], "predictions": predictions,
        "warnings": ([(f"mitra-2 read a stratified {fake.read_rows:,} of 26,048 context rows "
                      f"(its whole-context limit is {fake.read_rows:,} rows)")] if fake.read_rows else [])
                    + fake.answer_warnings,
    })  # fmt: skip


def _usage_of(
    fake: Fake, call: Call, predictor: str | None, snapshot: pa.Table | None, rows: int
) -> dict[str, Any]:
    """A call's usage in dollars: its context's cells, then its queries', unskipped rows by their inputs.

    A context is fresh the first time it is encoded, and cached on every call after.
    """
    assert call.table is not None
    inputs = call.table.num_columns
    if snapshot is not None:
        context = snapshot.num_rows * snapshot.num_columns
        held = _data.table_digest(snapshot)
    else:
        context, held = 26048 * (inputs + 1), f"{predictor}@1"
    skipped = sum(1 for i in fake.skip_rows if i < rows)
    kind = "cached" if held in fake.encoded else "fresh"
    fake.encoded.add(held)
    return priced(rows, queries=(rows - skipped) * inputs, **{kind: context})


def _selection_read(selection: dict[str, Any], queries: int) -> dict[str, Any]:
    """What a call's selection read, as gf-server's `context` says it: a core and neighbors, a key, a window."""
    core = selection.get("core")
    neighbors = selection.get("neighbors")
    # A whole number is rows, and a number with a fraction a share of the labeled rows.
    core_rows = (
        256 if core is None else core if isinstance(core, int) else int(core * 26048)
    )
    neighbor_rows = (
        768
        if neighbors is None
        else neighbors
        if isinstance(neighbors, int)
        else int(neighbors * 26048)
    )
    read: dict[str, Any] = {
        "used": "retrieved", "core": core_rows, "neighbors": neighbor_rows,
        "kind": selection.get("kind", "stratified"), "read": core_rows + neighbor_rows,
        "how": "retrieved", "why": "selection", "contexts": queries,
        "cells": 26048 * 14, "read_cells": (core_rows + neighbor_rows) * 14, "width": 14,
    }  # fmt: skip
    keyed = selection.get("group_by") or selection.get("match")
    if keyed:
        columns = [keyed] if isinstance(keyed, str) else keyed
        read["key"] = {"columns": columns, "read": "rows" if "group_by" in selection else "nearest",
                       "unkeyed": 0}  # fmt: skip
    if "before" in selection:
        read["window"] = {"before": selection["before"], "windows": queries}
        if "bucket" in selection:
            read["window"]["bucket"] = selection["bucket"]
    return read


def predictors_predict(fake: Fake, call: Call, name: str) -> Any:
    # The environment rides in the query; the payload holds only `as_of`,
    # `precision` and `selection`, and gf-server refuses any other field as
    # the engine does.
    assert set(call.query) <= {"env"}, (
        "a predictor call names its environment in the query"
    )
    payload = {} if call.envelope is None else call.envelope["payload"]
    if not payload.keys() <= {"as_of", "precision", "selection"}:
        raise Refusal(422, "ValidationError", "unknown fields are not supported")
    return _answer(fake, call, name)


def predict(fake: Fake, call: Call) -> Any:
    if "task" in call.envelope["payload"]:
        # As gf-server: the model, resolved for the target column, decides the task.
        raise Refusal(
            422, "ValidationError", "task is not a field: the model determines the task"
        )
    digest = call.envelope["payload"]["context"]["snapshot"]
    if digest not in fake.snapshots:
        raise Refusal(404, "NotFound", f"no snapshot {digest}")
    return _answer(fake, call, None)


def predictions_get(fake: Fake, call: Call, prediction: str) -> Any:
    raise AssertionError("handled by the server, which replays the original")


def _batch_table(
    fake: Fake, queries: dict[str, Any]
) -> tuple[pa.Table | None, int, dict[str, Any]]:
    """A batch's queries: their table, when the fake keeps one, their rows, and the source as the batch shows it."""
    if "snapshot" in queries:
        found = fake.training.get(queries["snapshot"])
        if found is None:
            raise Refusal(404, "NotFound", f"no snapshot {queries['snapshot']}")
        return (
            None,
            found["rows"],
            {"snapshot": queries["snapshot"], "rows": found["rows"]},
        )
    name = queries["context"]
    if name not in fake.contexts:
        raise Refusal(404, "NotFound", f"no context named `{name}`")
    ctx = fake.contexts[name]
    version = queries.get("version") or ctx["version"]
    held = next(v for v in ctx["_versions"] if v["version"] == version)
    table = fake.snapshots[held["digest"]]
    return (
        table,
        table.num_rows,
        {"context": name, "version": version, "rows": table.num_rows},
    )


def _job_json(job: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in job.items() if not k.startswith("_")}


def predictors_batch(fake: Fake, call: Call, name: str) -> Any:
    rid = call.headers["x-gf-request-id"]
    again = next((j for j in fake.jobs.values() if j["_rid"] == rid), None)
    if again is not None:
        return ok(
            _job_json(again),
            202,
            Location=f"{P}/predictors/{name}/batches/{again['id']}",
        )
    if name not in fake.predictors:
        raise Refusal(404, "NotFound", f"no predictor named `{name}`")
    payload = call.payload
    table, rows, source = _batch_table(fake, payload["queries"])
    key = payload.get("key", "row")
    if key != "row" and (table is None or key not in table.column_names):
        raise Refusal(
            422, "ValidationError", f"the queries have no column `{key}`", param="key"
        )
    ident = "batch-" + hashlib.sha256(rid.encode()).hexdigest()[:24]
    fake.jobs[ident] = {
        "id": ident, "predictor": name, "environment": payload.get("env", "production"),
        "state": "planning", "queries": source, "key": key,
        "precision": payload.get("precision", "fast"),
        "progress": {"chunks": {"done": 0, "running": 0, "total": None},
                     "rows": {"done": 0, "total": rows}},
        "cost": {"usd": 0.0, "cells": NO_CELLS}, "errors": [], "error": None, "results": [],
        "created": EPOCH, "finished": None, "expires": None, "origin": origin("cli"),
        "_rid": rid, "_polls": fake.polls_until_done, "_table": table, "_parts": [],
    }  # fmt: skip
    return ok(
        _job_json(fake.jobs[ident]),
        202,
        Location=f"{P}/predictors/{name}/batches/{ident}",
    )


def _end_job(fake: Fake, job: dict[str, Any]) -> None:
    rows = job["progress"]["rows"]["total"]
    chunks = max(1, -(-rows // 4096))
    job.update(finished=EPOCH, expires=EPOCH + 7 * DAY)
    if fake.batch_ends == "failed":
        job.update(state="failed", error={"code": "ValidationError", "message": "the predictor's context changed",
                                          "class": "caller"},
                   errors=[{"chunk": 0, "rows": 4096, "attempts": 1, "code": "ValidationError",
                            "message": "the predictor's context changed"}],
                   progress={"chunks": {"done": 0, "running": 0, "total": chunks},
                             "rows": {"done": 0, "total": rows}})  # fmt: skip
        return
    table = job["_table"]
    keys = (
        table.column(job["key"]).to_pylist()
        if job["key"] != "row"
        else list(range(rows))
    )
    answers = pa.table(
        {
            job["key"]: keys,
            "label": ["b"] * rows,
            "p_a": [0.25] * rows,
            "p_b": [0.75] * rows,
        }
    )
    parts = []
    for index, start in enumerate(range(0, rows, fake.batch_part_rows)):
        part = answers.slice(start, fake.batch_part_rows)
        body = _data.parquet(part)
        job["_parts"].append(body)
        parts.append({"part": index, "rows": part.num_rows, "bytes": len(body),
                      "url": f"/v1/predictors/{job['predictor']}/batches/{job['id']}/results/{index}"})  # fmt: skip
    job.update(state="done", results=parts,
               progress={"chunks": {"done": chunks, "running": 0, "total": chunks},
                         "rows": {"done": rows, "total": rows}},
               cost=_batch_cost(job))  # fmt: skip


def _batch_cost(job: dict[str, Any]) -> dict[str, Any]:
    """What a done batch's chunks cost: the predictor's context, fresh once, and every query's cells."""
    rows = job["progress"]["rows"]["total"]
    inputs = job["_table"].num_columns if job["_table"] is not None else 14
    cost = priced(rows, fresh=26048 * (inputs + 1), queries=rows * inputs)
    return {key: cost[key] for key in ("usd", "cells")}


def _job(fake: Fake, name: str, batch: str) -> dict[str, Any]:
    job = fake.jobs.get(batch)
    if job is None or job["predictor"] != name:
        raise Refusal(404, "NotFound", f"predictor {name} has no batch {batch}")
    return job


def predictors_batch_get(fake: Fake, call: Call, name: str, batch: str) -> Any:
    job = _job(fake, name, batch)
    if job["state"] in ("planning", "running"):
        job["_polls"] -= 1
        if job["_polls"] <= 0:
            _end_job(fake, job)
        else:
            rows = job["progress"]["rows"]["total"]
            job.update(state="running", progress={"chunks": {"done": 1, "running": 1, "total": 4},
                                                  "rows": {"done": rows // 4, "total": rows}})  # fmt: skip
    return ok(_job_json(job))


def predictors_batches(fake: Fake, call: Call, name: str) -> Any:
    found = [
        _job_json(j) for j in reversed(fake.jobs.values()) if j["predictor"] == name
    ]
    return ok({"batches": found})


def predictors_batch_cancel(fake: Fake, call: Call, name: str, batch: str) -> Any:
    job = _job(fake, name, batch)
    if job["state"] not in ("done", "failed", "cancelled"):
        job.update(state="cancelled", finished=EPOCH, expires=EPOCH + 7 * DAY)
    return ok(_job_json(job))


def predictors_batch_results(
    fake: Fake, call: Call, name: str, batch: str, part: str
) -> Any:
    job = _job(fake, name, batch)
    if job["state"] != "done":
        raise Refusal(
            409,
            "Conflict",
            f"batch {batch} is {job['state']}; its results come once it is done",
        )
    if int(part) >= len(job["_parts"]):
        raise Refusal(404, "NotFound", f"batch {batch} has no result part {part}")
    return ok(Download(job["_parts"][int(part)], "application/vnd.apache.parquet"))


@dataclass(frozen=True)
class Download:
    """A reply that is bytes, not an envelope, such as a batch's Parquet part."""

    body: bytes
    kind: str


def estimate(fake: Fake, call: Call) -> Any:
    """A call priced in dollars: its context's rows by its inputs and target, fresh, and its queries' cells."""
    queries = call.payload["queries"]
    inputs = call.payload.get("inputs", 32)
    context = call.payload["context_rows"] * (inputs + 1)
    return ok(
        {**priced(queries, fresh=context, queries=queries * inputs), "warnings": []}
    )


def models_list(fake: Fake, call: Call) -> Any:
    task = call.query.get("task")
    return ok({"models": [m for m in fake.catalog if not task or m["task"] == task]})


def models_get(fake: Fake, call: Call, name: str) -> Any:
    # The service refuses any escape in a path, and reads a catalog model by
    # its name without the owner.
    if "%" in name:
        raise Refusal(400, "ValidationError", "invalid request target")
    name = (
        f"general-forecast/{name}"
        if any(m["name"] == f"general-forecast/{name}" for m in fake.catalog)
        else name
    )
    task = call.query.get("task")
    found = [
        m
        for m in fake.catalog
        if name in (m["name"], m["short"]) and (not task or m["task"] == task)
    ]
    if not found:
        raise Refusal(404, "NotFound", f"no model named `{name}`")
    if len(found) > 1:
        raise Refusal(422, "AmbiguousReference", f"`{name}` names models for several tasks",
                      hint="pass task=")  # fmt: skip
    return ok(found[0])


def sources_list(fake: Fake, call: Call) -> Any:
    return ok({"sources": [_shown(s) for s in fake.sources.values()],
               "available": fake.sources_available})  # fmt: skip


def sources_create(fake: Fake, call: Call) -> Any:
    p = call.payload
    tables = contract.example("sources.tables")["tables"]
    fake.sources[p["name"]] = {"name": p["name"], "kind": p["kind"],
                               "access": "secret" if p.get("secret") else "service_account",
                               "state": "connected", "config": p["config"], "secret_expires": None,
                               "tested_at": NOW, "tables": len(tables), "contexts": 0,
                               "error": None, "origin": origin("cli"),
                               "created": NOW, "url": fake.link(f"data/sources/{p['name']}"),
                               "_secret": p.get("secret")}  # fmt: skip
    return ok(_shown(fake.sources[p["name"]]))


def sources_get(fake: Fake, call: Call, name: str) -> Any:
    return ok(_shown(fake.sources[name]))


def sources_action(fake: Fake, call: Call, name: str, verb: str) -> Any:
    if verb == "preview":
        return source_preview(fake, call, name)
    if verb == "delete":
        del fake.sources[name]
        return ok({"name": name, "deleted": True})
    if name in fake.source_errors:
        refused = dict(fake.source_errors[name])
        raise Refusal(422, refused.pop("code"), refused.pop("message"), **refused)
    return sources_get(fake, call, name)


def source_preview(fake: Fake, call: Call, name: str) -> Any:
    """A table's first rows as the plane answers them (`gfi.sources.store.preview`).

    `rows` is the table's row count and `columns` its fields, each
    `{name, type, mode}`; the rows are in `sample`, each a list of cells
    as text in column order, null where the cell is null.
    """
    table = call.payload.get("table") or "query"
    return ok({
        "source": name, "table": table, "location": f"acme-prod.analytics.{table}",
        "type": "TABLE", "readable": True, "rows": 48213, "bytes": 5242880,
        "columns": [{"name": "customer_id", "type": "STRING", "mode": "REQUIRED"},
                    {"name": "churned", "type": "BOOLEAN", "mode": "NULLABLE"}],
        "sample": [["C-100481", "false"], ["C-100482", "true"], ["C-100483", None]],
    })  # fmt: skip


def sources_tables(fake: Fake, call: Call, name: str) -> Any:
    return ok(contract.example("sources.tables"))


NEW_TOKEN = "gf_live_3kT9qR2mV8xPzL4wN7bY1cH6aaaaaaaa"
# The signed-in account the fake's keys are made by.
OWNER = {"issuer": "https://accounts.google.com", "subject": "108234567890123456789",
         "email": "maya@acme.com"}  # fmt: skip
ROTATED_TOKEN = "gf_live_Q8wE5tY1uI3oP7aS2dF6gH0jbbbbbbbb"


def keys_list(fake: Fake, call: Call) -> Any:
    return ok({"keys": list(fake.keys.values())})


def keys_create(fake: Fake, call: Call) -> Any:
    p = call.payload
    refused = sorted(NOT_KEY_GRANTABLE & set(p["permissions"]))
    if refused:
        raise Refusal(422, "ValidationError", f"an API key may not hold {refused[0]}",
                      param="permissions",
                      hint=f"{refused[0]} is a browser session's; give a key only the permissions "
                           "permission_inventory marks key_grantable")  # fmt: skip
    key_id = f"key-{len(fake.keys) + 1:020x}"
    fake.keys[key_id] = {"id": key_id, "project": fake.project, "name": p["name"],
                         "permissions": p["permissions"], "created_at": EPOCH,
                         "expires_at": None if p["expires_in"] is None else EPOCH + p["expires_in"],
                         "revoked_at": None, "state": "active", "prefix": NEW_TOKEN[:7],
                         "last_used_at": None, "owner": OWNER, "service": False, "legacy": False,
                         "machine": None}  # fmt: skip
    return ok({**fake.keys[key_id], "token": NEW_TOKEN})


def keys_action(fake: Fake, call: Call, key: str, verb: str) -> Any:
    if key not in fake.keys:
        raise Refusal(404, "NotFound", f"no key {key}")
    if verb == "revoke":
        fake.keys[key].update(revoked_at=EPOCH - 3600, state="revoked")
        return ok({"id": key, "revoked": True})
    if verb == "rotate":
        fake.keys[key].update(prefix=ROTATED_TOKEN[:7], last_used_at=None)
        return ok({**fake.keys[key], "token": ROTATED_TOKEN})
    if not fake.keys[key]["revoked_at"]:
        raise Refusal(409, "Conflict", f"key {fake.keys[key]['name']} is active", reason="key_active",
                      param="id", hint="revoke it first")  # fmt: skip
    del fake.keys[key]
    return ok({"id": key, "deleted": True})


def _snapshot_json(fake: Fake, name: str) -> dict[str, Any]:
    return {k: v for k, v in fake.training[name].items() if not k.startswith("_")}


def _store_snapshot(fake: Fake, name: str, table: pa.Table, metadata: dict[str, Any],
                    tags: list[str]) -> dict[str, Any]:  # fmt: skip
    digest = _data.table_digest(table)
    existing = fake.training.get(name)
    if existing is not None and existing["digest"] not in (None, digest):
        raise Refusal(409, "Conflict", f"snapshot {name} exists; a snapshot never changes",
                      param="name")  # fmt: skip
    arrow = {"double": "double", "int64": "int64", "bool": "bool", "string": "string"}
    fake.training[name] = {
        "name": name, "state": "ready", "digest": digest, "bytes": table.nbytes,
        "rows": table.num_rows,
        "columns": [{"name": f.name, "type": arrow.get(str(f.type), str(f.type))} for f in table.schema],
        "metadata": {**metadata, "origin": {"kind": "uploaded"}} if metadata.get("target") else None,
        "tags": sorted({*tags, "uploaded"}), "error": None, "expires": None,
        "created": 1761200000.0, "origin": origin(),
    }  # fmt: skip
    return fake.training[name]


def snapshots_post(fake: Fake, call: Call) -> Any:
    if call.table is not None:
        query = dict(call.query)
        name = query.pop("name")
        _store_snapshot(fake, name, _streamed(fake, call), query, [])
        return ok(_snapshot_json(fake, name))
    _plan_required(fake)
    p = call.payload
    url = (
        f"{fake.url}{_signed(f'/uploads/snapshots/{p["name"]}', p['name'], 1)}"
        if fake.signed_uploads
        else None
    )
    fake.training[p["name"]] = {
        "name": p["name"], "state": "open", "digest": None, "bytes": p["bytes"], "rows": None,
        "columns": None, "metadata": p["metadata"], "tags": sorted({*p.get("tags", []), "uploaded"}),
        "error": None, "expires": 1761286400.0, "created": 1761200000.0, "origin": origin(),
        "url": url, "method": "PUT", "_data": b"", "_tags": p.get("tags", []),
        **({"chunk_bytes": fake.chunk_bytes} if fake.snapshot_chunks else {}),
    }  # fmt: skip
    return ok(_snapshot_json(fake, p["name"]))


def _received_snapshot(fake: Fake, name: str, chunk: bytes) -> int:
    """Adds a chunk to a snapshot's open upload, verifying it on its last byte."""
    snap = fake.training[name]
    snap["_data"] += chunk
    if len(snap["_data"]) == snap["bytes"]:
        table = _data.read_parquet(snap["_data"])
        meta = {k: v for k, v in snap["metadata"].items() if k != "origin"}
        _store_snapshot(fake, name, table, meta, snap["_tags"])
        fake.training[name]["state"], fake.training[name]["_polls"] = "verifying", 1
    return len(snap["_data"])


def snapshots_upload(fake: Fake, call: Call, name: str) -> Any:
    """A chunk sent to a snapshot's upload URL, the resumable object store's and not an API route."""
    snap = fake.training[name]
    sent = _session(fake, call, _signed_session(name, 1))
    held = len(snap["_data"])
    if sent is not None and held < snap["bytes"]:
        assert sent[0] == held, (
            f"a chunk starts at byte {held}, where the session holds up to"
        )
        held = _received_snapshot(fake, name, sent[1])
    return _resumed(held, snap["bytes"])


def snapshots_bytes(fake: Fake, call: Call, name: str) -> Any:
    """A chunk of a snapshot's upload sent to the plane, which gave it no signed URL."""
    _plan_required(fake)
    snap = fake.training[name]
    assert snap["url"] is None, "a snapshot with a signed URL takes its chunks there"
    start, total = _content_range(call)
    if start != len(snap["_data"]) or total != snap["bytes"]:
        raise Refusal(
            422,
            "ValidationError",
            f"the next chunk starts at byte {len(snap['_data'])}",
        )
    received = _received_snapshot(fake, name, call.body)
    return ok({"name": name, "received": received, "bytes": snap["bytes"]})


def snapshots_get(fake: Fake, call: Call, name: str) -> Any:
    if name not in fake.training:
        raise Refusal(404, "NotFound", f"no snapshot named `{name}`")
    snap = fake.training[name]
    if snap.get("_polls"):
        snap["_polls"] -= 1
        if not snap["_polls"]:
            snap["state"] = "ready"
    return ok(_snapshot_json(fake, name))


def snapshots_list(fake: Fake, call: Call) -> Any:
    tag = call.query.get("tag")
    found = [
        _snapshot_json(fake, n)
        for n, v in fake.training.items()
        if not tag or tag in v["tags"]
    ]
    return ok({"snapshots": found})


def snapshots_update(fake: Fake, call: Call, name: str) -> Any:
    fake.training[name]["tags"] = sorted({*call.payload["tags"]})
    return ok(_snapshot_json(fake, name))


def snapshots_delete(fake: Fake, call: Call, name: str) -> Any:
    fake.training[name]["state"] = "deleted"
    return ok(_snapshot_json(fake, name))


def synthetic_post(fake: Fake, call: Call) -> Any:
    _plan_required(fake)
    p = dict(call.payload)
    name, count = p["name"], p.get("count", 1)
    fake.batches[name] = {
        "name": name, "tag": f"synthetic-{name}", "count": count, "seed": p.get("seed", 7),
        "snapshots": [f"{name}-{i}" for i in range(count)],
        "options": {k: v for k, v in p.items() if k != "tags"}, "state": "pending",
        "counts": {"pending": count, "ready": 0, "rejected": 0},
        "tables": [{"name": f"{name}-{i}", "state": "pending", "error": None} for i in range(count)],
        "created": 1761200000.0, "origin": origin(), "url": fake.link("fine-tunes"),
        "_polls": 1,
    }  # fmt: skip
    created = ("name", "tag", "count", "snapshots", "state", "created", "origin", "url")
    return ok({k: fake.batches[name][k] for k in created})


def synthetic_get(fake: Fake, call: Call, name: str) -> Any:
    if name not in fake.batches:
        raise Refusal(404, "NotFound", f"no synthetic batch named `{name}`")
    batch = fake.batches[name]
    if batch["_polls"]:
        batch["_polls"] -= 1
    else:
        batch.update(
            state="done", counts={"pending": 0, "ready": batch["count"], "rejected": 0}
        )
        for table in batch["tables"]:
            table["state"] = "ready"
    return ok({k: v for k, v in batch.items() if not k.startswith("_")})


def _run_json(run: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in run.items() if not k.startswith("_")}


def runs_post(fake: Fake, call: Call) -> Any:
    _plan_required(fake)
    p = call.payload
    versions = fake.runs.setdefault(p["name"], [])
    if versions and versions[0]["base"] != entry(p["base"])["name"]:
        raise Refusal(409, "Conflict", f"{p['name']} trains from {versions[0]['base']}")
    version = len(versions) + 1
    budget_of(p.get("budget"))
    data = []
    items = [(None, d) for d in p.get("data") or ()]
    items += [
        (phase["name"], d) for phase in p.get("phases", []) for d in phase["data"]
    ]
    for phase, item in items:
        pinned = {"phase": phase} if phase else {}
        if isinstance(item, dict) and "context" in item:
            ctx = fake.contexts[item["context"]]
            if "target" not in p:
                raise Refusal(422, "ValidationError", "a run on a context names its target",
                              param="target")  # fmt: skip
            if p["target"] not in [c["name"] for c in ctx["columns"]]:
                raise Refusal(422, "ValidationError", f"the context {ctx['name']} has no column "
                              f"`{p['target']}`", param="target")  # fmt: skip
            data.append({"context": item["context"], "version": item.get("version") or ctx["version"],
                         "name": f"context-{item['context']}", "digest": ctx["digest"], **pinned})  # fmt: skip
        elif isinstance(item, dict):
            data += [{"name": n, "digest": v["digest"], **pinned} for n, v in fake.training.items()
                     if item["tag"] in v["tags"]]  # fmt: skip
        elif item in fake.training:
            data.append(
                {"name": item, "digest": fake.training[item]["digest"], **pinned}
            )
        else:
            raise Refusal(404, "NotFound", f"no snapshot named `{item}`", param="data")
    model = f"{fake.project}/{p['name']}@ft{version}"
    for name in dict.fromkeys(d["context"] for d in data if "context" in d):
        fake.contexts[name]["fine_tunes"].append(model)
    run = {
        "model": model, "name": p["name"], "version": version,
        "state": "queued", "reason": None, "attempt": 0, "base": entry(p["base"])["name"],
        "data": data, "data_digest": digest(str(data)),
        "phases": [{**phase, "data": [d for d in data if d.get("phase") == phase["name"]]}
                   for phase in p.get("phases", [])],
        "architecture": [{"stages": [], "init": None, **a} for a in p.get("architecture", [])],
        "warnings": [], "progress": None, "method": p["method"],
        "evaluation": {**contract.example("runs.get")["evaluation"], **p.get("evaluation", {})},
        "budget": p.get("budget"), "seed": p.get("seed", 0), "tags": p.get("tags", []),
        "plan": p.get("plan", {"steps": sum(ph["plan"]["steps"] for ph in p.get("phases", []))}),
        "created": 1761200000.0, "updated": 1761200000.0, "usage": None, "published": None,
        "estimate": _estimate(p["plan"]["steps"]) if p.get("plan", {}).get("steps") else None,
        "origin": origin(), "url": fake.link(f"fine-tunes/{p['name']}"),
        "_polls": fake.polls_until_done, "_events": [
            {"at": 1761200000.0, "kind": "created", "body": {"name": p["name"], "base": p["base"]}},
            {"at": 1761200000.0, "kind": "state", "body": {"state": "queued", "reason": None}}],
        **({"target": p["target"]} if "target" in p else {}),
        **({"weighted": True} if p.get("weighted") else {}),
        "_payload": p,
    }  # fmt: skip
    versions.append(run)
    return ok(_run_json(run))


def _run_for(fake: Fake, segment: str) -> dict[str, Any]:
    name, _, version = segment.partition("@ft")
    versions = fake.runs.get(name)
    if not versions:
        raise Refusal(404, "NotFound", f"no run named `{segment}`")
    return versions[int(version) - 1] if version else versions[-1]


def _advance(fake: Fake, run: dict[str, Any]) -> None:
    if run["state"] in ("finished", "failed", "cancelled"):
        return
    run["_polls"] -= 1
    steps = run["plan"].get("steps", 100)
    if run["attempt"] == 0:
        run["attempt"] = 1
        run["_events"] += [
            {"at": 1761200002.0, "kind": "attempt", "body": {"attempt": 1}},
            {"at": 1761200010.0, "kind": "state", "body": {"state": "training", "reason": None}},
            {"at": 1761200030.0, "kind": "calibration", "body": {"base_loss": 0.47, "start_loss": 0.47}},
        ]  # fmt: skip
    if run["_polls"] > 0:
        # The attempt is still running, so its cells are pending, not yet charged.
        run.update(state="training", progress={"step": steps // 2, "loss": 0.45},
                   usage=_usage(steps // 2 * TRAIN_CELLS, charged=0))  # fmt: skip
        run["_events"].append({"at": 1761200060.0, "kind": "metrics",
                               "body": {"steps": steps // 2, "loss": 0.45, "validation_loss": 0.43}})  # fmt: skip
        return
    if fake.run_ends == "failed":
        run.update(state="failed", reason="the trainer ran out of memory")
        run["_events"] += [
            {"at": 1761200090.0, "kind": "failure", "body": {"error": "oom", "message": "the trainer ran out of memory"}},
            {"at": 1761200090.0, "kind": "state", "body": {"state": "failed", "reason": "oom"}},
        ]  # fmt: skip
        return
    run.update(state="finished", progress={"step": steps, "loss": 0.41},
               usage=_usage(steps * TRAIN_CELLS),
               published={"model": run["model"], "digest": digest(run["model"]), "kept_step": steps,
                          "validation_loss": 0.398, "base_validation_loss": 0.421,
                          "report": {"data": {"rows": 900, "base": 0.421, "kept": 0.398,
                                              "gain": 0.023, "ci95": [0.01, 0.03],
                                              "metrics": {"base": {"auroc": 0.81}, "kept": {"auroc": 0.84}}}}})  # fmt: skip
    run["_events"] += [
        {"at": 1761200120.0, "kind": "metrics", "body": {"steps": steps, "loss": 0.41, "validation_loss": 0.398}},
        {"at": 1761200130.0, "kind": "published", "body": {"model": run["model"]}},
        {"at": 1761200130.0, "kind": "state", "body": {"state": "finished", "reason": None}},
    ]  # fmt: skip


# The training cells of one step: 1,000 rows of 13 columns.
TRAIN_ROWS, TRAIN_COLUMNS = 1000, 13
TRAIN_CELLS = TRAIN_ROWS * TRAIN_COLUMNS


def _train_usd(cells: int) -> float:
    return round(cells * RATES["train"] / 1e6, 6)


def _usage(cells: int, charged: int | None = None) -> dict[str, Any]:
    """A run's usage in dollars: the training cells it metered, charged or pending."""
    charged = cells if charged is None else charged
    return {
        "cells": cells,
        "usd": _train_usd(cells),
        "charged_cells": charged,
        "voided_cells": 0,
    }


def _estimate(steps: int) -> dict[str, Any]:
    """What a run's steps are estimated to cost, in dollars."""
    cells = steps * TRAIN_CELLS
    return {"cells": cells, "usd": _train_usd(cells), "steps": steps, "rows_per_step": TRAIN_ROWS,
            "columns": TRAIN_COLUMNS, "price_book": 0}  # fmt: skip


def runs_get(fake: Fake, call: Call, segment: str) -> Any:
    run = _run_for(fake, segment)
    _advance(fake, run)
    return ok(_run_json(run))


def runs_list(fake: Fake, call: Call) -> Any:
    found = [_run_json(r) for versions in fake.runs.values() for r in versions
             if not call.query.get("tag") or call.query["tag"] in r["tags"]]  # fmt: skip
    return ok({"runs": found})


def runs_lineage(fake: Fake, call: Call, segment: str) -> Any:
    run = _run_for(fake, segment)
    return ok({"model": run["model"], "events": run["_events"]})


def runs_cancel(fake: Fake, call: Call, segment: str) -> Any:
    run = _run_for(fake, segment)
    run["state"] = "cancelled"
    if call.payload.get("save"):
        run["published"] = {"model": run["model"], "digest": digest(run["model"] + "-saved"), "kept_step": 10,
                            "validation_loss": 0.44, "base_validation_loss": 0.421, "report": None}  # fmt: skip
    return ok(_run_json(run))


P = "/v1/projects/acme"
N = r"([^/]+)"
ROUTES: list[tuple[str, str, Callable[..., Any]]] = [
    ("GET", "/v1/auth/status", auth_status),
    ("POST", "/v1/auth/logout", auth_logout),
    ("GET", "/v1/organization/plan", organization_plan),
    ("POST", "/v1/device-logins", device_start),
    ("POST", "/v1/device-logins/token", device_token),
    ("POST", f"{P}/contexts", contexts_create),
    ("GET", f"{P}/contexts", contexts_list),
    ("GET", f"{P}/contexts/{N}", contexts_get),
    ("POST", f"{P}/contexts/{N}/versions", contexts_version),
    ("POST", f"{P}/contexts/{N}/versions/(\\d+)/bytes", contexts_bytes),
    ("POST", f"{P}/contexts/{N}/refresh", contexts_refresh),
    ("GET", f"{P}/contexts/{N}/rows", contexts_rows),
    ("POST", f"{P}/contexts/{N}/(append|label)", contexts_write),
    ("POST", f"{P}/contexts/{N}/delete", contexts_delete),
    ("PUT", f"{P}/snapshots", snapshots_put),
    ("POST", f"{P}/snapshots", snapshots_post),
    ("GET", f"{P}/snapshots", snapshots_list),
    ("POST", f"{P}/snapshots/synthetic", synthetic_post),
    ("GET", f"{P}/snapshots/synthetic/{N}", synthetic_get),
    ("GET", f"{P}/snapshots/{N}", snapshots_get),
    ("PUT", f"/uploads/snapshots/{N}", snapshots_upload),
    ("POST", f"{P}/snapshots/{N}/bytes", snapshots_bytes),
    ("PUT", f"/uploads/contexts/{N}", contexts_signed_upload),
    ("POST", f"{P}/snapshots/{N}/update", snapshots_update),
    ("POST", f"{P}/snapshots/{N}/delete", snapshots_delete),
    ("POST", f"{P}/runs", runs_post),
    ("GET", f"{P}/runs", runs_list),
    ("GET", f"{P}/runs/{N}", runs_get),
    ("GET", f"{P}/runs/{N}/lineage", runs_lineage),
    ("POST", f"{P}/runs/{N}/cancel", runs_cancel),
    ("POST", f"{P}/experiments", experiments_create),
    ("GET", f"{P}/experiments", experiments_list),
    ("GET", f"{P}/experiments/{N}", experiments_get),
    ("POST", f"{P}/experiments/{N}/update", experiments_update),
    ("POST", f"{P}/experiments/{N}/runs", experiments_run),
    ("POST", f"{P}/experiments/{N}/runs/(\\d+)/cancel", experiments_cancel),
    ("GET", f"{P}/experiments/{N}/runs/(\\d+)/rows", experiments_rows),
    ("GET", f"{P}/experiments/{N}/runs/(\\d+)/slices", experiments_slices),
    ("POST", f"{P}/experiments/{N}/delete", experiments_delete),
    ("POST", f"{P}/predictors", predictors_create),
    ("GET", f"{P}/predictors", predictors_list),
    ("GET", f"{P}/predictors/{N}", predictors_get),
    ("POST", f"{P}/predictors/{N}/deploy", predictors_deploy),
    ("POST", f"{P}/predictors/{N}/update", predictors_update),
    ("GET", f"{P}/predictors/{N}/revisions", predictors_revisions),
    ("GET", f"{P}/predictors/{N}/environments/{N}", predictors_environment),
    (
        "POST",
        f"{P}/predictors/{N}/environments/{N}/(promote|rollback)",
        predictors_move,
    ),
    ("GET", f"{P}/predictors/{N}/environments/{N}/logs", predictors_logs),
    ("POST", f"{P}/predictors/{N}/delete", predictors_delete),
    ("POST", f"{P}/predictors/{N}/predict", predictors_predict),
    ("POST", f"{P}/predictors/{N}/batches", predictors_batch),
    ("GET", f"{P}/predictors/{N}/batches", predictors_batches),
    ("GET", f"{P}/predictors/{N}/batches/{N}", predictors_batch_get),
    ("POST", f"{P}/predictors/{N}/batches/{N}/cancel", predictors_batch_cancel),
    ("GET", f"{P}/predictors/{N}/batches/{N}/results/(\\d+)", predictors_batch_results),
    ("POST", f"{P}/predict", predict),
    ("POST", f"{P}/estimate", estimate),
    ("GET", f"{P}/models", models_list),
    ("GET", f"{P}/models/(.+)", models_get),
    ("GET", f"{P}/sources", sources_list),
    ("POST", f"{P}/sources", sources_create),
    ("GET", f"{P}/sources/{N}", sources_get),
    ("GET", f"{P}/sources/{N}/tables", sources_tables),
    ("POST", f"{P}/sources/{N}/(test|preview|delete)", sources_action),
    ("GET", f"{P}/keys", keys_list),
    ("POST", f"{P}/keys", keys_create),
    ("POST", f"{P}/keys/{N}/(rotate|revoke|delete)", keys_action),
]


# What each route's request envelope names, as the plane binds it
# (`gfi.http.routes.bind`): its resource kind, and its name as a literal, a
# path parameter (`{name}`), or the payload's `name` (`PAYLOAD`), any name
# when the payload has none, as an experiment named by no one.
PAYLOAD = "payload.name"
RESOURCES: dict[str, tuple[str, str]] = {
    "auth.logout": ("workspace", "auth"),
    "contexts.create": ("context", PAYLOAD),
    "contexts.upload": ("context", "{name}"),
    "contexts.refresh": ("context", "{name}"),
    "contexts.append": ("context", "{name}"),
    "contexts.label": ("context", "{name}"),
    "contexts.delete": ("context", "{name}"),
    "experiments.create": ("experiment", PAYLOAD),
    "experiments.update": ("experiment", "{name}"),
    "experiments.run": ("experiment", "{name}"),
    "experiments.cancel": ("experiment", "{name}"),
    "experiments.delete": ("experiment", "{name}"),
    "predictors.create": ("predictor", PAYLOAD),
    "predictors.update": ("predictor", "{name}"),
    "predictors.deploy": ("predictor", "{name}"),
    "predictors.delete": ("predictor", "{name}"),
    "predictors.predict": ("predictor", "{name}"),
    "predictors.batch": ("predictor", "{name}"),
    "predictors.batch_cancel": ("predictor", "{name}"),
    "environments.promote": ("predictor", "{name}"),
    "environments.rollback": ("predictor", "{name}"),
    "predict": ("predictor", "ad-hoc"),
    "estimate": ("estimate", "estimate"),
    "sources.create": ("source", PAYLOAD),
    "sources.test": ("source", "{source}"),
    "sources.preview": ("source", "{source}"),
    "sources.delete": ("source", "{source}"),
    "keys.create": ("api-key", "new"),
    "keys.rotate": ("api-key", "{key}"),
    "keys.revoke": ("api-key", "{key}"),
    "keys.delete": ("api-key", "{key}"),
    "snapshots.create": ("snapshot", PAYLOAD),
    "snapshots.update": ("snapshot", "{snapshot}"),
    "snapshots.delete": ("snapshot", "{snapshot}"),
    "snapshots.create_synthetic": ("snapshot", PAYLOAD),
    "runs.create": ("run", PAYLOAD),
    "runs.cancel": ("run", "{run}"),
}


def old_id(op: contract.Operation) -> str:
    """The operation id of a route's project form, which an unprefixed route's (`org.`) names."""
    return op.id.removeprefix("org.")


def resource_problems(
    op: contract.Operation, path: str, envelope: dict[str, Any]
) -> list[str]:
    """How a request envelope's `resource` departs from what the route binds (`RESOURCES`)."""
    if old_id(op) not in RESOURCES:
        return [f"{op.id}: the fake names no resource for the route's envelope"]
    kind, rule = RESOURCES[old_id(op)]
    if rule == PAYLOAD:
        named = envelope["payload"].get("name")
    elif rule.startswith("{"):
        named = op.bound(path)[rule[1:-1]]
    else:
        named = rule
    sent = envelope["resource"]
    if sent["kind"] != kind or named not in (None, sent["name"]):
        return [f"{op.id}: resource route/envelope mismatch, {sent} for {kind}/{named}"]
    return []


def request_problems(
    fake: Fake, op: contract.Operation, call: Call, rid: str
) -> list[str]:
    """How a request departs from what the plane takes, which it refuses with 422.

    Its query and headers keep to the route's parameters, its body to the
    route's media types, and its envelope names the request's id, the
    resource the route binds and the fake's project, or none, which the
    plane takes from the key.
    """
    problems = contract.parameter_problems(op, "query", call.query)
    problems += contract.parameter_problems(op, "header", call.headers)
    problems += contract.media_problems(
        op, call.headers.get("content-type", ""), call.body
    )
    if call.envelope is not None:
        sent = call.envelope
        if sent.get("api_version") != "gf/v1" or sent.get("request_id") != rid:
            problems.append(f"{op.id}: the envelope names another version or request")
        if sent.get("project", fake.project) != fake.project:
            problems.append(
                f"{op.id}: project path/envelope mismatch, {sent.get('project')!r}"
            )
        problems += resource_problems(op, call.path, sent)
    return [f"{op.id} request: {p}" for p in problems]


# Replies the plane gives in another shape than the pinned contract writes,
# which the fake gives as the plane does so the SDK reads what it will get: a
# source's preview, whose `rows` is a count, `columns` are `{name, type,
# mode}` and rows are in `sample` (`gfi.sources.store.preview`), where the
# contract's `RowsReply` holds rows of objects.
UNLIKE_CONTRACT = {"sources.preview"}


def reply_problems(
    op: contract.Operation, call: Call, status: int, data: Any
) -> list[str]:
    """How a request's body, or the fake's reply to it, departs from the route's schemas."""
    sent = call.envelope if call.envelope is not None else call.payload
    if call.table is not None and sent is not None:
        # Rows sent as Arrow: the envelope rides in the stream's metadata without them.
        sent = {
            **sent,
            "payload": {
                **sent["payload"],
                "rows" if old_id(op) == "contexts.append" else "queries": json.loads(
                    json.dumps(call.table.slice(0, 1).to_pylist(), default=str)
                ),
            },
        }
    problems = []
    if sent is not None:
        problems += [
            f"{op.id} request: {p}" for p in contract.request_problems(op, sent)
        ]
    if status == 200 and old_id(op) in UNLIKE_CONTRACT:
        return problems
    problems += [
        f"{op.id} reply {status}: {p}"
        for p in contract.reply_problems(op, status, data)
    ]
    return problems


def _accepts_arrow(headers: Mapping[str, str]) -> bool:
    accept = headers.get("accept", "")
    return any(part.split(";")[0].strip() == ARROW for part in accept.split(","))


def _arrow_answer(data: dict[str, Any]) -> bytes:
    """Predictions as the engine answers Arrow: rows `id`, `label`, `p_<class>`,
    `value` and `q_<level>`, and the reply envelope, its result without
    `predictions`, as JSON under `gf.result` in the schema metadata."""
    result = dict(data["result"])
    rows = []
    for prediction in result.pop("predictions"):
        row = {"id": prediction["id"]} if "id" in prediction else {}
        if "label" in prediction:
            row["label"] = prediction["label"]
        row.update(
            {f"p_{c}": p for c, p in (prediction.get("probabilities") or {}).items()}
        )
        if "value" in prediction:
            row["value"] = prediction["value"]
        row.update(
            {f"q_{q}": v for q, v in (prediction.get("quantiles") or {}).items()}
        )
        if "skipped" in prediction:
            row["skipped"] = prediction["skipped"]
        rows.append(row)
    # One schema, whichever queries were answered: a skipped query's row holds
    # nulls in the prediction columns, and `skipped` is null on the rest.
    columns = list(dict.fromkeys(k for row in rows for k in row if k != "skipped"))
    if any("skipped" in row for row in rows):
        columns.append("skipped")
    table = pa.Table.from_pylist([{k: row.get(k) for k in columns} for row in rows])
    table = table.replace_schema_metadata(
        {"gf.result": json.dumps({**data, "result": result})}
    )
    sink = pa.BufferOutputStream()
    with pa.ipc.new_stream(sink, table.schema) as writer:
        writer.write_table(table)
    return sink.getvalue().to_pybytes()


def serve(fake: Fake) -> Callable[[], None]:
    """Starts the fake on loopback; returns a function that stops it."""
    pending: dict[str, Any] = {}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_: Any) -> None:
            pass

        def do_GET(self) -> None:
            self.reply()

        def do_POST(self) -> None:
            self.reply()

        def do_PUT(self) -> None:
            self.reply()

        def do_DELETE(self) -> None:
            self.reply()

        def reply(self) -> None:
            parts = urlsplit(self.path)
            body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
            headers = {k.lower(): v for k, v in self.headers.items()}
            query = dict(parse_qsl(parts.query, keep_blank_values=True))
            if parts.path in PAGES:
                self.send(*_page(self.command, parts.path, query))
                return
            call = Call(self.command, parts.path, query, headers, body=body)
            rid = headers.get("x-gf-request-id", "r-none")
            status, result, extra = 500, None, {}
            upload = parts.path.startswith("/uploads/")
            op = None if upload else contract.operation(self.command, parts.path)
            envelope = not upload and not parts.path.startswith("/v1/device-logins")
            if op is not None and op.id.startswith("org."):
                # The project of the key, or the one X-GF-Project names.
                call.routed = P + parts.path.removeprefix("/v1")
            try:
                if op is not None and op.body.get("deprecated") and fake.unprefixed:
                    fake.errors.append(
                        f"{op.id}: {self.command} {parts.path} is deprecated; "
                        "send its unprefixed route"
                    )
                if headers.get("x-gf-project", fake.project) != fake.project:
                    raise Refusal(
                        422, "ValidationError", "project header/path mismatch"
                    )
                if envelope and headers.get("authorization") != f"Bearer {TOKEN}":
                    raise Refusal(401, "Unauthorized", "not logged in")
                kind = headers.get("content-type", "")
                if kind == ARROW and body and self.command == "POST":
                    call.table = pa.ipc.open_stream(body).read_all()
                    meta = call.table.schema.metadata or {}
                    if b"gf.request" in meta:
                        call.envelope = json.loads(meta[b"gf.request"])
                        call.payload = call.envelope["payload"]
                elif kind == "application/json" and body:
                    value = json.loads(body)
                    if envelope:
                        call.envelope, call.payload = value, value.get("payload")
                    else:
                        call.payload = value
                fake.calls.append(call)
                if call.routed and not fake.unprefixed:
                    raise Refusal(404, "NotFound", "route not found")
                if op is None and not upload:
                    raise Refusal(
                        404, "NotFound", f"no route {self.command} {parts.path}"
                    )
                refused = [] if op is None else request_problems(fake, op, call, rid)
                if refused:
                    fake.errors.extend(refused)
                    raise Refusal(422, "ValidationError", refused[0])
                prediction = re.fullmatch(
                    f"{P}/predictions/(.+)", call.routed or parts.path
                )
                predicting = op is not None and old_id(op) in (
                    "predict",
                    "predictors.predict",
                )
                kept = fake.kept.get(rid) if predicting else None
                if prediction:
                    found = pending[prediction[1]]
                    if isinstance(found, Refusal):
                        raise found
                    status, result, extra = found
                elif kept is not None and kept[0] not in (429, 502, 503, 504):
                    status, result, extra = kept
                else:
                    status, result, extra = fake.handle(call)
                    if status == 202:
                        held = re.sub(r".*/", "", extra["Location"])
                        if fake.final_failures:
                            failure = fake.final_failures.pop(0)
                            pending[held] = Refusal(
                                failure, "Unavailable" if failure == 503 else "Internal",
                                "hosted inference did not answer in time"
                                if failure == 504 else "the service restarted",
                            )  # fmt: skip
                            fake.kept[rid] = (failure, None, {})
                        else:
                            pending[held] = fake.kept[rid] = fake.handle(call)
                    elif predicting:
                        fake.kept[rid] = (status, result, extra)
                data = {"api_version": "gf/v1", "project": fake.project, "request_id": rid,
                        "resource": {"kind": "project", "name": "project"}, "result": result}  # fmt: skip
                if not envelope:
                    data = result
            except Refusal as refusal:
                status, data = refusal.status, {"error": refusal.body}
                if envelope:
                    data = {"api_version": "gf/v1", "project": fake.project, "request_id": rid,
                            "resource": {"kind": "project", "name": fake.project}, **data}  # fmt: skip
            except Exception as error:  # noqa: BLE001
                fake.errors.append(f"{type(error).__name__}: {error}")
                status, data = (
                    500,
                    {
                        "error": {
                            "code": "Internal",
                            "message": str(error),
                            "class": "fault",
                        }
                    },
                )
            if op is not None:
                fake.errors += reply_problems(op, call, status, data)
            elif not upload:
                fake.errors.append(
                    f"{self.command} {parts.path} is not a route of api/openapi.yaml"
                )
            error = data.get("error") if isinstance(data, dict) else None
            if isinstance(error, dict) and error.get("class") == "capacity":
                # The contract: Retry-After on capacity answers, and on no other.
                extra = {**extra, "Retry-After": "0"}
            if isinstance(result, Download) and status == 200:
                self.send(status, result.body, result.kind, extra)
                return
            raw, kind = json.dumps(data).encode(), "application/json"
            answers_rows = isinstance(result, dict) and "predictions" in result
            if status == 200 and answers_rows and _accepts_arrow(headers):
                raw, kind = _arrow_answer(data), ARROW
            self.send(status, raw, kind, extra)

        def send(
            self, status: int, raw: bytes, kind: str, extra: Mapping[str, str]
        ) -> None:
            self.send_response(status)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(raw)))
            for key, value in extra.items():
                self.send_header(key, value)
            self.end_headers()
            self.wfile.write(raw)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, args=(0.02,), daemon=True)
    thread.start()
    fake.url = f"http://127.0.0.1:{server.server_port}"

    def stop() -> None:
        fake.errors += _unreachable(fake.links)
        server.shutdown()
        server.server_close()
        thread.join()

    return stop


# The console's pages the fake links to, and the query each takes: the
# project, a versioned asset's `v`, and a device login's code.
PAGES = {"/": {"project", "v"}, "/device": {"code"}}


def _page(
    method: str, path: str, query: Mapping[str, str]
) -> tuple[int, bytes, str, dict[str, str]]:
    """A console page as the plane serves it: HTML, or 422 for a query it does not take."""
    if method != "GET":
        return 405, b"", "text/plain", {}
    if not set(query) <= PAGES[path]:
        return (
            422,
            b'{"code":"ValidationError","message":"unexpected query"}',
            "application/json",
            {},
        )
    return (
        200,
        b"<!doctype html><title>General Forecast</title>",
        "text/html; charset=utf-8",
        {},
    )


def _unreachable(links: set[str]) -> list[str]:
    """The console links that do not open a page."""
    import httpx

    problems = []
    with httpx.Client(trust_env=False) as client:
        for link in sorted(links):
            answer = client.get(link)
            if answer.status_code != 200 or not answer.headers[
                "content-type"
            ].startswith("text/html"):
                problems.append(f"the link {link} answers {answer.status_code}")
    return problems
