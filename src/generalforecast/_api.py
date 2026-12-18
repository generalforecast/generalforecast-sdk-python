# SPDX-FileCopyrightText: General Forecast, Inc.
# SPDX-License-Identifier: MIT

"""The HTTP API's request and reply types, generated from api/openapi.yaml.

Do not edit: run `python api/generate.py`. Every schema is a frozen dataclass
(or a type alias for scalars, arrays and mappings) with `from_payload`, which
checks the JSON shape and names the offending field in `PayloadError.param`,
and `to_payload`, which writes the JSON back without the optional fields left
as None. `ROUTES` lists every route with its request and reply types, and
the media type of its request body.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any, ClassVar, Literal

VERSION = "gf/v1"


class PayloadError(ValueError):
    """A payload that does not match the spec; `param` names the field."""

    def __init__(self, message: str, param: str) -> None:
        """Keep the message and the dotted path of the field."""
        super().__init__(f"{param}: {message}" if param else message)
        self.message, self.param = message, param


Decoder = Callable[[Any, str], Any]


def _at(param: str, key: str) -> str:
    return f"{param}.{key}" if param else key


def _text(value: Any, param: str) -> str:
    if type(value) is not str:
        raise PayloadError("expected a string", param)
    return value


def _integer(value: Any, param: str) -> int:
    if type(value) is not int:
        raise PayloadError("expected an integer", param)
    return value


def _number(value: Any, param: str) -> float:
    if type(value) not in (int, float):
        raise PayloadError("expected a number", param)
    return value


def _boolean(value: Any, param: str) -> bool:
    if type(value) is not bool:
        raise PayloadError("expected a boolean", param)
    return value


def _null(value: Any, param: str) -> None:
    if value is not None:
        raise PayloadError("expected null", param)


def _any(value: Any, param: str) -> Any:
    return value


def _pattern(expression: str) -> Decoder:
    compiled = re.compile(expression)

    def decode(value: Any, param: str) -> str:
        text = _text(value, param)
        if compiled.search(text) is None:
            raise PayloadError(f"expected a string matching {expression}", param)
        return text

    return decode


def _literal(*options: Any) -> Decoder:
    def decode(value: Any, param: str) -> Any:
        if type(value) is bool and bool not in {type(option) for option in options}:
            raise PayloadError(f"expected one of {list(options)}", param)
        if value not in options:
            raise PayloadError(f"expected one of {list(options)}", param)
        return value

    return decode


def _items(item: Decoder) -> Decoder:
    def decode(value: Any, param: str) -> tuple:
        if type(value) is not list:
            raise PayloadError("expected an array", param)
        return tuple(item(element, f"{param}[{i}]") for i, element in enumerate(value))

    return decode


def _mapping(item: Decoder) -> Decoder:
    def decode(value: Any, param: str) -> dict:
        if type(value) is not dict:
            raise PayloadError("expected an object", param)
        return {key: item(element, _at(param, key)) for key, element in value.items()}

    return decode


def _union(*options: Decoder) -> Decoder:
    def decode(value: Any, param: str) -> Any:
        errors = []
        for option in options:
            try:
                return option(value, param)
            except PayloadError as error:
                errors.append(error.message)
        raise PayloadError(" or ".join(errors), param)

    return decode


def _record(cls: type[Payload]) -> Decoder:
    return cls.from_payload


def _enum(cls: type[StrEnum]) -> Decoder:
    def decode(value: Any, param: str) -> StrEnum:
        try:
            return cls(_text(value, param))
        except ValueError:
            raise PayloadError(
                f"expected one of {[m.value for m in cls]}", param
            ) from None

    return decode


def _encode(value: Any) -> Any:
    if isinstance(value, Payload):
        return value.to_payload()
    if isinstance(value, StrEnum):
        return value.value
    if isinstance(value, (list, tuple)):
        return [_encode(item) for item in value]
    if isinstance(value, dict):
        return {key: _encode(item) for key, item in value.items()}
    return value


@dataclass(frozen=True)
class Field:
    """How one JSON key of a record maps to a dataclass field."""

    key: str
    name: str
    required: bool
    decode: Decoder


@dataclass(frozen=True, kw_only=True)
class Payload:
    """A record schema: JSON in through `from_payload`, out through `to_payload`."""

    FIELDS: ClassVar[tuple[Field, ...]] = ()
    DEFAULTS: ClassVar[dict[str, Any]] = {}
    EXTRA: ClassVar[bool] = False

    @classmethod
    def from_payload(cls, value: Any, param: str = ""):
        """Decode a JSON object, naming the first field that does not fit."""
        if type(value) is not dict:
            raise PayloadError("expected an object", param)
        known = {spec.key for spec in cls.FIELDS}
        kwargs: dict[str, Any] = {}
        for spec in cls.FIELDS:
            if spec.key in value:
                kwargs[spec.name] = spec.decode(value[spec.key], _at(param, spec.key))
            elif spec.required:
                raise PayloadError("required", _at(param, spec.key))
        unknown = [key for key in value if key not in known]
        if cls.EXTRA:
            kwargs["extra"] = {key: value[key] for key in unknown}
        elif unknown:
            raise PayloadError("unknown field", _at(param, unknown[0]))
        return cls(**kwargs)

    def to_payload(self) -> dict[str, Any]:
        """The JSON object, without optional fields left as None."""
        payload: dict[str, Any] = {}
        for spec in self.FIELDS:
            value = getattr(self, spec.name)
            if value is None and not spec.required:
                continue
            payload[spec.key] = _encode(value)
        if self.EXTRA:
            payload.update(_encode(self.__dict__["extra"]))
        return payload


@dataclass(frozen=True)
class Route:
    """A route: its request and reply types, and its request body's media type.

    `request` is None for a GET, which has no body, and for a body that is not
    JSON, such as an Arrow stream, which `body` names.
    """

    name: str
    method: str
    path: str
    request: type[Payload] | None
    reply: type[Payload]
    body: str | None


Name = str
_decode_Name: Decoder = _pattern("^[a-z][a-z0-9-]{0,62}$")


ModelName = str
_decode_ModelName: Decoder = _pattern("^[a-z0-9][a-z0-9.-]{0,62}$")


RunModel = str
_decode_RunModel: Decoder = _pattern(
    "^[a-z][a-z0-9-]{0,62}/[a-z][a-z0-9-]{0,62}@ft[1-9]\\d*$",
)


RunRef = str
_decode_RunRef: Decoder = _pattern("^[a-z][a-z0-9-]{0,62}(?:@ft[1-9]\\d*)?$")


FineTuneName = str
_decode_FineTuneName: Decoder = _pattern(
    "^[a-z][a-z0-9-]{0,62}@ft[1-9]\\d*(?:@step[1-9][0-9]{0,8})?$",
)


ModelId = str
_decode_ModelId: Decoder = _pattern(
    "^[a-z][a-z0-9-]{0,62}/[a-z0-9][a-z0-9.-]{0,62}(?:@ft[1-9]\\d*(?:@step[1-9][0-9]{0,8})?)?(?:@sha256:[0-9a-f]{64})?(?:@\\d+)?(?:\\*\\d+)?$",
)


Digest = str
_decode_Digest: Decoder = _pattern("^sha256:[0-9a-f]{64}$")


Task = Literal["classification", "regression", "forecast"]
_decode_Task: Decoder = _literal("classification", "regression", "forecast")


ResourceKind = Literal[
    "predictor",
    "model",
    "project",
    "api-key",
    "secret",
    "context",
    "source",
    "workspace",
    "snapshot",
    "run",
    "prediction",
    "experiment",
    "estimate",
]
_decode_ResourceKind: Decoder = _literal(
    "predictor",
    "model",
    "project",
    "api-key",
    "secret",
    "context",
    "source",
    "workspace",
    "snapshot",
    "run",
    "prediction",
    "experiment",
    "estimate",
)


@dataclass(frozen=True, kw_only=True)
class Resource(Payload):
    """What the envelope is about; GET lists use the collection name."""

    kind: ResourceKind
    name: str

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("kind", "kind", True, _decode_ResourceKind),
        Field("name", "name", True, _text),
    )


@dataclass(frozen=True, kw_only=True)
class Envelope(Payload):
    """The fields every request and reply carries.

    A request to a hosted plane may leave `project` out: the route, the API key or the
    signed-in person's organization names it, and the reply carries it. `gf serve`
    takes it in every request.
    """

    api_version: Literal["gf/v1"] = "gf/v1"
    request_id: str
    resource: Resource
    project: Name | None = None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("api_version", "api_version", True, _literal("gf/v1")),
        Field("project", "project", False, _decode_Name),
        Field("request_id", "request_id", True, _pattern("^[\\x20-\\x7e]+$")),
        Field("resource", "resource", True, _record(Resource)),
    )


class ErrorCode(StrEnum):
    """The ErrorCode values.

    ValidationError 422, NotFound 404, Unauthorized 401 or 403, CapacityExceeded 413 (a
    request body past one request's bytes), 422 (a request past a model's or the
    policy's limit) or 429 (a quota, a rate or the plan's concurrent requests),
    ModelNotReady 503 (a model, or the pool serving it, is loading, starting or out of
    room for the call now), Internal 500, 502 or 504 (the service failed or did not
    finish), Conflict 409 (a compare-and-swap on a stale generation), Unsupported 501
    (an operation this server does not offer, such as a hosted route on gf serve),
    PaymentRequired 402 (the workspace's plan does not include or allow the request, or
    the workspace reached its spend limit), AmbiguousReference 422 (a short model name
    whose task nothing decides: pass `task`, or the full id), Unavailable 503 (a
    service the request needs, such as a database, storage or a control plane, is down
    for now) or 504 (it did not answer in time). Every error has a `class`, which says
    who acts on it: `caller` (the request must change; a retry gets the same answer),
    `capacity` (the service is busy or starting; wait `Retry-After` and send the same
    request again) or `fault` (the service failed; report it with the request id). An
    answer carries `Retry-After` if and only if its class is `capacity`, so a client
    retries exactly those. A code the server raises that is not in this enum is sent as
    the enum code it folds into, with the code itself, in snake case, as `reason`:
    `CredentialUnavailable` 503 is `Unavailable` with reason `credential_unavailable`.
    `x-reasons` lists every code a General Forecast service raises, with the enum code
    it is sent as, its status, its class and what it means; it is the one table every
    service and client folds codes by. The hosted plan's gates, with their `reason`;
    `GET /v1/organization/plan` and `GET /v1/pricing` list a plan's terms:
    `PaymentRequired` 402 `spend_limit_reached` (the workspace has used the month's
    included usage and, where it pays as it goes, its overage cap, or it has no payment
    method on file past the included usage; it refuses predictions and fine-tuning
    alike); `plan_limit_reached` (a counted limit of the workspace's plan: `param`
    names it, `seats`, `deployed_predictors`, `context_cells`, `fine_tuning_runs`,
    `experiment_runs`, `experiments`, `open_uploads` or `storage_bytes`, with `limit`,
    `actual`, `unit` (`items` for a count, `cells` for `context_cells`, `bytes` for
    `storage_bytes`) and a `hint` to upgrade or contact sales); `plan_required` (a
    feature the workspace's plan does not include: `param` names it, `training` for
    fine-tuning and the training store's uploads and synthetic batches that feed it,
    `retrieval` or `licensed_models`, with a `hint`; a context's upload needs no plan);
    `CapacityExceeded` 429 `concurrency_limit_reached` (the workspace has as many
    predictions in flight as its plan allows: `param` `concurrent_requests`, `limit`,
    `actual` and `unit` `items`, of class `capacity` with `Retry-After`). Hosted
    fine-tuning's other gates: `Unauthorized` 403 `fine_tuning_unavailable`
    (fine-tuning is not turned on for the project); `CapacityExceeded` 429
    `run_limit_reached` (the project has as many runs queued or running as it may).
    That 429 carries `limit` and `actual`, is of class `caller` and lifts only when the
    caller ends a run; a 429 `rate_limited` is of class `capacity`, passes on its own
    and carries `Retry-After`. A run's create is refused with `Conflict` 409
    `run_active` (another run of the fine-tune is still queued or running) or
    `base_mismatch` (the fine-tune's versions train from another base), and with
    `ValidationError` 422 `base_is_fine_tune` (a fine-tune sent as the base).
    """

    ValidationError = "ValidationError"
    NotFound = "NotFound"
    Unauthorized = "Unauthorized"
    CapacityExceeded = "CapacityExceeded"
    ModelNotReady = "ModelNotReady"
    Internal = "Internal"
    Conflict = "Conflict"
    Unsupported = "Unsupported"
    PaymentRequired = "PaymentRequired"
    AmbiguousReference = "AmbiguousReference"
    Unavailable = "Unavailable"


@dataclass(frozen=True, kw_only=True)
class Error(Payload):
    """`param` names the payload field (`target`, `inputs.plan`, `queries`).

    `class` says who acts on the error (see `ErrorCode`). The request id is in the
    envelope. A request past a limit is one record, the same from every service:
    `CapacityExceeded` of class `caller` with `limit`, `actual`, what they count
    (`unit`), the model whose limit it is (`model`, unless the limit is the service's,
    such as a request body's bytes), what to do instead (`hint`) and, where uploading
    the table is the way past the limit, where it goes (`upload_route`). Its status is
    413 for a request body past one request's bytes (reason `body_too_large`), 422 for
    a request past a model's or the policy's limit, and 429 for a quota that lifts when
    the caller acts. A request past a limit of the workspace's plan is the same record
    as `PaymentRequired` 402 with reason `plan_limit_reached` and `param` naming the
    limit, and one past the plan's concurrent requests is `CapacityExceeded` 429
    `concurrency_limit_reached` of class `capacity`.
    """

    code: ErrorCode
    message: str
    class_: Literal["caller", "capacity", "fault"] | None = None
    reason: str | None = None
    param: str | None = None
    hint: str | None = None
    limit: int | None = None
    actual: int | None = None
    unit: Literal["rows", "cells", "columns", "bytes", "items", "seconds"] | None = None
    model: str | None = None
    upload_route: str | None = None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("code", "code", True, _enum(ErrorCode)),
        Field("message", "message", True, _text),
        Field("class", "class_", False, _literal("caller", "capacity", "fault")),
        Field("reason", "reason", False, _pattern("^[a-z][a-z0-9_]{0,63}$")),
        Field("param", "param", False, _text),
        Field("hint", "hint", False, _text),
        Field("limit", "limit", False, _integer),
        Field("actual", "actual", False, _integer),
        Field(
            "unit",
            "unit",
            False,
            _literal("rows", "cells", "columns", "bytes", "items", "seconds"),
        ),
        Field("model", "model", False, _text),
        Field("upload_route", "upload_route", False, _text),
    )


@dataclass(frozen=True, kw_only=True)
class ErrorReply(Payload):
    """The ErrorReply schema."""

    api_version: Literal["gf/v1"] = "gf/v1"
    request_id: str
    resource: Resource
    error: Error
    project: Name | None = None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("api_version", "api_version", True, _literal("gf/v1")),
        Field("project", "project", False, _decode_Name),
        Field("request_id", "request_id", True, _pattern("^[\\x20-\\x7e]+$")),
        Field("resource", "resource", True, _record(Resource)),
        Field("error", "error", True, _record(Error)),
    )


Row = dict[str, str | float | bool | None]
_decode_Row: Decoder = _mapping(_union(_text, _number, _boolean, _null))


Kind = Literal["int", "float", "0/1", "category", "text", "timestamp", "bool"]
_decode_Kind: Decoder = _literal(
    "int",
    "float",
    "0/1",
    "category",
    "text",
    "timestamp",
    "bool",
)


@dataclass(frozen=True, kw_only=True)
class Inputs(Payload):
    """The Inputs schema.

    inputs by rule rather than by list: `exclude` removes columns from the inferred
    set, `types` overrides inferred types; a forecaster's `past` and `future` are
    inputs whatever else is, and its other inputs are past covariates. An excluded
    column may still key each query's context, as `selection.group_by` or
    `selection.match`
    """

    exclude: tuple[str, ...] | None = None
    types: dict[str, Kind] | None = None
    past: tuple[str, ...] | None = None
    future: tuple[str, ...] | None = None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("exclude", "exclude", False, _items(_text)),
        Field("types", "types", False, _mapping(_decode_Kind)),
        Field("past", "past", False, _items(_text)),
        Field("future", "future", False, _items(_text)),
    )


ColumnType = Literal["number", "category", "text", "boolean", "date", "timestamp"]
_decode_ColumnType: Decoder = _literal(
    "number",
    "category",
    "text",
    "boolean",
    "date",
    "timestamp",
)


@dataclass(frozen=True, kw_only=True)
class Selection(Payload):
    """Which context rows a query reads.

    `core` is rows every query shares, drawn by `kind` with `seed`; `neighbors` is each
    query's nearest rows outside the core. Each is a whole number of rows, or a number
    with a fraction from 0 to 1, such as `0.25`, a share of the context's labeled rows:
    a predictor's when it deploys, an ad hoc call's own. `1` is one row and `1.0` every
    row. A predictor whose context comes with each call gives rows. Under `group_by` a
    share is of the per-query budget instead: 8,192 rows, or the model's whole-context
    limit where fewer. A count left out takes what the other leaves of that budget;
    with both left out, a quarter of it is the core and the rest the neighbors. `null`
    is the same as left out. With neither set and no `group_by`, a context within the
    model's whole-context limit is read whole, and one past it reads a core and nearest
    rows by those defaults, or one core every query shares where the model shares one.
    A query reads at most the model's whole-context limit of a retrieved context's
    rows: counts past it are refused (`CapacityExceeded`, `unit: rows`), as is a
    selection that reads no rows. `kind`, `recent` and `seed` shape retrieved rows, so
    a selection gives them with `core`, `neighbors` or `group_by`. `kind` is
    `stratified` (in proportion to each class or target bin), `random`, `balanced` (an
    equal share of each class or bin) or `diverse` (spread over the table by
    farthest-point sampling). `recent` leans each query's nearest rows to the newest of
    that many, by default four times `neighbors` where the context has times: a
    predictor's time column gives its rows theirs; an ad hoc call names no time column,
    so its rows have none. `strategy: exact`, alone, reads every context row or refuses
    the call (`CapacityExceeded`, `unit: rows`) where the context is past the rows the
    model reads whole: never a core or retrieved rows, nor a smaller retry after the
    device runs out of memory. `group_by` names a column whose value keys each query's
    context: a query reads the core and up to `neighbors` rows of its key, its latest
    where the context has times; a key of fewer rows is filled with the rows nearest
    them outside the key. Queries of one key share one context, the same whatever order
    they come in. A query whose key holds no rows reads its nearest rows, unless
    `unkeyed` is `skip`. A predictor deployed to the hosted platform and an ad hoc call
    read contexts by key; gf serve and a predictor read in process refuse `group_by`.
    Nearness is squared distance in the context's standardized inputs: `by` names the
    inputs that count (every input when left out), and `weights` multiplies an input's
    standardized value, 1 for the rest, so its share of the squared distance scales
    with the weight squared; a datetime input's parts each count, at its weight, and an
    input of weight 0 places no row. They shape the nearest rows a query reads, so with
    no counts, `group_by` or `match` they take effect only past the model's
    whole-context limit, where the context is read by retrieval. `match` names columns
    whose values a row must share with the query to be among its nearest rows: each
    query reads the core and its `neighbors` nearest rows among those, a context per
    query, never filled from elsewhere; a key of more than 4,096 rows is searched
    within a seeded sample of 4,096, and a query no row matches is skipped, unless
    `unkeyed` is `nearest`. `unkeyed` says what a query reads whose key no context row
    holds, before its time under `before`: `nearest`, the default under `group_by`,
    reads the whole context's nearest rows, counted in `context.key.unkeyed` and the
    answer's warnings; `skip`, the default under `match`, whose rows are its key's
    alone, answers it with no prediction, its row holding its id and `skipped:
    no_key_rows`, answers every other query as though it were not asked, and counts it
    in `context.key.skipped` and the warnings. `unkeyed` goes with `group_by` or
    `match`. `match` and `group_by` both key a query's context, so a selection gives
    one; gf serve and a predictor read in process refuse `match`. Either names columns
    of the context, inputs or not: a column `exclude` leaves out of the inputs, or a
    list of `inputs` does not name, still keys each query's context under either, and
    is never a feature the model reads. Queries carry the key, or are refused naming
    it. `before: time` reads, for each query, only the context rows strictly before its
    own time, in the predictor's time column: a query without one is refused, a context
    whose labeled rows include some without a time is refused, naming how many, at
    deploy and again when a call binds it, as a live context's rows change, and an ad
    hoc call, which names no time column, refuses `before`. Times compare in UTC: a
    time with a zone is read as its UTC instant, and one without a zone is read as
    though it were UTC, so give the context's and the queries' times the same way.
    `bucket` rounds each query's time down to its bucket's start, so every query of a
    bucket reads one window, encoded once: a span such as `1d`, `7d`, `12h` or `30min`
    for a column of dates and times, or a whole number of a numeric column's units.
    Buckets are counted from time 0, 1970-01-01 at midnight UTC for dates and times:
    `1d` starts at each UTC midnight, and `7d` or `1w` on a Thursday, the weekday of
    1970-01-01. A span is at most about 292,000 years, what times in microseconds hold.
    Without `core` or `neighbors`, each distinct window is a context read whole and
    encoded on its own, so a call reads at most 64 of them (`CapacityExceeded`, `unit:
    items`); a `bucket` its queries share, or a core and neighbors, keeps a call within
    that. Under `before`, each query's nearest rows are searched on the server that
    holds the context rather than by the shared search, so calls on a large context
    take longer. `before` reads with a context by key: under `group_by` a query reads
    the core drawn from the rows before its time and up to `neighbors` of its key's
    rows before its time, filled with the rows before its time nearest them, one
    context a key and window; under `match` it reads its nearest rows among its key's
    rows before its time. A key with no row before a query's time reads as a key the
    context does not hold, as `unkeyed` says: the whole context's rows before its time
    nearest it, or no prediction. A query no context row comes before, as one at or
    before the context's earliest time, has no rows to read, and no model predicts from
    none: `empty` says what it gets. `skip`, the default, answers it with no
    prediction, its row holding its id and `skipped: no_earlier_rows`, answers every
    other query as though it were not asked, and counts it in `context.window.skipped`
    and the answer's warnings; `refuse` refuses the whole call (`EmptyContext`, `param:
    selection.empty`). `empty` goes with `before` alone. A predictor read in process
    refuses `before`
    """

    strategy: Literal["exact"] | None = None
    core: float | None = None
    neighbors: float | None = None
    kind: Literal["stratified", "random", "balanced", "diverse"] | None = None
    recent: int | None = None
    seed: int | None = None
    group_by: str | None = None
    by: tuple[str, ...] | None = None
    weights: dict[str, float] | None = None
    match: tuple[str, ...] | None = None
    before: Literal["time"] | None = None
    bucket: str | int | None = None
    empty: Literal["skip", "refuse"] | None = None
    unkeyed: Literal["nearest", "skip"] | None = None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("strategy", "strategy", False, _literal("exact")),
        Field("core", "core", False, _union(_number, _null)),
        Field("neighbors", "neighbors", False, _number),
        Field(
            "kind",
            "kind",
            False,
            _literal("stratified", "random", "balanced", "diverse"),
        ),
        Field("recent", "recent", False, _union(_integer, _null)),
        Field("seed", "seed", False, _integer),
        Field("group_by", "group_by", False, _text),
        Field("by", "by", False, _items(_text)),
        Field("weights", "weights", False, _mapping(_number)),
        Field("match", "match", False, _items(_text)),
        Field("before", "before", False, _literal("time")),
        Field(
            "bucket",
            "bucket",
            False,
            _union(_pattern("^[1-9][0-9]*(s|min|h|d|w)$"), _integer),
        ),
        Field("empty", "empty", False, _literal("skip", "refuse")),
        Field("unkeyed", "unkeyed", False, _literal("nearest", "skip")),
    )
    DEFAULTS: ClassVar[dict[str, Any]] = {
        "kind": "stratified",
        "seed": 0,
        "empty": "skip",
    }


ModelBlend = str
_decode_ModelBlend: Decoder = _pattern(
    "^(?:[a-z][a-z0-9-]{0,62}/)?[a-z0-9][a-z0-9.-]{0,62}(?:@ft[1-9]\\d*(?:@step[1-9][0-9]{0,8})?)?(?:@sha256:[0-9a-f]{64})?(?:@\\d+)?(?:\\*\\d+)?(?:\\+(?:[a-z][a-z0-9-]{0,62}/)?[a-z0-9][a-z0-9.-]{0,62}(?:@ft[1-9]\\d*(?:@step[1-9][0-9]{0,8})?)?(?:@sha256:[0-9a-f]{64})?(?:@\\d+)?(?:\\*\\d+)?)*$",
)


ModelField = ModelId | ModelName | ModelBlend
_decode_ModelField: Decoder = _union(
    _decode_ModelId,
    _decode_ModelName,
    _decode_ModelBlend,
)


Precision = Literal["fast", "exact", "fast_half"]
_decode_Precision: Decoder = _literal("fast", "exact", "fast_half")


@dataclass(frozen=True, kw_only=True)
class SnapshotReference(Payload):
    """A context the service holds by its digest."""

    snapshot: Digest

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("snapshot", "snapshot", True, _decode_Digest),
    )


@dataclass(frozen=True, kw_only=True)
class Manifest(Payload):
    """The Manifest schema.

    the ad hoc predictor: a predictor's fields, with `context` as rows or by reference
    to a snapshot the service holds (`{"snapshot": "<digest>"}`, uploaded with `PUT
    /snapshots?digest=`), and `queries` as rows, or as the Arrow stream the request is.
    `exclude`, `types`, `past` and `future` take a predictor spec's forms beside
    `inputs`, or sit in `inputs` as `Inputs`, once. The target column decides a short
    model name's entry; there is no `task`. `model` is a catalog model's, or one
    version of the project's fine-tune alone, as `credit@ft3` or `credit@ft3*2`, which
    runs as its base with its own weights
    """

    model: ModelField
    target: str
    context: tuple[Row, ...] | SnapshotReference
    queries: tuple[Row, ...]
    exclude: tuple[str, ...] | None = None
    types: dict[str, ColumnType] | None = None
    past: tuple[str, ...] | None = None
    future: tuple[str, ...] | None = None
    id: str | None = None
    inputs: tuple[str, ...] | Inputs | None = None
    time: str | None = None
    series: tuple[str, ...] | None = None
    related: Literal["all"] | tuple[str, ...] | None = None
    frequency: str | float | None = None
    horizon: int | None = None
    quantiles: tuple[float, ...] | None = None
    outputs: (
        tuple[Literal["label", "value", "probabilities", "quantiles"], ...] | None
    ) = None
    selection: Selection | None = None
    precision: Precision | None = None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("exclude", "exclude", False, _items(_text)),
        Field("types", "types", False, _mapping(_decode_ColumnType)),
        Field("past", "past", False, _items(_text)),
        Field("future", "future", False, _items(_text)),
        Field("model", "model", True, _decode_ModelField),
        Field("target", "target", True, _text),
        Field("id", "id", False, _text),
        Field("inputs", "inputs", False, _union(_items(_text), _record(Inputs))),
        Field("time", "time", False, _text),
        Field("series", "series", False, _items(_text)),
        Field("related", "related", False, _union(_literal("all"), _items(_text))),
        Field(
            "frequency",
            "frequency",
            False,
            _union(_pattern("^[1-9][0-9]*(s|min|h|d|w)$"), _number),
        ),
        Field("horizon", "horizon", False, _integer),
        Field("quantiles", "quantiles", False, _items(_number)),
        Field(
            "outputs",
            "outputs",
            False,
            _items(_literal("label", "value", "probabilities", "quantiles")),
        ),
        Field("selection", "selection", False, _record(Selection)),
        Field("precision", "precision", False, _decode_Precision),
        Field(
            "context",
            "context",
            True,
            _union(_items(_decode_Row), _record(SnapshotReference)),
        ),
        Field("queries", "queries", True, _items(_decode_Row)),
    )
    DEFAULTS: ClassVar[dict[str, Any]] = {"quantiles": [0.1, 0.5, 0.9]}


@dataclass(frozen=True, kw_only=True)
class Cells(Payload):
    """The Cells schema.

    cells, one row of one column each, by the part of a call they are priced as: the
    context cells the engine encoded (`fresh`), those it read already encoded
    (`cached`), and the query rows times their input columns (`queries`). Each model of
    a call reads them all, so its price multiplies them by its members; a total of
    several calls is the sum of theirs
    """

    fresh: float
    cached: float
    queries: float

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("fresh", "fresh", True, _number),
        Field("cached", "cached", True, _number),
        Field("queries", "queries", True, _number),
    )


@dataclass(frozen=True, kw_only=True)
class PricedModel(Payload):
    """The PricedModel schema.

    one model of a call as the price book reads it: its key there, the catalog name
    less its task, such as `tabicl-v2` (a fine-tune's is its base's), and its members
    (estimators times codes), each of which reads the call's cells
    """

    model: str
    members: int

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("model", "model", True, _text),
        Field("members", "members", True, _integer),
    )


@dataclass(frozen=True, kw_only=True)
class Usage(Payload):
    """What a call is billed, in US dollars.

    `calls` is the model calls the engine made to answer it, its result's
    `timing.calls`, and `rows` its query rows. A call is priced by its cells, one row
    of one column each, in three parts (`cells`): `fresh`, the context cells the engine
    encoded for the call (a predictor revision's own context is fresh on its first
    answered call only); `cached`, the context cells it read already encoded; and
    `queries`, its query rows times their input columns. A context's columns are its
    input columns plus its target. Each part, times each model's `members`, is priced
    at the price book's dollars per million cells for the model, a fine-tune at its
    base model's price: `fresh_usd`, `cached_usd` and `query_usd`, which `usd` sums.
    `exact` precision costs the same as `fast`. `price_book` is the version of the
    price book the call was priced in. Dollars are rounded to 6 decimals
    """

    calls: int
    rows: int
    precision: Precision
    cells: Cells
    models: tuple[PricedModel, ...]
    usd: float
    fresh_usd: float
    cached_usd: float
    query_usd: float
    price_book: int

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("calls", "calls", True, _integer),
        Field("rows", "rows", True, _integer),
        Field("precision", "precision", True, _decode_Precision),
        Field("cells", "cells", True, _record(Cells)),
        Field("models", "models", True, _items(_record(PricedModel))),
        Field("usd", "usd", True, _number),
        Field("fresh_usd", "fresh_usd", True, _number),
        Field("cached_usd", "cached_usd", True, _number),
        Field("query_usd", "query_usd", True, _number),
        Field("price_book", "price_book", True, _integer),
    )


@dataclass(frozen=True, kw_only=True)
class Timing(Payload):
    """The Timing schema.

    where a call's time went, queueing and cold start apart from compute;
    `compile_seconds` is the time its steps spent compiling or loading programs they
    waited on, which `compute_seconds`, its own execution, leaves out
    """

    calls: int
    queued_seconds: float
    cold_start_seconds: float
    compute_seconds: float
    compile_seconds: float | None = None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("calls", "calls", True, _integer),
        Field("queued_seconds", "queued_seconds", True, _number),
        Field("cold_start_seconds", "cold_start_seconds", True, _number),
        Field("compile_seconds", "compile_seconds", False, _number),
        Field("compute_seconds", "compute_seconds", True, _number),
    )


@dataclass(frozen=True, kw_only=True)
class HeldSnapshot(Payload):
    """The HeldSnapshot schema."""

    digest: Digest
    rows: int

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("digest", "digest", True, _decode_Digest),
        Field("rows", "rows", True, _integer),
    )


@dataclass(frozen=True, kw_only=True)
class HeldSnapshotReply(Payload):
    """The HeldSnapshotReply schema."""

    api_version: Literal["gf/v1"] = "gf/v1"
    request_id: str
    resource: Resource
    result: HeldSnapshot
    project: Name | None = None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("api_version", "api_version", True, _literal("gf/v1")),
        Field("project", "project", False, _decode_Name),
        Field("request_id", "request_id", True, _pattern("^[\\x20-\\x7e]+$")),
        Field("resource", "resource", True, _record(Resource)),
        Field("result", "result", True, _record(HeldSnapshot)),
    )


@dataclass(frozen=True, kw_only=True)
class ManifestRequest(Payload):
    """The ManifestRequest schema."""

    api_version: Literal["gf/v1"] = "gf/v1"
    request_id: str
    resource: Resource
    payload: Manifest
    project: Name | None = None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("api_version", "api_version", True, _literal("gf/v1")),
        Field("project", "project", False, _decode_Name),
        Field("request_id", "request_id", True, _pattern("^[\\x20-\\x7e]+$")),
        Field("resource", "resource", True, _record(Resource)),
        Field("payload", "payload", True, _record(Manifest)),
    )


AsOfRequest = str | float
_decode_AsOfRequest: Decoder = _union(_text, _number)


@dataclass(frozen=True, kw_only=True)
class Queries(Payload):
    """The Queries schema.

    a predictor's payload: the queries, `as_of` for a live context, `precision`,
    `selection`, and `context` for a predictor whose lock takes its context with each
    request, which only gf serve serves. `selection` reads the context for this call in
    place of the predictor's own, by the same rules and within the same limits: a share
    is of the context's labeled rows, and its columns are the context's. It replaces
    the predictor's selection whole: a field it leaves out takes its default, not the
    predictor's value. A hosted revision binds the context once for each selection its
    calls give, keeping the few most recently used; a request's own context is bound
    for the call. gf serve and a predictor read in process refuse it. The environment
    is the route's `?env=`.
    """

    queries: tuple[Row, ...]
    as_of: AsOfRequest | None = None
    precision: Precision | None = None
    selection: Selection | None = None
    context: tuple[Row, ...] | None = None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("queries", "queries", True, _items(_decode_Row)),
        Field("as_of", "as_of", False, _decode_AsOfRequest),
        Field("precision", "precision", False, _decode_Precision),
        Field("selection", "selection", False, _record(Selection)),
        Field("context", "context", False, _items(_decode_Row)),
    )


@dataclass(frozen=True, kw_only=True)
class QueriesRequest(Payload):
    """The QueriesRequest schema."""

    api_version: Literal["gf/v1"] = "gf/v1"
    request_id: str
    resource: Resource
    payload: Queries
    project: Name | None = None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("api_version", "api_version", True, _literal("gf/v1")),
        Field("project", "project", False, _decode_Name),
        Field("request_id", "request_id", True, _pattern("^[\\x20-\\x7e]+$")),
        Field("resource", "resource", True, _record(Resource)),
        Field("payload", "payload", True, _record(Queries)),
    )


ContextKind = Literal["snapshot", "request", "live"]
_decode_ContextKind: Decoder = _literal("snapshot", "request", "live")


AsOf = str | None
_decode_AsOf: Decoder = _union(_pattern("Z$"), _null)


@dataclass(frozen=True, kw_only=True)
class ReadKey(Payload):
    """The ReadKey schema.

    where queries read their contexts by key: the `columns` whose values key each one
    (`selection.group_by`, or `selection.match`), how a key's rows were `read`, as the
    key's own rows filled to `neighbors` (`rows`) or as each query's nearest rows among
    them (`nearest`), and how many queries named no key the context holds (`unkeyed`),
    which read their nearest rows of the whole context instead, and how many were
    answered with no prediction for it (`skipped`), as `selection.unkeyed` says;
    `skipped` is left out where none was
    """

    columns: tuple[str, ...]
    read: Literal["rows", "nearest"]
    unkeyed: int | None = None
    skipped: int | None = None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("columns", "columns", True, _items(_text)),
        Field("read", "read", True, _literal("rows", "nearest")),
        Field("unkeyed", "unkeyed", False, _integer),
        Field("skipped", "skipped", False, _integer),
    )


@dataclass(frozen=True, kw_only=True)
class ReadWindow(Payload):
    """The ReadWindow schema.

    where each query read only the rows before its own time: `before`, its `bucket` and
    `empty`, as the selection gave them (`empty` only where it is `refuse`), how many
    distinct windows the call's queries read, each a context of its own (absent where
    no query read one), and how many queries no context row came before, which were
    answered with no prediction (`skipped`, absent where none was)
    """

    before: Literal["time"]
    bucket: str | int | None = None
    empty: Literal["refuse"] | None = None
    windows: int | None = None
    skipped: int | None = None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("before", "before", True, _literal("time")),
        Field("bucket", "bucket", False, _union(_text, _integer)),
        Field("empty", "empty", False, _literal("refuse")),
        Field("windows", "windows", False, _integer),
        Field("skipped", "skipped", False, _integer),
    )


ReadRows = int
_decode_ReadRows: Decoder = _integer


ReadHow = Literal["whole", "core", "retrieved"]
_decode_ReadHow: Decoder = _literal("whole", "core", "retrieved")


ReadWhy = Literal["whole_limit", "device_fallback", "selection"] | None
_decode_ReadWhy: Decoder = _union(
    _literal("whole_limit", "device_fallback", "selection"),
    _null,
)


@dataclass(frozen=True, kw_only=True)
class ContextInfo(Payload):
    """The ContextInfo schema.

    the context a prediction actually used, the same shape from gf serve and the hosted
    platform. `source` is the context's kind; `name` names a live context; `version` is
    a live context's accepted sequence; `digest` is a snapshot's content digest; `rows`
    counts the context's rows; `as_of` is the instant a live context was read as of.
    Each field a source does not have is null. `rows`, `read`, `how` and `why` are the
    call's `Reading`; `core`, `kind`, `neighbors`, `key` and `window` say what its
    selection read, where it read them.
    """

    source: ContextKind
    name: Name | None
    version: int | None
    digest: Digest | None
    rows: int
    as_of: AsOf
    used: Literal["exact", "retrieved"] | None = None
    core: int | None = None
    kind: Literal["stratified", "random", "balanced", "diverse"] | None = None
    neighbors: int | None = None
    key: ReadKey | None = None
    window: ReadWindow | None = None
    cells: int | None = None
    read_cells: int | None = None
    unread_targets: int | None = None
    read: ReadRows | None = None
    how: ReadHow | None = None
    why: ReadWhy | None = None
    contexts: int | None = None
    held: int | None = None
    width: int | None = None
    inputs: int | None = None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("source", "source", True, _decode_ContextKind),
        Field("name", "name", True, _union(_decode_Name, _null)),
        Field("version", "version", True, _union(_integer, _null)),
        Field("digest", "digest", True, _union(_decode_Digest, _null)),
        Field("rows", "rows", True, _integer),
        Field("as_of", "as_of", True, _decode_AsOf),
        Field("used", "used", False, _literal("exact", "retrieved")),
        Field("core", "core", False, _union(_integer, _null)),
        Field(
            "kind",
            "kind",
            False,
            _union(_literal("stratified", "random", "balanced", "diverse"), _null),
        ),
        Field("neighbors", "neighbors", False, _integer),
        Field("key", "key", False, _record(ReadKey)),
        Field("window", "window", False, _record(ReadWindow)),
        Field("cells", "cells", False, _integer),
        Field("read_cells", "read_cells", False, _integer),
        Field("unread_targets", "unread_targets", False, _integer),
        Field("read", "read", False, _decode_ReadRows),
        Field("how", "how", False, _decode_ReadHow),
        Field("why", "why", False, _decode_ReadWhy),
        Field("contexts", "contexts", False, _integer),
        Field("held", "held", False, _integer),
        Field("width", "width", False, _integer),
        Field("inputs", "inputs", False, _integer),
    )


@dataclass(frozen=True, kw_only=True)
class Reading(Payload):
    """The Reading schema.

    how much of its context a call read, the one record of it: an answer's `context`
    carries these fields, and gf-server's `context` event and the telemetry API's
    `TelemetryContext` carry the same names and types. `rows` is the context's rows;
    `read` those each query read; `how` they were drawn; `why` they are fewer.
    """

    rows: int
    read: ReadRows
    how: ReadHow
    why: ReadWhy

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("rows", "rows", True, _integer),
        Field("read", "read", True, _decode_ReadRows),
        Field("how", "how", True, _decode_ReadHow),
        Field("why", "why", True, _decode_ReadWhy),
    )


@dataclass(frozen=True, kw_only=True)
class Prediction(Payload):
    """The Prediction schema.

    the query's id under the predictor's id column name when it names one (omitted when
    it does not); `label` and `probabilities` for classification, `value` for
    regression, `value` and `quantiles` for forecasts. A query its selection left
    nothing to read, no context row coming before its time (`selection.before`) or none
    holding its key (`selection.unkeyed: skip`), has its id and `skipped` in place of a
    prediction; an Arrow answer's row for it holds nulls and `skipped`
    """

    label: str | int | bool | None = None
    value: float | None = None
    probabilities: dict[str, float] | None = None
    quantiles: dict[str, float] | None = None
    skipped: Literal["no_earlier_rows", "no_key_rows"] | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("label", "label", False, _union(_text, _integer, _boolean)),
        Field("value", "value", False, _number),
        Field("probabilities", "probabilities", False, _mapping(_number)),
        Field("quantiles", "quantiles", False, _mapping(_number)),
        Field("skipped", "skipped", False, _literal("no_earlier_rows", "no_key_rows")),
    )
    EXTRA: ClassVar[bool] = True


@dataclass(frozen=True, kw_only=True)
class Result(Payload):
    """The Result schema."""

    model: ModelId
    task: Task
    precision: Precision
    context: ContextInfo
    predictions: tuple[Prediction, ...]
    predictor: Name | None = None
    revision: int | None = None
    environment: Name | None = None
    usage: Usage | None = None
    timing: Timing | None = None
    notes: tuple[str, ...] | None = None
    warnings: tuple[str, ...] | None = None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("model", "model", True, _decode_ModelId),
        Field("task", "task", True, _decode_Task),
        Field("precision", "precision", True, _decode_Precision),
        Field("context", "context", True, _record(ContextInfo)),
        Field("predictor", "predictor", False, _union(_decode_Name, _null)),
        Field("revision", "revision", False, _union(_integer, _null)),
        Field("environment", "environment", False, _union(_decode_Name, _null)),
        Field("predictions", "predictions", True, _items(_record(Prediction))),
        Field("usage", "usage", False, _record(Usage)),
        Field("timing", "timing", False, _record(Timing)),
        Field("notes", "notes", False, _items(_text)),
        Field("warnings", "warnings", False, _items(_text)),
    )


@dataclass(frozen=True, kw_only=True)
class ResultReply(Payload):
    """The ResultReply schema."""

    api_version: Literal["gf/v1"] = "gf/v1"
    request_id: str
    resource: Resource
    result: Result
    project: Name | None = None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("api_version", "api_version", True, _literal("gf/v1")),
        Field("project", "project", False, _decode_Name),
        Field("request_id", "request_id", True, _pattern("^[\\x20-\\x7e]+$")),
        Field("resource", "resource", True, _record(Resource)),
        Field("result", "result", True, _record(Result)),
    )


PredictionId = str
_decode_PredictionId: Decoder = _pattern("^pred-[0-9a-f]{24}$")


@dataclass(frozen=True, kw_only=True)
class PredictionProgress(Payload):
    """The PredictionProgress schema.

    how far a running prediction has got, as the server that runs it reports it, every
    10 s and every 2 s near its deadline: its `phase`, `queued` (behind other calls'
    work, at `position`), `loading` (its model), `fit`, `encode` (its context, then its
    queries) or `decode` (its answers); the phase's items `done` of `total` in its
    current run, or its rows where it counts no items; its query rows answered; its
    share done, `percent`, and the seconds its phase has left at the rate it has moved
    (`eta_seconds`); when the plane stops waiting for it (`deadline`), which each
    report that moves on extends, a queued one's only as its `position` nears the
    front; and when it last reported (`updated`)
    """

    phase: Literal["queued", "loading", "fit", "encode", "decode"] | None
    done: int | None
    total: int | None
    rows_done: int
    rows_total: int
    position: int | None
    percent: float | None
    eta_seconds: float | None
    deadline: float | None
    updated: float
    long_call_limit: bool

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field(
            "phase",
            "phase",
            True,
            _union(_literal("queued", "loading", "fit", "encode", "decode"), _null),
        ),
        Field("done", "done", True, _union(_integer, _null)),
        Field("total", "total", True, _union(_integer, _null)),
        Field("rows_done", "rows_done", True, _integer),
        Field("rows_total", "rows_total", True, _integer),
        Field("position", "position", True, _union(_integer, _null)),
        Field("percent", "percent", True, _union(_number, _null)),
        Field("eta_seconds", "eta_seconds", True, _union(_number, _null)),
        Field("deadline", "deadline", True, _union(_number, _null)),
        Field("updated", "updated", True, _number),
        Field("long_call_limit", "long_call_limit", True, _boolean),
    )


@dataclass(frozen=True, kw_only=True)
class PredictionStatus(Payload):
    """The PredictionStatus schema.

    a prediction the hosted plane accepted and is still working on: `starting` while
    hosted inference starts, `running` once it has taken the work
    """

    id: PredictionId
    state: Literal["starting", "running"]
    created: float
    retry_after: int
    progress: PredictionProgress | None = None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("id", "id", True, _decode_PredictionId),
        Field("state", "state", True, _literal("starting", "running")),
        Field("created", "created", True, _number),
        Field("retry_after", "retry_after", True, _integer),
        Field(
            "progress",
            "progress",
            False,
            _union(_record(PredictionProgress), _null),
        ),
    )


@dataclass(frozen=True, kw_only=True)
class PredictionAccepted(Payload):
    """The PredictionAccepted schema."""

    api_version: Literal["gf/v1"] = "gf/v1"
    request_id: str
    resource: Resource
    result: PredictionStatus
    project: Name | None = None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("api_version", "api_version", True, _literal("gf/v1")),
        Field("project", "project", False, _decode_Name),
        Field("request_id", "request_id", True, _pattern("^[\\x20-\\x7e]+$")),
        Field("resource", "resource", True, _record(Resource)),
        Field("result", "result", True, _record(PredictionStatus)),
    )


@dataclass(frozen=True, kw_only=True)
class StepRows(Payload):
    """The StepRows schema.

    the most rows one step of a model reads at a table of up to `width` model features
    """

    width: int
    rows: int

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("width", "width", True, _integer),
        Field("rows", "rows", True, _integer),
    )


@dataclass(frozen=True, kw_only=True)
class AcceptLimits(Payload):
    """What a stored context a predictor deploys on may hold."""

    rows: int
    columns: int
    cells: int
    bytes: int

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("rows", "rows", True, _integer),
        Field("columns", "columns", True, _integer),
        Field("cells", "cells", True, _integer),
        Field("bytes", "bytes", True, _integer),
    )


@dataclass(frozen=True, kw_only=True)
class Extent(Payload):
    """A bound in rows and in cells, rows times model features; both hold."""

    rows: int
    cells: int

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("rows", "rows", True, _integer),
        Field("cells", "cells", True, _integer),
    )


@dataclass(frozen=True, kw_only=True)
class VariantLimits(Payload):
    """The VariantLimits schema.

    what a variant of `runs` estimator runs, its `@K` codes times its `*N` estimators
    times a fine-tune's bags, reads whole and holds in a call, up to the next entry's
    runs. Past `whole` its stored context reads a stratified core of `whole` rows, and
    the answer's reading says so
    """

    runs: int
    whole: Extent
    inline: Extent

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("runs", "runs", True, _integer),
        Field("whole", "whole", True, _record(Extent)),
        Field("inline", "inline", True, _record(Extent)),
    )


@dataclass(frozen=True, kw_only=True)
class TransportLimits(Payload):
    """What one request carries."""

    bytes: int
    json_bytes: int
    json_values: int
    query_rows: int

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("bytes", "bytes", True, _integer),
        Field("json_bytes", "json_bytes", True, _integer),
        Field("json_values", "json_values", True, _integer),
        Field("query_rows", "query_rows", True, _integer),
    )


@dataclass(frozen=True, kw_only=True)
class Limits(Payload):
    """The Limits schema.

    what a context may hold and how a model reads it, the one block the plane, gf serve
    and gf-server report from the model catalog, each bound in rows and in cells (rows
    times model features), from the model's cache on the pool's GPU. `accept` is what a
    stored context a predictor deploys on may hold; `whole` what a predictor's context
    reads whole on the device, encoded once when its revision publishes (also
    `context_rows`); `inline` what a call's own context holds, encoded in the call.
    Past `whole` a stored context is read by `beyond`, a shared stratified core or
    retrieved rows per query, and is never refused; an exact selection refuses it
    instead. `steps` is the rows one step of the encode maps at each grid width, widest
    last. `variants` is what a variant of more estimator runs reads whole and holds in
    a call instead: each `@K` code and `*N` estimator caches every context row once
    more, so `*4` holds a quarter of the rows. `most_runs` is the most runs a variant
    of a model whose step holds its whole context at once may have: each run peaks that
    step once more, and a variant of more is refused with `UnsupportedVariant`.
    Precision changes none of these memory bounds: the pool caches contexts in float16
    at `fast`, `exact` and `fast_half` alike. A model whose encode rate is estimated
    also holds a call's own context to what encodes within half of a call's time at
    `fast`; `exact` encodes slower. `transport` is what one request carries. A
    forecaster has `accept` and `transport` alone. A call or upload past any of it is
    refused with `CapacityExceeded`, the limit, what was sent, what they count and what
    to do instead
    """

    context_rows: int
    inputs: int
    accept: AcceptLimits
    transport: TransportLimits
    steps: tuple[StepRows, ...] | None = None
    retrieved_rows: int | None = None
    whole: Extent | None = None
    inline: Extent | None = None
    beyond: Literal["retrieval"] | None = None
    variants: tuple[VariantLimits, ...] | None = None
    most_runs: int | None = None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("context_rows", "context_rows", True, _integer),
        Field("inputs", "inputs", True, _integer),
        Field("steps", "steps", False, _items(_record(StepRows))),
        Field("retrieved_rows", "retrieved_rows", False, _integer),
        Field("accept", "accept", True, _record(AcceptLimits)),
        Field("whole", "whole", False, _record(Extent)),
        Field("inline", "inline", False, _record(Extent)),
        Field("beyond", "beyond", False, _literal("retrieval")),
        Field("variants", "variants", False, _items(_record(VariantLimits))),
        Field("most_runs", "most_runs", False, _integer),
        Field("transport", "transport", True, _record(TransportLimits)),
    )


@dataclass(frozen=True, kw_only=True)
class Shape(Payload):
    """A compiled program's shape."""

    context_rows: int
    queries: int
    inputs: int
    classes: int | None = None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("context_rows", "context_rows", True, _integer),
        Field("queries", "queries", True, _integer),
        Field("inputs", "inputs", True, _integer),
        Field("classes", "classes", False, _integer),
    )


@dataclass(frozen=True, kw_only=True)
class TrainedOn(Payload):
    """The TrainedOn schema.

    what a catalog model saw in training: its upstream's stated context rows, inputs
    and classes, each null where none is stated. A note shown beside results, never a
    limit; null for a forecaster
    """

    rows: int | None
    inputs: int | None
    classes: int | None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("rows", "rows", True, _union(_integer, _null)),
        Field("inputs", "inputs", True, _union(_integer, _null)),
        Field("classes", "classes", True, _union(_integer, _null)),
    )


FineTuneKind = Literal["lora", "input_adapter", "full"]
_decode_FineTuneKind: Decoder = _literal("lora", "input_adapter", "full")


KeptStep = int | None
_decode_KeptStep: Decoder = _union(_integer, _null)


RunArchitectureComponent = Literal[
    "attention.kv_heads",
    "attention.query_scale",
    "attention.qk_norm",
    "attention.output_gate",
    "positional_encoding",
    "norm",
    "norm_placement",
    "feed_forward",
    "attention.temperature",
    "feed_forward_branch",
    "cell_embedding.numeric",
    "cell_embedding.categorical",
]
_decode_RunArchitectureComponent: Decoder = _literal(
    "attention.kv_heads",
    "attention.query_scale",
    "attention.qk_norm",
    "attention.output_gate",
    "positional_encoding",
    "norm",
    "norm_placement",
    "feed_forward",
    "attention.temperature",
    "feed_forward_branch",
    "cell_embedding.numeric",
    "cell_embedding.categorical",
)


@dataclass(frozen=True, kw_only=True)
class RunArchitectureOption(Payload):
    """The RunArchitectureOption schema.

    What a component becomes: `{"type": <option>}` with the option's settings beside
    it, as `{"type": "grouped", "heads": 2}` or `{"type": "rope", "theta": 10000}`. A
    catalog model's `architecture` lists each component's options, their settings and
    defaults; a setting left out takes its default, and an unknown one is refused with
    422.
    """

    type: str
    extra: dict[str, Any] = field(default_factory=dict)

    FIELDS: ClassVar[tuple[Field, ...]] = (Field("type", "type", True, _text),)
    EXTRA: ClassVar[bool] = True


RunArchitectureInitType = Literal[
    "default",
    "zeros",
    "ones",
    "constant",
    "normal",
    "truncated_normal",
    "uniform",
    "xavier_uniform",
    "xavier_normal",
    "kaiming_uniform",
    "kaiming_normal",
    "orthogonal",
]
_decode_RunArchitectureInitType: Decoder = _literal(
    "default",
    "zeros",
    "ones",
    "constant",
    "normal",
    "truncated_normal",
    "uniform",
    "xavier_uniform",
    "xavier_normal",
    "kaiming_uniform",
    "kaiming_normal",
    "orthogonal",
)


@dataclass(frozen=True, kw_only=True)
class RunArchitectureInit(Payload):
    """The RunArchitectureInit schema.

    How a change's new parameters start, each matching its `torch.nn.init` /
    `jax.nn.initializers` namesake: `default` (the option's documented init), `zeros`,
    `ones`, `constant` (`value`), `normal` (`mean` 0 and `std` 0.02 when left out),
    `truncated_normal` (`std` 0.02, cut at 2 standard deviations), `uniform` (`low` 0
    and `high` 1), and `xavier_uniform`, `xavier_normal`, `kaiming_uniform`,
    `kaiming_normal` (fan in, ReLU gain) and `orthogonal`, which draw the change's
    matrices while its vectors take the option's default. Draws are deterministic in
    the run's `seed`, the component and the stage. Every init is accepted for every
    option with parameters.
    """

    type: RunArchitectureInitType
    extra: dict[str, Any] = field(default_factory=dict)

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("type", "type", True, _decode_RunArchitectureInitType),
    )
    EXTRA: ClassVar[bool] = True


@dataclass(frozen=True, kw_only=True)
class RunResolvedArchitectureChange(Payload):
    """The RunResolvedArchitectureChange schema.

    A change as the run resolved it and its version records it: the stages it applies
    in, the option with every setting filled in (a null `hidden` is the block's own
    width), and its init with every setting filled in, null for an option without
    parameters
    """

    component: RunArchitectureComponent
    stages: tuple[str, ...]
    to: RunArchitectureOption
    init: RunArchitectureInit | None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("component", "component", True, _decode_RunArchitectureComponent),
        Field("stages", "stages", True, _items(_text)),
        Field("to", "to", True, _record(RunArchitectureOption)),
        Field("init", "init", True, _union(_record(RunArchitectureInit), _null)),
    )


@dataclass(frozen=True, kw_only=True)
class DerivedModel(Payload):
    """The DerivedModel schema.

    what a fine-tune is made of, as a predictor's lock records it: its base, pinned,
    and its weights; present on the project's fine-tunes alone, which otherwise
    describe themselves as their base does
    """

    base: ModelId
    base_digest: Digest
    digest: Digest
    bags: int
    kind: FineTuneKind
    version: int
    created: float
    kept_step: KeptStep
    architecture: tuple[RunResolvedArchitectureChange, ...] | None = None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("base", "base", True, _decode_ModelId),
        Field("base_digest", "base_digest", True, _decode_Digest),
        Field("digest", "digest", True, _decode_Digest),
        Field("bags", "bags", True, _integer),
        Field("kind", "kind", True, _decode_FineTuneKind),
        Field("version", "version", True, _integer),
        Field("created", "created", True, _number),
        Field("kept_step", "kept_step", True, _decode_KeptStep),
        Field(
            "architecture",
            "architecture",
            False,
            _items(_record(RunResolvedArchitectureChange)),
        ),
    )


@dataclass(frozen=True, kw_only=True)
class FineTuneVersion(Payload):
    """The FineTuneVersion schema.

    one published version of a fine-tune: its id, its weights' digest and the step its
    run kept. The run that trained it has the same id as its `model`. A version never
    changes: its id names the same weights for as long as it exists.
    """

    name: ModelId
    digest: Digest
    version: int
    kind: FineTuneKind
    created: float
    kept_step: KeptStep

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("name", "name", True, _decode_ModelId),
        Field("digest", "digest", True, _decode_Digest),
        Field("version", "version", True, _integer),
        Field("kind", "kind", True, _decode_FineTuneKind),
        Field("created", "created", True, _number),
        Field("kept_step", "kept_step", True, _decode_KeptStep),
    )


@dataclass(frozen=True, kw_only=True)
class Artifact(Payload):
    """The Artifact schema."""

    repository: str
    revision: str
    digest: Digest
    license: str
    files: dict[str, str]
    digest_format: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("repository", "repository", True, _text),
        Field("revision", "revision", True, _text),
        Field("digest", "digest", True, _decode_Digest),
        Field("license", "license", True, _text),
        Field("digest_format", "digest_format", False, _text),
        Field("files", "files", True, _mapping(_text)),
    )
    EXTRA: ClassVar[bool] = True


@dataclass(frozen=True, kw_only=True)
class ModelVariant(Payload):
    """A catalog variant's ensemble, `@K` codes and `*N` estimators."""

    codes: int
    estimators: int

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("codes", "codes", True, _integer),
        Field("estimators", "estimators", True, _integer),
    )


@dataclass(frozen=True, kw_only=True)
class Capability(Payload):
    """The Capability schema."""

    name: str
    state: Literal["supported", "unsupported", "unconfigured"]
    code: str | None = None
    reason: str | None = None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("name", "name", True, _text),
        Field(
            "state",
            "state",
            True,
            _literal("supported", "unsupported", "unconfigured"),
        ),
        Field("code", "code", False, _union(_text, _null)),
        Field("reason", "reason", False, _union(_text, _null)),
    )


@dataclass(frozen=True, kw_only=True)
class ArchitectureSetting(Payload):
    """The ArchitectureSetting schema.

    one setting of an option or an init; `default` is its value when left out (null for
    a width the block gives), absent for a `required` one
    """

    name: str
    type: Literal["integer", "number", "boolean"]
    description: str
    default: int | float | bool | None = None
    minimum: float | None = None
    required: bool | None = None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("name", "name", True, _text),
        Field("type", "type", True, _literal("integer", "number", "boolean")),
        Field("description", "description", True, _text),
        Field("default", "default", False, _union(_integer, _number, _boolean, _null)),
        Field("minimum", "minimum", False, _number),
        Field("required", "required", False, _boolean),
    )


@dataclass(frozen=True, kw_only=True)
class ArchitectureOption(Payload):
    """The ArchitectureOption schema.

    one option of a component, its settings, and how its new parameters start under the
    `default` init; `default_init` is null for an option without parameters, which
    takes no init
    """

    type: str
    description: str
    settings: tuple[ArchitectureSetting, ...]
    default_init: str | None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("type", "type", True, _text),
        Field("description", "description", True, _text),
        Field("settings", "settings", True, _items(_record(ArchitectureSetting))),
        Field("default_init", "default_init", True, _union(_text, _null)),
    )


@dataclass(frozen=True, kw_only=True)
class ArchitectureUnavailable(Payload):
    """The ArchitectureUnavailable schema.

    options of a component the model cannot take in some stages, and why; empty
    `options` is every option, empty `stages` every stage
    """

    options: tuple[str, ...]
    stages: tuple[str, ...]
    reason: str

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("options", "options", True, _items(_text)),
        Field("stages", "stages", True, _items(_text)),
        Field("reason", "reason", True, _text),
    )


@dataclass(frozen=True, kw_only=True)
class ArchitectureComponent(Payload):
    """A component kind, its options and what this model cannot take of it."""

    component: RunArchitectureComponent
    description: str
    options: tuple[ArchitectureOption, ...]
    unavailable: tuple[ArchitectureUnavailable, ...]

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("component", "component", True, _decode_RunArchitectureComponent),
        Field("description", "description", True, _text),
        Field("options", "options", True, _items(_record(ArchitectureOption))),
        Field(
            "unavailable",
            "unavailable",
            True,
            _items(_record(ArchitectureUnavailable)),
        ),
    )


@dataclass(frozen=True, kw_only=True)
class ArchitectureInit(Payload):
    """The ArchitectureInit schema.

    an init type; a `fan_based` one draws matrices alone, a change's vectors then
    taking the option's default
    """

    type: str
    description: str
    settings: tuple[ArchitectureSetting, ...]
    fan_based: bool

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("type", "type", True, _text),
        Field("description", "description", True, _text),
        Field("settings", "settings", True, _items(_record(ArchitectureSetting))),
        Field("fan_based", "fan_based", True, _boolean),
    )


@dataclass(frozen=True, kw_only=True)
class ModelArchitecture(Payload):
    """The ModelArchitecture schema.

    what a run's `architecture` may change of a catalog model: its stages, every
    standard component kind with its options, their settings and default inits and what
    the model cannot take, and the init types. Present on the catalog models a run may
    change, the ones that can be fine-tuned.
    """

    stages: tuple[str, ...]
    components: tuple[ArchitectureComponent, ...]
    inits: tuple[ArchitectureInit, ...]

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("stages", "stages", True, _items(_text)),
        Field("components", "components", True, _items(_record(ArchitectureComponent))),
        Field("inits", "inits", True, _items(_record(ArchitectureInit))),
    )


@dataclass(frozen=True, kw_only=True)
class Model(Payload):
    """The Model schema.

    the catalog's description of a served model: `model` is the resolved id with its
    content digest, `limits` the model's own sizes as the catalog gives them (the same
    from gf serve and the hosted plane), and `warm_shapes` the shapes compiled at
    startup, empty where none were
    """

    short: str | None
    kind: Literal["catalog", "fine-tune"]
    base: str | None
    trained_on: TrainedOn | None
    model: str
    name: ModelId
    task: Task
    repository: str
    revision: str
    license: str
    runtime: Literal["cpu", "gpu"]
    artifact: Artifact
    bounds: dict[str, tuple[float, ...] | int | float | None]
    capabilities: tuple[Capability, ...]
    limits: Limits
    warm_shapes: tuple[Shape, ...]
    family: str | None = None
    hostable: bool | None = None
    derived: DerivedModel | None = None
    versions: tuple[FineTuneVersion, ...] | None = None
    artifact_verification: str | None = None
    license_source: str | None = None
    variant: ModelVariant | None = None
    architecture: ModelArchitecture | None = None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("short", "short", True, _union(_text, _null)),
        Field("kind", "kind", True, _literal("catalog", "fine-tune")),
        Field("family", "family", False, _text),
        Field("base", "base", True, _union(_text, _null)),
        Field("trained_on", "trained_on", True, _union(_record(TrainedOn), _null)),
        Field("hostable", "hostable", False, _boolean),
        Field("model", "model", True, _text),
        Field("name", "name", True, _decode_ModelId),
        Field("derived", "derived", False, _record(DerivedModel)),
        Field("versions", "versions", False, _items(_record(FineTuneVersion))),
        Field("task", "task", True, _decode_Task),
        Field("repository", "repository", True, _text),
        Field("revision", "revision", True, _text),
        Field("license", "license", True, _text),
        Field("runtime", "runtime", True, _literal("cpu", "gpu")),
        Field("artifact", "artifact", True, _record(Artifact)),
        Field("artifact_verification", "artifact_verification", False, _text),
        Field("license_source", "license_source", False, _text),
        Field("variant", "variant", False, _record(ModelVariant)),
        Field(
            "bounds",
            "bounds",
            True,
            _mapping(_union(_items(_number), _union(_integer, _number, _null))),
        ),
        Field("capabilities", "capabilities", True, _items(_record(Capability))),
        Field("limits", "limits", True, _record(Limits)),
        Field("warm_shapes", "warm_shapes", True, _items(_record(Shape))),
        Field("architecture", "architecture", False, _record(ModelArchitecture)),
    )


@dataclass(frozen=True, kw_only=True)
class ModelList(Payload):
    """The ModelList schema."""

    models: tuple[Model, ...]

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("models", "models", True, _items(_record(Model))),
    )


@dataclass(frozen=True, kw_only=True)
class ModelReply(Payload):
    """The ModelReply schema."""

    api_version: Literal["gf/v1"] = "gf/v1"
    request_id: str
    resource: Resource
    result: Model
    project: Name | None = None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("api_version", "api_version", True, _literal("gf/v1")),
        Field("project", "project", False, _decode_Name),
        Field("request_id", "request_id", True, _pattern("^[\\x20-\\x7e]+$")),
        Field("resource", "resource", True, _record(Resource)),
        Field("result", "result", True, _record(Model)),
    )


@dataclass(frozen=True, kw_only=True)
class ModelListReply(Payload):
    """The ModelListReply schema."""

    api_version: Literal["gf/v1"] = "gf/v1"
    request_id: str
    resource: Resource
    result: ModelList
    project: Name | None = None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("api_version", "api_version", True, _literal("gf/v1")),
        Field("project", "project", False, _decode_Name),
        Field("request_id", "request_id", True, _pattern("^[\\x20-\\x7e]+$")),
        Field("resource", "resource", True, _record(Resource)),
        Field("result", "result", True, _record(ModelList)),
    )


@dataclass(frozen=True, kw_only=True)
class Build(Payload):
    """The Build schema."""

    commit: str | None
    version: str | None
    gf_version: str | None
    gf_commit: str | None = None
    journal: int | None = None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("commit", "commit", True, _union(_text, _null)),
        Field("version", "version", True, _union(_text, _null)),
        Field("gf_commit", "gf_commit", False, _union(_text, _null)),
        Field("gf_version", "gf_version", True, _union(_text, _null)),
        Field("journal", "journal", False, _integer),
    )


@dataclass(frozen=True, kw_only=True)
class Health(Payload):
    """The Health schema."""

    status: Literal["ok"] = "ok"
    build: Build | None = None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("status", "status", True, _literal("ok")),
        Field("build", "build", False, _record(Build)),
    )


@dataclass(frozen=True, kw_only=True)
class HealthError(Payload):
    """The HealthError schema."""

    error: Error

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("error", "error", True, _record(Error)),
    )


@dataclass(frozen=True, kw_only=True)
class Empty(Payload):
    """The Empty schema."""

    FIELDS: ClassVar[tuple[Field, ...]] = ()


@dataclass(frozen=True, kw_only=True)
class EmptyRequest(Payload):
    """The EmptyRequest schema."""

    api_version: Literal["gf/v1"] = "gf/v1"
    request_id: str
    resource: Resource
    payload: Empty
    project: Name | None = None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("api_version", "api_version", True, _literal("gf/v1")),
        Field("project", "project", False, _decode_Name),
        Field("request_id", "request_id", True, _pattern("^[\\x20-\\x7e]+$")),
        Field("resource", "resource", True, _record(Resource)),
        Field("payload", "payload", True, _record(Empty)),
    )


@dataclass(frozen=True, kw_only=True)
class Project(Payload):
    """The Project schema."""

    name: Name
    organization: Name

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("name", "name", True, _decode_Name),
        Field("organization", "organization", True, _decode_Name),
    )


@dataclass(frozen=True, kw_only=True)
class ProjectReply(Payload):
    """The ProjectReply schema."""

    api_version: Literal["gf/v1"] = "gf/v1"
    request_id: str
    resource: Resource
    result: Project
    project: Name | None = None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("api_version", "api_version", True, _literal("gf/v1")),
        Field("project", "project", False, _decode_Name),
        Field("request_id", "request_id", True, _pattern("^[\\x20-\\x7e]+$")),
        Field("resource", "resource", True, _record(Resource)),
        Field("result", "result", True, _record(Project)),
    )


@dataclass(frozen=True, kw_only=True)
class ProjectList(Payload):
    """The ProjectList schema."""

    projects: tuple[Project, ...]
    organizations: tuple[Name, ...]

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("projects", "projects", True, _items(_record(Project))),
        Field("organizations", "organizations", True, _items(_decode_Name)),
    )


@dataclass(frozen=True, kw_only=True)
class Projects(Payload):
    """The projects the credential reaches; `workspace.get` adds their organizations."""

    projects: tuple[Project, ...]

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("projects", "projects", True, _items(_record(Project))),
    )


@dataclass(frozen=True, kw_only=True)
class ProjectsReply(Payload):
    """The ProjectsReply schema."""

    api_version: Literal["gf/v1"] = "gf/v1"
    request_id: str
    resource: Resource
    result: Projects
    project: Name | None = None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("api_version", "api_version", True, _literal("gf/v1")),
        Field("project", "project", False, _decode_Name),
        Field("request_id", "request_id", True, _pattern("^[\\x20-\\x7e]+$")),
        Field("resource", "resource", True, _record(Resource)),
        Field("result", "result", True, _record(Projects)),
    )


@dataclass(frozen=True, kw_only=True)
class ProjectListReply(Payload):
    """The ProjectListReply schema."""

    api_version: Literal["gf/v1"] = "gf/v1"
    request_id: str
    resource: Resource
    result: ProjectList
    project: Name | None = None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("api_version", "api_version", True, _literal("gf/v1")),
        Field("project", "project", False, _decode_Name),
        Field("request_id", "request_id", True, _pattern("^[\\x20-\\x7e]+$")),
        Field("resource", "resource", True, _record(Resource)),
        Field("result", "result", True, _record(ProjectList)),
    )


@dataclass(frozen=True, kw_only=True)
class ProjectCreate(Payload):
    """The ProjectCreate schema."""

    name: Name
    organization: Name

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("name", "name", True, _decode_Name),
        Field("organization", "organization", True, _decode_Name),
    )


@dataclass(frozen=True, kw_only=True)
class ProjectCreateRequest(Payload):
    """The ProjectCreateRequest schema."""

    api_version: Literal["gf/v1"] = "gf/v1"
    request_id: str
    resource: Resource
    payload: ProjectCreate
    project: Name | None = None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("api_version", "api_version", True, _literal("gf/v1")),
        Field("project", "project", False, _decode_Name),
        Field("request_id", "request_id", True, _pattern("^[\\x20-\\x7e]+$")),
        Field("resource", "resource", True, _record(Resource)),
        Field("payload", "payload", True, _record(ProjectCreate)),
    )


Permission = (
    Literal[
        "predictors:read",
        "predictors:write",
        "predictors:predict",
        "contexts:read",
        "contexts:write",
        "contexts:history",
        "sources:read",
        "sources:write",
        "sources:manage",
        "models:read",
        "snapshots:read",
        "snapshots:write",
        "runs:read",
        "runs:write",
        "keys:read",
        "keys:write",
        "secrets:read",
        "secrets:write",
        "members:read",
        "members:write",
        "sso:read",
        "sso:write",
        "audit:read",
        "operators:read",
        "operators:write",
        "projects:read",
    ]
    | str
)
_decode_Permission: Decoder = _union(
    _literal(
        "predictors:read",
        "predictors:write",
        "predictors:predict",
        "contexts:read",
        "contexts:write",
        "contexts:history",
        "sources:read",
        "sources:write",
        "sources:manage",
        "models:read",
        "snapshots:read",
        "snapshots:write",
        "runs:read",
        "runs:write",
        "keys:read",
        "keys:write",
        "secrets:read",
        "secrets:write",
        "members:read",
        "members:write",
        "sso:read",
        "sso:write",
        "audit:read",
        "operators:read",
        "operators:write",
        "projects:read",
    ),
    _pattern("^[a-z][a-z0-9-]*:[a-z][a-z0-9-]*$"),
)


@dataclass(frozen=True, kw_only=True)
class KeyOwner(Payload):
    """The KeyOwner schema.

    the signed-in account behind a key: `issuer` and `subject` name it, and stay the
    same when its email changes
    """

    issuer: str
    subject: str
    email: str | None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("issuer", "issuer", True, _text),
        Field("subject", "subject", True, _text),
        Field("email", "email", True, _union(_text, _null)),
    )


@dataclass(frozen=True, kw_only=True)
class Key(Payload):
    """`token` is present only in the create and rotate replies."""

    id: str
    project: Name
    name: Name
    permissions: tuple[Permission, ...]
    created_at: float
    expires_at: float | None
    revoked_at: float | None
    state: Literal["active", "expired", "revoked"] | None = None
    prefix: str | None = None
    last_used_at: float | None = None
    ephemeral: bool | None = None
    owner: KeyOwner | None = None
    service: bool | None = None
    legacy: bool | None = None
    machine: str | None = None
    token: str | None = None
    replaces: str | None = None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("id", "id", True, _pattern("^key-[0-9a-f]{20,24}$")),
        Field("project", "project", True, _decode_Name),
        Field("name", "name", True, _decode_Name),
        Field("permissions", "permissions", True, _items(_decode_Permission)),
        Field("created_at", "created_at", True, _number),
        Field("expires_at", "expires_at", True, _union(_number, _null)),
        Field("revoked_at", "revoked_at", True, _union(_number, _null)),
        Field("state", "state", False, _literal("active", "expired", "revoked")),
        Field("prefix", "prefix", False, _union(_text, _null)),
        Field("last_used_at", "last_used_at", False, _union(_number, _null)),
        Field("ephemeral", "ephemeral", False, _boolean),
        Field("owner", "owner", False, _union(_record(KeyOwner), _null)),
        Field("service", "service", False, _boolean),
        Field("legacy", "legacy", False, _boolean),
        Field("machine", "machine", False, _union(_text, _null)),
        Field("token", "token", False, _pattern("^gf_[A-Za-z0-9_-]{32,}$")),
        Field("replaces", "replaces", False, _pattern("^key-[0-9a-f]{20,24}$")),
    )


@dataclass(frozen=True, kw_only=True)
class KeyReply(Payload):
    """The KeyReply schema."""

    api_version: Literal["gf/v1"] = "gf/v1"
    request_id: str
    resource: Resource
    result: Key
    project: Name | None = None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("api_version", "api_version", True, _literal("gf/v1")),
        Field("project", "project", False, _decode_Name),
        Field("request_id", "request_id", True, _pattern("^[\\x20-\\x7e]+$")),
        Field("resource", "resource", True, _record(Resource)),
        Field("result", "result", True, _record(Key)),
    )


@dataclass(frozen=True, kw_only=True)
class KeyList(Payload):
    """The KeyList schema."""

    keys: tuple[Key, ...]

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("keys", "keys", True, _items(_record(Key))),
    )


@dataclass(frozen=True, kw_only=True)
class KeyListReply(Payload):
    """The KeyListReply schema."""

    api_version: Literal["gf/v1"] = "gf/v1"
    request_id: str
    resource: Resource
    result: KeyList
    project: Name | None = None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("api_version", "api_version", True, _literal("gf/v1")),
        Field("project", "project", False, _decode_Name),
        Field("request_id", "request_id", True, _pattern("^[\\x20-\\x7e]+$")),
        Field("resource", "resource", True, _record(Resource)),
        Field("result", "result", True, _record(KeyList)),
    )


@dataclass(frozen=True, kw_only=True)
class KeyCreate(Payload):
    """The KeyCreate schema."""

    name: Name
    permissions: tuple[Permission, ...]
    expires_in: float | None = None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("name", "name", True, _decode_Name),
        Field("permissions", "permissions", True, _items(_decode_Permission)),
        Field("expires_in", "expires_in", False, _union(_number, _null)),
    )
    DEFAULTS: ClassVar[dict[str, Any]] = {"expires_in": 2592000}


@dataclass(frozen=True, kw_only=True)
class KeyCreateRequest(Payload):
    """The KeyCreateRequest schema."""

    api_version: Literal["gf/v1"] = "gf/v1"
    request_id: str
    resource: Resource
    payload: KeyCreate
    project: Name | None = None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("api_version", "api_version", True, _literal("gf/v1")),
        Field("project", "project", False, _decode_Name),
        Field("request_id", "request_id", True, _pattern("^[\\x20-\\x7e]+$")),
        Field("resource", "resource", True, _record(Resource)),
        Field("payload", "payload", True, _record(KeyCreate)),
    )


@dataclass(frozen=True, kw_only=True)
class KeyRef(Payload):
    """The KeyRef schema."""

    id: str

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("id", "id", True, _pattern("^key-[0-9a-f]{20,24}$")),
    )


@dataclass(frozen=True, kw_only=True)
class KeyRefRequest(Payload):
    """The KeyRefRequest schema."""

    api_version: Literal["gf/v1"] = "gf/v1"
    request_id: str
    resource: Resource
    payload: KeyRef
    project: Name | None = None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("api_version", "api_version", True, _literal("gf/v1")),
        Field("project", "project", False, _decode_Name),
        Field("request_id", "request_id", True, _pattern("^[\\x20-\\x7e]+$")),
        Field("resource", "resource", True, _record(Resource)),
        Field("payload", "payload", True, _record(KeyRef)),
    )


@dataclass(frozen=True, kw_only=True)
class KeyRevoked(Payload):
    """The KeyRevoked schema."""

    id: str
    revoked: Literal[True] = True

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("id", "id", True, _text),
        Field("revoked", "revoked", True, _literal(True)),
    )


@dataclass(frozen=True, kw_only=True)
class KeyRevokedReply(Payload):
    """The KeyRevokedReply schema."""

    api_version: Literal["gf/v1"] = "gf/v1"
    request_id: str
    resource: Resource
    result: KeyRevoked
    project: Name | None = None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("api_version", "api_version", True, _literal("gf/v1")),
        Field("project", "project", False, _decode_Name),
        Field("request_id", "request_id", True, _pattern("^[\\x20-\\x7e]+$")),
        Field("resource", "resource", True, _record(Resource)),
        Field("result", "result", True, _record(KeyRevoked)),
    )


@dataclass(frozen=True, kw_only=True)
class Secret(Payload):
    """Metadata only; a value is never returned."""

    project: Name
    name: Name
    version: int
    created_at: float
    updated_at: float

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("project", "project", True, _decode_Name),
        Field("name", "name", True, _decode_Name),
        Field("version", "version", True, _integer),
        Field("created_at", "created_at", True, _number),
        Field("updated_at", "updated_at", True, _number),
    )


@dataclass(frozen=True, kw_only=True)
class SecretReply(Payload):
    """The SecretReply schema."""

    api_version: Literal["gf/v1"] = "gf/v1"
    request_id: str
    resource: Resource
    result: Secret
    project: Name | None = None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("api_version", "api_version", True, _literal("gf/v1")),
        Field("project", "project", False, _decode_Name),
        Field("request_id", "request_id", True, _pattern("^[\\x20-\\x7e]+$")),
        Field("resource", "resource", True, _record(Resource)),
        Field("result", "result", True, _record(Secret)),
    )


@dataclass(frozen=True, kw_only=True)
class SecretList(Payload):
    """The SecretList schema."""

    secrets: tuple[Secret, ...]

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("secrets", "secrets", True, _items(_record(Secret))),
    )


@dataclass(frozen=True, kw_only=True)
class SecretListReply(Payload):
    """The SecretListReply schema."""

    api_version: Literal["gf/v1"] = "gf/v1"
    request_id: str
    resource: Resource
    result: SecretList
    project: Name | None = None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("api_version", "api_version", True, _literal("gf/v1")),
        Field("project", "project", False, _decode_Name),
        Field("request_id", "request_id", True, _pattern("^[\\x20-\\x7e]+$")),
        Field("resource", "resource", True, _record(Resource)),
        Field("result", "result", True, _record(SecretList)),
    )


@dataclass(frozen=True, kw_only=True)
class SecretCreate(Payload):
    """The SecretCreate schema."""

    name: Name
    value: str

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("name", "name", True, _decode_Name),
        Field("value", "value", True, _text),
    )


@dataclass(frozen=True, kw_only=True)
class SecretCreateRequest(Payload):
    """The SecretCreateRequest schema."""

    api_version: Literal["gf/v1"] = "gf/v1"
    request_id: str
    resource: Resource
    payload: SecretCreate
    project: Name | None = None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("api_version", "api_version", True, _literal("gf/v1")),
        Field("project", "project", False, _decode_Name),
        Field("request_id", "request_id", True, _pattern("^[\\x20-\\x7e]+$")),
        Field("resource", "resource", True, _record(Resource)),
        Field("payload", "payload", True, _record(SecretCreate)),
    )


@dataclass(frozen=True, kw_only=True)
class SecretRotate(Payload):
    """The SecretRotate schema."""

    name: Name
    value: str
    expected_version: int

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("name", "name", True, _decode_Name),
        Field("value", "value", True, _text),
        Field("expected_version", "expected_version", True, _integer),
    )


@dataclass(frozen=True, kw_only=True)
class SecretRotateRequest(Payload):
    """The SecretRotateRequest schema."""

    api_version: Literal["gf/v1"] = "gf/v1"
    request_id: str
    resource: Resource
    payload: SecretRotate
    project: Name | None = None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("api_version", "api_version", True, _literal("gf/v1")),
        Field("project", "project", False, _decode_Name),
        Field("request_id", "request_id", True, _pattern("^[\\x20-\\x7e]+$")),
        Field("resource", "resource", True, _record(Resource)),
        Field("payload", "payload", True, _record(SecretRotate)),
    )


@dataclass(frozen=True, kw_only=True)
class SecretRef(Payload):
    """The SecretRef schema."""

    name: Name

    FIELDS: ClassVar[tuple[Field, ...]] = (Field("name", "name", True, _decode_Name),)


@dataclass(frozen=True, kw_only=True)
class SecretRefRequest(Payload):
    """The SecretRefRequest schema."""

    api_version: Literal["gf/v1"] = "gf/v1"
    request_id: str
    resource: Resource
    payload: SecretRef
    project: Name | None = None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("api_version", "api_version", True, _literal("gf/v1")),
        Field("project", "project", False, _decode_Name),
        Field("request_id", "request_id", True, _pattern("^[\\x20-\\x7e]+$")),
        Field("resource", "resource", True, _record(Resource)),
        Field("payload", "payload", True, _record(SecretRef)),
    )


@dataclass(frozen=True, kw_only=True)
class SecretDeleted(Payload):
    """The SecretDeleted schema."""

    name: Name
    deleted: Literal[True] = True

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("name", "name", True, _decode_Name),
        Field("deleted", "deleted", True, _literal(True)),
    )


@dataclass(frozen=True, kw_only=True)
class SecretDeletedReply(Payload):
    """The SecretDeletedReply schema."""

    api_version: Literal["gf/v1"] = "gf/v1"
    request_id: str
    resource: Resource
    result: SecretDeleted
    project: Name | None = None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("api_version", "api_version", True, _literal("gf/v1")),
        Field("project", "project", False, _decode_Name),
        Field("request_id", "request_id", True, _pattern("^[\\x20-\\x7e]+$")),
        Field("resource", "resource", True, _record(Resource)),
        Field("result", "result", True, _record(SecretDeleted)),
    )


RunState = Literal[
    "queued",
    "setting_up",
    "training",
    "preempted",
    "finished",
    "cancelling",
    "cancelled",
    "failed",
]
_decode_RunState: Decoder = _literal(
    "queued",
    "setting_up",
    "training",
    "preempted",
    "finished",
    "cancelling",
    "cancelled",
    "failed",
)


@dataclass(frozen=True, kw_only=True)
class RunData(Payload):
    """The RunData schema.

    a snapshot a run reads, by its name and the digest the name had when the run was
    created
    """

    name: Name
    digest: Digest
    phase: Name | None = None
    context: Name | None = None
    version: int | None = None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("name", "name", True, _decode_Name),
        Field("digest", "digest", True, _decode_Digest),
        Field("phase", "phase", False, _decode_Name),
        Field("context", "context", False, _decode_Name),
        Field("version", "version", False, _integer),
    )


RunComponent = Literal[
    "column_encoder",
    "row_encoder",
    "in_context_transformer",
    "prediction_head",
]
_decode_RunComponent: Decoder = _literal(
    "column_encoder",
    "row_encoder",
    "in_context_transformer",
    "prediction_head",
)


@dataclass(frozen=True, kw_only=True)
class RunMethod(Payload):
    """The RunMethod schema.

    How a run changes the network: `{"type": "lora", "rank": 16}`, with
    `"input_adapter": true` to train an input adapter in front of it; `{"type":
    "input_adapter"}`; or `{"type": "full", "components": [...]}`, some of
    `column_encoder`, `row_encoder`, `in_context_transformer` and `prediction_head`. A
    method the base does not take is refused with 422.
    """

    type: Literal["lora", "input_adapter", "full"]
    rank: int | None = None
    input_adapter: bool | None = None
    components: tuple[RunComponent, ...] | None = None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("type", "type", True, _literal("lora", "input_adapter", "full")),
        Field("rank", "rank", False, _integer),
        Field("input_adapter", "input_adapter", False, _boolean),
        Field("components", "components", False, _items(_decode_RunComponent)),
    )


@dataclass(frozen=True, kw_only=True)
class RunArchitectureChange(Payload):
    """The RunArchitectureChange schema.

    One change to the base's architecture, as a create sends it: `{"component":
    "attention.query_scale", "stages": ["icl"], "to": {"type": "gated_log_scale"},
    "init": {"type": "normal", "std": 0.02}}`. `stages` left out is every stage of the
    base that can take the option; `init` left out is `{"type": "default"}`, and an
    option without parameters (`none`, `pre`, `all`, `grouped`, `rope`) takes none.
    """

    component: RunArchitectureComponent
    to: RunArchitectureOption
    stages: tuple[str, ...] | None = None
    init: RunArchitectureInit | None = None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("component", "component", True, _decode_RunArchitectureComponent),
        Field("stages", "stages", False, _items(_text)),
        Field("to", "to", True, _record(RunArchitectureOption)),
        Field("init", "init", False, _record(RunArchitectureInit)),
    )


@dataclass(frozen=True, kw_only=True)
class RunWarning(Payload):
    """Something about the run to know, which does not stop it.

    `uncalibrated_architecture`: the run changes the base's architecture, so the
    changed model is not calibrated to the base and starts from `start_loss` where the
    base scores `base_loss`, on the evaluation rows; both are null until step 0
    measures them.
    """

    code: Literal["uncalibrated_architecture"]
    message: str
    base_loss: float | None
    start_loss: float | None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("code", "code", True, _literal("uncalibrated_architecture")),
        Field("message", "message", True, _text),
        Field("base_loss", "base_loss", True, _union(_number, _null)),
        Field("start_loss", "start_loss", True, _union(_number, _null)),
    )


SyntheticBatchName = str
_decode_SyntheticBatchName: Decoder = _pattern("^[a-z][a-z0-9-]{0,53}$")


@dataclass(frozen=True, kw_only=True)
class RunWaiting(Payload):
    """The RunWaiting schema.

    the synthetic batches a run waits for before it trains, and how many of their
    tables are still pending. `data` holds the snapshots already pinned, and the
    batches' ready tables join it once every batch is done; absent once the run is not
    waiting.
    """

    batches: tuple[SyntheticBatchName, ...]
    pending: int

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("batches", "batches", True, _items(_decode_SyntheticBatchName)),
        Field("pending", "pending", True, _integer),
    )


RunTag = str
_decode_RunTag: Decoder = _pattern("^[a-z0-9][a-z0-9._:/-]{0,63}$")


@dataclass(frozen=True, kw_only=True)
class RunDataTag(Payload):
    """Every ready snapshot in the project carrying `tag`, sorted by name.

    The run expands it when it is created, or once the synthetic batches it names are
    done, and keeps the names and digests it found, so `runs.get` shows exactly what it
    trains on and tagging snapshots later changes nothing. A tag no ready or generating
    snapshot carries is refused with 422.
    """

    tag: RunTag

    FIELDS: ClassVar[tuple[Field, ...]] = (Field("tag", "tag", True, _decode_RunTag),)


@dataclass(frozen=True, kw_only=True)
class RunDataContext(Payload):
    """The RunDataContext schema.

    a context version a run trains on: `version`, or the latest when it is left out,
    pinned to that version's snapshot digest when the run is created. Its rows train to
    predict the run's `target`
    """

    context: Name
    version: int | None = None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("context", "context", True, _decode_Name),
        Field("version", "version", False, _integer),
    )


RunDataItem = Name | RunDataTag | RunDataContext
_decode_RunDataItem: Decoder = _union(
    _decode_Name,
    _record(RunDataTag),
    _record(RunDataContext),
)


@dataclass(frozen=True, kw_only=True)
class Origin(Payload):
    """The Origin schema.

    where a resource was made: the surface from the request's `X-GF-Origin` header
    (`api` when it sends none) and who made it
    """

    surface: Literal["console", "cli", "notebook", "script", "api"]
    notebook: str | None
    client: str | None
    by: str | None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field(
            "surface",
            "surface",
            True,
            _literal("console", "cli", "notebook", "script", "api"),
        ),
        Field("notebook", "notebook", True, _union(_text, _null)),
        Field("client", "client", True, _union(_text, _null)),
        Field("by", "by", True, _union(_text, _null)),
    )


@dataclass(frozen=True, kw_only=True)
class EpisodeSampling(Payload):
    """How the trainer draws an episode from the table's training rows."""

    rows: int | Literal["auto"] | None = None
    context_fraction: float | None = None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("rows", "rows", False, _union(_integer, _literal("auto"))),
        Field("context_fraction", "context_fraction", False, _number),
    )


@dataclass(frozen=True, kw_only=True)
class RunPhasePlan(Payload):
    """The RunPhasePlan schema.

    A phase's own settings: its `steps`, how it samples episodes and its episodes per
    step, `{"steps": 400, "episode_sampling": {"rows": 1024}}`. A setting left out
    takes the service's default, never the phase before's. Every other plan setting is
    set for the whole run, in the run's `plan` (`RunCurriculumPlan`), and is refused
    here with 422.
    """

    steps: int
    episode_sampling: EpisodeSampling | None = None
    episodes_per_step: int | None = None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("steps", "steps", True, _integer),
        Field("episode_sampling", "episode_sampling", False, _record(EpisodeSampling)),
        Field("episodes_per_step", "episodes_per_step", False, _integer),
    )


@dataclass(frozen=True, kw_only=True)
class RunPinnedPhase(Payload):
    """The RunPinnedPhase schema.

    a curriculum run's phase as the run keeps it, each snapshot pinned to its digest
    """

    name: Name
    data: tuple[RunData, ...]
    plan: RunPhasePlan

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("name", "name", True, _decode_Name),
        Field("data", "data", True, _items(_record(RunData))),
        Field("plan", "plan", True, _record(RunPhasePlan)),
    )


@dataclass(frozen=True, kw_only=True)
class RunPhaseProgress(Payload):
    """One phase's training so far."""

    name: Name
    step: int
    loss: float | None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("name", "name", True, _decode_Name),
        Field("step", "step", True, _integer),
        Field("loss", "loss", True, _union(_number, _null)),
    )


@dataclass(frozen=True, kw_only=True)
class RunProgress(Payload):
    """The RunProgress schema.

    Where training is: the steps trained over the whole run and the latest training
    loss. A curriculum run adds the phase it is in, by name and by its place in
    `phases` (from 0), the steps trained within that phase, and each phase reached so
    far with its own steps and latest training loss.
    """

    step: int
    loss: float | None
    phase: Name | None = None
    phase_index: int | None = None
    phase_step: int | None = None
    phases: tuple[RunPhaseProgress, ...] | None = None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("step", "step", True, _integer),
        Field("loss", "loss", True, _union(_number, _null)),
        Field("phase", "phase", False, _decode_Name),
        Field("phase_index", "phase_index", False, _integer),
        Field("phase_step", "phase_step", False, _integer),
        Field("phases", "phases", False, _items(_record(RunPhaseProgress))),
    )


@dataclass(frozen=True, kw_only=True)
class EarlyStoppingThreshold(Payload):
    """How far above 0 a step's paired gain over the base must be to keep it."""

    standard_errors: float

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("standard_errors", "standard_errors", True, _number),
    )


@dataclass(frozen=True, kw_only=True)
class RunEvaluation(Payload):
    """How the run holds out rows and keeps a step.

    `holdout` of the table's rows, clamped to 2,000..50,000 rows, are held out by its
    time column, its group column, or stratified by class or target; `report_share` of
    them are report rows, the rest select rows. Every `eval_steps`, a check scores
    every select row against `contexts` fixed contexts of `context_rows` training rows,
    the base's trained row cap when null, and a step becomes the new best only if its
    gain over the base, row by row, is more than
    `early_stopping_threshold.standard_errors` standard errors above 0 and beats the
    best so far. Training stops early once the plan's `early_stopping_patience` checks
    in a row have not lowered the run's lowest select loss, significant or not, so a
    run whose gain is still rising goes on. A create may leave any setting out; the run
    says each.
    """

    holdout: float
    context_rows: int | None
    contexts: int
    early_stopping_threshold: EarlyStoppingThreshold
    report_share: float

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("holdout", "holdout", True, _number),
        Field("context_rows", "context_rows", True, _union(_integer, _null)),
        Field("contexts", "contexts", True, _integer),
        Field(
            "early_stopping_threshold",
            "early_stopping_threshold",
            True,
            _record(EarlyStoppingThreshold),
        ),
        Field("report_share", "report_share", True, _number),
    )


Dollars = str
_decode_Dollars: Decoder = _pattern("^\\d+(\\.\\d+)?$")


@dataclass(frozen=True, kw_only=True)
class RunBudget(Payload):
    """The RunBudget schema.

    the most a run may cost, in US dollars: a decimal string, such as `"50"`, or a
    number. The run finishes with reason `budget` at its next report once its `usage`
    reaches it, publishing the weights trained so far, as it does when its workspace
    reaches its spend limit
    """

    usd: Dollars | float

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("usd", "usd", True, _union(_decode_Dollars, _number)),
    )


@dataclass(frozen=True, kw_only=True)
class AucUniform(Payload):
    """The AucUniform schema."""

    kind: Literal["uniform"]

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("kind", "kind", True, _literal("uniform")),
    )


@dataclass(frozen=True, kw_only=True)
class AucPartial(Payload):
    """The AucPartial schema."""

    kind: Literal["partial"]
    max_fpr: float

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("kind", "kind", True, _literal("partial")),
        Field("max_fpr", "max_fpr", True, _number),
    )


@dataclass(frozen=True, kw_only=True)
class AucExponential(Payload):
    """The AucExponential schema."""

    kind: Literal["exponential"]
    half_life: float

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("kind", "kind", True, _literal("exponential")),
        Field("half_life", "half_life", True, _number),
    )


@dataclass(frozen=True, kw_only=True)
class AucWeighting(Payload):
    """The AucWeighting schema.

    With a positive auc_loss_weight, compare each positive query with each negative
    query in a binary episode. Normalize each class separately and multiply their
    shares to weight each pair. An episode with no usable mass on either side
    contributes zero ranking loss. These settings are independent of weighted and apply
    only during training.
    """

    basis: Literal["equal", "row_weight"] | None = None
    distribution: AucUniform | AucPartial | AucExponential | None = None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("basis", "basis", False, _literal("equal", "row_weight")),
        Field(
            "distribution",
            "distribution",
            False,
            _union(_record(AucUniform), _record(AucPartial), _record(AucExponential)),
        ),
    )


@dataclass(frozen=True, kw_only=True)
class RunPlan(Payload):
    """The RunPlan schema.

    How a run trains: its `steps`, how it samples episodes, the optimizer's settings
    and its checkpoint settings, `{"steps": 200, "learning_rate": 5e-5,
    "episode_sampling": {"rows": 1024}}`. A setting the trainer does not read is
    refused with 422.
    """

    steps: int
    episode_sampling: EpisodeSampling | None = None
    auc_loss_weight: float | None = None
    auc_loss_tau: float | None = None
    auc_weighting: AucWeighting | None = None
    learning_rate: float | None = None
    optimizer: Literal["adamw"] | None = None
    schedule: Literal["cosine"] | None = None
    warmup_steps: int | None = None
    weight_decay: float | None = None
    beta2: float | None = None
    grad_clip: float | None = None
    episodes_per_step: int | None = None
    eval_steps: int | None = None
    early_stopping_patience: int | None = None
    save_steps: int | None = None
    save_total_limit: int | None = None
    save_only_model: bool | None = None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("steps", "steps", True, _integer),
        Field("episode_sampling", "episode_sampling", False, _record(EpisodeSampling)),
        Field("auc_loss_weight", "auc_loss_weight", False, _number),
        Field("auc_loss_tau", "auc_loss_tau", False, _number),
        Field("auc_weighting", "auc_weighting", False, _record(AucWeighting)),
        Field("learning_rate", "learning_rate", False, _number),
        Field("optimizer", "optimizer", False, _literal("adamw")),
        Field("schedule", "schedule", False, _literal("cosine")),
        Field("warmup_steps", "warmup_steps", False, _integer),
        Field("weight_decay", "weight_decay", False, _number),
        Field("beta2", "beta2", False, _number),
        Field("grad_clip", "grad_clip", False, _number),
        Field("episodes_per_step", "episodes_per_step", False, _integer),
        Field("eval_steps", "eval_steps", False, _integer),
        Field("early_stopping_patience", "early_stopping_patience", False, _integer),
        Field("save_steps", "save_steps", False, _integer),
        Field("save_total_limit", "save_total_limit", False, _integer),
        Field("save_only_model", "save_only_model", False, _boolean),
    )


@dataclass(frozen=True, kw_only=True)
class RunCurriculumPlan(Payload):
    """The RunCurriculumPlan schema.

    The settings of a curriculum run that span the whole run: the optimizer's, the
    learning-rate schedule's, the checks' and the checkpoints', `{"learning_rate":
    1e-4, "warmup_steps": 20, "eval_steps": 25}`. One optimizer and one schedule run
    over the phases' steps together, and the trained weights and the optimizer's
    moments carry from one phase into the next. Checks, `early_stopping_patience` and
    the kept step belong to the last phase alone, from its first step; checkpoints are
    saved in every phase. `steps`, `episode_sampling` and `episodes_per_step` are set
    per phase (`RunPhasePlan`) and are refused here with 422.
    """

    auc_loss_weight: float | None = None
    auc_loss_tau: float | None = None
    auc_weighting: AucWeighting | None = None
    learning_rate: float | None = None
    optimizer: Literal["adamw"] | None = None
    schedule: Literal["cosine"] | None = None
    warmup_steps: int | None = None
    weight_decay: float | None = None
    beta2: float | None = None
    grad_clip: float | None = None
    eval_steps: int | None = None
    early_stopping_patience: int | None = None
    save_steps: int | None = None
    save_total_limit: int | None = None
    save_only_model: bool | None = None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("auc_loss_weight", "auc_loss_weight", False, _number),
        Field("auc_loss_tau", "auc_loss_tau", False, _number),
        Field("auc_weighting", "auc_weighting", False, _record(AucWeighting)),
        Field("learning_rate", "learning_rate", False, _number),
        Field("optimizer", "optimizer", False, _literal("adamw")),
        Field("schedule", "schedule", False, _literal("cosine")),
        Field("warmup_steps", "warmup_steps", False, _integer),
        Field("weight_decay", "weight_decay", False, _number),
        Field("beta2", "beta2", False, _number),
        Field("grad_clip", "grad_clip", False, _number),
        Field("eval_steps", "eval_steps", False, _integer),
        Field("early_stopping_patience", "early_stopping_patience", False, _integer),
        Field("save_steps", "save_steps", False, _integer),
        Field("save_total_limit", "save_total_limit", False, _integer),
        Field("save_only_model", "save_only_model", False, _boolean),
    )


@dataclass(frozen=True, kw_only=True)
class RunUsage(Payload):
    """The RunUsage schema.

    the cells a run trained, its steps times each step's rows (its episodes' context
    and query rows) times the table's input columns plus its target, priced at the base
    model's `train` dollars per million cells. An attempt's cells are charged once it
    ends, and voided when it failed on the service's side
    """

    cells: float
    usd: float
    charged_cells: float
    voided_cells: float

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("cells", "cells", True, _number),
        Field("usd", "usd", True, _number),
        Field("charged_cells", "charged_cells", True, _number),
        Field("voided_cells", "voided_cells", True, _number),
    )


@dataclass(frozen=True, kw_only=True)
class FineTuneEstimate(Payload):
    """The FineTuneEstimate schema.

    what a fine-tune is estimated to cost: the cells it trains, `steps` times
    `rows_per_step` (each step's episodes' context and query rows) times `columns` (the
    table's input columns plus its target), priced at the base model's `train` dollars
    per million cells in the price book of version `price_book`
    """

    cells: float
    usd: float
    steps: int
    rows_per_step: int
    columns: int
    price_book: int

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("cells", "cells", True, _number),
        Field("usd", "usd", True, _number),
        Field("steps", "steps", True, _integer),
        Field("rows_per_step", "rows_per_step", True, _integer),
        Field("columns", "columns", True, _integer),
        Field("price_book", "price_book", True, _integer),
    )


@dataclass(frozen=True, kw_only=True)
class RunCheckpoint(Payload):
    """A step from a published run that a predictor can serve."""

    step: int
    model: ModelId
    digest: Digest

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("step", "step", True, _integer),
        Field("model", "model", True, _decode_ModelId),
        Field("digest", "digest", True, _decode_Digest),
    )


@dataclass(frozen=True, kw_only=True)
class RunReportMetrics(Payload):
    """The RunReportMetrics schema.

    the task metrics of the base's and the kept step's predictions on the report rows
    """

    base: dict[str, float]
    kept: dict[str, float]

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("base", "base", True, _mapping(_number)),
        Field("kept", "kept", True, _mapping(_number)),
    )


@dataclass(frozen=True, kw_only=True)
class RunReportPlain(Payload):
    """A weighted run's report losses as plain means over the report rows."""

    base: float
    kept: float
    gain: float
    ci95: tuple[float, ...]

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("base", "base", True, _number),
        Field("kept", "kept", True, _number),
        Field("gain", "gain", True, _number),
        Field("ci95", "ci95", True, _items(_number)),
    )


@dataclass(frozen=True, kw_only=True)
class RunTableReport(Payload):
    """The RunTableReport schema.

    Report rows, scored once for the base and once for the kept step against the check
    contexts: their mean losses, the gain (the base's loss less the kept step's, above
    0 when the kept step is better) with its 95% interval from the per-row gains, and
    task metrics for each: log loss, accuracy and, for two classes, ROC AUC; or CRPS,
    RMSE, MAE and R². In a weighted run the losses, gain and interval are weighted by
    the rows' weights and `unweighted` holds them as plain means; the task metrics are
    plain means either way.
    """

    rows: int
    base: float
    kept: float
    gain: float
    ci95: tuple[float, ...]
    metrics: RunReportMetrics
    unweighted: RunReportPlain | None = None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("rows", "rows", True, _integer),
        Field("base", "base", True, _number),
        Field("kept", "kept", True, _number),
        Field("gain", "gain", True, _number),
        Field("ci95", "ci95", True, _items(_number)),
        Field("metrics", "metrics", True, _record(RunReportMetrics)),
        Field("unweighted", "unweighted", False, _record(RunReportPlain)),
    )


@dataclass(frozen=True, kw_only=True)
class RunReport(Payload):
    """The RunReport schema.

    the report rows' scores under `data`, the report rows of every snapshot the run
    holds rows out from (a curriculum run's last phase's) scored together
    """

    data: RunTableReport

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("data", "data", True, _record(RunTableReport)),
    )


@dataclass(frozen=True, kw_only=True)
class RunPublished(Payload):
    """The RunPublished schema.

    What a run published: the version, its weights' digest, the step the weights were
    kept at and how they scored on the rows the run held out, against the base on the
    same rows. The same as the lineage's `published` note. A version kept at step 0
    predicts exactly as its base does: no check during training beat the base.
    """

    model: ModelId
    digest: Digest
    kept_step: KeptStep
    validation_loss: float | None
    base_validation_loss: float | None
    checkpoints: tuple[RunCheckpoint, ...] | None = None
    unweighted_validation_loss: float | None = None
    base_unweighted_validation_loss: float | None = None
    diverged_at_step: int | None = None
    check_context_rows: int | None = None
    check_contexts: int | None = None
    report: RunReport | None = None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("model", "model", True, _decode_ModelId),
        Field("digest", "digest", True, _decode_Digest),
        Field("kept_step", "kept_step", True, _decode_KeptStep),
        Field("checkpoints", "checkpoints", False, _items(_record(RunCheckpoint))),
        Field("validation_loss", "validation_loss", True, _union(_number, _null)),
        Field(
            "base_validation_loss",
            "base_validation_loss",
            True,
            _union(_number, _null),
        ),
        Field(
            "unweighted_validation_loss",
            "unweighted_validation_loss",
            False,
            _union(_number, _null),
        ),
        Field(
            "base_unweighted_validation_loss",
            "base_unweighted_validation_loss",
            False,
            _union(_number, _null),
        ),
        Field("diverged_at_step", "diverged_at_step", False, _integer),
        Field("check_context_rows", "check_context_rows", False, _integer),
        Field("check_contexts", "check_contexts", False, _integer),
        Field("report", "report", False, _union(_record(RunReport), _null)),
    )


@dataclass(frozen=True, kw_only=True)
class Run(Payload):
    """The Run schema."""

    origin: Origin
    url: str
    model: RunModel
    name: Name
    version: int
    state: RunState
    reason: str | None
    attempt: int
    base: ModelId
    data: tuple[RunData, ...]
    data_digest: Digest | None
    progress: RunProgress | None
    method: RunMethod
    evaluation: RunEvaluation
    budget: RunBudget | None
    seed: int
    tags: tuple[RunTag, ...]
    plan: RunPlan | RunCurriculumPlan
    created: float
    updated: float
    published: RunPublished | None
    target: str | None = None
    weighted: Literal[True] | None = None
    waiting: RunWaiting | None = None
    phases: tuple[RunPinnedPhase, ...] | None = None
    architecture: tuple[RunResolvedArchitectureChange, ...] | None = None
    warnings: tuple[RunWarning, ...] | None = None
    usage: RunUsage | None = None
    estimate: FineTuneEstimate | None = None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("origin", "origin", True, _record(Origin)),
        Field("url", "url", True, _text),
        Field("model", "model", True, _decode_RunModel),
        Field("name", "name", True, _decode_Name),
        Field("version", "version", True, _integer),
        Field("state", "state", True, _decode_RunState),
        Field("reason", "reason", True, _union(_text, _null)),
        Field("attempt", "attempt", True, _integer),
        Field("base", "base", True, _decode_ModelId),
        Field("data", "data", True, _items(_record(RunData))),
        Field("target", "target", False, _text),
        Field("weighted", "weighted", False, _literal(True)),
        Field("data_digest", "data_digest", True, _union(_decode_Digest, _null)),
        Field("waiting", "waiting", False, _record(RunWaiting)),
        Field("phases", "phases", False, _items(_record(RunPinnedPhase))),
        Field(
            "architecture",
            "architecture",
            False,
            _items(_record(RunResolvedArchitectureChange)),
        ),
        Field("warnings", "warnings", False, _items(_record(RunWarning))),
        Field("progress", "progress", True, _union(_record(RunProgress), _null)),
        Field("method", "method", True, _record(RunMethod)),
        Field("evaluation", "evaluation", True, _record(RunEvaluation)),
        Field("budget", "budget", True, _union(_record(RunBudget), _null)),
        Field("seed", "seed", True, _integer),
        Field("tags", "tags", True, _items(_decode_RunTag)),
        Field(
            "plan",
            "plan",
            True,
            _union(_record(RunPlan), _record(RunCurriculumPlan)),
        ),
        Field("created", "created", True, _number),
        Field("updated", "updated", True, _number),
        Field("usage", "usage", False, _union(_record(RunUsage), _null)),
        Field("estimate", "estimate", False, _union(_record(FineTuneEstimate), _null)),
        Field("published", "published", True, _union(_record(RunPublished), _null)),
    )


@dataclass(frozen=True, kw_only=True)
class RunPhase(Payload):
    """The RunPhase schema.

    One phase of a curriculum run, as a create sends it: its `name`, unique in the run;
    the ready snapshots it trains on, unique in the phase, each its own table with its
    own encoding and holdout; and its `plan` (`RunPhasePlan`), its steps and how it
    samples episodes.
    """

    name: Name
    data: tuple[RunDataItem, ...]
    plan: RunPhasePlan

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("name", "name", True, _decode_Name),
        Field("data", "data", True, _items(_decode_RunDataItem)),
        Field("plan", "plan", True, _record(RunPhasePlan)),
    )


@dataclass(frozen=True, kw_only=True)
class RunEvaluationRequest(Payload):
    """The RunEvaluationRequest schema.

    a create's evaluation settings; each left out takes its default (`RunEvaluation`)
    """

    holdout: float | None = None
    context_rows: int | None = None
    contexts: int | None = None
    early_stopping_threshold: EarlyStoppingThreshold | None = None
    report_share: float | None = None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("holdout", "holdout", False, _number),
        Field("context_rows", "context_rows", False, _integer),
        Field("contexts", "contexts", False, _integer),
        Field(
            "early_stopping_threshold",
            "early_stopping_threshold",
            False,
            _record(EarlyStoppingThreshold),
        ),
        Field("report_share", "report_share", False, _number),
    )


@dataclass(frozen=True, kw_only=True)
class RunEstimate(Payload):
    """A dry run's answer, what the run would cost."""

    estimate: FineTuneEstimate | None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("estimate", "estimate", True, _union(_record(FineTuneEstimate), _null)),
    )


@dataclass(frozen=True, kw_only=True)
class RunReply(Payload):
    """The RunReply schema."""

    api_version: Literal["gf/v1"] = "gf/v1"
    request_id: str
    resource: Resource
    result: Run | RunEstimate
    project: Name | None = None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("api_version", "api_version", True, _literal("gf/v1")),
        Field("project", "project", False, _decode_Name),
        Field("request_id", "request_id", True, _pattern("^[\\x20-\\x7e]+$")),
        Field("resource", "resource", True, _record(Resource)),
        Field("result", "result", True, _union(_record(Run), _record(RunEstimate))),
    )


@dataclass(frozen=True, kw_only=True)
class RunList(Payload):
    """The RunList schema."""

    runs: tuple[Run, ...]

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("runs", "runs", True, _items(_record(Run))),
    )


@dataclass(frozen=True, kw_only=True)
class RunListReply(Payload):
    """The RunListReply schema."""

    api_version: Literal["gf/v1"] = "gf/v1"
    request_id: str
    resource: Resource
    result: RunList
    project: Name | None = None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("api_version", "api_version", True, _literal("gf/v1")),
        Field("project", "project", False, _decode_Name),
        Field("request_id", "request_id", True, _pattern("^[\\x20-\\x7e]+$")),
        Field("resource", "resource", True, _record(Resource)),
        Field("result", "result", True, _record(RunList)),
    )


@dataclass(frozen=True, kw_only=True)
class RunCreate(Payload):
    """A run's settings.

    It trains on `data` with a `plan` (`RunPlan`), or on a curriculum of `phases`, with
    an optional `plan` of the settings that span the whole run (`RunCurriculumPlan`); a
    create that sends both `data` and `phases`, or neither, is refused with 422.
    `method`, `evaluation`, `budget`, `seed` and `tags` apply to the whole run either
    way. Every snapshot is its own table, never pooled with another, and has the base's
    task. With an input adapter every snapshot has exactly the last phase's columns in
    the same order (with `data`, every snapshot has the same columns).
    """

    name: Name
    base: ModelField
    method: RunMethod
    data: tuple[RunDataItem, ...] | None = None
    dry_run: bool | None = None
    target: str | None = None
    weighted: bool | None = None
    plan: RunPlan | RunCurriculumPlan | None = None
    phases: tuple[RunPhase, ...] | None = None
    architecture: tuple[RunArchitectureChange, ...] | None = None
    evaluation: RunEvaluationRequest | None = None
    budget: RunBudget | None = None
    seed: int | None = None
    tags: tuple[RunTag, ...] | None = None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("name", "name", True, _decode_Name),
        Field("base", "base", True, _decode_ModelField),
        Field("data", "data", False, _items(_decode_RunDataItem)),
        Field("dry_run", "dry_run", False, _boolean),
        Field("target", "target", False, _text),
        Field("weighted", "weighted", False, _boolean),
        Field("method", "method", True, _record(RunMethod)),
        Field(
            "plan",
            "plan",
            False,
            _union(_record(RunPlan), _record(RunCurriculumPlan)),
        ),
        Field("phases", "phases", False, _items(_record(RunPhase))),
        Field(
            "architecture",
            "architecture",
            False,
            _items(_record(RunArchitectureChange)),
        ),
        Field("evaluation", "evaluation", False, _record(RunEvaluationRequest)),
        Field("budget", "budget", False, _union(_record(RunBudget), _null)),
        Field("seed", "seed", False, _integer),
        Field("tags", "tags", False, _items(_decode_RunTag)),
    )
    DEFAULTS: ClassVar[dict[str, Any]] = {"weighted": False}


@dataclass(frozen=True, kw_only=True)
class RunCreateRequest(Payload):
    """The RunCreateRequest schema."""

    api_version: Literal["gf/v1"] = "gf/v1"
    request_id: str
    resource: Resource
    payload: RunCreate
    project: Name | None = None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("api_version", "api_version", True, _literal("gf/v1")),
        Field("project", "project", False, _decode_Name),
        Field("request_id", "request_id", True, _pattern("^[\\x20-\\x7e]+$")),
        Field("resource", "resource", True, _record(Resource)),
        Field("payload", "payload", True, _record(RunCreate)),
    )


@dataclass(frozen=True, kw_only=True)
class RunCancel(Payload):
    """How a run is cancelled; an empty payload cancels without saving."""

    save: bool | None = None

    FIELDS: ClassVar[tuple[Field, ...]] = (Field("save", "save", False, _boolean),)
    DEFAULTS: ClassVar[dict[str, Any]] = {"save": False}


@dataclass(frozen=True, kw_only=True)
class RunCancelRequest(Payload):
    """The RunCancelRequest schema."""

    api_version: Literal["gf/v1"] = "gf/v1"
    request_id: str
    resource: Resource
    payload: RunCancel
    project: Name | None = None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("api_version", "api_version", True, _literal("gf/v1")),
        Field("project", "project", False, _decode_Name),
        Field("request_id", "request_id", True, _pattern("^[\\x20-\\x7e]+$")),
        Field("resource", "resource", True, _record(Resource)),
        Field("payload", "payload", True, _record(RunCancel)),
    )


@dataclass(frozen=True, kw_only=True)
class RunEvent(Payload):
    """The RunEvent schema."""

    at: float
    kind: str
    body: dict[str, Any]

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("at", "at", True, _number),
        Field("kind", "kind", True, _text),
        Field("body", "body", True, _mapping(_any)),
    )


@dataclass(frozen=True, kw_only=True)
class RunLineage(Payload):
    """The RunLineage schema."""

    model: RunModel
    events: tuple[RunEvent, ...]

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("model", "model", True, _decode_RunModel),
        Field("events", "events", True, _items(_record(RunEvent))),
    )


@dataclass(frozen=True, kw_only=True)
class RunLineageReply(Payload):
    """The RunLineageReply schema."""

    api_version: Literal["gf/v1"] = "gf/v1"
    request_id: str
    resource: Resource
    result: RunLineage
    project: Name | None = None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("api_version", "api_version", True, _literal("gf/v1")),
        Field("project", "project", False, _decode_Name),
        Field("request_id", "request_id", True, _pattern("^[\\x20-\\x7e]+$")),
        Field("resource", "resource", True, _record(Resource)),
        Field("result", "result", True, _record(RunLineage)),
    )


SnapshotState = Literal["open", "pending", "ready", "rejected", "expired", "deleted"]
_decode_SnapshotState: Decoder = _literal(
    "open",
    "pending",
    "ready",
    "rejected",
    "expired",
    "deleted",
)


@dataclass(frozen=True, kw_only=True)
class SnapshotColumn(Payload):
    """The SnapshotColumn schema."""

    name: str
    type: str

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("name", "name", True, _text),
        Field("type", "type", True, _text),
    )


@dataclass(frozen=True, kw_only=True)
class UploadedOrigin(Payload):
    """A table someone uploaded or streamed; an upload's origin when it sends none."""

    kind: Literal["uploaded"] = "uploaded"

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("kind", "kind", True, _literal("uploaded")),
    )


@dataclass(frozen=True, kw_only=True)
class ContextOrigin(Payload):
    """A table made from a live context's rows, as they stood at `as_of`."""

    kind: Literal["context"] = "context"
    context: Name
    as_of: str | float | None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("kind", "kind", True, _literal("context")),
        Field("context", "context", True, _decode_Name),
        Field("as_of", "as_of", True, _union(_text, _number, _null)),
    )


@dataclass(frozen=True, kw_only=True)
class SyntheticOrigin(Payload):
    """The SyntheticOrigin schema.

    A table a synthetic batch generated: the batch, the seed the table was drawn from,
    the generator's version, and every option as this table used it, with each range
    replaced by its draw and `schema_from` expanded to the schema it copied, with the
    source snapshot's name and digest. The service sets it; an upload that sends it is
    refused with 422.
    """

    kind: Literal["synthetic"] = "synthetic"
    batch: SyntheticBatchName
    seed: int
    generator: str
    options: dict[str, Any]

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("kind", "kind", True, _literal("synthetic")),
        Field("batch", "batch", True, _decode_SyntheticBatchName),
        Field("seed", "seed", True, _integer),
        Field("generator", "generator", True, _text),
        Field("options", "options", True, _mapping(_any)),
    )


@dataclass(frozen=True, kw_only=True)
class SnapshotMetadata(Payload):
    """The SnapshotMetadata schema.

    A table's training metadata: its `target` and `task`, and optionally its `time`,
    `group` and `weight` columns, its column types and its origin. A run refuses a
    snapshot without a target and task. The columns set how a run holds rows out of the
    snapshot: its latest rows with `time`, otherwise whole groups with `group`,
    otherwise a share stratified by class or target.
    """

    target: str
    task: Literal["classification", "regression"]
    column_types: dict[str, Literal["numerical", "categorical"]] | None = None
    time: str | None = None
    group: str | None = None
    weight: str | None = None
    origin: UploadedOrigin | ContextOrigin | SyntheticOrigin | None = None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("target", "target", True, _text),
        Field("task", "task", True, _literal("classification", "regression")),
        Field(
            "column_types",
            "column_types",
            False,
            _mapping(_literal("numerical", "categorical")),
        ),
        Field("time", "time", False, _text),
        Field("group", "group", False, _text),
        Field("weight", "weight", False, _text),
        Field(
            "origin",
            "origin",
            False,
            _union(
                _record(UploadedOrigin),
                _record(ContextOrigin),
                _record(SyntheticOrigin),
            ),
        ),
    )


@dataclass(frozen=True, kw_only=True)
class Snapshot(Payload):
    """A named, immutable table.

    `digest`, `rows` and `columns` are set once it is `ready`; `origin` says where it
    was uploaded from. A create that opens an upload also carries where its bytes go:
    `url`, `method` and `chunk_bytes`.
    """

    name: Name
    state: SnapshotState
    digest: Digest | None
    bytes: int
    rows: int | None
    columns: tuple[SnapshotColumn, ...] | None
    metadata: SnapshotMetadata | None
    tags: tuple[RunTag, ...]
    error: str | None
    expires: float | None
    created: float
    origin: Origin | None = None
    url: str | None = None
    method: Literal["PUT"] | None = None
    chunk_bytes: int | None = None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("origin", "origin", False, _record(Origin)),
        Field("name", "name", True, _decode_Name),
        Field("state", "state", True, _decode_SnapshotState),
        Field("digest", "digest", True, _union(_decode_Digest, _null)),
        Field("bytes", "bytes", True, _integer),
        Field("rows", "rows", True, _union(_integer, _null)),
        Field(
            "columns",
            "columns",
            True,
            _union(_items(_record(SnapshotColumn)), _null),
        ),
        Field("metadata", "metadata", True, _union(_record(SnapshotMetadata), _null)),
        Field("tags", "tags", True, _items(_decode_RunTag)),
        Field("error", "error", True, _union(_text, _null)),
        Field("expires", "expires", True, _union(_number, _null)),
        Field("created", "created", True, _number),
        Field("url", "url", False, _union(_text, _null)),
        Field("method", "method", False, _literal("PUT")),
        Field("chunk_bytes", "chunk_bytes", False, _integer),
    )


@dataclass(frozen=True, kw_only=True)
class SnapshotReply(Payload):
    """The SnapshotReply schema."""

    api_version: Literal["gf/v1"] = "gf/v1"
    request_id: str
    resource: Resource
    result: Snapshot
    project: Name | None = None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("api_version", "api_version", True, _literal("gf/v1")),
        Field("project", "project", False, _decode_Name),
        Field("request_id", "request_id", True, _pattern("^[\\x20-\\x7e]+$")),
        Field("resource", "resource", True, _record(Resource)),
        Field("result", "result", True, _record(Snapshot)),
    )


@dataclass(frozen=True, kw_only=True)
class SnapshotList(Payload):
    """The SnapshotList schema."""

    snapshots: tuple[Snapshot, ...]

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("snapshots", "snapshots", True, _items(_record(Snapshot))),
    )


@dataclass(frozen=True, kw_only=True)
class SnapshotListReply(Payload):
    """The SnapshotListReply schema."""

    api_version: Literal["gf/v1"] = "gf/v1"
    request_id: str
    resource: Resource
    result: SnapshotList
    project: Name | None = None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("api_version", "api_version", True, _literal("gf/v1")),
        Field("project", "project", False, _decode_Name),
        Field("request_id", "request_id", True, _pattern("^[\\x20-\\x7e]+$")),
        Field("resource", "resource", True, _record(Resource)),
        Field("result", "result", True, _record(SnapshotList)),
    )


@dataclass(frozen=True, kw_only=True)
class SnapshotCreate(Payload):
    """The SnapshotCreate schema."""

    name: Name
    bytes: int
    format: Literal["parquet", "csv", "arrow"]
    metadata: SnapshotMetadata
    tags: tuple[RunTag, ...] | None = None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("name", "name", True, _decode_Name),
        Field("bytes", "bytes", True, _integer),
        Field("format", "format", True, _literal("parquet", "csv", "arrow")),
        Field("metadata", "metadata", True, _record(SnapshotMetadata)),
        Field("tags", "tags", False, _items(_decode_RunTag)),
    )


@dataclass(frozen=True, kw_only=True)
class SnapshotCreateRequest(Payload):
    """The SnapshotCreateRequest schema."""

    api_version: Literal["gf/v1"] = "gf/v1"
    request_id: str
    resource: Resource
    payload: SnapshotCreate
    project: Name | None = None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("api_version", "api_version", True, _literal("gf/v1")),
        Field("project", "project", False, _decode_Name),
        Field("request_id", "request_id", True, _pattern("^[\\x20-\\x7e]+$")),
        Field("resource", "resource", True, _record(Resource)),
        Field("payload", "payload", True, _record(SnapshotCreate)),
    )


@dataclass(frozen=True, kw_only=True)
class SnapshotUpdate(Payload):
    """The SnapshotUpdate schema.

    A snapshot's new tags, which replace the tags a user gave it; an empty list clears
    them. The reserved tags (`uploaded`, `synthetic` and any starting `synthetic-`)
    stay as they are and are refused here with 422. Nothing else about a snapshot
    changes, so any other field is refused with 422.
    """

    tags: tuple[RunTag, ...]

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("tags", "tags", True, _items(_decode_RunTag)),
    )


@dataclass(frozen=True, kw_only=True)
class SnapshotUpdateRequest(Payload):
    """The SnapshotUpdateRequest schema."""

    api_version: Literal["gf/v1"] = "gf/v1"
    request_id: str
    resource: Resource
    payload: SnapshotUpdate
    project: Name | None = None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("api_version", "api_version", True, _literal("gf/v1")),
        Field("project", "project", False, _decode_Name),
        Field("request_id", "request_id", True, _pattern("^[\\x20-\\x7e]+$")),
        Field("resource", "resource", True, _record(Resource)),
        Field("payload", "payload", True, _record(SnapshotUpdate)),
    )


SyntheticBatchState = Literal["pending", "done"]
_decode_SyntheticBatchState: Decoder = _literal("pending", "done")


SyntheticFunction = Literal[
    "linear",
    "mlp",
    "tree",
    "gp",
    "discretize",
    "quadratic",
    "cluster",
]
_decode_SyntheticFunction: Decoder = _literal(
    "linear",
    "mlp",
    "tree",
    "gp",
    "discretize",
    "quadratic",
    "cluster",
)


SyntheticMissingPattern = Literal[
    "random",
    "rows",
    "blocks",
    "by_target",
    "censored",
    "latent",
    "near_empty",
]
_decode_SyntheticMissingPattern: Decoder = _literal(
    "random",
    "rows",
    "blocks",
    "by_target",
    "censored",
    "latent",
    "near_empty",
)


@dataclass(frozen=True, kw_only=True)
class SyntheticRowsRange(Payload):
    """A range of rows per table, drawn log-uniformly."""

    min: int
    max: int

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("min", "min", True, _integer),
        Field("max", "max", True, _integer),
    )


@dataclass(frozen=True, kw_only=True)
class SyntheticColumnsRange(Payload):
    """A range of feature columns per table."""

    min: int
    max: int

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("min", "min", True, _integer),
        Field("max", "max", True, _integer),
    )


@dataclass(frozen=True, kw_only=True)
class SyntheticClassesRange(Payload):
    """A range of classes per table."""

    min: int
    max: int

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("min", "min", True, _integer),
        Field("max", "max", True, _integer),
    )


@dataclass(frozen=True, kw_only=True)
class SyntheticCategoriesRange(Payload):
    """The SyntheticCategoriesRange schema.

    a range for the most categories a categorical column may have, drawn log-uniformly
    """

    min: int
    max: int

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("min", "min", True, _integer),
        Field("max", "max", True, _integer),
    )


@dataclass(frozen=True, kw_only=True)
class SyntheticGraphNodesRange(Payload):
    """A range of hidden nodes in a table's causal graph, drawn log-uniformly."""

    min: int
    max: int

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("min", "min", True, _integer),
        Field("max", "max", True, _integer),
    )


@dataclass(frozen=True, kw_only=True)
class SyntheticGroupsRange(Payload):
    """A range of groups of correlated columns per table."""

    min: int
    max: int

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("min", "min", True, _integer),
        Field("max", "max", True, _integer),
    )


@dataclass(frozen=True, kw_only=True)
class SyntheticLevelsRange(Payload):
    """A range of levels a coarsened column is cut into."""

    min: int
    max: int

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("min", "min", True, _integer),
        Field("max", "max", True, _integer),
    )


@dataclass(frozen=True, kw_only=True)
class SyntheticHighCardinalityRange(Payload):
    """A range of high-cardinality categorical columns per table."""

    min: int
    max: int

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("min", "min", True, _integer),
        Field("max", "max", True, _integer),
    )


@dataclass(frozen=True, kw_only=True)
class SyntheticShareRange(Payload):
    """A range of shares from 0 to 1."""

    min: float
    max: float

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("min", "min", True, _number),
        Field("max", "max", True, _number),
    )


@dataclass(frozen=True, kw_only=True)
class SyntheticShare90Range(Payload):
    """A range of shares from 0 to 0.9."""

    min: float
    max: float

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("min", "min", True, _number),
        Field("max", "max", True, _number),
    )


@dataclass(frozen=True, kw_only=True)
class SyntheticShare50Range(Payload):
    """A range of shares from 0 to 0.5."""

    min: float
    max: float

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("min", "min", True, _number),
        Field("max", "max", True, _number),
    )


@dataclass(frozen=True, kw_only=True)
class SyntheticCategorical(Payload):
    """The SyntheticCategorical schema.

    how many of a table's feature columns are categorical, and how many categories each
    may have
    """

    share: float | SyntheticShareRange | None = None
    max_categories: int | SyntheticCategoriesRange | None = None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("share", "share", False, _union(_number, _record(SyntheticShareRange))),
        Field(
            "max_categories",
            "max_categories",
            False,
            _union(_integer, _record(SyntheticCategoriesRange)),
        ),
    )
    DEFAULTS: ClassVar[dict[str, Any]] = {
        "share": {"min": 0, "max": 0.5},
        "max_categories": {"min": 2, "max": 50},
    }


@dataclass(frozen=True, kw_only=True)
class SyntheticCorrelated(Payload):
    """The SyntheticCorrelated schema.

    groups of feature columns made to move together through a shared hidden factor
    """

    share: float | SyntheticShareRange | None = None
    groups: int | SyntheticGroupsRange | None = None
    strength: float | SyntheticShareRange | None = None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("share", "share", False, _union(_number, _record(SyntheticShareRange))),
        Field(
            "groups",
            "groups",
            False,
            _union(_integer, _record(SyntheticGroupsRange)),
        ),
        Field(
            "strength",
            "strength",
            False,
            _union(_number, _record(SyntheticShareRange)),
        ),
    )
    DEFAULTS: ClassVar[dict[str, Any]] = {
        "share": 0,
        "groups": 1,
        "strength": {"min": 0.2, "max": 0.7},
    }


@dataclass(frozen=True, kw_only=True)
class SyntheticCoarsened(Payload):
    """The SyntheticCoarsened schema.

    numeric columns cut into a few ordered levels, as a rounded or bucketed measurement
    is
    """

    share: float | SyntheticShareRange | None = None
    levels: int | SyntheticLevelsRange | None = None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("share", "share", False, _union(_number, _record(SyntheticShareRange))),
        Field(
            "levels",
            "levels",
            False,
            _union(_integer, _record(SyntheticLevelsRange)),
        ),
    )
    DEFAULTS: ClassVar[dict[str, Any]] = {"share": 0, "levels": {"min": 2, "max": 8}}


@dataclass(frozen=True, kw_only=True)
class SyntheticMissing(Payload):
    """Missing cells, null in categorical columns and NaN in numeric ones."""

    rate: float | SyntheticShare90Range | None = None
    patterns: tuple[SyntheticMissingPattern, ...] | None = None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("rate", "rate", False, _union(_number, _record(SyntheticShare90Range))),
        Field("patterns", "patterns", False, _items(_decode_SyntheticMissingPattern)),
    )
    DEFAULTS: ClassVar[dict[str, Any]] = {"rate": 0, "patterns": ["random"]}


@dataclass(frozen=True, kw_only=True)
class SyntheticTarget(Payload):
    """How noisy, imbalanced or heavy-tailed the target `y` is."""

    noise: float | SyntheticShareRange | None = None
    label_noise: float | SyntheticShare50Range | None = None
    imbalance: float | SyntheticShareRange | None = None
    heavy_tail: float | SyntheticShareRange | None = None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("noise", "noise", False, _union(_number, _record(SyntheticShareRange))),
        Field(
            "label_noise",
            "label_noise",
            False,
            _union(_number, _record(SyntheticShare50Range)),
        ),
        Field(
            "imbalance",
            "imbalance",
            False,
            _union(_number, _record(SyntheticShareRange)),
        ),
        Field(
            "heavy_tail",
            "heavy_tail",
            False,
            _union(_number, _record(SyntheticShareRange)),
        ),
    )
    DEFAULTS: ClassVar[dict[str, Any]] = {
        "noise": {"min": 0.01, "max": 0.1},
        "label_noise": 0,
        "imbalance": 0,
        "heavy_tail": 0,
    }


@dataclass(frozen=True, kw_only=True)
class SyntheticBatchCreate(Payload):
    """The SyntheticBatchCreate schema.

    A synthetic batch: its name, how many tables, the seed, and the options every table
    is drawn with. Each numeric option is an exact value or a range `{"min": a, "max":
    b}`, a <= b, both within the option's bounds, drawn once per table; an option left
    out takes its default. `task` is required without `schema_from`.
    """

    name: SyntheticBatchName
    count: int | None = None
    seed: int | None = None
    schema_from: Name | None = None
    task: Literal["classification", "regression"] | None = None
    rows: int | SyntheticRowsRange | None = None
    columns: int | SyntheticColumnsRange | None = None
    classes: int | SyntheticClassesRange | None = None
    categorical: SyntheticCategorical | None = None
    functions: tuple[SyntheticFunction, ...] | None = None
    graph_nodes: int | SyntheticGraphNodesRange | None = None
    irrelevant_columns: float | SyntheticShare90Range | None = None
    correlated_columns: SyntheticCorrelated | None = None
    coarsened_columns: SyntheticCoarsened | None = None
    high_cardinality_columns: int | SyntheticHighCardinalityRange | None = None
    missing: SyntheticMissing | None = None
    target: SyntheticTarget | None = None
    reject: tuple[Literal["trivial", "unlearnable"], ...] | None = None
    tags: tuple[RunTag, ...] | None = None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("name", "name", True, _decode_SyntheticBatchName),
        Field("count", "count", False, _integer),
        Field("seed", "seed", False, _integer),
        Field("schema_from", "schema_from", False, _decode_Name),
        Field("task", "task", False, _literal("classification", "regression")),
        Field("rows", "rows", False, _union(_integer, _record(SyntheticRowsRange))),
        Field(
            "columns",
            "columns",
            False,
            _union(_integer, _record(SyntheticColumnsRange)),
        ),
        Field(
            "classes",
            "classes",
            False,
            _union(_integer, _record(SyntheticClassesRange)),
        ),
        Field("categorical", "categorical", False, _record(SyntheticCategorical)),
        Field("functions", "functions", False, _items(_decode_SyntheticFunction)),
        Field(
            "graph_nodes",
            "graph_nodes",
            False,
            _union(_integer, _record(SyntheticGraphNodesRange)),
        ),
        Field(
            "irrelevant_columns",
            "irrelevant_columns",
            False,
            _union(_number, _record(SyntheticShare90Range)),
        ),
        Field(
            "correlated_columns",
            "correlated_columns",
            False,
            _record(SyntheticCorrelated),
        ),
        Field(
            "coarsened_columns",
            "coarsened_columns",
            False,
            _record(SyntheticCoarsened),
        ),
        Field(
            "high_cardinality_columns",
            "high_cardinality_columns",
            False,
            _union(_integer, _record(SyntheticHighCardinalityRange)),
        ),
        Field("missing", "missing", False, _record(SyntheticMissing)),
        Field("target", "target", False, _record(SyntheticTarget)),
        Field("reject", "reject", False, _items(_literal("trivial", "unlearnable"))),
        Field("tags", "tags", False, _items(_decode_RunTag)),
    )
    DEFAULTS: ClassVar[dict[str, Any]] = {
        "count": 1,
        "rows": 4096,
        "columns": {"min": 2, "max": 32},
        "classes": {"min": 2, "max": 10},
        "functions": [
            "linear",
            "mlp",
            "tree",
            "gp",
            "discretize",
            "quadratic",
            "cluster",
        ],
        "graph_nodes": {"min": 2, "max": 32},
        "irrelevant_columns": 0,
        "high_cardinality_columns": 0,
        "reject": [],
    }


@dataclass(frozen=True, kw_only=True)
class SyntheticBatchCreateRequest(Payload):
    """The SyntheticBatchCreateRequest schema."""

    api_version: Literal["gf/v1"] = "gf/v1"
    request_id: str
    resource: Resource
    payload: SyntheticBatchCreate
    project: Name | None = None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("api_version", "api_version", True, _literal("gf/v1")),
        Field("project", "project", False, _decode_Name),
        Field("request_id", "request_id", True, _pattern("^[\\x20-\\x7e]+$")),
        Field("resource", "resource", True, _record(Resource)),
        Field("payload", "payload", True, _record(SyntheticBatchCreate)),
    )


@dataclass(frozen=True, kw_only=True)
class SyntheticBatchCreated(Payload):
    """A batch as its create answers it, every table pending."""

    name: SyntheticBatchName
    tag: RunTag
    count: int
    snapshots: tuple[Name, ...]
    state: SyntheticBatchState
    created: float
    origin: Origin
    url: str

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("name", "name", True, _decode_SyntheticBatchName),
        Field("tag", "tag", True, _decode_RunTag),
        Field("count", "count", True, _integer),
        Field("snapshots", "snapshots", True, _items(_decode_Name)),
        Field("state", "state", True, _decode_SyntheticBatchState),
        Field("created", "created", True, _number),
        Field("origin", "origin", True, _record(Origin)),
        Field("url", "url", True, _text),
    )


@dataclass(frozen=True, kw_only=True)
class SyntheticTable(Payload):
    """The SyntheticTable schema.

    one table of a batch, by its snapshot name, with its state and, once rejected, why
    """

    name: Name
    state: SnapshotState
    error: str | None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("name", "name", True, _decode_Name),
        Field("state", "state", True, _decode_SnapshotState),
        Field("error", "error", True, _union(_text, _null)),
    )


@dataclass(frozen=True, kw_only=True)
class SyntheticCounts(Payload):
    """How many of a batch's tables are in each state."""

    pending: int
    ready: int
    rejected: int

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("pending", "pending", True, _integer),
        Field("ready", "ready", True, _integer),
        Field("rejected", "rejected", True, _integer),
    )


@dataclass(frozen=True, kw_only=True)
class SyntheticBatch(Payload):
    """The SyntheticBatch schema.

    a batch as `snapshots.synthetic` reads it: its create's answer, and the seed,
    options, tables and counts. Its fields are listed whole, as `SyntheticBatchCreated`
    allows no other fields.
    """

    name: SyntheticBatchName
    tag: RunTag
    count: int
    snapshots: tuple[Name, ...]
    state: SyntheticBatchState
    created: float
    origin: Origin
    url: str
    seed: int
    options: SyntheticBatchCreate
    tables: tuple[SyntheticTable, ...]
    counts: SyntheticCounts

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("name", "name", True, _decode_SyntheticBatchName),
        Field("tag", "tag", True, _decode_RunTag),
        Field("count", "count", True, _integer),
        Field("snapshots", "snapshots", True, _items(_decode_Name)),
        Field("state", "state", True, _decode_SyntheticBatchState),
        Field("created", "created", True, _number),
        Field("origin", "origin", True, _record(Origin)),
        Field("url", "url", True, _text),
        Field("seed", "seed", True, _integer),
        Field("options", "options", True, _record(SyntheticBatchCreate)),
        Field("tables", "tables", True, _items(_record(SyntheticTable))),
        Field("counts", "counts", True, _record(SyntheticCounts)),
    )


@dataclass(frozen=True, kw_only=True)
class SyntheticBatchCreatedReply(Payload):
    """The SyntheticBatchCreatedReply schema."""

    api_version: Literal["gf/v1"] = "gf/v1"
    request_id: str
    resource: Resource
    result: SyntheticBatchCreated
    project: Name | None = None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("api_version", "api_version", True, _literal("gf/v1")),
        Field("project", "project", False, _decode_Name),
        Field("request_id", "request_id", True, _pattern("^[\\x20-\\x7e]+$")),
        Field("resource", "resource", True, _record(Resource)),
        Field("result", "result", True, _record(SyntheticBatchCreated)),
    )


@dataclass(frozen=True, kw_only=True)
class SyntheticBatchReply(Payload):
    """The SyntheticBatchReply schema."""

    api_version: Literal["gf/v1"] = "gf/v1"
    request_id: str
    resource: Resource
    result: SyntheticBatch
    project: Name | None = None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("api_version", "api_version", True, _literal("gf/v1")),
        Field("project", "project", False, _decode_Name),
        Field("request_id", "request_id", True, _pattern("^[\\x20-\\x7e]+$")),
        Field("resource", "resource", True, _record(Resource)),
        Field("result", "result", True, _record(SyntheticBatch)),
    )


State = Literal["pending", "building", "ready", "failed", "stopped"]
_decode_State: Decoder = _literal("pending", "building", "ready", "failed", "stopped")


@dataclass(frozen=True, kw_only=True)
class Spec(Payload):
    """A predictor's spec: `gf.Predictor`'s fields but its name, as JSON."""

    context: str
    model: ModelField
    target: str
    task: Task | None = None
    id: str | None = None
    time: str | None = None
    inputs: tuple[str, ...] | None = None
    exclude: tuple[str, ...] | None = None
    types: dict[str, ColumnType] | None = None
    series: tuple[str, ...] | None = None
    frequency: str | float | None = None
    horizon: int | None = None
    quantiles: tuple[float, ...] | None = None
    past: tuple[str, ...] | None = None
    future: tuple[str, ...] | None = None
    selection: Selection | None = None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field(
            "context",
            "context",
            True,
            _pattern("^[a-z][a-z0-9-]{0,62}(@[1-9][0-9]{0,8})?$"),
        ),
        Field("model", "model", True, _decode_ModelField),
        Field("target", "target", True, _text),
        Field("task", "task", False, _decode_Task),
        Field("id", "id", False, _text),
        Field("time", "time", False, _text),
        Field("inputs", "inputs", False, _items(_text)),
        Field("exclude", "exclude", False, _items(_text)),
        Field("types", "types", False, _mapping(_decode_ColumnType)),
        Field("series", "series", False, _items(_text)),
        Field("frequency", "frequency", False, _union(_text, _number)),
        Field("horizon", "horizon", False, _integer),
        Field("quantiles", "quantiles", False, _items(_number)),
        Field("past", "past", False, _items(_text)),
        Field("future", "future", False, _items(_text)),
        Field("selection", "selection", False, _record(Selection)),
    )


@dataclass(frozen=True, kw_only=True)
class Resolved(Payload):
    """The Resolved schema.

    what a spec resolved to against its context version's rows, by the engine's
    `resolve`: the full model id and digest, the task, inputs and their types. A deploy
    compares these, so a short name and its full id are one predictor
    """

    model: ModelField
    short: str | None
    model_digest: Digest
    base_digest: Digest | None
    task: Task
    context: Name
    context_version: int | None
    context_digest: Digest | None
    inputs: tuple[str, ...]
    types: dict[str, ColumnType]
    context_rows: int | None = None
    warnings: tuple[str, ...] | None = None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("model", "model", True, _decode_ModelField),
        Field("short", "short", True, _union(_text, _null)),
        Field("model_digest", "model_digest", True, _decode_Digest),
        Field("base_digest", "base_digest", True, _union(_decode_Digest, _null)),
        Field("task", "task", True, _decode_Task),
        Field("context", "context", True, _decode_Name),
        Field("context_version", "context_version", True, _union(_integer, _null)),
        Field("context_digest", "context_digest", True, _union(_decode_Digest, _null)),
        Field("context_rows", "context_rows", False, _union(_integer, _null)),
        Field("inputs", "inputs", True, _items(_text)),
        Field("types", "types", True, _mapping(_decode_ColumnType)),
        Field("warnings", "warnings", False, _items(_text)),
    )


@dataclass(frozen=True, kw_only=True)
class Revision(Payload):
    """The Revision schema.

    an immutable spec with what it resolved to; the plane keeps its lock beside it
    """

    predictor: Name
    number: int
    status: Literal["pending", "building", "ready", "failed", "stopped"]
    lock_digest: Digest
    spec: Spec
    resolved: Resolved
    origin: Origin
    created: str

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("predictor", "predictor", True, _decode_Name),
        Field("number", "number", True, _integer),
        Field(
            "status",
            "status",
            True,
            _literal("pending", "building", "ready", "failed", "stopped"),
        ),
        Field("lock_digest", "lock_digest", True, _decode_Digest),
        Field("spec", "spec", True, _record(Spec)),
        Field("resolved", "resolved", True, _record(Resolved)),
        Field("origin", "origin", True, _record(Origin)),
        Field("created", "created", True, _text),
    )


@dataclass(frozen=True, kw_only=True)
class RevisionReply(Payload):
    """The RevisionReply schema."""

    api_version: Literal["gf/v1"] = "gf/v1"
    request_id: str
    resource: Resource
    result: Revision
    project: Name | None = None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("api_version", "api_version", True, _literal("gf/v1")),
        Field("project", "project", False, _decode_Name),
        Field("request_id", "request_id", True, _pattern("^[\\x20-\\x7e]+$")),
        Field("resource", "resource", True, _record(Resource)),
        Field("result", "result", True, _record(Revision)),
    )


@dataclass(frozen=True, kw_only=True)
class RevisionList(Payload):
    """The RevisionList schema."""

    revisions: tuple[Revision, ...]

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("revisions", "revisions", True, _items(_record(Revision))),
    )


@dataclass(frozen=True, kw_only=True)
class RevisionListReply(Payload):
    """The RevisionListReply schema."""

    api_version: Literal["gf/v1"] = "gf/v1"
    request_id: str
    resource: Resource
    result: RevisionList
    project: Name | None = None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("api_version", "api_version", True, _literal("gf/v1")),
        Field("project", "project", False, _decode_Name),
        Field("request_id", "request_id", True, _pattern("^[\\x20-\\x7e]+$")),
        Field("resource", "resource", True, _record(Resource)),
        Field("result", "result", True, _record(RevisionList)),
    )


@dataclass(frozen=True, kw_only=True)
class EnvironmentFailure(Payload):
    """The EnvironmentFailure schema.

    why an environment's revision failed to start: the failure in words, the request
    whose deploy or promote started it, and the revision the environment still serves
    (null when it served none)
    """

    message: str
    request_id: str | None
    serving_revision: int | None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("message", "message", True, _text),
        Field("request_id", "request_id", True, _union(_text, _null)),
        Field("serving_revision", "serving_revision", True, _union(_integer, _null)),
    )


@dataclass(frozen=True, kw_only=True)
class Environment(Payload):
    """A pointer to a revision; `generation` guards promote and rollback."""

    name: Name
    revision: int | None
    state: Literal["starting", "ready", "failed", "stopped"]
    generation: int
    resolved: Resolved | None
    url: str
    calls_today: int | None = None
    p50_seconds: float | None = None
    updated: str | None = None
    error: EnvironmentFailure | None = None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("name", "name", True, _decode_Name),
        Field("revision", "revision", True, _union(_integer, _null)),
        Field(
            "state",
            "state",
            True,
            _literal("starting", "ready", "failed", "stopped"),
        ),
        Field("generation", "generation", True, _integer),
        Field("resolved", "resolved", True, _union(_record(Resolved), _null)),
        Field("calls_today", "calls_today", False, _integer),
        Field("p50_seconds", "p50_seconds", False, _union(_number, _null)),
        Field("updated", "updated", False, _text),
        Field("url", "url", True, _text),
        Field("error", "error", False, _union(_record(EnvironmentFailure), _null)),
    )


@dataclass(frozen=True, kw_only=True)
class EnvironmentReply(Payload):
    """The EnvironmentReply schema."""

    api_version: Literal["gf/v1"] = "gf/v1"
    request_id: str
    resource: Resource
    result: Environment
    project: Name | None = None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("api_version", "api_version", True, _literal("gf/v1")),
        Field("project", "project", False, _decode_Name),
        Field("request_id", "request_id", True, _pattern("^[\\x20-\\x7e]+$")),
        Field("resource", "resource", True, _record(Resource)),
        Field("result", "result", True, _record(Environment)),
    )


@dataclass(frozen=True, kw_only=True)
class EnvironmentList(Payload):
    """The EnvironmentList schema."""

    environments: tuple[Environment, ...]

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("environments", "environments", True, _items(_record(Environment))),
    )


@dataclass(frozen=True, kw_only=True)
class EnvironmentListReply(Payload):
    """The EnvironmentListReply schema."""

    api_version: Literal["gf/v1"] = "gf/v1"
    request_id: str
    resource: Resource
    result: EnvironmentList
    project: Name | None = None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("api_version", "api_version", True, _literal("gf/v1")),
        Field("project", "project", False, _decode_Name),
        Field("request_id", "request_id", True, _pattern("^[\\x20-\\x7e]+$")),
        Field("resource", "resource", True, _record(Resource)),
        Field("result", "result", True, _record(EnvironmentList)),
    )


@dataclass(frozen=True, kw_only=True)
class Promote(Payload):
    """The Promote schema.

    the revision to point at, or `from_env`, the environment whose revision to take;
    `expected_generation` refuses a change past a stale read
    """

    revision: int | None = None
    from_env: Name | None = None
    expected_generation: int | None = None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("revision", "revision", False, _integer),
        Field("from_env", "from_env", False, _decode_Name),
        Field("expected_generation", "expected_generation", False, _integer),
    )


@dataclass(frozen=True, kw_only=True)
class PromoteRequest(Payload):
    """The PromoteRequest schema."""

    api_version: Literal["gf/v1"] = "gf/v1"
    request_id: str
    resource: Resource
    payload: Promote
    project: Name | None = None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("api_version", "api_version", True, _literal("gf/v1")),
        Field("project", "project", False, _decode_Name),
        Field("request_id", "request_id", True, _pattern("^[\\x20-\\x7e]+$")),
        Field("resource", "resource", True, _record(Resource)),
        Field("payload", "payload", True, _record(Promote)),
    )


@dataclass(frozen=True, kw_only=True)
class ServingContext(Payload):
    """The ServingContext schema.

    the context an environment serves: `source` is `snapshot`, `request` or
    `live/<context>`; the version fields and `freshness_lag_seconds` are set for live
    contexts
    """

    source: str
    version: int | str | None
    rows: int
    as_of: AsOf
    accepted_version: int | str | None
    serving_version: int | str | None
    freshness_lag_seconds: float | None
    extra: dict[str, Any] = field(default_factory=dict)

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("source", "source", True, _text),
        Field("version", "version", True, _union(_integer, _text, _null)),
        Field("rows", "rows", True, _integer),
        Field("as_of", "as_of", True, _decode_AsOf),
        Field(
            "accepted_version",
            "accepted_version",
            True,
            _union(_integer, _text, _null),
        ),
        Field(
            "serving_version",
            "serving_version",
            True,
            _union(_integer, _text, _null),
        ),
        Field(
            "freshness_lag_seconds",
            "freshness_lag_seconds",
            True,
            _union(_number, _null),
        ),
    )
    EXTRA: ClassVar[bool] = True


@dataclass(frozen=True, kw_only=True)
class Metrics(Payload):
    """The Metrics schema.

    serving facts: `context` is the context the environment is serving now,
    `accepted_version`/`serving_version` compare the newest accepted write of a live
    context with the one being served, `fresh` says whether they agree (null without a
    context); `error` is set while the environment serves its last good view and a
    rebuild of it keeps failing, else null
    """

    status: State
    error: str | None
    context: ServingContext | None
    accepted_version: int | str | None
    serving_version: int | str | None
    fresh: bool | None
    requests: int
    errors: int
    mean_latency_seconds: float | None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("status", "status", True, _decode_State),
        Field("error", "error", True, _union(_text, _null)),
        Field("context", "context", True, _union(_record(ServingContext), _null)),
        Field(
            "accepted_version",
            "accepted_version",
            True,
            _union(_integer, _text, _null),
        ),
        Field(
            "serving_version",
            "serving_version",
            True,
            _union(_integer, _text, _null),
        ),
        Field("fresh", "fresh", True, _union(_boolean, _null)),
        Field("requests", "requests", True, _integer),
        Field("errors", "errors", True, _integer),
        Field(
            "mean_latency_seconds",
            "mean_latency_seconds",
            True,
            _union(_number, _null),
        ),
    )


@dataclass(frozen=True, kw_only=True)
class MetricsReply(Payload):
    """The MetricsReply schema."""

    api_version: Literal["gf/v1"] = "gf/v1"
    request_id: str
    resource: Resource
    result: Metrics
    project: Name | None = None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("api_version", "api_version", True, _literal("gf/v1")),
        Field("project", "project", False, _decode_Name),
        Field("request_id", "request_id", True, _pattern("^[\\x20-\\x7e]+$")),
        Field("resource", "resource", True, _record(Resource)),
        Field("result", "result", True, _record(Metrics)),
    )


LogCursor = str
_decode_LogCursor: Decoder = _pattern("^[0-9]{1,18}$")


LogLevel = Literal["info", "warn", "error"]
_decode_LogLevel: Decoder = _literal("info", "warn", "error")


@dataclass(frozen=True, kw_only=True)
class LogEntry(Payload):
    """One thing that happened.

    `id` is the entry's cursor, which `after` and `before` take.
    """

    id: LogCursor
    at: float
    level: LogLevel
    source: str
    code: str
    message: str
    environment: str | None
    revision: int | None
    request_id: str | None
    fields: dict[str, str | float | bool]

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("id", "id", True, _decode_LogCursor),
        Field("at", "at", True, _number),
        Field("level", "level", True, _decode_LogLevel),
        Field("source", "source", True, _text),
        Field("code", "code", True, _text),
        Field("message", "message", True, _text),
        Field("environment", "environment", True, _union(_text, _null)),
        Field("revision", "revision", True, _union(_integer, _null)),
        Field("request_id", "request_id", True, _union(_text, _null)),
        Field("fields", "fields", True, _mapping(_union(_text, _number, _boolean))),
    )


@dataclass(frozen=True, kw_only=True)
class Logs(Payload):
    """A page of a log, oldest first.

    `next` is the cursor to pass as `after` for the entries that follow the page.
    """

    logs: tuple[LogEntry, ...]
    next: LogCursor
    previous: str | None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("logs", "logs", True, _items(_record(LogEntry))),
        Field("next", "next", True, _decode_LogCursor),
        Field("previous", "previous", True, _union(_pattern("^[0-9]{1,18}$"), _null)),
    )


@dataclass(frozen=True, kw_only=True)
class LogsReply(Payload):
    """The LogsReply schema."""

    api_version: Literal["gf/v1"] = "gf/v1"
    request_id: str
    resource: Resource
    result: Logs
    project: Name | None = None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("api_version", "api_version", True, _literal("gf/v1")),
        Field("project", "project", False, _decode_Name),
        Field("request_id", "request_id", True, _pattern("^[\\x20-\\x7e]+$")),
        Field("resource", "resource", True, _record(Resource)),
        Field("result", "result", True, _record(Logs)),
    )


@dataclass(frozen=True, kw_only=True)
class LogBucket(Payload):
    """The LogBucket schema."""

    at: float
    info: int
    warn: int
    error: int

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("at", "at", True, _number),
        Field("info", "info", True, _integer),
        Field("warn", "warn", True, _integer),
        Field("error", "error", True, _integer),
    )


@dataclass(frozen=True, kw_only=True)
class LogHistogram(Payload):
    """The LogHistogram schema."""

    since: float
    until: float
    bucket_seconds: float
    buckets: tuple[LogBucket, ...]

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("since", "since", True, _number),
        Field("until", "until", True, _number),
        Field("bucket_seconds", "bucket_seconds", True, _number),
        Field("buckets", "buckets", True, _items(_record(LogBucket))),
    )


@dataclass(frozen=True, kw_only=True)
class LogHistogramReply(Payload):
    """The LogHistogramReply schema."""

    api_version: Literal["gf/v1"] = "gf/v1"
    request_id: str
    resource: Resource
    result: LogHistogram
    project: Name | None = None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("api_version", "api_version", True, _literal("gf/v1")),
        Field("project", "project", False, _decode_Name),
        Field("request_id", "request_id", True, _pattern("^[\\x20-\\x7e]+$")),
        Field("resource", "resource", True, _record(Resource)),
        Field("result", "result", True, _record(LogHistogram)),
    )


@dataclass(frozen=True, kw_only=True)
class PredictorDeleted(Payload):
    """The PredictorDeleted schema."""

    name: Name
    deleted: Literal[True] = True

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("name", "name", True, _decode_Name),
        Field("deleted", "deleted", True, _literal(True)),
    )


@dataclass(frozen=True, kw_only=True)
class PredictorDeletedReply(Payload):
    """The PredictorDeletedReply schema."""

    api_version: Literal["gf/v1"] = "gf/v1"
    request_id: str
    resource: Resource
    result: PredictorDeleted
    project: Name | None = None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("api_version", "api_version", True, _literal("gf/v1")),
        Field("project", "project", False, _decode_Name),
        Field("request_id", "request_id", True, _pattern("^[\\x20-\\x7e]+$")),
        Field("resource", "resource", True, _record(Resource)),
        Field("result", "result", True, _record(PredictorDeleted)),
    )


@dataclass(frozen=True, kw_only=True)
class LiveContextAppend(Payload):
    """The LiveContextAppend schema."""

    write_id: str
    rows: tuple[Row, ...]

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("write_id", "write_id", True, _text),
        Field("rows", "rows", True, _items(_decode_Row)),
    )


@dataclass(frozen=True, kw_only=True)
class LiveContextAppendRequest(Payload):
    """The LiveContextAppendRequest schema."""

    api_version: Literal["gf/v1"] = "gf/v1"
    request_id: str
    resource: Resource
    payload: LiveContextAppend
    project: Name | None = None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("api_version", "api_version", True, _literal("gf/v1")),
        Field("project", "project", False, _decode_Name),
        Field("request_id", "request_id", True, _pattern("^[\\x20-\\x7e]+$")),
        Field("resource", "resource", True, _record(Resource)),
        Field("payload", "payload", True, _record(LiveContextAppend)),
    )


@dataclass(frozen=True, kw_only=True)
class Label(Payload):
    """The Label schema."""

    id: str | int
    value: str | float | bool

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("id", "id", True, _union(_text, _integer)),
        Field("value", "value", True, _union(_text, _number, _boolean)),
    )


@dataclass(frozen=True, kw_only=True)
class LiveContextLabel(Payload):
    """The LiveContextLabel schema."""

    write_id: str
    target: str
    labels: tuple[Label, ...]

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("write_id", "write_id", True, _text),
        Field("target", "target", True, _text),
        Field("labels", "labels", True, _items(_record(Label))),
    )


@dataclass(frozen=True, kw_only=True)
class LiveContextLabelRequest(Payload):
    """The LiveContextLabelRequest schema."""

    api_version: Literal["gf/v1"] = "gf/v1"
    request_id: str
    resource: Resource
    payload: LiveContextLabel
    project: Name | None = None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("api_version", "api_version", True, _literal("gf/v1")),
        Field("project", "project", False, _decode_Name),
        Field("request_id", "request_id", True, _pattern("^[\\x20-\\x7e]+$")),
        Field("resource", "resource", True, _record(Resource)),
        Field("payload", "payload", True, _record(LiveContextLabel)),
    )


@dataclass(frozen=True, kw_only=True)
class Receipt(Payload):
    """Durable acceptance of an append or label write."""

    context: Name
    write_id: str
    operation: Literal["append", "label"]
    rows: int
    sequence: int
    accepted_at: float
    durably_accepted: bool

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("context", "context", True, _decode_Name),
        Field("write_id", "write_id", True, _text),
        Field("operation", "operation", True, _literal("append", "label")),
        Field("rows", "rows", True, _integer),
        Field("sequence", "sequence", True, _integer),
        Field("accepted_at", "accepted_at", True, _number),
        Field("durably_accepted", "durably_accepted", True, _boolean),
    )


@dataclass(frozen=True, kw_only=True)
class ReceiptReply(Payload):
    """The ReceiptReply schema."""

    api_version: Literal["gf/v1"] = "gf/v1"
    request_id: str
    resource: Resource
    result: Receipt
    project: Name | None = None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("api_version", "api_version", True, _literal("gf/v1")),
        Field("project", "project", False, _decode_Name),
        Field("request_id", "request_id", True, _pattern("^[\\x20-\\x7e]+$")),
        Field("resource", "resource", True, _record(Resource)),
        Field("result", "result", True, _record(Receipt)),
    )


@dataclass(frozen=True, kw_only=True)
class PredictorCreate(Payload):
    """The PredictorCreate schema."""

    name: Name
    spec: Spec
    env: Name
    dry_run: bool | None = None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("name", "name", True, _decode_Name),
        Field("spec", "spec", True, _record(Spec)),
        Field("env", "env", True, _decode_Name),
        Field("dry_run", "dry_run", False, _boolean),
    )


@dataclass(frozen=True, kw_only=True)
class PredictorCreateRequest(Payload):
    """The PredictorCreateRequest schema."""

    api_version: Literal["gf/v1"] = "gf/v1"
    request_id: str
    resource: Resource
    payload: PredictorCreate
    project: Name | None = None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("api_version", "api_version", True, _literal("gf/v1")),
        Field("project", "project", False, _decode_Name),
        Field("request_id", "request_id", True, _pattern("^[\\x20-\\x7e]+$")),
        Field("resource", "resource", True, _record(Resource)),
        Field("payload", "payload", True, _record(PredictorCreate)),
    )


@dataclass(frozen=True, kw_only=True)
class SourcePrepare(Payload):
    """The SourcePrepare schema."""

    kind: Literal["bigquery", "gcs", "snowflake"]

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("kind", "kind", True, _literal("bigquery", "gcs", "snowflake")),
    )


@dataclass(frozen=True, kw_only=True)
class SourcePrepareRequest(Payload):
    """The SourcePrepareRequest schema."""

    api_version: Literal["gf/v1"] = "gf/v1"
    request_id: str
    resource: Resource
    payload: SourcePrepare
    project: Name | None = None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("api_version", "api_version", True, _literal("gf/v1")),
        Field("project", "project", False, _decode_Name),
        Field("request_id", "request_id", True, _pattern("^[\\x20-\\x7e]+$")),
        Field("resource", "resource", True, _record(Resource)),
        Field("payload", "payload", True, _record(SourcePrepare)),
    )


@dataclass(frozen=True, kw_only=True)
class SourceIdentity(Payload):
    """The workspace's Google service account."""

    email: str
    unique_id: str
    principal: str

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("email", "email", True, _text),
        Field("unique_id", "unique_id", True, _pattern("^[0-9]+$")),
        Field("principal", "principal", True, _text),
    )


@dataclass(frozen=True, kw_only=True)
class SourceGrant(Payload):
    """The SourceGrant schema."""

    role: str
    on: Literal["dataset", "bucket"]

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("role", "role", True, _text),
        Field("on", "on", True, _literal("dataset", "bucket")),
    )


@dataclass(frozen=True, kw_only=True)
class SourceTrust(Payload):
    """The SourceTrust schema.

    what a Snowflake source trusts, the issuer and subject of the account's ID tokens
    """

    issuer: str
    subject: str

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("issuer", "issuer", True, _text),
        Field("subject", "subject", True, _text),
    )


@dataclass(frozen=True, kw_only=True)
class SourcePrepared(Payload):
    """The SourcePrepared schema."""

    kind: Literal["bigquery", "gcs", "snowflake"]
    identity: SourceIdentity
    grants: tuple[SourceGrant, ...]
    oidc: SourceTrust | None = None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("kind", "kind", True, _literal("bigquery", "gcs", "snowflake")),
        Field("identity", "identity", True, _record(SourceIdentity)),
        Field("grants", "grants", True, _items(_record(SourceGrant))),
        Field("oidc", "oidc", False, _record(SourceTrust)),
    )


@dataclass(frozen=True, kw_only=True)
class SourcePreparedReply(Payload):
    """The SourcePreparedReply schema."""

    api_version: Literal["gf/v1"] = "gf/v1"
    request_id: str
    resource: Resource
    result: SourcePrepared
    project: Name | None = None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("api_version", "api_version", True, _literal("gf/v1")),
        Field("project", "project", False, _decode_Name),
        Field("request_id", "request_id", True, _pattern("^[\\x20-\\x7e]+$")),
        Field("resource", "resource", True, _record(Resource)),
        Field("result", "result", True, _record(SourcePrepared)),
    )


SourceKind = Literal["bigquery", "gcs", "snowflake", "databricks", "s3", "postgres"]
_decode_SourceKind: Decoder = _literal(
    "bigquery",
    "gcs",
    "snowflake",
    "databricks",
    "s3",
    "postgres",
)


@dataclass(frozen=True, kw_only=True)
class Source(Payload):
    """A workspace connection to a warehouse or bucket.

    Config keys by kind: bigquery `project, dataset`; gcs `bucket, prefix`; snowflake
    `account, warehouse, database, role`; databricks `host, warehouse, client_id`; s3
    `role_arn, region, bucket, prefix`; postgres `host, port, database, user, tls`
    """

    name: Name
    kind: SourceKind
    access: Literal["service_account", "secret"]
    state: Literal[
        "untested", "connected", "unauthorized", "not_found", "unavailable", "expired"
    ]
    config: dict[str, str]
    secret_expires: str | None
    tested_at: str | None
    tables: int | None
    contexts: int
    error: str | None
    origin: Origin
    created: str
    url: str

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("name", "name", True, _decode_Name),
        Field("kind", "kind", True, _decode_SourceKind),
        Field("access", "access", True, _literal("service_account", "secret")),
        Field(
            "state",
            "state",
            True,
            _literal(
                "untested",
                "connected",
                "unauthorized",
                "not_found",
                "unavailable",
                "expired",
            ),
        ),
        Field("config", "config", True, _mapping(_text)),
        Field("secret_expires", "secret_expires", True, _union(_text, _null)),
        Field("tested_at", "tested_at", True, _union(_text, _null)),
        Field("tables", "tables", True, _union(_integer, _null)),
        Field("contexts", "contexts", True, _integer),
        Field("error", "error", True, _union(_text, _null)),
        Field("origin", "origin", True, _record(Origin)),
        Field("created", "created", True, _text),
        Field("url", "url", True, _text),
    )


@dataclass(frozen=True, kw_only=True)
class SourceList(Payload):
    """`available` says whether this plane can connect sources at all."""

    available: bool
    sources: tuple[Source, ...]

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("available", "available", True, _boolean),
        Field("sources", "sources", True, _items(_record(Source))),
    )


@dataclass(frozen=True, kw_only=True)
class SourceListReply(Payload):
    """The SourceListReply schema."""

    api_version: Literal["gf/v1"] = "gf/v1"
    request_id: str
    resource: Resource
    result: SourceList
    project: Name | None = None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("api_version", "api_version", True, _literal("gf/v1")),
        Field("project", "project", False, _decode_Name),
        Field("request_id", "request_id", True, _pattern("^[\\x20-\\x7e]+$")),
        Field("resource", "resource", True, _record(Resource)),
        Field("result", "result", True, _record(SourceList)),
    )


@dataclass(frozen=True, kw_only=True)
class PermissionGrant(Payload):
    """A permission a role holds; one that is not enforced authorizes nothing yet.

    `key_grantable` says whether an API key may hold it: false for those only a
    signed-in browser session uses (`operators:read`, `sso:read`) and for every
    reserved one, true for every other enforced permission. `keys.create` and
    `keys.rotate` refuse a key a permission it may not hold
    """

    name: Permission
    description: str
    enforced: bool
    key_grantable: bool
    roles: tuple[Literal["admin", "member"], ...]

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("name", "name", True, _decode_Permission),
        Field("description", "description", True, _text),
        Field("enforced", "enforced", True, _boolean),
        Field("key_grantable", "key_grantable", True, _boolean),
        Field("roles", "roles", True, _items(_literal("admin", "member"))),
    )


@dataclass(frozen=True, kw_only=True)
class KeyIdentity(Payload):
    """The KeyIdentity schema."""

    id: str
    name: Name
    project: Name
    expires_at: float | None
    ephemeral: bool | None = None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("id", "id", True, _pattern("^key-[0-9a-f]{20,24}$")),
        Field("name", "name", True, _decode_Name),
        Field("project", "project", True, _decode_Name),
        Field("expires_at", "expires_at", True, _union(_number, _null)),
        Field("ephemeral", "ephemeral", False, _boolean),
    )


@dataclass(frozen=True, kw_only=True)
class OrganizationIdentity(Payload):
    """An organization, by its id and its name."""

    id: str
    display_name: str

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("id", "id", True, _text),
        Field("display_name", "display_name", True, _text),
    )


@dataclass(frozen=True, kw_only=True)
class WorkspaceIdentity(Payload):
    """The WorkspaceIdentity schema."""

    id: str
    display_name: str

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("id", "id", True, _text),
        Field("display_name", "display_name", True, _text),
    )


@dataclass(frozen=True, kw_only=True)
class Principal(Payload):
    """The credential's kind and id, with what the server knows of it."""

    kind: str
    id: str
    extra: dict[str, Any] = field(default_factory=dict)

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("kind", "kind", True, _text),
        Field("id", "id", True, _text),
    )
    EXTRA: ClassVar[bool] = True


@dataclass(frozen=True, kw_only=True)
class UploadLimits(Payload):
    """The UploadLimits schema.

    the sizes this service takes data in, from the serving policy, for a client to pick
    a table's route by instead of copying them: a table of up to `snapshot_bytes` goes
    in one request (a call's own context, a streamed snapshot, `snapshots.create` with
    an Arrow body and `?name=`, or a context's upload in one `PUT`); a larger one is a
    resumable upload of up to `upload_bytes` (`csv_bytes` for a CSV, the same), sent in
    chunks of `chunk_bytes` unless the upload names its own. A table holds at most
    `upload_rows` rows (`snapshot_rows` the same); a JSON request body at most
    `request_bytes`, 32 MiB. What a workspace keeps, and the uploads it has open at
    once, are bounded by its plan (`storage_bytes` and `open_uploads`, `GET
    /v1/organization/plan`)
    """

    snapshot_bytes: int
    snapshot_rows: int
    upload_bytes: int
    upload_rows: int
    csv_bytes: int
    chunk_bytes: int
    request_bytes: int

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("snapshot_bytes", "snapshot_bytes", True, _integer),
        Field("snapshot_rows", "snapshot_rows", True, _integer),
        Field("upload_bytes", "upload_bytes", True, _integer),
        Field("upload_rows", "upload_rows", True, _integer),
        Field("csv_bytes", "csv_bytes", True, _integer),
        Field("chunk_bytes", "chunk_bytes", True, _integer),
        Field("request_bytes", "request_bytes", True, _integer),
    )


@dataclass(frozen=True, kw_only=True)
class AuthStatus(Payload):
    """The AuthStatus schema."""

    authenticated: Literal[True] = True
    principal: Principal
    sign_in: tuple[Literal["google", "microsoft", "github"], ...]
    secrets: Literal["configured", "unconfigured"]
    capabilities: tuple[Capability, ...]
    permission_inventory: tuple[PermissionGrant, ...]
    bootstrap: Literal["unconfigured", "available", "consumed"]
    trains: bool
    limits: UploadLimits
    key: KeyIdentity | None = None
    email: str | None = None
    machine: str | None = None
    organization: OrganizationIdentity | None = None
    workspace: WorkspaceIdentity | None = None
    url: str | None = None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("authenticated", "authenticated", True, _literal(True)),
        Field("principal", "principal", True, _record(Principal)),
        Field(
            "sign_in",
            "sign_in",
            True,
            _items(_literal("google", "microsoft", "github")),
        ),
        Field("secrets", "secrets", True, _literal("configured", "unconfigured")),
        Field("capabilities", "capabilities", True, _items(_record(Capability))),
        Field(
            "permission_inventory",
            "permission_inventory",
            True,
            _items(_record(PermissionGrant)),
        ),
        Field(
            "bootstrap",
            "bootstrap",
            True,
            _literal("unconfigured", "available", "consumed"),
        ),
        Field("trains", "trains", True, _boolean),
        Field("limits", "limits", True, _record(UploadLimits)),
        Field("key", "key", False, _record(KeyIdentity)),
        Field("email", "email", False, _union(_text, _null)),
        Field("machine", "machine", False, _union(_text, _null)),
        Field(
            "organization",
            "organization",
            False,
            _union(_record(OrganizationIdentity), _null),
        ),
        Field(
            "workspace",
            "workspace",
            False,
            _union(_record(WorkspaceIdentity), _null),
        ),
        Field("url", "url", False, _text),
    )


@dataclass(frozen=True, kw_only=True)
class AuthStatusReply(Payload):
    """The AuthStatusReply schema."""

    api_version: Literal["gf/v1"] = "gf/v1"
    request_id: str
    resource: Resource
    result: AuthStatus
    project: Name | None = None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("api_version", "api_version", True, _literal("gf/v1")),
        Field("project", "project", False, _decode_Name),
        Field("request_id", "request_id", True, _pattern("^[\\x20-\\x7e]+$")),
        Field("resource", "resource", True, _record(Resource)),
        Field("result", "result", True, _record(AuthStatus)),
    )


@dataclass(frozen=True, kw_only=True)
class LoggedOut(Payload):
    """The LoggedOut schema."""

    revoked: str

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("revoked", "revoked", True, _pattern("^key-[0-9a-f]{20,24}$")),
    )


@dataclass(frozen=True, kw_only=True)
class LoggedOutReply(Payload):
    """The LoggedOutReply schema."""

    api_version: Literal["gf/v1"] = "gf/v1"
    request_id: str
    resource: Resource
    result: LoggedOut
    project: Name | None = None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("api_version", "api_version", True, _literal("gf/v1")),
        Field("project", "project", False, _decode_Name),
        Field("request_id", "request_id", True, _pattern("^[\\x20-\\x7e]+$")),
        Field("resource", "resource", True, _record(Resource)),
        Field("result", "result", True, _record(LoggedOut)),
    )


@dataclass(frozen=True, kw_only=True)
class Organization(Payload):
    """The Organization schema."""

    name: Name
    account: Name

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("name", "name", True, _decode_Name),
        Field("account", "account", True, _decode_Name),
    )


@dataclass(frozen=True, kw_only=True)
class OrganizationReply(Payload):
    """The OrganizationReply schema."""

    api_version: Literal["gf/v1"] = "gf/v1"
    request_id: str
    resource: Resource
    result: Organization
    project: Name | None = None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("api_version", "api_version", True, _literal("gf/v1")),
        Field("project", "project", False, _decode_Name),
        Field("request_id", "request_id", True, _pattern("^[\\x20-\\x7e]+$")),
        Field("resource", "resource", True, _record(Resource)),
        Field("result", "result", True, _record(Organization)),
    )


@dataclass(frozen=True, kw_only=True)
class OrganizationCreateRequest(Payload):
    """The OrganizationCreateRequest schema."""

    api_version: Literal["gf/v1"] = "gf/v1"
    request_id: str
    resource: Resource
    payload: Organization
    project: Name | None = None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("api_version", "api_version", True, _literal("gf/v1")),
        Field("project", "project", False, _decode_Name),
        Field("request_id", "request_id", True, _pattern("^[\\x20-\\x7e]+$")),
        Field("resource", "resource", True, _record(Resource)),
        Field("payload", "payload", True, _record(Organization)),
    )


@dataclass(frozen=True, kw_only=True)
class OrganizationList(Payload):
    """The OrganizationList schema."""

    organizations: tuple[Organization, ...]

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("organizations", "organizations", True, _items(_record(Organization))),
    )


@dataclass(frozen=True, kw_only=True)
class OrganizationListReply(Payload):
    """The OrganizationListReply schema."""

    api_version: Literal["gf/v1"] = "gf/v1"
    request_id: str
    resource: Resource
    result: OrganizationList
    project: Name | None = None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("api_version", "api_version", True, _literal("gf/v1")),
        Field("project", "project", False, _decode_Name),
        Field("request_id", "request_id", True, _pattern("^[\\x20-\\x7e]+$")),
        Field("resource", "resource", True, _record(Resource)),
        Field("result", "result", True, _record(OrganizationList)),
    )


Plan = Literal["starter", "premium", "enterprise"]
_decode_Plan: Decoder = _literal("starter", "premium", "enterprise")


@dataclass(frozen=True, kw_only=True)
class PlanLimits(Payload):
    """The PlanLimits schema.

    a plan's counted limits, each a whole number or null for unlimited: `seats`, people
    in the organization, invitations still open included; `deployed_predictors`,
    predictors with an environment serving; `context_cells`, the cells a context may
    hold, its rows times its columns, which it must hold fewer than;
    `concurrent_requests`, predictions in flight at once; `fine_tuning_runs` and
    `experiment_runs`, runs queued or running at once; `experiments`, experiments kept;
    `open_uploads`, uploads open at once; `storage_bytes`, bytes of uploads and
    training data kept. A request past one is refused with 402 `plan_limit_reached`,
    its `param` the limit's key, and one past `concurrent_requests` with 429
    `concurrency_limit_reached`
    """

    seats: int | None
    deployed_predictors: int | None
    context_cells: int | None
    concurrent_requests: int | None
    fine_tuning_runs: int | None
    experiment_runs: int | None
    experiments: int | None
    open_uploads: int | None
    storage_bytes: int | None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("seats", "seats", True, _union(_integer, _null)),
        Field(
            "deployed_predictors",
            "deployed_predictors",
            True,
            _union(_integer, _null),
        ),
        Field("context_cells", "context_cells", True, _union(_integer, _null)),
        Field(
            "concurrent_requests",
            "concurrent_requests",
            True,
            _union(_integer, _null),
        ),
        Field("fine_tuning_runs", "fine_tuning_runs", True, _union(_integer, _null)),
        Field("experiment_runs", "experiment_runs", True, _union(_integer, _null)),
        Field("experiments", "experiments", True, _union(_integer, _null)),
        Field("open_uploads", "open_uploads", True, _union(_integer, _null)),
        Field("storage_bytes", "storage_bytes", True, _union(_integer, _null)),
    )


@dataclass(frozen=True, kw_only=True)
class PlanFeatures(Payload):
    """The PlanFeatures schema.

    what a plan includes: `training`, fine-tuning and the training store's uploads and
    synthetic batches that feed it; `retrieval`; `licensed_models`; `audit_logs`, the
    organization's audit log; `hipaa`; where its calls queue (`priority`); and its
    support (`support`). A request for a feature the plan does not include is refused
    with 402 `plan_required`, its `param` the feature's key
    """

    training: bool
    retrieval: bool
    licensed_models: bool
    audit_logs: bool
    hipaa: bool
    priority: Literal["standard", "prioritized", "dedicated"]
    support: Literal["community", "private"]

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("training", "training", True, _boolean),
        Field("retrieval", "retrieval", True, _boolean),
        Field("licensed_models", "licensed_models", True, _boolean),
        Field("audit_logs", "audit_logs", True, _boolean),
        Field("hipaa", "hipaa", True, _boolean),
        Field(
            "priority",
            "priority",
            True,
            _literal("standard", "prioritized", "dedicated"),
        ),
        Field("support", "support", True, _literal("community", "private")),
    )


@dataclass(frozen=True, kw_only=True)
class PlanEntitlements(Payload):
    """The PlanEntitlements schema.

    what a workspace may do, its plan's limits and features with the workspace's own
    terms applied
    """

    limits: PlanLimits
    features: PlanFeatures

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("limits", "limits", True, _record(PlanLimits)),
        Field("features", "features", True, _record(PlanFeatures)),
    )


@dataclass(frozen=True, kw_only=True)
class PlanUsed(Payload):
    """What the workspace uses now of the limits it counts, by the limits' keys."""

    seats: int
    deployed_predictors: int
    concurrent_requests: int
    storage_bytes: int
    open_uploads: int

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("seats", "seats", True, _integer),
        Field("deployed_predictors", "deployed_predictors", True, _integer),
        Field("concurrent_requests", "concurrent_requests", True, _integer),
        Field("storage_bytes", "storage_bytes", True, _integer),
        Field("open_uploads", "open_uploads", True, _integer),
    )


@dataclass(frozen=True, kw_only=True)
class Payer(Payload):
    """The Payer schema."""

    workspace: str
    display_name: str

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("workspace", "workspace", True, _text),
        Field("display_name", "display_name", True, _text),
    )


@dataclass(frozen=True, kw_only=True)
class OrganizationPlan(Payload):
    """The OrganizationPlan schema.

    the organization's plan and this month's spend, in US dollars, as JSON numbers
    rounded to 6 decimals: `period` is the calendar month (UTC), `included_usd` the
    usage it includes, `spent_usd` the usage so far, and `available_usd` what may still
    be spent before requests are refused with 402 `spend_limit_reached` (null where
    nothing caps it). `upgrade_url` is the console's billing page
    """

    plan: Plan
    plan_name: str
    period: str
    included_usd: float
    spent_usd: float
    available_usd: float | None
    entitlements: PlanEntitlements
    used: PlanUsed
    upgrade_url: str
    billed_by: Payer | None = None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("plan", "plan", True, _decode_Plan),
        Field("plan_name", "plan_name", True, _text),
        Field("period", "period", True, _pattern("^\\d{4}-\\d{2}$")),
        Field("included_usd", "included_usd", True, _number),
        Field("spent_usd", "spent_usd", True, _number),
        Field("available_usd", "available_usd", True, _union(_number, _null)),
        Field("entitlements", "entitlements", True, _record(PlanEntitlements)),
        Field("used", "used", True, _record(PlanUsed)),
        Field("upgrade_url", "upgrade_url", True, _text),
        Field("billed_by", "billed_by", False, _union(_record(Payer), _null)),
    )


@dataclass(frozen=True, kw_only=True)
class OrganizationPlanReply(Payload):
    """The OrganizationPlanReply schema."""

    api_version: Literal["gf/v1"] = "gf/v1"
    request_id: str
    resource: Resource
    result: OrganizationPlan
    project: Name | None = None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("api_version", "api_version", True, _literal("gf/v1")),
        Field("project", "project", False, _decode_Name),
        Field("request_id", "request_id", True, _pattern("^[\\x20-\\x7e]+$")),
        Field("resource", "resource", True, _record(Resource)),
        Field("result", "result", True, _record(OrganizationPlan)),
    )


@dataclass(frozen=True, kw_only=True)
class PricePlan(Payload):
    """The PricePlan schema.

    one plan's terms: its monthly price (null for one priced by contract), the usage
    each calendar month (UTC) includes, which does not roll over, whether usage past it
    is billed as it goes (`overage`) and up to how far past it (`overage_cap_usd`, null
    uncapped), whether the console subscribes an organization to it on its own
    (`self_serve`), and its limits and features
    """

    plan: Plan
    name: str
    monthly_usd: Dollars | None
    included_usd: Dollars
    overage: bool
    overage_cap_usd: Dollars | None
    self_serve: bool
    limits: PlanLimits
    features: PlanFeatures

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("plan", "plan", True, _decode_Plan),
        Field("name", "name", True, _text),
        Field("monthly_usd", "monthly_usd", True, _union(_decode_Dollars, _null)),
        Field("included_usd", "included_usd", True, _decode_Dollars),
        Field("overage", "overage", True, _boolean),
        Field(
            "overage_cap_usd",
            "overage_cap_usd",
            True,
            _union(_decode_Dollars, _null),
        ),
        Field("self_serve", "self_serve", True, _boolean),
        Field("limits", "limits", True, _record(PlanLimits)),
        Field("features", "features", True, _record(PlanFeatures)),
    )


@dataclass(frozen=True, kw_only=True)
class PriceModel(Payload):
    """The PriceModel schema.

    one model's prices, in US dollars per million cells, by its key in the price book,
    the catalog name less its task: `fresh` context the engine encodes, `cached`
    context it reads already encoded, `queries` and fine-tuning (`train`). A fine-tune
    is priced as its base
    """

    model: str
    name: str
    fresh: Dollars
    cached: Dollars
    queries: Dollars
    train: Dollars

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("model", "model", True, _text),
        Field("name", "name", True, _text),
        Field("fresh", "fresh", True, _decode_Dollars),
        Field("cached", "cached", True, _decode_Dollars),
        Field("queries", "queries", True, _decode_Dollars),
        Field("train", "train", True, _decode_Dollars),
    )


@dataclass(frozen=True, kw_only=True)
class Pricing(Payload):
    """The Pricing schema.

    the live price book's public terms, its plans, the models it lists and storage's
    dollars per gigabyte-month
    """

    plans: tuple[PricePlan, ...]
    models: tuple[PriceModel, ...]
    storage_gb_month: Dollars

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("plans", "plans", True, _items(_record(PricePlan))),
        Field("models", "models", True, _items(_record(PriceModel))),
        Field("storage_gb_month", "storage_gb_month", True, _decode_Dollars),
    )


@dataclass(frozen=True, kw_only=True)
class Sso(Payload):
    """The Sso schema."""

    organization: Name
    providers: tuple[Literal["google", "microsoft", "github"], ...]
    enabled: Literal[True] = True
    configured: bool
    membership_required: Literal[True] = True

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("organization", "organization", True, _decode_Name),
        Field(
            "providers",
            "providers",
            True,
            _items(_literal("google", "microsoft", "github")),
        ),
        Field("enabled", "enabled", True, _literal(True)),
        Field("configured", "configured", True, _boolean),
        Field("membership_required", "membership_required", True, _literal(True)),
    )


@dataclass(frozen=True, kw_only=True)
class SsoReply(Payload):
    """The SsoReply schema."""

    api_version: Literal["gf/v1"] = "gf/v1"
    request_id: str
    resource: Resource
    result: Sso
    project: Name | None = None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("api_version", "api_version", True, _literal("gf/v1")),
        Field("project", "project", False, _decode_Name),
        Field("request_id", "request_id", True, _pattern("^[\\x20-\\x7e]+$")),
        Field("resource", "resource", True, _record(Resource)),
        Field("result", "result", True, _record(Sso)),
    )


@dataclass(frozen=True, kw_only=True)
class SsoConfigure(Payload):
    """The SsoConfigure schema."""

    enabled: bool

    FIELDS: ClassVar[tuple[Field, ...]] = (Field("enabled", "enabled", True, _boolean),)


@dataclass(frozen=True, kw_only=True)
class SsoConfigureRequest(Payload):
    """The SsoConfigureRequest schema."""

    api_version: Literal["gf/v1"] = "gf/v1"
    request_id: str
    resource: Resource
    payload: SsoConfigure
    project: Name | None = None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("api_version", "api_version", True, _literal("gf/v1")),
        Field("project", "project", False, _decode_Name),
        Field("request_id", "request_id", True, _pattern("^[\\x20-\\x7e]+$")),
        Field("resource", "resource", True, _record(Resource)),
        Field("payload", "payload", True, _record(SsoConfigure)),
    )


@dataclass(frozen=True, kw_only=True)
class AuditEvent(Payload):
    """The AuditEvent schema."""

    sequence: int
    at: float
    actor: str
    project: Name
    action: str
    target: str
    outcome: str

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("sequence", "sequence", True, _integer),
        Field("at", "at", True, _number),
        Field("actor", "actor", True, _text),
        Field("project", "project", True, _decode_Name),
        Field("action", "action", True, _text),
        Field("target", "target", True, _text),
        Field("outcome", "outcome", True, _text),
    )


@dataclass(frozen=True, kw_only=True)
class AuditLog(Payload):
    """The AuditLog schema."""

    events: tuple[AuditEvent, ...]

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("events", "events", True, _items(_record(AuditEvent))),
    )


@dataclass(frozen=True, kw_only=True)
class AuditLogReply(Payload):
    """The AuditLogReply schema."""

    api_version: Literal["gf/v1"] = "gf/v1"
    request_id: str
    resource: Resource
    result: AuditLog
    project: Name | None = None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("api_version", "api_version", True, _literal("gf/v1")),
        Field("project", "project", False, _decode_Name),
        Field("request_id", "request_id", True, _pattern("^[\\x20-\\x7e]+$")),
        Field("resource", "resource", True, _record(Resource)),
        Field("result", "result", True, _record(AuditLog)),
    )


@dataclass(frozen=True, kw_only=True)
class DeviceLoginStart(Payload):
    """The DeviceLoginStart schema."""

    machine: str
    client: Literal["cli", "notebook"]

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("machine", "machine", True, _text),
        Field("client", "client", True, _literal("cli", "notebook")),
    )


@dataclass(frozen=True, kw_only=True)
class DeviceLoginGrant(Payload):
    """The DeviceLoginGrant schema."""

    device_code: str
    user_code: str
    verification_uri: str
    verification_uri_complete: str
    expires_in: int
    interval: int

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field(
            "device_code",
            "device_code",
            True,
            _pattern("^gf_dc_[A-Za-z0-9_-]{43}$"),
        ),
        Field("user_code", "user_code", True, _pattern("^[A-Z0-9]{4}-[A-Z0-9]{4}$")),
        Field("verification_uri", "verification_uri", True, _text),
        Field("verification_uri_complete", "verification_uri_complete", True, _text),
        Field("expires_in", "expires_in", True, _integer),
        Field("interval", "interval", True, _integer),
    )


@dataclass(frozen=True, kw_only=True)
class DeviceLoginPoll(Payload):
    """The DeviceLoginPoll schema."""

    device_code: str

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field(
            "device_code",
            "device_code",
            True,
            _pattern("^gf_dc_[A-Za-z0-9_-]{43}$"),
        ),
    )


@dataclass(frozen=True, kw_only=True)
class DeviceLoginToken(Payload):
    """The DeviceLoginToken schema."""

    access_token: str
    token_type: Literal["bearer"] = "bearer"
    expires_at: float | None
    key: KeyIdentity
    email: str
    organization: OrganizationIdentity
    workspace: WorkspaceIdentity
    project: Name
    url: str

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("access_token", "access_token", True, _text),
        Field("token_type", "token_type", True, _literal("bearer")),
        Field("expires_at", "expires_at", True, _union(_number, _null)),
        Field("key", "key", True, _record(KeyIdentity)),
        Field("email", "email", True, _text),
        Field("organization", "organization", True, _record(OrganizationIdentity)),
        Field("workspace", "workspace", True, _record(WorkspaceIdentity)),
        Field("project", "project", True, _decode_Name),
        Field("url", "url", True, _text),
    )


@dataclass(frozen=True, kw_only=True)
class LoginErrorReply(Payload):
    """Why a device login cannot go on, outside the envelope as the login is.

    `reason` says which: `authorization_pending` (`Unauthorized`, poll again),
    `slow_down` (`ValidationError`, poll less often), `expired_token` and
    `access_denied` (`Unauthorized`, start again) or `rate_limited`
    (`CapacityExceeded`).
    """

    error: Error

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("error", "error", True, _record(Error)),
    )


WorkspaceRole = Literal["admin", "member"]
_decode_WorkspaceRole: Decoder = _literal("admin", "member")


GrantableRole = Literal["member", "admin"]
_decode_GrantableRole: Decoder = _literal("member", "admin")


JoinRequestId = str
_decode_JoinRequestId: Decoder = _pattern("^jr-[0-9a-f]{16}$")


InvitationId = str
_decode_InvitationId: Decoder = _pattern("^inv-[0-9a-f]{16}$")


WaitlistId = str
_decode_WaitlistId: Decoder = _pattern("^wl-[0-9a-f]{16}$")


WorkspaceName = str
_decode_WorkspaceName: Decoder = _text


UserCode = str
_decode_UserCode: Decoder = _text


@dataclass(frozen=True, kw_only=True)
class WorkspaceSummary(Payload):
    """A workspace the caller belongs to: its role there and the projects it may use."""

    workspace: Name
    display_name: str
    role: WorkspaceRole | None
    admin: bool
    default_project: Name | None
    projects: tuple[Name, ...]

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("workspace", "workspace", True, _decode_Name),
        Field("display_name", "display_name", True, _text),
        Field("role", "role", True, _union(_decode_WorkspaceRole, _null)),
        Field("admin", "admin", True, _boolean),
        Field("default_project", "default_project", True, _union(_decode_Name, _null)),
        Field("projects", "projects", True, _items(_decode_Name)),
    )


@dataclass(frozen=True, kw_only=True)
class WorkspaceDetails(Payload):
    """The WorkspaceDetails schema.

    a workspace as `workspaces.get` reads it: its summary, its organization and when it
    was made. Its fields are listed whole, as `WorkspaceSummary` allows no other
    fields.
    """

    workspace: Name
    display_name: str
    role: WorkspaceRole | None
    admin: bool
    default_project: Name | None
    projects: tuple[Name, ...]
    organization: Name
    created_at: float

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("workspace", "workspace", True, _decode_Name),
        Field("display_name", "display_name", True, _text),
        Field("role", "role", True, _union(_decode_WorkspaceRole, _null)),
        Field("admin", "admin", True, _boolean),
        Field("default_project", "default_project", True, _union(_decode_Name, _null)),
        Field("projects", "projects", True, _items(_decode_Name)),
        Field("organization", "organization", True, _decode_Name),
        Field("created_at", "created_at", True, _number),
    )


@dataclass(frozen=True, kw_only=True)
class JoinRequest(Payload):
    """A request to join a workspace, as the person who asked sees it."""

    id: JoinRequestId
    workspace: Name
    display_name: str
    state: Literal["pending", "approved", "denied", "cancelled"]
    created_at: float
    decided_at: float | None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("id", "id", True, _decode_JoinRequestId),
        Field("workspace", "workspace", True, _decode_Name),
        Field("display_name", "display_name", True, _text),
        Field(
            "state",
            "state",
            True,
            _literal("pending", "approved", "denied", "cancelled"),
        ),
        Field("created_at", "created_at", True, _number),
        Field("decided_at", "decided_at", True, _union(_number, _null)),
    )


@dataclass(frozen=True, kw_only=True)
class JoinRequestAdmin(Payload):
    """A request to join a workspace, as its admins see it."""

    id: JoinRequestId
    workspace: Name
    subject: str
    email: str
    name: str | None
    domain: str
    state: Literal["pending", "approved", "denied", "cancelled"]
    role: WorkspaceRole | None
    created_at: float
    decided_at: float | None
    decided_by: str | None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("id", "id", True, _decode_JoinRequestId),
        Field("workspace", "workspace", True, _decode_Name),
        Field("subject", "subject", True, _text),
        Field("email", "email", True, _text),
        Field("name", "name", True, _union(_text, _null)),
        Field("domain", "domain", True, _text),
        Field(
            "state",
            "state",
            True,
            _literal("pending", "approved", "denied", "cancelled"),
        ),
        Field("role", "role", True, _union(_decode_WorkspaceRole, _null)),
        Field("created_at", "created_at", True, _number),
        Field("decided_at", "decided_at", True, _union(_number, _null)),
        Field("decided_by", "decided_by", True, _union(_text, _null)),
    )


@dataclass(frozen=True, kw_only=True)
class OnboardingProfile(Payload):
    """The signed-in person's verified email, all null until they sign in again."""

    email: str | None
    email_domain: str | None
    display_name: str | None
    personal_domain: bool | None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("email", "email", True, _union(_text, _null)),
        Field("email_domain", "email_domain", True, _union(_text, _null)),
        Field("display_name", "display_name", True, _union(_text, _null)),
        Field("personal_domain", "personal_domain", True, _union(_boolean, _null)),
    )


@dataclass(frozen=True, kw_only=True)
class DiscoveredWorkspace(Payload):
    """A workspace the person's email domain may ask to join."""

    workspace: Name
    display_name: str
    domain: str
    request: JoinRequest | None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("workspace", "workspace", True, _decode_Name),
        Field("display_name", "display_name", True, _text),
        Field("domain", "domain", True, _text),
        Field("request", "request", True, _union(_record(JoinRequest), _null)),
    )


@dataclass(frozen=True, kw_only=True)
class SignupSuggestion(Payload):
    """The SignupSuggestion schema.

    the organization that claimed the person's email domain; `joins` is `now` with
    auto-join on and a managed sign-in, else `request`
    """

    workspace: Name
    display_name: str
    domain: str
    joins: Literal["now", "request"]

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("workspace", "workspace", True, _decode_Name),
        Field("display_name", "display_name", True, _text),
        Field("domain", "domain", True, _text),
        Field("joins", "joins", True, _literal("now", "request")),
    )


SignupJobRole = str
_decode_SignupJobRole: Decoder = _pattern("^[a-z][a-z0-9_]{0,40}$")


SignupUseCase = str
_decode_SignupUseCase: Decoder = _pattern("^[a-z][a-z0-9_]{0,40}$")


SignupSource = str
_decode_SignupSource: Decoder = _pattern("^[a-z][a-z0-9_]{0,40}$")


@dataclass(frozen=True, kw_only=True)
class SignupAnswers(Payload):
    """What the person answered on the signup form."""

    display_name: str | None
    job_role: SignupJobRole | None
    company: str | None
    organization: str | None
    use_cases: tuple[SignupUseCase, ...]
    use_case_other: str | None
    heard_from: SignupSource | None
    org_choice: Literal["create", "join", "request", "personal", "invited"] | None
    sign_in_class: Literal["managed", "verified", "personal"]

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("display_name", "display_name", True, _union(_text, _null)),
        Field("job_role", "job_role", True, _union(_decode_SignupJobRole, _null)),
        Field("company", "company", True, _union(_text, _null)),
        Field("organization", "organization", True, _union(_text, _null)),
        Field("use_cases", "use_cases", True, _items(_decode_SignupUseCase)),
        Field("use_case_other", "use_case_other", True, _union(_text, _null)),
        Field("heard_from", "heard_from", True, _union(_decode_SignupSource, _null)),
        Field(
            "org_choice",
            "org_choice",
            True,
            _union(_literal("create", "join", "request", "personal", "invited"), _null),
        ),
        Field(
            "sign_in_class",
            "sign_in_class",
            True,
            _literal("managed", "verified", "personal"),
        ),
    )


@dataclass(frozen=True, kw_only=True)
class SignupChoice(Payload):
    """The SignupChoice schema."""

    value: str
    label: str

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("value", "value", True, _pattern("^[a-z][a-z0-9_]{0,40}$")),
        Field("label", "label", True, _text),
    )


@dataclass(frozen=True, kw_only=True)
class SignupChoices(Payload):
    """The SignupChoices schema.

    the signup form's fixed choices, each list in the order the form shows it; the
    plane refuses any other value
    """

    job_roles: tuple[SignupChoice, ...]
    use_cases: tuple[SignupChoice, ...]
    heard_from: tuple[SignupChoice, ...]

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("job_roles", "job_roles", True, _items(_record(SignupChoice))),
        Field("use_cases", "use_cases", True, _items(_record(SignupChoice))),
        Field("heard_from", "heard_from", True, _items(_record(SignupChoice))),
    )


@dataclass(frozen=True, kw_only=True)
class Onboarding(Payload):
    """The Onboarding schema.

    where a signed-in person stands: their workspaces, those their domain may join, and
    whether they may create one
    """

    step: Literal["form", "waitlist", "request", "approved", "member", "reauthenticate"]
    sign_in_class: Literal["managed", "verified", "personal"] | None
    suggestion: SignupSuggestion | None
    answers: SignupAnswers | None
    suggested_name: str | None
    state: Literal["member", "onboarding", "reauthentication_required"]
    profile: OnboardingProfile
    workspaces: tuple[WorkspaceSummary, ...]
    discovered: tuple[DiscoveredWorkspace, ...]
    requests: tuple[JoinRequest, ...]
    can_create_workspace: bool
    signup: Literal["open", "waitlist", "pending"]
    workspace_name: str | None
    sign_in_url: str
    choices: SignupChoices | None = None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field(
            "step",
            "step",
            True,
            _literal(
                "form",
                "waitlist",
                "request",
                "approved",
                "member",
                "reauthenticate",
            ),
        ),
        Field(
            "sign_in_class",
            "sign_in_class",
            True,
            _union(_literal("managed", "verified", "personal"), _null),
        ),
        Field(
            "suggestion",
            "suggestion",
            True,
            _union(_record(SignupSuggestion), _null),
        ),
        Field("answers", "answers", True, _union(_record(SignupAnswers), _null)),
        Field("suggested_name", "suggested_name", True, _union(_text, _null)),
        Field("choices", "choices", False, _record(SignupChoices)),
        Field(
            "state",
            "state",
            True,
            _literal("member", "onboarding", "reauthentication_required"),
        ),
        Field("profile", "profile", True, _record(OnboardingProfile)),
        Field("workspaces", "workspaces", True, _items(_record(WorkspaceSummary))),
        Field("discovered", "discovered", True, _items(_record(DiscoveredWorkspace))),
        Field("requests", "requests", True, _items(_record(JoinRequest))),
        Field("can_create_workspace", "can_create_workspace", True, _boolean),
        Field("signup", "signup", True, _literal("open", "waitlist", "pending")),
        Field("workspace_name", "workspace_name", True, _union(_text, _null)),
        Field("sign_in_url", "sign_in_url", True, _text),
    )


@dataclass(frozen=True, kw_only=True)
class SignupSubmit(Payload):
    """The SignupSubmit schema.

    the signup form; one of `join`, `organization` or `invitation`, none for a personal
    email address; `{}` carries out an approved signup
    """

    display_name: str | None = None
    job_role: SignupJobRole | None = None
    company: str | None = None
    join: Name | None = None
    organization: WorkspaceName | None = None
    invitation: str | None = None
    use_cases: tuple[SignupUseCase, ...] | None = None
    use_case_other: str | None = None
    heard_from: SignupSource | None = None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("display_name", "display_name", False, _text),
        Field("job_role", "job_role", False, _decode_SignupJobRole),
        Field("company", "company", False, _text),
        Field("join", "join", False, _decode_Name),
        Field("organization", "organization", False, _decode_WorkspaceName),
        Field("invitation", "invitation", False, _text),
        Field("use_cases", "use_cases", False, _items(_decode_SignupUseCase)),
        Field("use_case_other", "use_case_other", False, _text),
        Field("heard_from", "heard_from", False, _decode_SignupSource),
    )


@dataclass(frozen=True, kw_only=True)
class WorkspaceList(Payload):
    """The WorkspaceList schema."""

    workspaces: tuple[WorkspaceSummary, ...]

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("workspaces", "workspaces", True, _items(_record(WorkspaceSummary))),
    )


@dataclass(frozen=True, kw_only=True)
class WorkspaceCreate(Payload):
    """The WorkspaceCreate schema."""

    display_name: WorkspaceName

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("display_name", "display_name", True, _decode_WorkspaceName),
    )


@dataclass(frozen=True, kw_only=True)
class WorkspaceCreated(Payload):
    """`created` is false when the request id already made this workspace."""

    workspace: WorkspaceSummary
    organization: Name
    created: bool

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("workspace", "workspace", True, _record(WorkspaceSummary)),
        Field("organization", "organization", True, _decode_Name),
        Field("created", "created", True, _boolean),
    )


@dataclass(frozen=True, kw_only=True)
class WorkspaceRef(Payload):
    """The WorkspaceRef schema."""

    workspace: Name

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("workspace", "workspace", True, _decode_Name),
    )


@dataclass(frozen=True, kw_only=True)
class WorkspaceRename(Payload):
    """The WorkspaceRename schema.

    `workspace` is required on the deprecated `/v1/workspaces/{workspace}` routes, and
    left out on `/v1/organization`, which acts on the caller's own
    """

    display_name: WorkspaceName
    workspace: Name | None = None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("workspace", "workspace", False, _decode_Name),
        Field("display_name", "display_name", True, _decode_WorkspaceName),
    )


@dataclass(frozen=True, kw_only=True)
class WorkspaceJoin(Payload):
    """The WorkspaceJoin schema.

    `workspace` is set once the caller is a member, `request` while a join request is
    pending or was denied lately
    """

    status: Literal["already_member", "pending", "denied"]
    workspace: WorkspaceSummary | None
    request: JoinRequest | None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field(
            "status",
            "status",
            True,
            _literal("already_member", "pending", "denied"),
        ),
        Field("workspace", "workspace", True, _union(_record(WorkspaceSummary), _null)),
        Field("request", "request", True, _union(_record(JoinRequest), _null)),
    )


@dataclass(frozen=True, kw_only=True)
class WorkspaceMember(Payload):
    """One membership in the workspace, its organizations or projects."""

    issuer: str
    subject: str
    email: str | None
    name: str | None
    scope_kind: Literal["account", "organization", "project"]
    scope_id: str
    role: WorkspaceRole

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("issuer", "issuer", True, _text),
        Field("subject", "subject", True, _text),
        Field("email", "email", True, _union(_text, _null)),
        Field("name", "name", True, _union(_text, _null)),
        Field(
            "scope_kind",
            "scope_kind",
            True,
            _literal("account", "organization", "project"),
        ),
        Field("scope_id", "scope_id", True, _text),
        Field("role", "role", True, _decode_WorkspaceRole),
    )


@dataclass(frozen=True, kw_only=True)
class WorkspaceMemberList(Payload):
    """The WorkspaceMemberList schema."""

    members: tuple[WorkspaceMember, ...]

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("members", "members", True, _items(_record(WorkspaceMember))),
    )


@dataclass(frozen=True, kw_only=True)
class MemberRoleChange(Payload):
    """The MemberRoleChange schema.

    `workspace` is required on the deprecated `/v1/workspaces/{workspace}` routes, and
    left out on `/v1/organization`, which acts on the caller's own
    """

    issuer: str
    subject: str
    role: GrantableRole
    workspace: Name | None = None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("workspace", "workspace", False, _decode_Name),
        Field("issuer", "issuer", True, _text),
        Field("subject", "subject", True, _text),
        Field("role", "role", True, _decode_GrantableRole),
    )


@dataclass(frozen=True, kw_only=True)
class MemberRole(Payload):
    """The MemberRole schema."""

    issuer: str
    subject: str
    role: WorkspaceRole

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("issuer", "issuer", True, _text),
        Field("subject", "subject", True, _text),
        Field("role", "role", True, _decode_WorkspaceRole),
    )


@dataclass(frozen=True, kw_only=True)
class MemberRoleChanged(Payload):
    """The MemberRoleChanged schema."""

    member: MemberRole

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("member", "member", True, _record(MemberRole)),
    )


@dataclass(frozen=True, kw_only=True)
class MemberRemove(Payload):
    """The MemberRemove schema.

    `workspace` is required on the deprecated `/v1/workspaces/{workspace}` routes, and
    left out on `/v1/organization`, which acts on the caller's own
    """

    issuer: str
    subject: str
    workspace: Name | None = None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("workspace", "workspace", False, _decode_Name),
        Field("issuer", "issuer", True, _text),
        Field("subject", "subject", True, _text),
    )


@dataclass(frozen=True, kw_only=True)
class MemberGone(Payload):
    """The MemberGone schema."""

    issuer: str
    subject: str
    removed: Literal[True] = True

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("issuer", "issuer", True, _text),
        Field("subject", "subject", True, _text),
        Field("removed", "removed", True, _literal(True)),
    )


@dataclass(frozen=True, kw_only=True)
class MemberRemoved(Payload):
    """The MemberRemoved schema."""

    member: MemberGone

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("member", "member", True, _record(MemberGone)),
    )


@dataclass(frozen=True, kw_only=True)
class Invitation(Payload):
    """An invitation to a workspace; `state` is `expired` once a pending one lapses."""

    id: InvitationId
    workspace: Name
    email: str
    role: WorkspaceRole
    state: Literal["pending", "expired", "accepted", "revoked"]
    created_at: float
    expires_at: float
    created_by: str
    accepted_at: float | None
    revoked_at: float | None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("id", "id", True, _decode_InvitationId),
        Field("workspace", "workspace", True, _decode_Name),
        Field("email", "email", True, _text),
        Field("role", "role", True, _decode_WorkspaceRole),
        Field(
            "state",
            "state",
            True,
            _literal("pending", "expired", "accepted", "revoked"),
        ),
        Field("created_at", "created_at", True, _number),
        Field("expires_at", "expires_at", True, _number),
        Field("created_by", "created_by", True, _text),
        Field("accepted_at", "accepted_at", True, _union(_number, _null)),
        Field("revoked_at", "revoked_at", True, _union(_number, _null)),
    )


@dataclass(frozen=True, kw_only=True)
class InvitationList(Payload):
    """The InvitationList schema."""

    invitations: tuple[Invitation, ...]

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("invitations", "invitations", True, _items(_record(Invitation))),
    )


@dataclass(frozen=True, kw_only=True)
class InvitationCreate(Payload):
    """`role` is `member` and `expires_in` a week unless given."""

    email: str
    workspace: Name | None = None
    role: GrantableRole | None = None
    expires_in: float | None = None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("workspace", "workspace", False, _decode_Name),
        Field("email", "email", True, _text),
        Field("role", "role", False, _decode_GrantableRole),
        Field("expires_in", "expires_in", False, _number),
    )


@dataclass(frozen=True, kw_only=True)
class InvitationCreated(Payload):
    """The InvitationCreated schema.

    `token` and `invitation_url` only when the server has no mailer and `delivery` is
    `link`; `replaces` names a pending invitation to the same email it revoked
    """

    invitation: Invitation
    delivery: Literal["email", "link"]
    replaces: InvitationId | None
    token: str | None = None
    invitation_url: str | None = None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("invitation", "invitation", True, _record(Invitation)),
        Field("delivery", "delivery", True, _literal("email", "link")),
        Field("replaces", "replaces", True, _union(_decode_InvitationId, _null)),
        Field("token", "token", False, _pattern("^gf_inv_[A-Za-z0-9_-]{43}$")),
        Field("invitation_url", "invitation_url", False, _text),
    )


@dataclass(frozen=True, kw_only=True)
class InvitationRevoke(Payload):
    """The InvitationRevoke schema.

    `workspace` is required on the deprecated `/v1/workspaces/{workspace}` routes, and
    left out on `/v1/organization`, which acts on the caller's own
    """

    id: InvitationId
    workspace: Name | None = None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("workspace", "workspace", False, _decode_Name),
        Field("id", "id", True, _decode_InvitationId),
    )


@dataclass(frozen=True, kw_only=True)
class InvitationView(Payload):
    """The InvitationView schema."""

    invitation: Invitation

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("invitation", "invitation", True, _record(Invitation)),
    )


@dataclass(frozen=True, kw_only=True)
class InvitationToken(Payload):
    """The token from the invitation link."""

    token: str

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("token", "token", True, _pattern("^gf_inv_[A-Za-z0-9_-]{43}$")),
    )


@dataclass(frozen=True, kw_only=True)
class InvitationPreview(Payload):
    """The InvitationPreview schema."""

    workspace: Name
    display_name: str
    role: WorkspaceRole
    expires_at: float

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("workspace", "workspace", True, _decode_Name),
        Field("display_name", "display_name", True, _text),
        Field("role", "role", True, _decode_WorkspaceRole),
        Field("expires_at", "expires_at", True, _number),
    )


@dataclass(frozen=True, kw_only=True)
class InvitationAccepted(Payload):
    """The InvitationAccepted schema."""

    status: Literal["joined", "already_member"]
    workspace: WorkspaceSummary

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("status", "status", True, _literal("joined", "already_member")),
        Field("workspace", "workspace", True, _record(WorkspaceSummary)),
    )


@dataclass(frozen=True, kw_only=True)
class JoinRequestRef(Payload):
    """The JoinRequestRef schema."""

    id: JoinRequestId

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("id", "id", True, _decode_JoinRequestId),
    )


@dataclass(frozen=True, kw_only=True)
class JoinRequestView(Payload):
    """The JoinRequestView schema."""

    request: JoinRequest

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("request", "request", True, _record(JoinRequest)),
    )


@dataclass(frozen=True, kw_only=True)
class JoinRequestList(Payload):
    """The JoinRequestList schema."""

    requests: tuple[JoinRequestAdmin, ...]

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("requests", "requests", True, _items(_record(JoinRequestAdmin))),
    )


@dataclass(frozen=True, kw_only=True)
class JoinRequestApprove(Payload):
    """`role` is `member` unless given."""

    id: JoinRequestId
    workspace: Name | None = None
    role: GrantableRole | None = None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("workspace", "workspace", False, _decode_Name),
        Field("id", "id", True, _decode_JoinRequestId),
        Field("role", "role", False, _decode_GrantableRole),
    )


@dataclass(frozen=True, kw_only=True)
class JoinRequestDeny(Payload):
    """The JoinRequestDeny schema.

    `workspace` is required on the deprecated `/v1/workspaces/{workspace}` routes, and
    left out on `/v1/organization`, which acts on the caller's own
    """

    id: JoinRequestId
    workspace: Name | None = None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("workspace", "workspace", False, _decode_Name),
        Field("id", "id", True, _decode_JoinRequestId),
    )


@dataclass(frozen=True, kw_only=True)
class WorkspaceMembership(Payload):
    """The WorkspaceMembership schema.

    the account membership an approval granted, or the one the person already held
    """

    issuer: str
    subject: str
    scope_kind: Literal["account"] = "account"
    scope_id: Name
    role: WorkspaceRole

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("issuer", "issuer", True, _text),
        Field("subject", "subject", True, _text),
        Field("scope_kind", "scope_kind", True, _literal("account")),
        Field("scope_id", "scope_id", True, _decode_Name),
        Field("role", "role", True, _decode_WorkspaceRole),
    )


@dataclass(frozen=True, kw_only=True)
class JoinRequestApproved(Payload):
    """The JoinRequestApproved schema."""

    request: JoinRequestAdmin
    membership: WorkspaceMembership

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("request", "request", True, _record(JoinRequestAdmin)),
        Field("membership", "membership", True, _record(WorkspaceMembership)),
    )


@dataclass(frozen=True, kw_only=True)
class JoinRequestDenied(Payload):
    """The JoinRequestDenied schema."""

    request: JoinRequestAdmin

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("request", "request", True, _record(JoinRequestAdmin)),
    )


@dataclass(frozen=True, kw_only=True)
class JoinDomain(Payload):
    """The JoinDomain schema.

    an email domain the organization claimed; with `auto_join`, a managed sign-in at it
    joins at once, else it asks an owner
    """

    workspace: Name
    domain: str
    enabled_by: str
    enabled_at: float
    auto_join: bool

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("workspace", "workspace", True, _decode_Name),
        Field("domain", "domain", True, _text),
        Field("enabled_by", "enabled_by", True, _text),
        Field("enabled_at", "enabled_at", True, _number),
        Field("auto_join", "auto_join", True, _boolean),
    )


@dataclass(frozen=True, kw_only=True)
class JoinDomainList(Payload):
    """The JoinDomainList schema.

    `email_domain` is the caller's own company domain, the one it may enable; null for
    a personal one
    """

    domains: tuple[JoinDomain, ...]
    email_domain: str | None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("domains", "domains", True, _items(_record(JoinDomain))),
        Field("email_domain", "email_domain", True, _union(_text, _null)),
    )


@dataclass(frozen=True, kw_only=True)
class JoinDomainConfigure(Payload):
    """The JoinDomainConfigure schema.

    enabling takes only the domain of the admin's own verified email; `auto_join` is on
    by default for a new claim and kept for an existing one
    """

    domain: str
    enabled: bool
    workspace: Name | None = None
    auto_join: bool | None = None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("workspace", "workspace", False, _decode_Name),
        Field("domain", "domain", True, _text),
        Field("enabled", "enabled", True, _boolean),
        Field("auto_join", "auto_join", False, _boolean),
    )


@dataclass(frozen=True, kw_only=True)
class JoinDomainConfigured(Payload):
    """The JoinDomainConfigured schema."""

    workspace: Name
    domain: str
    enabled: bool
    auto_join: bool

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("workspace", "workspace", True, _decode_Name),
        Field("domain", "domain", True, _text),
        Field("enabled", "enabled", True, _boolean),
        Field("auto_join", "auto_join", True, _boolean),
    )


@dataclass(frozen=True, kw_only=True)
class WaitlistJoin(Payload):
    """`display_name` is the workspace the person means to create."""

    display_name: WorkspaceName | None = None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("display_name", "display_name", False, _decode_WorkspaceName),
    )


@dataclass(frozen=True, kw_only=True)
class WaitlistStatus(Payload):
    """The WaitlistStatus schema."""

    status: Literal["approved", "pending"]
    message: str | None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("status", "status", True, _literal("approved", "pending")),
        Field("message", "message", True, _union(_text, _null)),
    )


@dataclass(frozen=True, kw_only=True)
class WaitlistEntry(Payload):
    """The WaitlistEntry schema.

    a waitlist sign-up; approving one from a company domain approves the whole domain
    """

    id: WaitlistId
    email: str
    display_name: str | None
    state: Literal["pending", "approved"]
    approves: Literal["person", "domain"]
    domain: str
    created_at: float
    decided_at: float | None
    workspace_name: str | None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("id", "id", True, _decode_WaitlistId),
        Field("email", "email", True, _text),
        Field("display_name", "display_name", True, _union(_text, _null)),
        Field("state", "state", True, _literal("pending", "approved")),
        Field("approves", "approves", True, _literal("person", "domain")),
        Field("domain", "domain", True, _text),
        Field("created_at", "created_at", True, _number),
        Field("decided_at", "decided_at", True, _union(_number, _null)),
        Field("workspace_name", "workspace_name", True, _union(_text, _null)),
    )


@dataclass(frozen=True, kw_only=True)
class WaitlistRef(Payload):
    """The WaitlistRef schema."""

    id: WaitlistId

    FIELDS: ClassVar[tuple[Field, ...]] = (Field("id", "id", True, _decode_WaitlistId),)


@dataclass(frozen=True, kw_only=True)
class WaitlistEntryView(Payload):
    """The WaitlistEntryView schema."""

    entry: WaitlistEntry

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("entry", "entry", True, _record(WaitlistEntry)),
    )


@dataclass(frozen=True, kw_only=True)
class DeviceLoginCode(Payload):
    """The DeviceLoginCode schema."""

    user_code: UserCode

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("user_code", "user_code", True, _decode_UserCode),
    )


@dataclass(frozen=True, kw_only=True)
class DeviceLoginWorkspace(Payload):
    """The DeviceLoginWorkspace schema."""

    workspace: Name
    display_name: str

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("workspace", "workspace", True, _decode_Name),
        Field("display_name", "display_name", True, _text),
    )


@dataclass(frozen=True, kw_only=True)
class DeviceLoginPreview(Payload):
    """The DeviceLoginPreview schema.

    what the sign-in page confirms: the machine and client asking ("Approve the CLI on
    maya-mbp", "Approve a notebook on maya-mbp") and the workspaces with a project the
    key may serve
    """

    user_code: str
    machine: str
    client: Literal["cli", "notebook"]
    expires_at: float
    email: str
    workspaces: tuple[DeviceLoginWorkspace, ...]

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field(
            "user_code",
            "user_code",
            True,
            _pattern("^[BCDFGHJKLMNPQRSTVWXZ]{4}-[BCDFGHJKLMNPQRSTVWXZ]{4}$"),
        ),
        Field("machine", "machine", True, _text),
        Field("client", "client", True, _literal("cli", "notebook")),
        Field("expires_at", "expires_at", True, _number),
        Field("email", "email", True, _text),
        Field("workspaces", "workspaces", True, _items(_record(DeviceLoginWorkspace))),
    )


@dataclass(frozen=True, kw_only=True)
class DeviceLoginApprove(Payload):
    """The DeviceLoginApprove schema."""

    user_code: UserCode
    workspace: Name

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("user_code", "user_code", True, _decode_UserCode),
        Field("workspace", "workspace", True, _decode_Name),
    )


@dataclass(frozen=True, kw_only=True)
class DeviceLoginGranted(Payload):
    """The DeviceLoginGranted schema."""

    id: Name
    display_name: str

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("id", "id", True, _decode_Name),
        Field("display_name", "display_name", True, _text),
    )


@dataclass(frozen=True, kw_only=True)
class DeviceLoginApproved(Payload):
    """The DeviceLoginApproved schema."""

    user_code: str
    state: Literal["approved"] = "approved"
    workspace: DeviceLoginGranted

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field(
            "user_code",
            "user_code",
            True,
            _pattern("^[BCDFGHJKLMNPQRSTVWXZ]{4}-[BCDFGHJKLMNPQRSTVWXZ]{4}$"),
        ),
        Field("state", "state", True, _literal("approved")),
        Field("workspace", "workspace", True, _record(DeviceLoginGranted)),
    )


@dataclass(frozen=True, kw_only=True)
class DeviceLoginDenied(Payload):
    """The DeviceLoginDenied schema."""

    user_code: str
    state: Literal["denied"] = "denied"

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field(
            "user_code",
            "user_code",
            True,
            _pattern("^[BCDFGHJKLMNPQRSTVWXZ]{4}-[BCDFGHJKLMNPQRSTVWXZ]{4}$"),
        ),
        Field("state", "state", True, _literal("denied")),
    )


@dataclass(frozen=True, kw_only=True)
class DeviceLoginApproveRequest(Payload):
    """The DeviceLoginApproveRequest schema."""

    api_version: Literal["gf/v1"] = "gf/v1"
    request_id: str
    resource: Resource
    payload: DeviceLoginApprove
    project: Name | None = None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("api_version", "api_version", True, _literal("gf/v1")),
        Field("project", "project", False, _decode_Name),
        Field("request_id", "request_id", True, _pattern("^[\\x20-\\x7e]+$")),
        Field("resource", "resource", True, _record(Resource)),
        Field("payload", "payload", True, _record(DeviceLoginApprove)),
    )


@dataclass(frozen=True, kw_only=True)
class DeviceLoginCodeRequest(Payload):
    """The DeviceLoginCodeRequest schema."""

    api_version: Literal["gf/v1"] = "gf/v1"
    request_id: str
    resource: Resource
    payload: DeviceLoginCode
    project: Name | None = None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("api_version", "api_version", True, _literal("gf/v1")),
        Field("project", "project", False, _decode_Name),
        Field("request_id", "request_id", True, _pattern("^[\\x20-\\x7e]+$")),
        Field("resource", "resource", True, _record(Resource)),
        Field("payload", "payload", True, _record(DeviceLoginCode)),
    )


@dataclass(frozen=True, kw_only=True)
class InvitationCreateRequest(Payload):
    """The InvitationCreateRequest schema."""

    api_version: Literal["gf/v1"] = "gf/v1"
    request_id: str
    resource: Resource
    payload: InvitationCreate
    project: Name | None = None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("api_version", "api_version", True, _literal("gf/v1")),
        Field("project", "project", False, _decode_Name),
        Field("request_id", "request_id", True, _pattern("^[\\x20-\\x7e]+$")),
        Field("resource", "resource", True, _record(Resource)),
        Field("payload", "payload", True, _record(InvitationCreate)),
    )


@dataclass(frozen=True, kw_only=True)
class InvitationRevokeRequest(Payload):
    """The InvitationRevokeRequest schema."""

    api_version: Literal["gf/v1"] = "gf/v1"
    request_id: str
    resource: Resource
    payload: InvitationRevoke
    project: Name | None = None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("api_version", "api_version", True, _literal("gf/v1")),
        Field("project", "project", False, _decode_Name),
        Field("request_id", "request_id", True, _pattern("^[\\x20-\\x7e]+$")),
        Field("resource", "resource", True, _record(Resource)),
        Field("payload", "payload", True, _record(InvitationRevoke)),
    )


@dataclass(frozen=True, kw_only=True)
class InvitationTokenRequest(Payload):
    """The InvitationTokenRequest schema."""

    api_version: Literal["gf/v1"] = "gf/v1"
    request_id: str
    resource: Resource
    payload: InvitationToken
    project: Name | None = None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("api_version", "api_version", True, _literal("gf/v1")),
        Field("project", "project", False, _decode_Name),
        Field("request_id", "request_id", True, _pattern("^[\\x20-\\x7e]+$")),
        Field("resource", "resource", True, _record(Resource)),
        Field("payload", "payload", True, _record(InvitationToken)),
    )


@dataclass(frozen=True, kw_only=True)
class JoinDomainConfigureRequest(Payload):
    """The JoinDomainConfigureRequest schema."""

    api_version: Literal["gf/v1"] = "gf/v1"
    request_id: str
    resource: Resource
    payload: JoinDomainConfigure
    project: Name | None = None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("api_version", "api_version", True, _literal("gf/v1")),
        Field("project", "project", False, _decode_Name),
        Field("request_id", "request_id", True, _pattern("^[\\x20-\\x7e]+$")),
        Field("resource", "resource", True, _record(Resource)),
        Field("payload", "payload", True, _record(JoinDomainConfigure)),
    )


@dataclass(frozen=True, kw_only=True)
class JoinRequestApproveRequest(Payload):
    """The JoinRequestApproveRequest schema."""

    api_version: Literal["gf/v1"] = "gf/v1"
    request_id: str
    resource: Resource
    payload: JoinRequestApprove
    project: Name | None = None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("api_version", "api_version", True, _literal("gf/v1")),
        Field("project", "project", False, _decode_Name),
        Field("request_id", "request_id", True, _pattern("^[\\x20-\\x7e]+$")),
        Field("resource", "resource", True, _record(Resource)),
        Field("payload", "payload", True, _record(JoinRequestApprove)),
    )


@dataclass(frozen=True, kw_only=True)
class JoinRequestDenyRequest(Payload):
    """The JoinRequestDenyRequest schema."""

    api_version: Literal["gf/v1"] = "gf/v1"
    request_id: str
    resource: Resource
    payload: JoinRequestDeny
    project: Name | None = None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("api_version", "api_version", True, _literal("gf/v1")),
        Field("project", "project", False, _decode_Name),
        Field("request_id", "request_id", True, _pattern("^[\\x20-\\x7e]+$")),
        Field("resource", "resource", True, _record(Resource)),
        Field("payload", "payload", True, _record(JoinRequestDeny)),
    )


@dataclass(frozen=True, kw_only=True)
class JoinRequestRefRequest(Payload):
    """The JoinRequestRefRequest schema."""

    api_version: Literal["gf/v1"] = "gf/v1"
    request_id: str
    resource: Resource
    payload: JoinRequestRef
    project: Name | None = None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("api_version", "api_version", True, _literal("gf/v1")),
        Field("project", "project", False, _decode_Name),
        Field("request_id", "request_id", True, _pattern("^[\\x20-\\x7e]+$")),
        Field("resource", "resource", True, _record(Resource)),
        Field("payload", "payload", True, _record(JoinRequestRef)),
    )


@dataclass(frozen=True, kw_only=True)
class MemberRemoveRequest(Payload):
    """The MemberRemoveRequest schema."""

    api_version: Literal["gf/v1"] = "gf/v1"
    request_id: str
    resource: Resource
    payload: MemberRemove
    project: Name | None = None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("api_version", "api_version", True, _literal("gf/v1")),
        Field("project", "project", False, _decode_Name),
        Field("request_id", "request_id", True, _pattern("^[\\x20-\\x7e]+$")),
        Field("resource", "resource", True, _record(Resource)),
        Field("payload", "payload", True, _record(MemberRemove)),
    )


@dataclass(frozen=True, kw_only=True)
class MemberRoleChangeRequest(Payload):
    """The MemberRoleChangeRequest schema."""

    api_version: Literal["gf/v1"] = "gf/v1"
    request_id: str
    resource: Resource
    payload: MemberRoleChange
    project: Name | None = None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("api_version", "api_version", True, _literal("gf/v1")),
        Field("project", "project", False, _decode_Name),
        Field("request_id", "request_id", True, _pattern("^[\\x20-\\x7e]+$")),
        Field("resource", "resource", True, _record(Resource)),
        Field("payload", "payload", True, _record(MemberRoleChange)),
    )


@dataclass(frozen=True, kw_only=True)
class WaitlistJoinRequest(Payload):
    """The WaitlistJoinRequest schema."""

    api_version: Literal["gf/v1"] = "gf/v1"
    request_id: str
    resource: Resource
    payload: WaitlistJoin
    project: Name | None = None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("api_version", "api_version", True, _literal("gf/v1")),
        Field("project", "project", False, _decode_Name),
        Field("request_id", "request_id", True, _pattern("^[\\x20-\\x7e]+$")),
        Field("resource", "resource", True, _record(Resource)),
        Field("payload", "payload", True, _record(WaitlistJoin)),
    )


@dataclass(frozen=True, kw_only=True)
class SignupSubmitRequest(Payload):
    """The SignupSubmitRequest schema."""

    api_version: Literal["gf/v1"] = "gf/v1"
    request_id: str
    resource: Resource
    payload: SignupSubmit
    project: Name | None = None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("api_version", "api_version", True, _literal("gf/v1")),
        Field("project", "project", False, _decode_Name),
        Field("request_id", "request_id", True, _pattern("^[\\x20-\\x7e]+$")),
        Field("resource", "resource", True, _record(Resource)),
        Field("payload", "payload", True, _record(SignupSubmit)),
    )


@dataclass(frozen=True, kw_only=True)
class WaitlistRefRequest(Payload):
    """The WaitlistRefRequest schema."""

    api_version: Literal["gf/v1"] = "gf/v1"
    request_id: str
    resource: Resource
    payload: WaitlistRef
    project: Name | None = None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("api_version", "api_version", True, _literal("gf/v1")),
        Field("project", "project", False, _decode_Name),
        Field("request_id", "request_id", True, _pattern("^[\\x20-\\x7e]+$")),
        Field("resource", "resource", True, _record(Resource)),
        Field("payload", "payload", True, _record(WaitlistRef)),
    )


@dataclass(frozen=True, kw_only=True)
class WorkspaceCreateRequest(Payload):
    """The WorkspaceCreateRequest schema."""

    api_version: Literal["gf/v1"] = "gf/v1"
    request_id: str
    resource: Resource
    payload: WorkspaceCreate
    project: Name | None = None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("api_version", "api_version", True, _literal("gf/v1")),
        Field("project", "project", False, _decode_Name),
        Field("request_id", "request_id", True, _pattern("^[\\x20-\\x7e]+$")),
        Field("resource", "resource", True, _record(Resource)),
        Field("payload", "payload", True, _record(WorkspaceCreate)),
    )


@dataclass(frozen=True, kw_only=True)
class WorkspaceRefRequest(Payload):
    """The WorkspaceRefRequest schema."""

    api_version: Literal["gf/v1"] = "gf/v1"
    request_id: str
    resource: Resource
    payload: WorkspaceRef
    project: Name | None = None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("api_version", "api_version", True, _literal("gf/v1")),
        Field("project", "project", False, _decode_Name),
        Field("request_id", "request_id", True, _pattern("^[\\x20-\\x7e]+$")),
        Field("resource", "resource", True, _record(Resource)),
        Field("payload", "payload", True, _record(WorkspaceRef)),
    )


@dataclass(frozen=True, kw_only=True)
class WorkspaceRenameRequest(Payload):
    """The WorkspaceRenameRequest schema."""

    api_version: Literal["gf/v1"] = "gf/v1"
    request_id: str
    resource: Resource
    payload: WorkspaceRename
    project: Name | None = None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("api_version", "api_version", True, _literal("gf/v1")),
        Field("project", "project", False, _decode_Name),
        Field("request_id", "request_id", True, _pattern("^[\\x20-\\x7e]+$")),
        Field("resource", "resource", True, _record(Resource)),
        Field("payload", "payload", True, _record(WorkspaceRename)),
    )


@dataclass(frozen=True, kw_only=True)
class DeviceLoginApprovedReply(Payload):
    """The DeviceLoginApprovedReply schema."""

    api_version: Literal["gf/v1"] = "gf/v1"
    request_id: str
    resource: Resource
    result: DeviceLoginApproved
    project: Name | None = None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("api_version", "api_version", True, _literal("gf/v1")),
        Field("project", "project", False, _decode_Name),
        Field("request_id", "request_id", True, _pattern("^[\\x20-\\x7e]+$")),
        Field("resource", "resource", True, _record(Resource)),
        Field("result", "result", True, _record(DeviceLoginApproved)),
    )


@dataclass(frozen=True, kw_only=True)
class DeviceLoginDeniedReply(Payload):
    """The DeviceLoginDeniedReply schema."""

    api_version: Literal["gf/v1"] = "gf/v1"
    request_id: str
    resource: Resource
    result: DeviceLoginDenied
    project: Name | None = None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("api_version", "api_version", True, _literal("gf/v1")),
        Field("project", "project", False, _decode_Name),
        Field("request_id", "request_id", True, _pattern("^[\\x20-\\x7e]+$")),
        Field("resource", "resource", True, _record(Resource)),
        Field("result", "result", True, _record(DeviceLoginDenied)),
    )


@dataclass(frozen=True, kw_only=True)
class DeviceLoginPreviewReply(Payload):
    """The DeviceLoginPreviewReply schema."""

    api_version: Literal["gf/v1"] = "gf/v1"
    request_id: str
    resource: Resource
    result: DeviceLoginPreview
    project: Name | None = None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("api_version", "api_version", True, _literal("gf/v1")),
        Field("project", "project", False, _decode_Name),
        Field("request_id", "request_id", True, _pattern("^[\\x20-\\x7e]+$")),
        Field("resource", "resource", True, _record(Resource)),
        Field("result", "result", True, _record(DeviceLoginPreview)),
    )


@dataclass(frozen=True, kw_only=True)
class InvitationAcceptedReply(Payload):
    """The InvitationAcceptedReply schema."""

    api_version: Literal["gf/v1"] = "gf/v1"
    request_id: str
    resource: Resource
    result: InvitationAccepted
    project: Name | None = None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("api_version", "api_version", True, _literal("gf/v1")),
        Field("project", "project", False, _decode_Name),
        Field("request_id", "request_id", True, _pattern("^[\\x20-\\x7e]+$")),
        Field("resource", "resource", True, _record(Resource)),
        Field("result", "result", True, _record(InvitationAccepted)),
    )


@dataclass(frozen=True, kw_only=True)
class InvitationCreatedReply(Payload):
    """The InvitationCreatedReply schema."""

    api_version: Literal["gf/v1"] = "gf/v1"
    request_id: str
    resource: Resource
    result: InvitationCreated
    project: Name | None = None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("api_version", "api_version", True, _literal("gf/v1")),
        Field("project", "project", False, _decode_Name),
        Field("request_id", "request_id", True, _pattern("^[\\x20-\\x7e]+$")),
        Field("resource", "resource", True, _record(Resource)),
        Field("result", "result", True, _record(InvitationCreated)),
    )


@dataclass(frozen=True, kw_only=True)
class InvitationListReply(Payload):
    """The InvitationListReply schema."""

    api_version: Literal["gf/v1"] = "gf/v1"
    request_id: str
    resource: Resource
    result: InvitationList
    project: Name | None = None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("api_version", "api_version", True, _literal("gf/v1")),
        Field("project", "project", False, _decode_Name),
        Field("request_id", "request_id", True, _pattern("^[\\x20-\\x7e]+$")),
        Field("resource", "resource", True, _record(Resource)),
        Field("result", "result", True, _record(InvitationList)),
    )


@dataclass(frozen=True, kw_only=True)
class InvitationPreviewReply(Payload):
    """The InvitationPreviewReply schema."""

    api_version: Literal["gf/v1"] = "gf/v1"
    request_id: str
    resource: Resource
    result: InvitationPreview
    project: Name | None = None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("api_version", "api_version", True, _literal("gf/v1")),
        Field("project", "project", False, _decode_Name),
        Field("request_id", "request_id", True, _pattern("^[\\x20-\\x7e]+$")),
        Field("resource", "resource", True, _record(Resource)),
        Field("result", "result", True, _record(InvitationPreview)),
    )


@dataclass(frozen=True, kw_only=True)
class InvitationViewReply(Payload):
    """The InvitationViewReply schema."""

    api_version: Literal["gf/v1"] = "gf/v1"
    request_id: str
    resource: Resource
    result: InvitationView
    project: Name | None = None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("api_version", "api_version", True, _literal("gf/v1")),
        Field("project", "project", False, _decode_Name),
        Field("request_id", "request_id", True, _pattern("^[\\x20-\\x7e]+$")),
        Field("resource", "resource", True, _record(Resource)),
        Field("result", "result", True, _record(InvitationView)),
    )


@dataclass(frozen=True, kw_only=True)
class JoinDomainConfiguredReply(Payload):
    """The JoinDomainConfiguredReply schema."""

    api_version: Literal["gf/v1"] = "gf/v1"
    request_id: str
    resource: Resource
    result: JoinDomainConfigured
    project: Name | None = None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("api_version", "api_version", True, _literal("gf/v1")),
        Field("project", "project", False, _decode_Name),
        Field("request_id", "request_id", True, _pattern("^[\\x20-\\x7e]+$")),
        Field("resource", "resource", True, _record(Resource)),
        Field("result", "result", True, _record(JoinDomainConfigured)),
    )


@dataclass(frozen=True, kw_only=True)
class JoinDomainListReply(Payload):
    """The JoinDomainListReply schema."""

    api_version: Literal["gf/v1"] = "gf/v1"
    request_id: str
    resource: Resource
    result: JoinDomainList
    project: Name | None = None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("api_version", "api_version", True, _literal("gf/v1")),
        Field("project", "project", False, _decode_Name),
        Field("request_id", "request_id", True, _pattern("^[\\x20-\\x7e]+$")),
        Field("resource", "resource", True, _record(Resource)),
        Field("result", "result", True, _record(JoinDomainList)),
    )


@dataclass(frozen=True, kw_only=True)
class JoinRequestApprovedReply(Payload):
    """The JoinRequestApprovedReply schema."""

    api_version: Literal["gf/v1"] = "gf/v1"
    request_id: str
    resource: Resource
    result: JoinRequestApproved
    project: Name | None = None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("api_version", "api_version", True, _literal("gf/v1")),
        Field("project", "project", False, _decode_Name),
        Field("request_id", "request_id", True, _pattern("^[\\x20-\\x7e]+$")),
        Field("resource", "resource", True, _record(Resource)),
        Field("result", "result", True, _record(JoinRequestApproved)),
    )


@dataclass(frozen=True, kw_only=True)
class JoinRequestDeniedReply(Payload):
    """The JoinRequestDeniedReply schema."""

    api_version: Literal["gf/v1"] = "gf/v1"
    request_id: str
    resource: Resource
    result: JoinRequestDenied
    project: Name | None = None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("api_version", "api_version", True, _literal("gf/v1")),
        Field("project", "project", False, _decode_Name),
        Field("request_id", "request_id", True, _pattern("^[\\x20-\\x7e]+$")),
        Field("resource", "resource", True, _record(Resource)),
        Field("result", "result", True, _record(JoinRequestDenied)),
    )


@dataclass(frozen=True, kw_only=True)
class JoinRequestListReply(Payload):
    """The JoinRequestListReply schema."""

    api_version: Literal["gf/v1"] = "gf/v1"
    request_id: str
    resource: Resource
    result: JoinRequestList
    project: Name | None = None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("api_version", "api_version", True, _literal("gf/v1")),
        Field("project", "project", False, _decode_Name),
        Field("request_id", "request_id", True, _pattern("^[\\x20-\\x7e]+$")),
        Field("resource", "resource", True, _record(Resource)),
        Field("result", "result", True, _record(JoinRequestList)),
    )


@dataclass(frozen=True, kw_only=True)
class JoinRequestViewReply(Payload):
    """The JoinRequestViewReply schema."""

    api_version: Literal["gf/v1"] = "gf/v1"
    request_id: str
    resource: Resource
    result: JoinRequestView
    project: Name | None = None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("api_version", "api_version", True, _literal("gf/v1")),
        Field("project", "project", False, _decode_Name),
        Field("request_id", "request_id", True, _pattern("^[\\x20-\\x7e]+$")),
        Field("resource", "resource", True, _record(Resource)),
        Field("result", "result", True, _record(JoinRequestView)),
    )


@dataclass(frozen=True, kw_only=True)
class MemberRemovedReply(Payload):
    """The MemberRemovedReply schema."""

    api_version: Literal["gf/v1"] = "gf/v1"
    request_id: str
    resource: Resource
    result: MemberRemoved
    project: Name | None = None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("api_version", "api_version", True, _literal("gf/v1")),
        Field("project", "project", False, _decode_Name),
        Field("request_id", "request_id", True, _pattern("^[\\x20-\\x7e]+$")),
        Field("resource", "resource", True, _record(Resource)),
        Field("result", "result", True, _record(MemberRemoved)),
    )


@dataclass(frozen=True, kw_only=True)
class MemberRoleChangedReply(Payload):
    """The MemberRoleChangedReply schema."""

    api_version: Literal["gf/v1"] = "gf/v1"
    request_id: str
    resource: Resource
    result: MemberRoleChanged
    project: Name | None = None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("api_version", "api_version", True, _literal("gf/v1")),
        Field("project", "project", False, _decode_Name),
        Field("request_id", "request_id", True, _pattern("^[\\x20-\\x7e]+$")),
        Field("resource", "resource", True, _record(Resource)),
        Field("result", "result", True, _record(MemberRoleChanged)),
    )


@dataclass(frozen=True, kw_only=True)
class OnboardingReply(Payload):
    """The OnboardingReply schema."""

    api_version: Literal["gf/v1"] = "gf/v1"
    request_id: str
    resource: Resource
    result: Onboarding
    project: Name | None = None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("api_version", "api_version", True, _literal("gf/v1")),
        Field("project", "project", False, _decode_Name),
        Field("request_id", "request_id", True, _pattern("^[\\x20-\\x7e]+$")),
        Field("resource", "resource", True, _record(Resource)),
        Field("result", "result", True, _record(Onboarding)),
    )


@dataclass(frozen=True, kw_only=True)
class WaitlistEntryViewReply(Payload):
    """The WaitlistEntryViewReply schema."""

    api_version: Literal["gf/v1"] = "gf/v1"
    request_id: str
    resource: Resource
    result: WaitlistEntryView
    project: Name | None = None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("api_version", "api_version", True, _literal("gf/v1")),
        Field("project", "project", False, _decode_Name),
        Field("request_id", "request_id", True, _pattern("^[\\x20-\\x7e]+$")),
        Field("resource", "resource", True, _record(Resource)),
        Field("result", "result", True, _record(WaitlistEntryView)),
    )


@dataclass(frozen=True, kw_only=True)
class WaitlistStatusReply(Payload):
    """The WaitlistStatusReply schema."""

    api_version: Literal["gf/v1"] = "gf/v1"
    request_id: str
    resource: Resource
    result: WaitlistStatus
    project: Name | None = None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("api_version", "api_version", True, _literal("gf/v1")),
        Field("project", "project", False, _decode_Name),
        Field("request_id", "request_id", True, _pattern("^[\\x20-\\x7e]+$")),
        Field("resource", "resource", True, _record(Resource)),
        Field("result", "result", True, _record(WaitlistStatus)),
    )


@dataclass(frozen=True, kw_only=True)
class WorkspaceCreatedReply(Payload):
    """The WorkspaceCreatedReply schema."""

    api_version: Literal["gf/v1"] = "gf/v1"
    request_id: str
    resource: Resource
    result: WorkspaceCreated
    project: Name | None = None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("api_version", "api_version", True, _literal("gf/v1")),
        Field("project", "project", False, _decode_Name),
        Field("request_id", "request_id", True, _pattern("^[\\x20-\\x7e]+$")),
        Field("resource", "resource", True, _record(Resource)),
        Field("result", "result", True, _record(WorkspaceCreated)),
    )


@dataclass(frozen=True, kw_only=True)
class WorkspaceDetailsReply(Payload):
    """The WorkspaceDetailsReply schema."""

    api_version: Literal["gf/v1"] = "gf/v1"
    request_id: str
    resource: Resource
    result: WorkspaceDetails
    project: Name | None = None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("api_version", "api_version", True, _literal("gf/v1")),
        Field("project", "project", False, _decode_Name),
        Field("request_id", "request_id", True, _pattern("^[\\x20-\\x7e]+$")),
        Field("resource", "resource", True, _record(Resource)),
        Field("result", "result", True, _record(WorkspaceDetails)),
    )


@dataclass(frozen=True, kw_only=True)
class WorkspaceJoinReply(Payload):
    """The WorkspaceJoinReply schema."""

    api_version: Literal["gf/v1"] = "gf/v1"
    request_id: str
    resource: Resource
    result: WorkspaceJoin
    project: Name | None = None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("api_version", "api_version", True, _literal("gf/v1")),
        Field("project", "project", False, _decode_Name),
        Field("request_id", "request_id", True, _pattern("^[\\x20-\\x7e]+$")),
        Field("resource", "resource", True, _record(Resource)),
        Field("result", "result", True, _record(WorkspaceJoin)),
    )


@dataclass(frozen=True, kw_only=True)
class WorkspaceListReply(Payload):
    """The WorkspaceListReply schema."""

    api_version: Literal["gf/v1"] = "gf/v1"
    request_id: str
    resource: Resource
    result: WorkspaceList
    project: Name | None = None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("api_version", "api_version", True, _literal("gf/v1")),
        Field("project", "project", False, _decode_Name),
        Field("request_id", "request_id", True, _pattern("^[\\x20-\\x7e]+$")),
        Field("resource", "resource", True, _record(Resource)),
        Field("result", "result", True, _record(WorkspaceList)),
    )


@dataclass(frozen=True, kw_only=True)
class WorkspaceMemberListReply(Payload):
    """The WorkspaceMemberListReply schema."""

    api_version: Literal["gf/v1"] = "gf/v1"
    request_id: str
    resource: Resource
    result: WorkspaceMemberList
    project: Name | None = None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("api_version", "api_version", True, _literal("gf/v1")),
        Field("project", "project", False, _decode_Name),
        Field("request_id", "request_id", True, _pattern("^[\\x20-\\x7e]+$")),
        Field("resource", "resource", True, _record(Resource)),
        Field("result", "result", True, _record(WorkspaceMemberList)),
    )


@dataclass(frozen=True, kw_only=True)
class WorkspaceSummaryReply(Payload):
    """The WorkspaceSummaryReply schema."""

    api_version: Literal["gf/v1"] = "gf/v1"
    request_id: str
    resource: Resource
    result: WorkspaceSummary
    project: Name | None = None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("api_version", "api_version", True, _literal("gf/v1")),
        Field("project", "project", False, _decode_Name),
        Field("request_id", "request_id", True, _pattern("^[\\x20-\\x7e]+$")),
        Field("resource", "resource", True, _record(Resource)),
        Field("result", "result", True, _record(WorkspaceSummary)),
    )


@dataclass(frozen=True, kw_only=True)
class Code(Payload):
    """The Code schema.

    the same resource made in code: the SDK call, the `gf` command and a curl request
    """

    python: str
    cli: str
    curl: str

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("python", "python", True, _text),
        Field("cli", "cli", True, _text),
        Field("curl", "curl", True, _text),
    )


@dataclass(frozen=True, kw_only=True)
class Deleted(Payload):
    """The Deleted schema."""

    name: Name
    deleted: Literal[True] = True

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("name", "name", True, _decode_Name),
        Field("deleted", "deleted", True, _literal(True)),
    )


@dataclass(frozen=True, kw_only=True)
class Estimate(Payload):
    """The Estimate schema.

    what a call, or an experiment run's calls, would cost from the project's price
    book, as an answer's `usage` shows it: model calls, query rows, cells by part and
    dollars, and for one call (`POST /v1/estimate`) its precision, each model's
    members, each part's dollars, the price book's version and `warnings`. `calls` is
    the model calls the queries of each call decode in, as the engine's worker splits
    them by its shape buckets (the engine's `gf_engine.hosting.estimate_calls`); no
    model bounds the queries of a call, and an answered call's `timing.calls` says what
    it took
    """

    calls: int
    rows: int
    cells: Cells
    usd: float
    precision: Precision | None = None
    models: tuple[PricedModel, ...] | None = None
    fresh_usd: float | None = None
    cached_usd: float | None = None
    query_usd: float | None = None
    price_book: int | None = None
    warnings: tuple[str, ...] | None = None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("calls", "calls", True, _integer),
        Field("rows", "rows", True, _integer),
        Field("precision", "precision", False, _decode_Precision),
        Field("cells", "cells", True, _record(Cells)),
        Field("models", "models", False, _items(_record(PricedModel))),
        Field("usd", "usd", True, _number),
        Field("fresh_usd", "fresh_usd", False, _number),
        Field("cached_usd", "cached_usd", False, _number),
        Field("query_usd", "query_usd", False, _number),
        Field("price_book", "price_book", False, _integer),
        Field("warnings", "warnings", False, _items(_text)),
    )


@dataclass(frozen=True, kw_only=True)
class Column(Payload):
    """The Column schema."""

    name: str
    type: ColumnType
    missing: int
    distinct: int | None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("name", "name", True, _text),
        Field("type", "type", True, _decode_ColumnType),
        Field("missing", "missing", True, _integer),
        Field("distinct", "distinct", True, _union(_integer, _null)),
    )


@dataclass(frozen=True, kw_only=True)
class ContextData(Payload):
    """The ContextData schema.

    an upload's announcement; the bytes follow in chunks unless the rows are unchanged
    """

    format: Literal["parquet", "arrow", "csv"]
    bytes: int
    digest: Digest
    rows: int | None = None
    file: str | None = None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("format", "format", True, _literal("parquet", "arrow", "csv")),
        Field("bytes", "bytes", True, _integer),
        Field("digest", "digest", True, _decode_Digest),
        Field("rows", "rows", False, _integer),
        Field("file", "file", False, _union(_text, _null)),
    )


@dataclass(frozen=True, kw_only=True)
class ContextSourceRead(Payload):
    """What a context reads from a source: one `table` or a `sql` query."""

    source: Name
    table: str | None = None
    sql: str | None = None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("source", "source", True, _decode_Name),
        Field("table", "table", False, _text),
        Field("sql", "sql", False, _text),
    )


@dataclass(frozen=True, kw_only=True)
class ContextSource(Payload):
    """The ContextSource schema."""

    source: Name
    kind: SourceKind
    table: str | None
    sql: str | None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("source", "source", True, _decode_Name),
        Field("kind", "kind", True, _decode_SourceKind),
        Field("table", "table", True, _union(_text, _null)),
        Field("sql", "sql", True, _union(_text, _null)),
    )


@dataclass(frozen=True, kw_only=True)
class ContextCreate(Payload):
    """The ContextCreate schema.

    one origin: `data` (an upload, version 1), `source` (an import, or with `kind:
    live` a read at call time cached for `freshness_seconds`), or `kind: live` with
    `columns` for rows that arrive through `append`
    """

    name: Name
    kind: Literal["snapshot", "live"]
    data: ContextData | None = None
    source: ContextSourceRead | None = None
    columns: dict[str, ColumnType] | None = None
    targets: tuple[str, ...] | None = None
    id: str | None = None
    time: str | None = None
    freshness_seconds: int | None = None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("name", "name", True, _decode_Name),
        Field("kind", "kind", True, _literal("snapshot", "live")),
        Field("data", "data", False, _record(ContextData)),
        Field("source", "source", False, _record(ContextSourceRead)),
        Field("columns", "columns", False, _mapping(_decode_ColumnType)),
        Field("targets", "targets", False, _items(_text)),
        Field("id", "id", False, _union(_text, _null)),
        Field("time", "time", False, _union(_text, _null)),
        Field("freshness_seconds", "freshness_seconds", False, _integer),
    )


@dataclass(frozen=True, kw_only=True)
class ContextUploadTarget(Payload):
    """The ContextUploadTarget schema."""

    version: int
    url: str | None
    chunk_bytes: int
    route: Literal["single", "resumable"] | None = None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("version", "version", True, _integer),
        Field("url", "url", True, _union(_text, _null)),
        Field("chunk_bytes", "chunk_bytes", True, _integer),
        Field("route", "route", False, _literal("single", "resumable")),
    )


@dataclass(frozen=True, kw_only=True)
class Context(Payload):
    """The Context schema.

    the data a model learns from; `version` is the latest (or the one read), `upload`
    where an upload's chunks go
    """

    name: Name
    kind: Literal["snapshot", "live"]
    state: Literal["uploading", "importing", "ready", "failed"]
    version: int | None
    versions: int
    digest: Digest | None
    rows: int | None
    columns: tuple[Column, ...]
    id: str | None
    time: str | None
    source: ContextSource | None
    freshness_seconds: int | None
    read_at: str | None
    error: str | None
    predictors: tuple[Name, ...]
    experiments: tuple[Name, ...]
    fine_tunes: tuple[str, ...]
    origin: Origin
    created: str
    updated: str
    url: str
    targets: tuple[str, ...] | None = None
    file: str | None = None
    upload: ContextUploadTarget | None = None
    unchanged: bool | None = None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("name", "name", True, _decode_Name),
        Field("kind", "kind", True, _literal("snapshot", "live")),
        Field(
            "state",
            "state",
            True,
            _literal("uploading", "importing", "ready", "failed"),
        ),
        Field("version", "version", True, _union(_integer, _null)),
        Field("versions", "versions", True, _integer),
        Field("digest", "digest", True, _union(_decode_Digest, _null)),
        Field("rows", "rows", True, _union(_integer, _null)),
        Field("columns", "columns", True, _items(_record(Column))),
        Field("id", "id", True, _union(_text, _null)),
        Field("time", "time", True, _union(_text, _null)),
        Field("targets", "targets", False, _items(_text)),
        Field("source", "source", True, _union(_record(ContextSource), _null)),
        Field("freshness_seconds", "freshness_seconds", True, _union(_integer, _null)),
        Field("read_at", "read_at", True, _union(_text, _null)),
        Field("error", "error", True, _union(_text, _null)),
        Field("predictors", "predictors", True, _items(_decode_Name)),
        Field("experiments", "experiments", True, _items(_decode_Name)),
        Field("fine_tunes", "fine_tunes", True, _items(_text)),
        Field("origin", "origin", True, _record(Origin)),
        Field("created", "created", True, _text),
        Field("updated", "updated", True, _text),
        Field("url", "url", True, _text),
        Field("file", "file", False, _union(_text, _null)),
        Field("upload", "upload", False, _record(ContextUploadTarget)),
        Field("unchanged", "unchanged", False, _boolean),
    )


@dataclass(frozen=True, kw_only=True)
class ContextUpload(Payload):
    """The ContextUpload schema."""

    data: ContextData

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("data", "data", True, _record(ContextData)),
    )


@dataclass(frozen=True, kw_only=True)
class ContextList(Payload):
    """The ContextList schema."""

    contexts: tuple[Context, ...]

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("contexts", "contexts", True, _items(_record(Context))),
    )


@dataclass(frozen=True, kw_only=True)
class ContextVersionInfo(Payload):
    """The ContextVersionInfo schema."""

    version: int
    digest: Digest
    rows: int
    created: str
    origin: Origin

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("version", "version", True, _integer),
        Field("digest", "digest", True, _decode_Digest),
        Field("rows", "rows", True, _integer),
        Field("created", "created", True, _text),
        Field("origin", "origin", True, _record(Origin)),
    )


@dataclass(frozen=True, kw_only=True)
class ContextVersions(Payload):
    """The ContextVersions schema."""

    versions: tuple[ContextVersionInfo, ...]

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("versions", "versions", True, _items(_record(ContextVersionInfo))),
    )


@dataclass(frozen=True, kw_only=True)
class Rows(Payload):
    """A page of rows; `next` is the cursor for the page after, or null at the end."""

    columns: tuple[Column, ...]
    rows: tuple[Row, ...]
    next: str | None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("columns", "columns", True, _items(_record(Column))),
        Field("rows", "rows", True, _items(_decode_Row)),
        Field("next", "next", True, _union(_text, _null)),
    )


@dataclass(frozen=True, kw_only=True)
class Received(Payload):
    """The bytes of the version the service holds so far."""

    received: int

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("received", "received", True, _integer),
    )


@dataclass(frozen=True, kw_only=True)
class Holdout(Payload):
    """The Holdout schema.

    the rows held out to score: a random share or count (optionally stratified), whole
    groups of a column, the latest by time, or none
    """

    kind: Literal["random", "group", "time", "none"]
    fraction: float | None = None
    rows: int | None = None
    column: str | None = None
    until: str | None = None
    stratify: bool | None = None
    seed: int | None = None
    repeats: int | None = None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("kind", "kind", True, _literal("random", "group", "time", "none")),
        Field("fraction", "fraction", False, _number),
        Field("rows", "rows", False, _integer),
        Field("column", "column", False, _text),
        Field("until", "until", False, _text),
        Field("stratify", "stratify", False, _boolean),
        Field("seed", "seed", False, _integer),
        Field("repeats", "repeats", False, _integer),
    )


@dataclass(frozen=True, kw_only=True)
class ExperimentSetup(Payload):
    """The ExperimentSetup schema.

    an experiment's setup; `name` defaults to `<context>-<target>`, the task is
    inferred from the target, the holdout is the latest 20% by `time` when one is
    declared, else 20% at random
    """

    context: Name
    target: str
    name: Name | None = None
    title: str | None = None
    version: int | None = None
    task: Task | None = None
    id: str | None = None
    time: str | None = None
    inputs: tuple[str, ...] | None = None
    exclude: tuple[str, ...] | None = None
    types: dict[str, ColumnType] | None = None
    holdout: Holdout | None = None
    sql: str | None = None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("name", "name", False, _decode_Name),
        Field("title", "title", False, _text),
        Field("context", "context", True, _decode_Name),
        Field("version", "version", False, _integer),
        Field("target", "target", True, _text),
        Field("task", "task", False, _decode_Task),
        Field("id", "id", False, _text),
        Field("time", "time", False, _text),
        Field("inputs", "inputs", False, _items(_text)),
        Field("exclude", "exclude", False, _items(_text)),
        Field("types", "types", False, _mapping(_decode_ColumnType)),
        Field("holdout", "holdout", False, _record(Holdout)),
        Field("sql", "sql", False, _text),
    )


@dataclass(frozen=True, kw_only=True)
class ExperimentCreate(Payload):
    """The setup, and the models of run 1: the recommended set when left out."""

    context: Name
    target: str
    name: Name | None = None
    title: str | None = None
    version: int | None = None
    task: Task | None = None
    id: str | None = None
    time: str | None = None
    inputs: tuple[str, ...] | None = None
    exclude: tuple[str, ...] | None = None
    types: dict[str, ColumnType] | None = None
    holdout: Holdout | None = None
    sql: str | None = None
    models: tuple[ModelField, ...] | None = None
    precision: Precision | None = None
    dry_run: bool | None = None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("name", "name", False, _decode_Name),
        Field("title", "title", False, _text),
        Field("context", "context", True, _decode_Name),
        Field("version", "version", False, _integer),
        Field("target", "target", True, _text),
        Field("task", "task", False, _decode_Task),
        Field("id", "id", False, _text),
        Field("time", "time", False, _text),
        Field("inputs", "inputs", False, _items(_text)),
        Field("exclude", "exclude", False, _items(_text)),
        Field("types", "types", False, _mapping(_decode_ColumnType)),
        Field("holdout", "holdout", False, _record(Holdout)),
        Field("sql", "sql", False, _text),
        Field("models", "models", False, _items(_decode_ModelField)),
        Field("precision", "precision", False, _decode_Precision),
        Field("dry_run", "dry_run", False, _boolean),
    )


@dataclass(frozen=True, kw_only=True)
class ExperimentUpdate(Payload):
    """The setup fields that change; earlier runs become `stale`."""

    title: str | None = None
    context: Name | None = None
    version: int | None = None
    target: str | None = None
    task: Task | None = None
    id: str | None = None
    time: str | None = None
    inputs: tuple[str, ...] | None = None
    exclude: tuple[str, ...] | None = None
    types: dict[str, ColumnType] | None = None
    holdout: Holdout | None = None
    sql: str | None = None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("title", "title", False, _text),
        Field("context", "context", False, _decode_Name),
        Field("version", "version", False, _integer),
        Field("target", "target", False, _text),
        Field("task", "task", False, _decode_Task),
        Field("id", "id", False, _text),
        Field("time", "time", False, _text),
        Field("inputs", "inputs", False, _items(_text)),
        Field("exclude", "exclude", False, _items(_text)),
        Field("types", "types", False, _mapping(_decode_ColumnType)),
        Field("holdout", "holdout", False, _record(Holdout)),
        Field("sql", "sql", False, _text),
    )


@dataclass(frozen=True, kw_only=True)
class Entry(Payload):
    """The Entry schema.

    one model's place in a run: its score on the held-out rows, the rows it scored, and
    the cells and dollars its calls were billed, as their `usage` sums them
    """

    model: ModelField
    short: str | None
    state: Literal["queued", "running", "finished", "failed", "cancelled"]
    score: float | None
    interval: tuple[float, ...] | None
    metrics: dict[str, float]
    seconds: float
    rows: int
    cells: Cells
    usd: float
    error: str | None
    backend: Literal["XLA", "GFIR"] | None = None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("model", "model", True, _decode_ModelField),
        Field("backend", "backend", False, _literal("XLA", "GFIR")),
        Field("short", "short", True, _union(_text, _null)),
        Field(
            "state",
            "state",
            True,
            _literal("queued", "running", "finished", "failed", "cancelled"),
        ),
        Field("score", "score", True, _union(_number, _null)),
        Field("interval", "interval", True, _union(_items(_number), _null)),
        Field("metrics", "metrics", True, _mapping(_number)),
        Field("seconds", "seconds", True, _number),
        Field("rows", "rows", True, _integer),
        Field("cells", "cells", True, _record(Cells)),
        Field("usd", "usd", True, _number),
        Field("error", "error", True, _union(_text, _null)),
    )


BatchId = str
_decode_BatchId: Decoder = _pattern("^batch-[0-9a-f]{24}$")


@dataclass(frozen=True, kw_only=True)
class BatchSnapshotQueries(Payload):
    """A ready snapshot of the project, by name."""

    snapshot: Name

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("snapshot", "snapshot", True, _decode_Name),
    )


@dataclass(frozen=True, kw_only=True)
class BatchContextQueries(Payload):
    """A snapshot context's version, the latest when `version` is left out."""

    context: Name
    version: int | None = None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("context", "context", True, _decode_Name),
        Field("version", "version", False, _integer),
    )


@dataclass(frozen=True, kw_only=True)
class BatchCreate(Payload):
    """`queries` is the table of queries, as `predict` takes them, one a row.

    `key` is its column of query ids, unique and never empty, which each row of the
    results carries; left out, each query's row number, as `row`. `env` is the
    environment whose revision scores it. `selection` reads the context for every chunk
    in place of the predictor's own, as `predict`'s does, replacing it whole. It is
    resolved against the revision's context when the batch is created, so counts past
    what the model reads or a column the context lacks are refused before any chunk
    runs.
    """

    queries: BatchSnapshotQueries | BatchContextQueries
    key: str | None = None
    env: Name | None = None
    precision: Precision | None = None
    selection: Selection | None = None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field(
            "queries",
            "queries",
            True,
            _union(_record(BatchSnapshotQueries), _record(BatchContextQueries)),
        ),
        Field("key", "key", False, _text),
        Field("env", "env", False, _decode_Name),
        Field("precision", "precision", False, _decode_Precision),
        Field("selection", "selection", False, _record(Selection)),
    )


@dataclass(frozen=True, kw_only=True)
class BatchCreateRequest(Payload):
    """The BatchCreateRequest schema."""

    api_version: Literal["gf/v1"] = "gf/v1"
    request_id: str
    resource: Resource
    payload: BatchCreate
    project: Name | None = None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("api_version", "api_version", True, _literal("gf/v1")),
        Field("project", "project", False, _decode_Name),
        Field("request_id", "request_id", True, _pattern("^[\\x20-\\x7e]+$")),
        Field("resource", "resource", True, _record(Resource)),
        Field("payload", "payload", True, _record(BatchCreate)),
    )


@dataclass(frozen=True, kw_only=True)
class BatchSource(Payload):
    """The queries as the batch was given them, with their rows."""

    rows: int
    snapshot: Name | None = None
    context: Name | None = None
    version: int | None = None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("snapshot", "snapshot", False, _decode_Name),
        Field("context", "context", False, _decode_Name),
        Field("version", "version", False, _integer),
        Field("rows", "rows", True, _integer),
    )


@dataclass(frozen=True, kw_only=True)
class BatchChunks(Payload):
    """The BatchChunks schema.

    the chunks answered, in flight, and in all; `total` is null while the batch is
    planned
    """

    done: int
    running: int
    total: int | None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("done", "done", True, _integer),
        Field("running", "running", True, _integer),
        Field("total", "total", True, _union(_integer, _null)),
    )


@dataclass(frozen=True, kw_only=True)
class BatchRows(Payload):
    """The BatchRows schema."""

    done: int
    total: int

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("done", "done", True, _integer),
        Field("total", "total", True, _integer),
    )


@dataclass(frozen=True, kw_only=True)
class BatchProgress(Payload):
    """The BatchProgress schema."""

    chunks: BatchChunks
    rows: BatchRows
    percent: float | None = None
    eta_seconds: float | None = None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("chunks", "chunks", True, _record(BatchChunks)),
        Field("rows", "rows", True, _record(BatchRows)),
        Field("percent", "percent", False, _union(_number, _null)),
        Field("eta_seconds", "eta_seconds", False, _union(_number, _null)),
    )


@dataclass(frozen=True, kw_only=True)
class BatchCost(Payload):
    """The BatchCost schema.

    what the batch's answered chunks were billed, each as a call: the dollars and cells
    their `usage` sums
    """

    usd: float
    cells: Cells

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("usd", "usd", True, _number),
        Field("cells", "cells", True, _record(Cells)),
    )


@dataclass(frozen=True, kw_only=True)
class BatchChunkError(Payload):
    """A chunk's latest failure, the tries it has taken, and the queries it holds."""

    chunk: int
    rows: int
    attempts: int
    code: ErrorCode
    message: str
    reason: str | None = None
    hint: str | None = None
    param: str | None = None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("chunk", "chunk", True, _integer),
        Field("rows", "rows", True, _integer),
        Field("attempts", "attempts", True, _integer),
        Field("code", "code", True, _enum(ErrorCode)),
        Field("message", "message", True, _text),
        Field("reason", "reason", False, _text),
        Field("hint", "hint", False, _text),
        Field("param", "param", False, _text),
    )


@dataclass(frozen=True, kw_only=True)
class BatchPart(Payload):
    """The BatchPart schema.

    one Parquet part of a done batch's answers, downloaded from `url` with the same key
    """

    part: int
    rows: int
    bytes: int
    url: str

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("part", "part", True, _integer),
        Field("rows", "rows", True, _integer),
        Field("bytes", "bytes", True, _integer),
        Field("url", "url", True, _text),
    )


@dataclass(frozen=True, kw_only=True)
class Batch(Payload):
    """A batch job of a predictor's queries."""

    id: BatchId
    predictor: Name
    environment: Name
    state: Literal["planning", "running", "assembling", "done", "failed", "cancelled"]
    queries: BatchSource
    key: str
    precision: Precision
    progress: BatchProgress
    cost: BatchCost
    errors: tuple[BatchChunkError, ...]
    error: Error | None
    results: tuple[BatchPart, ...]
    created: float
    finished: float | None
    expires: float | None
    origin: Origin | None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("id", "id", True, _decode_BatchId),
        Field("predictor", "predictor", True, _decode_Name),
        Field("environment", "environment", True, _decode_Name),
        Field(
            "state",
            "state",
            True,
            _literal(
                "planning",
                "running",
                "assembling",
                "done",
                "failed",
                "cancelled",
            ),
        ),
        Field("queries", "queries", True, _record(BatchSource)),
        Field("key", "key", True, _text),
        Field("precision", "precision", True, _decode_Precision),
        Field("progress", "progress", True, _record(BatchProgress)),
        Field("cost", "cost", True, _record(BatchCost)),
        Field("errors", "errors", True, _items(_record(BatchChunkError))),
        Field("error", "error", True, _union(_record(Error), _null)),
        Field("results", "results", True, _items(_record(BatchPart))),
        Field("created", "created", True, _number),
        Field("finished", "finished", True, _union(_number, _null)),
        Field("expires", "expires", True, _union(_number, _null)),
        Field("origin", "origin", True, _union(_record(Origin), _null)),
    )


@dataclass(frozen=True, kw_only=True)
class BatchReply(Payload):
    """The BatchReply schema."""

    api_version: Literal["gf/v1"] = "gf/v1"
    request_id: str
    resource: Resource
    result: Batch
    project: Name | None = None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("api_version", "api_version", True, _literal("gf/v1")),
        Field("project", "project", False, _decode_Name),
        Field("request_id", "request_id", True, _pattern("^[\\x20-\\x7e]+$")),
        Field("resource", "resource", True, _record(Resource)),
        Field("result", "result", True, _record(Batch)),
    )


@dataclass(frozen=True, kw_only=True)
class BatchList(Payload):
    """The BatchList schema."""

    batches: tuple[Batch, ...]

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("batches", "batches", True, _items(_record(Batch))),
    )


@dataclass(frozen=True, kw_only=True)
class BatchListReply(Payload):
    """The BatchListReply schema."""

    api_version: Literal["gf/v1"] = "gf/v1"
    request_id: str
    resource: Resource
    result: BatchList
    project: Name | None = None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("api_version", "api_version", True, _literal("gf/v1")),
        Field("project", "project", False, _decode_Name),
        Field("request_id", "request_id", True, _pattern("^[\\x20-\\x7e]+$")),
        Field("resource", "resource", True, _record(Resource)),
        Field("result", "result", True, _record(BatchList)),
    )


@dataclass(frozen=True, kw_only=True)
class ExperimentRun(Payload):
    """The ExperimentRun schema.

    a run: its models scored on the held-out rows, best first; it pins the context
    digest, setup digest and model digests, and is `stale` once the setup moved.
    `rows`, `cells` and `usd` sum its entries'
    """

    experiment: Name
    number: int
    state: Literal["queued", "running", "finished", "failed", "cancelled"]
    stale: bool
    models: tuple[ModelId, ...]
    precision: Precision
    metric: str
    lower_is_better: bool
    held_rows: int
    context_rows: int
    repeats: int
    leaderboard: tuple[Entry, ...]
    rows: int
    cells: Cells
    usd: float
    created: str
    started: str | None
    finished: str | None
    origin: Origin
    error: str | None
    url: str

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("experiment", "experiment", True, _decode_Name),
        Field("number", "number", True, _integer),
        Field(
            "state",
            "state",
            True,
            _literal("queued", "running", "finished", "failed", "cancelled"),
        ),
        Field("stale", "stale", True, _boolean),
        Field("models", "models", True, _items(_decode_ModelId)),
        Field("precision", "precision", True, _decode_Precision),
        Field("metric", "metric", True, _text),
        Field("lower_is_better", "lower_is_better", True, _boolean),
        Field("held_rows", "held_rows", True, _integer),
        Field("context_rows", "context_rows", True, _integer),
        Field("repeats", "repeats", True, _integer),
        Field("leaderboard", "leaderboard", True, _items(_record(Entry))),
        Field("rows", "rows", True, _integer),
        Field("cells", "cells", True, _record(Cells)),
        Field("usd", "usd", True, _number),
        Field("created", "created", True, _text),
        Field("started", "started", True, _union(_text, _null)),
        Field("finished", "finished", True, _union(_text, _null)),
        Field("origin", "origin", True, _record(Origin)),
        Field("error", "error", True, _union(_text, _null)),
        Field("url", "url", True, _text),
    )


@dataclass(frozen=True, kw_only=True)
class ExperimentRunSummary(Payload):
    """The ExperimentRunSummary schema."""

    number: int
    state: Literal["queued", "running", "finished", "failed", "cancelled"]
    models: tuple[ModelId, ...]
    best: str | None
    score: float | None
    origin: Origin
    created: str

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("number", "number", True, _integer),
        Field(
            "state",
            "state",
            True,
            _literal("queued", "running", "finished", "failed", "cancelled"),
        ),
        Field("models", "models", True, _items(_decode_ModelId)),
        Field("best", "best", True, _union(_text, _null)),
        Field("score", "score", True, _union(_number, _null)),
        Field("origin", "origin", True, _record(Origin)),
        Field("created", "created", True, _text),
    )


@dataclass(frozen=True, kw_only=True)
class Experiment(Payload):
    """The Experiment schema.

    models evaluated on one context for one target; `run` is the latest, or the one
    asked for
    """

    name: Name
    title: str
    context: Name
    context_version: int
    target: str
    task: Task
    id: str | None
    time: str | None
    inputs: tuple[str, ...]
    types: dict[str, ColumnType]
    holdout: Holdout
    sql: str | None
    metric: str
    runs: tuple[ExperimentRunSummary, ...]
    run: ExperimentRun | None
    origin: Origin
    created: str
    updated: str
    url: str

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("name", "name", True, _decode_Name),
        Field("title", "title", True, _text),
        Field("context", "context", True, _decode_Name),
        Field("context_version", "context_version", True, _integer),
        Field("target", "target", True, _text),
        Field("task", "task", True, _decode_Task),
        Field("id", "id", True, _union(_text, _null)),
        Field("time", "time", True, _union(_text, _null)),
        Field("inputs", "inputs", True, _items(_text)),
        Field("types", "types", True, _mapping(_decode_ColumnType)),
        Field("holdout", "holdout", True, _record(Holdout)),
        Field("sql", "sql", True, _union(_text, _null)),
        Field("metric", "metric", True, _text),
        Field("runs", "runs", True, _items(_record(ExperimentRunSummary))),
        Field("run", "run", True, _union(_record(ExperimentRun), _null)),
        Field("origin", "origin", True, _record(Origin)),
        Field("created", "created", True, _text),
        Field("updated", "updated", True, _text),
        Field("url", "url", True, _text),
    )


@dataclass(frozen=True, kw_only=True)
class ExperimentPlan(Payload):
    """A dry run: the setup as it resolves, and what run 1 would cost."""

    setup: ExperimentSetup
    estimate: Estimate
    warnings: tuple[str, ...]

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("setup", "setup", True, _record(ExperimentSetup)),
        Field("estimate", "estimate", True, _record(Estimate)),
        Field("warnings", "warnings", True, _items(_text)),
    )


ExperimentCreated = Experiment | ExperimentPlan
_decode_ExperimentCreated: Decoder = _union(
    _record(Experiment),
    _record(ExperimentPlan),
)


@dataclass(frozen=True, kw_only=True)
class ExperimentList(Payload):
    """The experiments, each without its run's leaderboard."""

    experiments: tuple[Experiment, ...]
    next: str | None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("experiments", "experiments", True, _items(_record(Experiment))),
        Field("next", "next", True, _union(_text, _null)),
    )


@dataclass(frozen=True, kw_only=True)
class ExperimentRunCreate(Payload):
    """The ExperimentRunCreate schema."""

    models: tuple[ModelField, ...] | None = None
    precision: Precision | None = None
    dry_run: bool | None = None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("models", "models", False, _items(_decode_ModelField)),
        Field("precision", "precision", False, _decode_Precision),
        Field("dry_run", "dry_run", False, _boolean),
    )


@dataclass(frozen=True, kw_only=True)
class ExperimentRunEstimate(Payload):
    """The ExperimentRunEstimate schema."""

    estimate: Estimate

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("estimate", "estimate", True, _record(Estimate)),
    )


ExperimentRunCreated = ExperimentRun | ExperimentRunEstimate
_decode_ExperimentRunCreated: Decoder = _union(
    _record(ExperimentRun),
    _record(ExperimentRunEstimate),
)


@dataclass(frozen=True, kw_only=True)
class ExperimentRunList(Payload):
    """The ExperimentRunList schema."""

    runs: tuple[ExperimentRun, ...]

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("runs", "runs", True, _items(_record(ExperimentRun))),
    )


@dataclass(frozen=True, kw_only=True)
class Slice(Payload):
    """The Slice schema."""

    column: str
    value: str
    rows: int
    score: float
    delta: float

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("column", "column", True, _text),
        Field("value", "value", True, _text),
        Field("rows", "rows", True, _integer),
        Field("score", "score", True, _number),
        Field("delta", "delta", True, _number),
    )


@dataclass(frozen=True, kw_only=True)
class SliceList(Payload):
    """The SliceList schema."""

    slices: tuple[Slice, ...]

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("slices", "slices", True, _items(_record(Slice))),
    )


@dataclass(frozen=True, kw_only=True)
class TelemetrySpan(Payload):
    """One phase of a request or a model's run, in seconds since its origin."""

    stage: Literal["start", "queue", "load", "encode", "decode"]
    phase: str
    from_: float
    to: float
    ongoing: bool

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field(
            "stage",
            "stage",
            True,
            _literal("start", "queue", "load", "encode", "decode"),
        ),
        Field("phase", "phase", True, _text),
        Field("from", "from_", True, _number),
        Field("to", "to", True, _number),
        Field("ongoing", "ongoing", True, _boolean),
    )


@dataclass(frozen=True, kw_only=True)
class TelemetryContext(Payload):
    """The TelemetryContext schema.

    how a request's context was read, its `Reading`, and whether its encode was a hit
    """

    rows: int
    read: ReadRows
    how: ReadHow
    why: ReadWhy
    encode: str | None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("rows", "rows", True, _integer),
        Field("read", "read", True, _decode_ReadRows),
        Field("how", "how", True, _decode_ReadHow),
        Field("why", "why", True, _decode_ReadWhy),
        Field("encode", "encode", True, _union(_text, _null)),
    )


@dataclass(frozen=True, kw_only=True)
class TelemetryContainer(Payload):
    """The TelemetryContainer schema.

    the container that served a request: its GPUs, how it started and how the context
    was read
    """

    id: str | None
    gpu: str | None
    gpus: int | None
    start: str | None
    snapshot: str | None
    snapshot_seconds: float | None
    ready_at: float | None
    context: TelemetryContext | None
    first_rows: float | None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("id", "id", True, _union(_text, _null)),
        Field("gpu", "gpu", True, _union(_text, _null)),
        Field("gpus", "gpus", True, _union(_integer, _null)),
        Field("start", "start", True, _union(_text, _null)),
        Field("snapshot", "snapshot", True, _union(_text, _null)),
        Field("snapshot_seconds", "snapshot_seconds", True, _union(_number, _null)),
        Field("ready_at", "ready_at", True, _union(_number, _null)),
        Field("context", "context", True, _union(_record(TelemetryContext), _null)),
        Field("first_rows", "first_rows", True, _union(_number, _null)),
    )


FallbackCode = Literal[
    "not_built",
    "arena",
    "schedule",
    "devices",
    "unavailable",
    "not_loaded",
    "failed",
]
_decode_FallbackCode: Decoder = _literal(
    "not_built",
    "arena",
    "schedule",
    "devices",
    "unavailable",
    "not_loaded",
    "failed",
)


@dataclass(frozen=True, kw_only=True)
class TelemetryBackend(Payload):
    """Backend call counts for one stage of an inference request or experiment lane."""

    backend: Literal["gfir", "xla", "mixed"]
    gfir_calls: int
    xla_calls: int
    why: tuple[FallbackCode, ...]

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("backend", "backend", True, _literal("gfir", "xla", "mixed")),
        Field("gfir_calls", "gfir_calls", True, _integer),
        Field("xla_calls", "xla_calls", True, _integer),
        Field("why", "why", True, _items(_decode_FallbackCode)),
    )


TelemetryBackends = dict[str, TelemetryBackend]
_decode_TelemetryBackends: Decoder = _mapping(_record(TelemetryBackend))


@dataclass(frozen=True, kw_only=True)
class TelemetryEvent(Payload):
    """The TelemetryEvent schema.

    one event of a run or a request, in seconds since its origin; docs/telemetry.md in
    gfi names each
    """

    id: int
    at: float
    level: Literal["info", "warn"]
    source: Literal["plane", "modal", "gf-server", "engine"]
    event: str
    model: str | None
    container: str | None
    request_id: str | None
    message: str

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("id", "id", True, _integer),
        Field("at", "at", True, _number),
        Field("level", "level", True, _literal("info", "warn")),
        Field(
            "source",
            "source",
            True,
            _literal("plane", "modal", "gf-server", "engine"),
        ),
        Field("event", "event", True, _text),
        Field("model", "model", True, _union(_text, _null)),
        Field("container", "container", True, _union(_text, _null)),
        Field("request_id", "request_id", True, _union(_text, _null)),
        Field("message", "message", True, _text),
    )


@dataclass(frozen=True, kw_only=True)
class LatestAnswer(Payload):
    """One held-out row a model answered: its id, its answer and its truth."""

    id: str | float | bool | None
    label: str | float | bool | None
    probabilities: dict[str, float] | None
    actual: str | float | bool | None
    at: float | None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("id", "id", True, _union(_text, _number, _boolean, _null)),
        Field("label", "label", True, _union(_text, _number, _boolean, _null)),
        Field("probabilities", "probabilities", True, _union(_mapping(_number), _null)),
        Field("actual", "actual", True, _union(_text, _number, _boolean, _null)),
        Field("at", "at", True, _union(_number, _null)),
    )


@dataclass(frozen=True, kw_only=True)
class ProbabilityHistogram(Payload):
    """The ProbabilityHistogram schema.

    the answers so far by their positive class's probability, in twentieths from 0 to 1
    """

    class_: str | float | bool | None
    counts: tuple[int, ...]

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("class", "class_", True, _union(_text, _number, _boolean, _null)),
        Field("counts", "counts", True, _items(_integer)),
    )


@dataclass(frozen=True, kw_only=True)
class ModelTelemetry(Payload):
    """One model of a run: its rows, its stages and the container that served it."""

    model: ModelField
    short: str | None
    state: str
    rows: int
    total: int
    stage: str | None
    container: TelemetryContainer | None
    stages: tuple[TelemetrySpan, ...]
    phases: dict[str, float]
    stage_seconds: dict[str, float]
    first_rows: float | None
    backends: TelemetryBackends
    seconds: float | None
    latest: tuple[LatestAnswer, ...] | None = None
    histogram: ProbabilityHistogram | None = None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("model", "model", True, _decode_ModelField),
        Field("short", "short", True, _union(_text, _null)),
        Field("state", "state", True, _text),
        Field("rows", "rows", True, _integer),
        Field("total", "total", True, _integer),
        Field("stage", "stage", True, _union(_text, _null)),
        Field(
            "container",
            "container",
            True,
            _union(_record(TelemetryContainer), _null),
        ),
        Field("stages", "stages", True, _items(_record(TelemetrySpan))),
        Field("phases", "phases", True, _mapping(_number)),
        Field("stage_seconds", "stage_seconds", True, _mapping(_number)),
        Field("first_rows", "first_rows", True, _union(_number, _null)),
        Field("backends", "backends", True, _decode_TelemetryBackends),
        Field("seconds", "seconds", True, _union(_number, _null)),
        Field("latest", "latest", False, _items(_record(LatestAnswer))),
        Field(
            "histogram",
            "histogram",
            False,
            _union(_record(ProbabilityHistogram), _null),
        ),
    )


@dataclass(frozen=True, kw_only=True)
class RunTelemetry(Payload):
    """The RunTelemetry schema."""

    number: int
    state: str
    started: float | None
    now: float
    elapsed_seconds: float
    held_rows: int
    models: tuple[ModelTelemetry, ...]
    events: tuple[TelemetryEvent, ...]
    next: str

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("number", "number", True, _integer),
        Field("state", "state", True, _text),
        Field("started", "started", True, _union(_number, _null)),
        Field("now", "now", True, _number),
        Field("elapsed_seconds", "elapsed_seconds", True, _number),
        Field("held_rows", "held_rows", True, _integer),
        Field("models", "models", True, _items(_record(ModelTelemetry))),
        Field("events", "events", True, _items(_record(TelemetryEvent))),
        Field("next", "next", True, _text),
    )


@dataclass(frozen=True, kw_only=True)
class RequestSummary(Payload):
    """One request as the recent requests list it."""

    request_id: str
    environment: str | None
    revision: int | None
    model: str | None
    received: float
    status: Literal["answering", "answered", "failed"]
    code: str | None
    rows: int | None
    start: str | None
    context_encode: str | None
    container: str | None
    gpu: str | None
    gpus: int | None
    first_row_seconds: float | None
    latency_seconds: float | None
    turned_away: int
    seconds: float | None
    message: str | None = None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("request_id", "request_id", True, _text),
        Field("environment", "environment", True, _union(_text, _null)),
        Field("revision", "revision", True, _union(_integer, _null)),
        Field("model", "model", True, _union(_text, _null)),
        Field("received", "received", True, _number),
        Field("status", "status", True, _literal("answering", "answered", "failed")),
        Field("code", "code", True, _union(_text, _null)),
        Field("message", "message", False, _union(_text, _null)),
        Field("rows", "rows", True, _union(_integer, _null)),
        Field("start", "start", True, _union(_text, _null)),
        Field("context_encode", "context_encode", True, _union(_text, _null)),
        Field("container", "container", True, _union(_text, _null)),
        Field("gpu", "gpu", True, _union(_text, _null)),
        Field("gpus", "gpus", True, _union(_integer, _null)),
        Field("first_row_seconds", "first_row_seconds", True, _union(_number, _null)),
        Field("latency_seconds", "latency_seconds", True, _union(_number, _null)),
        Field("turned_away", "turned_away", True, _integer),
        Field("seconds", "seconds", True, _union(_number, _null)),
    )


@dataclass(frozen=True, kw_only=True)
class RequestsToday(Payload):
    """The RequestsToday schema."""

    day: str
    requests: int
    warm_p50_seconds: float | None
    cold_p50_seconds: float | None
    cold_starts: int
    containers: int
    containers_state: str | None
    recent: tuple[RequestSummary, ...]

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("day", "day", True, _text),
        Field("requests", "requests", True, _integer),
        Field("warm_p50_seconds", "warm_p50_seconds", True, _union(_number, _null)),
        Field("cold_p50_seconds", "cold_p50_seconds", True, _union(_number, _null)),
        Field("cold_starts", "cold_starts", True, _integer),
        Field("containers", "containers", True, _integer),
        Field("containers_state", "containers_state", True, _union(_text, _null)),
        Field("recent", "recent", True, _items(_record(RequestSummary))),
    )


@dataclass(frozen=True, kw_only=True)
class RowBack(Payload):
    """The RowBack schema.

    one row of a request's answer, as the answer holds it, and when it came in seconds
    since the request
    """

    row: dict[str, Any]
    at: float | None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("row", "row", True, _mapping(_any)),
        Field("at", "at", True, _union(_number, _null)),
    )


@dataclass(frozen=True, kw_only=True)
class RequestServed(Payload):
    """The upstream that answered a request.

    The standalone TabICLv2 replica reports modal-tabicl. XLA pools report modal or
    gfc, with -lanes for experiment lanes.
    """

    upstream: str

    FIELDS: ClassVar[tuple[Field, ...]] = (Field("upstream", "upstream", True, _text),)


@dataclass(frozen=True, kw_only=True)
class RequestTelemetry(Payload):
    """The RequestTelemetry schema."""

    request_id: str
    kind: Literal["predictor", "experiment"]
    subject: str
    environment: str | None
    revision: int | None
    model: str | None
    received: float
    status: Literal["answering", "answered", "failed"]
    code: str | None
    rows: int | None
    rows_done: int
    start: str | None
    context_encode: str | None
    container: TelemetryContainer
    backends: TelemetryBackends
    gpu: str | None
    gpus: int | None
    first_row_seconds: float | None
    latency_seconds: float | None
    turned_away: int
    seconds: float | None
    stage: str | None
    stages: tuple[TelemetrySpan, ...]
    events: tuple[TelemetryEvent, ...]
    rows_back: tuple[RowBack, ...] | None
    message: str | None = None
    progress: PredictionProgress | None = None
    served: RequestServed | None = None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("request_id", "request_id", True, _text),
        Field("kind", "kind", True, _literal("predictor", "experiment")),
        Field("subject", "subject", True, _text),
        Field("environment", "environment", True, _union(_text, _null)),
        Field("revision", "revision", True, _union(_integer, _null)),
        Field("model", "model", True, _union(_text, _null)),
        Field("received", "received", True, _number),
        Field("status", "status", True, _literal("answering", "answered", "failed")),
        Field("code", "code", True, _union(_text, _null)),
        Field("message", "message", False, _union(_text, _null)),
        Field("rows", "rows", True, _union(_integer, _null)),
        Field("rows_done", "rows_done", True, _integer),
        Field("start", "start", True, _union(_text, _null)),
        Field("context_encode", "context_encode", True, _union(_text, _null)),
        Field("container", "container", True, _record(TelemetryContainer)),
        Field("backends", "backends", True, _decode_TelemetryBackends),
        Field("gpu", "gpu", True, _union(_text, _null)),
        Field("gpus", "gpus", True, _union(_integer, _null)),
        Field("first_row_seconds", "first_row_seconds", True, _union(_number, _null)),
        Field("latency_seconds", "latency_seconds", True, _union(_number, _null)),
        Field("turned_away", "turned_away", True, _integer),
        Field("seconds", "seconds", True, _union(_number, _null)),
        Field("stage", "stage", True, _union(_text, _null)),
        Field("stages", "stages", True, _items(_record(TelemetrySpan))),
        Field("events", "events", True, _items(_record(TelemetryEvent))),
        Field(
            "progress",
            "progress",
            False,
            _union(_record(PredictionProgress), _null),
        ),
        Field("rows_back", "rows_back", True, _union(_items(_record(RowBack)), _null)),
        Field("served", "served", False, _union(_record(RequestServed), _null)),
    )


@dataclass(frozen=True, kw_only=True)
class HeldRows(Payload):
    """The held-out rows with one model's predictions beside them."""

    model: ModelField
    rows: tuple[Row, ...]
    next: str | None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("model", "model", True, _decode_ModelField),
        Field("rows", "rows", True, _items(_decode_Row)),
        Field("next", "next", True, _union(_text, _null)),
    )


@dataclass(frozen=True, kw_only=True)
class SpecPatch(Payload):
    """The spec fields that change; `null` clears one."""

    context: str | None = None
    model: ModelField | None = None
    target: str | None = None
    task: Task | None = None
    id: str | None = None
    time: str | None = None
    inputs: tuple[str, ...] | None = None
    exclude: tuple[str, ...] | None = None
    types: dict[str, ColumnType] | None = None
    series: tuple[str, ...] | None = None
    frequency: str | float | None = None
    horizon: int | None = None
    quantiles: tuple[float, ...] | None = None
    past: tuple[str, ...] | None = None
    future: tuple[str, ...] | None = None
    selection: Selection | None = None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field(
            "context",
            "context",
            False,
            _union(_pattern("^[a-z][a-z0-9-]{0,62}(@[1-9][0-9]{0,8})?$"), _null),
        ),
        Field("model", "model", False, _union(_decode_ModelField, _null)),
        Field("target", "target", False, _union(_text, _null)),
        Field("task", "task", False, _union(_decode_Task, _null)),
        Field("id", "id", False, _union(_text, _null)),
        Field("time", "time", False, _union(_text, _null)),
        Field("inputs", "inputs", False, _union(_items(_text), _null)),
        Field("exclude", "exclude", False, _union(_items(_text), _null)),
        Field("types", "types", False, _union(_mapping(_decode_ColumnType), _null)),
        Field("series", "series", False, _union(_items(_text), _null)),
        Field("frequency", "frequency", False, _union(_union(_text, _number), _null)),
        Field("horizon", "horizon", False, _union(_integer, _null)),
        Field("quantiles", "quantiles", False, _union(_items(_number), _null)),
        Field("past", "past", False, _union(_items(_text), _null)),
        Field("future", "future", False, _union(_items(_text), _null)),
        Field("selection", "selection", False, _union(_record(Selection), _null)),
    )


@dataclass(frozen=True, kw_only=True)
class PredictorUpdate(Payload):
    """The PredictorUpdate schema."""

    spec: SpecPatch
    env: Name
    dry_run: bool | None = None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("spec", "spec", True, _record(SpecPatch)),
        Field("env", "env", True, _decode_Name),
        Field("dry_run", "dry_run", False, _boolean),
    )


@dataclass(frozen=True, kw_only=True)
class PredictorDeploy(Payload):
    """The PredictorDeploy schema."""

    spec: Spec
    env: Name
    dry_run: bool | None = None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("spec", "spec", True, _record(Spec)),
        Field("env", "env", True, _decode_Name),
        Field("dry_run", "dry_run", False, _boolean),
    )


@dataclass(frozen=True, kw_only=True)
class Change(Payload):
    """The Change schema."""

    field: str
    before: str | None
    after: str | None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("field", "field", True, _text),
        Field("before", "before", True, _union(_text, _null)),
        Field("after", "after", True, _union(_text, _null)),
    )


@dataclass(frozen=True, kw_only=True)
class Deploy(Payload):
    """What a create, update or deploy did; `unchanged` wrote nothing.

    The environment is `starting` until its replica is ready, which `environments.get`
    reports
    """

    predictor: Name
    env: Name
    action: Literal["created", "updated", "unchanged"]
    changes: tuple[Change, ...]
    revision: Revision
    environment: Environment | None
    warnings: tuple[str, ...] | None = None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("predictor", "predictor", True, _decode_Name),
        Field("env", "env", True, _decode_Name),
        Field("action", "action", True, _literal("created", "updated", "unchanged")),
        Field("changes", "changes", True, _items(_record(Change))),
        Field("warnings", "warnings", False, _items(_text)),
        Field("revision", "revision", True, _record(Revision)),
        Field("environment", "environment", True, _union(_record(Environment), _null)),
    )


@dataclass(frozen=True, kw_only=True)
class PredictorInfo(Payload):
    """A named, versioned endpoint: its latest revision's spec and each environment."""

    name: Name
    spec: Spec
    resolved: Resolved
    revision: int
    environments: dict[str, Environment]
    origin: Origin
    created: str
    url: str

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("name", "name", True, _decode_Name),
        Field("spec", "spec", True, _record(Spec)),
        Field("resolved", "resolved", True, _record(Resolved)),
        Field("revision", "revision", True, _integer),
        Field("environments", "environments", True, _mapping(_record(Environment))),
        Field("origin", "origin", True, _record(Origin)),
        Field("created", "created", True, _text),
        Field("url", "url", True, _text),
    )


@dataclass(frozen=True, kw_only=True)
class PredictorInfoList(Payload):
    """The PredictorInfoList schema."""

    predictors: tuple[PredictorInfo, ...]

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("predictors", "predictors", True, _items(_record(PredictorInfo))),
    )


@dataclass(frozen=True, kw_only=True)
class EstimateQuery(Payload):
    """The EstimateQuery schema."""

    model: ModelField
    context_rows: int
    queries: int
    task: Task | None = None
    inputs: int | None = None
    timestamps: int | None = None
    precision: Precision | None = None
    shared: bool | None = None
    keys: int | None = None
    selection: Selection | None = None
    windows: int | None = None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("model", "model", True, _decode_ModelField),
        Field("task", "task", False, _decode_Task),
        Field("context_rows", "context_rows", True, _integer),
        Field("queries", "queries", True, _integer),
        Field("inputs", "inputs", False, _integer),
        Field("timestamps", "timestamps", False, _integer),
        Field("precision", "precision", False, _decode_Precision),
        Field("shared", "shared", False, _boolean),
        Field("keys", "keys", False, _integer),
        Field("selection", "selection", False, _record(Selection)),
        Field("windows", "windows", False, _integer),
    )


@dataclass(frozen=True, kw_only=True)
class FineTuneEstimateQuery(Payload):
    """The FineTuneEstimateQuery schema."""

    model: ModelField
    steps: int
    task: Task | None = None
    rows_per_step: int | None = None
    columns: int | None = None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("model", "model", True, _decode_ModelField),
        Field("task", "task", False, _decode_Task),
        Field("steps", "steps", True, _integer),
        Field("rows_per_step", "rows_per_step", False, _integer),
        Field("columns", "columns", False, _integer),
    )


@dataclass(frozen=True, kw_only=True)
class SourceCreate(Payload):
    """The SourceCreate schema."""

    name: Name
    kind: SourceKind
    config: dict[str, str]
    secret: str | None = None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("name", "name", True, _decode_Name),
        Field("kind", "kind", True, _decode_SourceKind),
        Field("config", "config", True, _mapping(_text)),
        Field("secret", "secret", False, _text),
    )


@dataclass(frozen=True, kw_only=True)
class SourceTable(Payload):
    """A table of the source's location, as the warehouse lists it."""

    name: str
    type: str
    readable: bool

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("name", "name", True, _text),
        Field("type", "type", True, _text),
        Field("readable", "readable", True, _boolean),
    )


@dataclass(frozen=True, kw_only=True)
class SourceTables(Payload):
    """The SourceTables schema.

    the tables of the source's location, the BigQuery `project` and `dataset`, whose
    names start with `prefix`; `more` says the warehouse holds more than were listed
    """

    project: str
    dataset: str
    tables: tuple[SourceTable, ...]
    more: bool

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("project", "project", True, _text),
        Field("dataset", "dataset", True, _text),
        Field("tables", "tables", True, _items(_record(SourceTable))),
        Field("more", "more", True, _boolean),
    )


@dataclass(frozen=True, kw_only=True)
class SourcePreview(Payload):
    """One `table` or a `sql` query; the answer is its first 20 rows."""

    table: str | None = None
    sql: str | None = None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("table", "table", False, _text),
        Field("sql", "sql", False, _text),
    )


@dataclass(frozen=True, kw_only=True)
class SourceColumn(Payload):
    """A column as the warehouse declares it."""

    name: str
    type: str
    mode: str

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("name", "name", True, _text),
        Field("type", "type", True, _text),
        Field("mode", "mode", True, _text),
    )


@dataclass(frozen=True, kw_only=True)
class SourceSample(Payload):
    """The SourceSample schema.

    a table's columns, its size, and its first rows as `sample`, one array per row in
    the columns' order; a view or other table that cannot be read without a job is not
    `readable`, and has no sample. `rows` and `bytes` are 0 where the warehouse does
    not say
    """

    source: Name
    table: str
    location: str
    type: str
    readable: bool
    rows: int
    bytes: int
    columns: tuple[SourceColumn, ...]
    sample: tuple[tuple[Any, ...], ...]

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("source", "source", True, _decode_Name),
        Field("table", "table", True, _text),
        Field("location", "location", True, _text),
        Field("type", "type", True, _text),
        Field("readable", "readable", True, _boolean),
        Field("rows", "rows", True, _integer),
        Field("bytes", "bytes", True, _integer),
        Field("columns", "columns", True, _items(_record(SourceColumn))),
        Field("sample", "sample", True, _items(_items(_any))),
    )


@dataclass(frozen=True, kw_only=True)
class SourcePreviewReply(Payload):
    """The SourcePreviewReply schema."""

    api_version: Literal["gf/v1"] = "gf/v1"
    request_id: str
    resource: Resource
    result: SourceSample
    project: Name | None = None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("api_version", "api_version", True, _literal("gf/v1")),
        Field("project", "project", False, _decode_Name),
        Field("request_id", "request_id", True, _pattern("^[\\x20-\\x7e]+$")),
        Field("resource", "resource", True, _record(Resource)),
        Field("result", "result", True, _record(SourceSample)),
    )


@dataclass(frozen=True, kw_only=True)
class KeyDeleted(Payload):
    """The KeyDeleted schema."""

    id: str
    deleted: Literal[True] = True

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("id", "id", True, _text),
        Field("deleted", "deleted", True, _literal(True)),
    )


@dataclass(frozen=True, kw_only=True)
class ContextReply(Payload):
    """The ContextReply schema."""

    api_version: Literal["gf/v1"] = "gf/v1"
    request_id: str
    resource: Resource
    result: Context
    project: Name | None = None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("api_version", "api_version", True, _literal("gf/v1")),
        Field("project", "project", False, _decode_Name),
        Field("request_id", "request_id", True, _pattern("^[\\x20-\\x7e]+$")),
        Field("resource", "resource", True, _record(Resource)),
        Field("result", "result", True, _record(Context)),
    )


@dataclass(frozen=True, kw_only=True)
class ContextListReply(Payload):
    """The ContextListReply schema."""

    api_version: Literal["gf/v1"] = "gf/v1"
    request_id: str
    resource: Resource
    result: ContextList
    project: Name | None = None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("api_version", "api_version", True, _literal("gf/v1")),
        Field("project", "project", False, _decode_Name),
        Field("request_id", "request_id", True, _pattern("^[\\x20-\\x7e]+$")),
        Field("resource", "resource", True, _record(Resource)),
        Field("result", "result", True, _record(ContextList)),
    )


@dataclass(frozen=True, kw_only=True)
class ContextVersionsReply(Payload):
    """The ContextVersionsReply schema."""

    api_version: Literal["gf/v1"] = "gf/v1"
    request_id: str
    resource: Resource
    result: ContextVersions
    project: Name | None = None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("api_version", "api_version", True, _literal("gf/v1")),
        Field("project", "project", False, _decode_Name),
        Field("request_id", "request_id", True, _pattern("^[\\x20-\\x7e]+$")),
        Field("resource", "resource", True, _record(Resource)),
        Field("result", "result", True, _record(ContextVersions)),
    )


@dataclass(frozen=True, kw_only=True)
class RowsReply(Payload):
    """The RowsReply schema."""

    api_version: Literal["gf/v1"] = "gf/v1"
    request_id: str
    resource: Resource
    result: Rows
    project: Name | None = None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("api_version", "api_version", True, _literal("gf/v1")),
        Field("project", "project", False, _decode_Name),
        Field("request_id", "request_id", True, _pattern("^[\\x20-\\x7e]+$")),
        Field("resource", "resource", True, _record(Resource)),
        Field("result", "result", True, _record(Rows)),
    )


@dataclass(frozen=True, kw_only=True)
class ReceivedReply(Payload):
    """The ReceivedReply schema."""

    api_version: Literal["gf/v1"] = "gf/v1"
    request_id: str
    resource: Resource
    result: Received
    project: Name | None = None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("api_version", "api_version", True, _literal("gf/v1")),
        Field("project", "project", False, _decode_Name),
        Field("request_id", "request_id", True, _pattern("^[\\x20-\\x7e]+$")),
        Field("resource", "resource", True, _record(Resource)),
        Field("result", "result", True, _record(Received)),
    )


@dataclass(frozen=True, kw_only=True)
class SnapshotReceived(Payload):
    """The SnapshotReceived schema.

    the bytes of a snapshot's upload the plane holds so far, of the `bytes` it declared
    """

    name: Name
    received: int
    bytes: int

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("name", "name", True, _decode_Name),
        Field("received", "received", True, _integer),
        Field("bytes", "bytes", True, _integer),
    )


@dataclass(frozen=True, kw_only=True)
class SnapshotReceivedReply(Payload):
    """The SnapshotReceivedReply schema."""

    api_version: Literal["gf/v1"] = "gf/v1"
    request_id: str
    resource: Resource
    result: SnapshotReceived
    project: Name | None = None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("api_version", "api_version", True, _literal("gf/v1")),
        Field("project", "project", False, _decode_Name),
        Field("request_id", "request_id", True, _pattern("^[\\x20-\\x7e]+$")),
        Field("resource", "resource", True, _record(Resource)),
        Field("result", "result", True, _record(SnapshotReceived)),
    )


@dataclass(frozen=True, kw_only=True)
class DeletedReply(Payload):
    """The DeletedReply schema."""

    api_version: Literal["gf/v1"] = "gf/v1"
    request_id: str
    resource: Resource
    result: Deleted
    project: Name | None = None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("api_version", "api_version", True, _literal("gf/v1")),
        Field("project", "project", False, _decode_Name),
        Field("request_id", "request_id", True, _pattern("^[\\x20-\\x7e]+$")),
        Field("resource", "resource", True, _record(Resource)),
        Field("result", "result", True, _record(Deleted)),
    )


@dataclass(frozen=True, kw_only=True)
class CodeReply(Payload):
    """The CodeReply schema."""

    api_version: Literal["gf/v1"] = "gf/v1"
    request_id: str
    resource: Resource
    result: Code
    project: Name | None = None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("api_version", "api_version", True, _literal("gf/v1")),
        Field("project", "project", False, _decode_Name),
        Field("request_id", "request_id", True, _pattern("^[\\x20-\\x7e]+$")),
        Field("resource", "resource", True, _record(Resource)),
        Field("result", "result", True, _record(Code)),
    )


@dataclass(frozen=True, kw_only=True)
class ExperimentReply(Payload):
    """The ExperimentReply schema."""

    api_version: Literal["gf/v1"] = "gf/v1"
    request_id: str
    resource: Resource
    result: Experiment
    project: Name | None = None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("api_version", "api_version", True, _literal("gf/v1")),
        Field("project", "project", False, _decode_Name),
        Field("request_id", "request_id", True, _pattern("^[\\x20-\\x7e]+$")),
        Field("resource", "resource", True, _record(Resource)),
        Field("result", "result", True, _record(Experiment)),
    )


@dataclass(frozen=True, kw_only=True)
class ExperimentCreatedReply(Payload):
    """The ExperimentCreatedReply schema."""

    api_version: Literal["gf/v1"] = "gf/v1"
    request_id: str
    resource: Resource
    result: ExperimentCreated
    project: Name | None = None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("api_version", "api_version", True, _literal("gf/v1")),
        Field("project", "project", False, _decode_Name),
        Field("request_id", "request_id", True, _pattern("^[\\x20-\\x7e]+$")),
        Field("resource", "resource", True, _record(Resource)),
        Field("result", "result", True, _decode_ExperimentCreated),
    )


@dataclass(frozen=True, kw_only=True)
class ExperimentListReply(Payload):
    """The ExperimentListReply schema."""

    api_version: Literal["gf/v1"] = "gf/v1"
    request_id: str
    resource: Resource
    result: ExperimentList
    project: Name | None = None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("api_version", "api_version", True, _literal("gf/v1")),
        Field("project", "project", False, _decode_Name),
        Field("request_id", "request_id", True, _pattern("^[\\x20-\\x7e]+$")),
        Field("resource", "resource", True, _record(Resource)),
        Field("result", "result", True, _record(ExperimentList)),
    )


@dataclass(frozen=True, kw_only=True)
class ExperimentRunReply(Payload):
    """The ExperimentRunReply schema."""

    api_version: Literal["gf/v1"] = "gf/v1"
    request_id: str
    resource: Resource
    result: ExperimentRun
    project: Name | None = None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("api_version", "api_version", True, _literal("gf/v1")),
        Field("project", "project", False, _decode_Name),
        Field("request_id", "request_id", True, _pattern("^[\\x20-\\x7e]+$")),
        Field("resource", "resource", True, _record(Resource)),
        Field("result", "result", True, _record(ExperimentRun)),
    )


@dataclass(frozen=True, kw_only=True)
class ExperimentRunCreatedReply(Payload):
    """The ExperimentRunCreatedReply schema."""

    api_version: Literal["gf/v1"] = "gf/v1"
    request_id: str
    resource: Resource
    result: ExperimentRunCreated
    project: Name | None = None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("api_version", "api_version", True, _literal("gf/v1")),
        Field("project", "project", False, _decode_Name),
        Field("request_id", "request_id", True, _pattern("^[\\x20-\\x7e]+$")),
        Field("resource", "resource", True, _record(Resource)),
        Field("result", "result", True, _decode_ExperimentRunCreated),
    )


@dataclass(frozen=True, kw_only=True)
class ExperimentRunListReply(Payload):
    """The ExperimentRunListReply schema."""

    api_version: Literal["gf/v1"] = "gf/v1"
    request_id: str
    resource: Resource
    result: ExperimentRunList
    project: Name | None = None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("api_version", "api_version", True, _literal("gf/v1")),
        Field("project", "project", False, _decode_Name),
        Field("request_id", "request_id", True, _pattern("^[\\x20-\\x7e]+$")),
        Field("resource", "resource", True, _record(Resource)),
        Field("result", "result", True, _record(ExperimentRunList)),
    )


@dataclass(frozen=True, kw_only=True)
class SliceListReply(Payload):
    """The SliceListReply schema."""

    api_version: Literal["gf/v1"] = "gf/v1"
    request_id: str
    resource: Resource
    result: SliceList
    project: Name | None = None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("api_version", "api_version", True, _literal("gf/v1")),
        Field("project", "project", False, _decode_Name),
        Field("request_id", "request_id", True, _pattern("^[\\x20-\\x7e]+$")),
        Field("resource", "resource", True, _record(Resource)),
        Field("result", "result", True, _record(SliceList)),
    )


@dataclass(frozen=True, kw_only=True)
class RunTelemetryReply(Payload):
    """The RunTelemetryReply schema."""

    api_version: Literal["gf/v1"] = "gf/v1"
    request_id: str
    resource: Resource
    result: RunTelemetry
    project: Name | None = None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("api_version", "api_version", True, _literal("gf/v1")),
        Field("project", "project", False, _decode_Name),
        Field("request_id", "request_id", True, _pattern("^[\\x20-\\x7e]+$")),
        Field("resource", "resource", True, _record(Resource)),
        Field("result", "result", True, _record(RunTelemetry)),
    )


@dataclass(frozen=True, kw_only=True)
class RequestsTodayReply(Payload):
    """The RequestsTodayReply schema."""

    api_version: Literal["gf/v1"] = "gf/v1"
    request_id: str
    resource: Resource
    result: RequestsToday
    project: Name | None = None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("api_version", "api_version", True, _literal("gf/v1")),
        Field("project", "project", False, _decode_Name),
        Field("request_id", "request_id", True, _pattern("^[\\x20-\\x7e]+$")),
        Field("resource", "resource", True, _record(Resource)),
        Field("result", "result", True, _record(RequestsToday)),
    )


@dataclass(frozen=True, kw_only=True)
class RequestTelemetryReply(Payload):
    """The RequestTelemetryReply schema."""

    api_version: Literal["gf/v1"] = "gf/v1"
    request_id: str
    resource: Resource
    result: RequestTelemetry
    project: Name | None = None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("api_version", "api_version", True, _literal("gf/v1")),
        Field("project", "project", False, _decode_Name),
        Field("request_id", "request_id", True, _pattern("^[\\x20-\\x7e]+$")),
        Field("resource", "resource", True, _record(Resource)),
        Field("result", "result", True, _record(RequestTelemetry)),
    )


@dataclass(frozen=True, kw_only=True)
class HeldRowsReply(Payload):
    """The HeldRowsReply schema."""

    api_version: Literal["gf/v1"] = "gf/v1"
    request_id: str
    resource: Resource
    result: HeldRows
    project: Name | None = None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("api_version", "api_version", True, _literal("gf/v1")),
        Field("project", "project", False, _decode_Name),
        Field("request_id", "request_id", True, _pattern("^[\\x20-\\x7e]+$")),
        Field("resource", "resource", True, _record(Resource)),
        Field("result", "result", True, _record(HeldRows)),
    )


@dataclass(frozen=True, kw_only=True)
class DeployReply(Payload):
    """The DeployReply schema."""

    api_version: Literal["gf/v1"] = "gf/v1"
    request_id: str
    resource: Resource
    result: Deploy
    project: Name | None = None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("api_version", "api_version", True, _literal("gf/v1")),
        Field("project", "project", False, _decode_Name),
        Field("request_id", "request_id", True, _pattern("^[\\x20-\\x7e]+$")),
        Field("resource", "resource", True, _record(Resource)),
        Field("result", "result", True, _record(Deploy)),
    )


@dataclass(frozen=True, kw_only=True)
class PredictorInfoReply(Payload):
    """The PredictorInfoReply schema."""

    api_version: Literal["gf/v1"] = "gf/v1"
    request_id: str
    resource: Resource
    result: PredictorInfo
    project: Name | None = None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("api_version", "api_version", True, _literal("gf/v1")),
        Field("project", "project", False, _decode_Name),
        Field("request_id", "request_id", True, _pattern("^[\\x20-\\x7e]+$")),
        Field("resource", "resource", True, _record(Resource)),
        Field("result", "result", True, _record(PredictorInfo)),
    )


@dataclass(frozen=True, kw_only=True)
class PredictorInfoListReply(Payload):
    """The PredictorInfoListReply schema."""

    api_version: Literal["gf/v1"] = "gf/v1"
    request_id: str
    resource: Resource
    result: PredictorInfoList
    project: Name | None = None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("api_version", "api_version", True, _literal("gf/v1")),
        Field("project", "project", False, _decode_Name),
        Field("request_id", "request_id", True, _pattern("^[\\x20-\\x7e]+$")),
        Field("resource", "resource", True, _record(Resource)),
        Field("result", "result", True, _record(PredictorInfoList)),
    )


@dataclass(frozen=True, kw_only=True)
class EstimateReply(Payload):
    """The EstimateReply schema."""

    api_version: Literal["gf/v1"] = "gf/v1"
    request_id: str
    resource: Resource
    result: Estimate | FineTuneEstimate
    project: Name | None = None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("api_version", "api_version", True, _literal("gf/v1")),
        Field("project", "project", False, _decode_Name),
        Field("request_id", "request_id", True, _pattern("^[\\x20-\\x7e]+$")),
        Field("resource", "resource", True, _record(Resource)),
        Field(
            "result",
            "result",
            True,
            _union(_record(Estimate), _record(FineTuneEstimate)),
        ),
    )


@dataclass(frozen=True, kw_only=True)
class SourceReply(Payload):
    """The SourceReply schema."""

    api_version: Literal["gf/v1"] = "gf/v1"
    request_id: str
    resource: Resource
    result: Source
    project: Name | None = None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("api_version", "api_version", True, _literal("gf/v1")),
        Field("project", "project", False, _decode_Name),
        Field("request_id", "request_id", True, _pattern("^[\\x20-\\x7e]+$")),
        Field("resource", "resource", True, _record(Resource)),
        Field("result", "result", True, _record(Source)),
    )


@dataclass(frozen=True, kw_only=True)
class SourceTablesReply(Payload):
    """The SourceTablesReply schema."""

    api_version: Literal["gf/v1"] = "gf/v1"
    request_id: str
    resource: Resource
    result: SourceTables
    project: Name | None = None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("api_version", "api_version", True, _literal("gf/v1")),
        Field("project", "project", False, _decode_Name),
        Field("request_id", "request_id", True, _pattern("^[\\x20-\\x7e]+$")),
        Field("resource", "resource", True, _record(Resource)),
        Field("result", "result", True, _record(SourceTables)),
    )


@dataclass(frozen=True, kw_only=True)
class KeyDeletedReply(Payload):
    """The KeyDeletedReply schema."""

    api_version: Literal["gf/v1"] = "gf/v1"
    request_id: str
    resource: Resource
    result: KeyDeleted
    project: Name | None = None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("api_version", "api_version", True, _literal("gf/v1")),
        Field("project", "project", False, _decode_Name),
        Field("request_id", "request_id", True, _pattern("^[\\x20-\\x7e]+$")),
        Field("resource", "resource", True, _record(Resource)),
        Field("result", "result", True, _record(KeyDeleted)),
    )


@dataclass(frozen=True, kw_only=True)
class ContextCreateRequest(Payload):
    """The ContextCreateRequest schema."""

    api_version: Literal["gf/v1"] = "gf/v1"
    request_id: str
    resource: Resource
    payload: ContextCreate
    project: Name | None = None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("api_version", "api_version", True, _literal("gf/v1")),
        Field("project", "project", False, _decode_Name),
        Field("request_id", "request_id", True, _pattern("^[\\x20-\\x7e]+$")),
        Field("resource", "resource", True, _record(Resource)),
        Field("payload", "payload", True, _record(ContextCreate)),
    )


@dataclass(frozen=True, kw_only=True)
class ContextUploadRequest(Payload):
    """The ContextUploadRequest schema."""

    api_version: Literal["gf/v1"] = "gf/v1"
    request_id: str
    resource: Resource
    payload: ContextUpload
    project: Name | None = None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("api_version", "api_version", True, _literal("gf/v1")),
        Field("project", "project", False, _decode_Name),
        Field("request_id", "request_id", True, _pattern("^[\\x20-\\x7e]+$")),
        Field("resource", "resource", True, _record(Resource)),
        Field("payload", "payload", True, _record(ContextUpload)),
    )


@dataclass(frozen=True, kw_only=True)
class ExperimentCreateRequest(Payload):
    """The ExperimentCreateRequest schema."""

    api_version: Literal["gf/v1"] = "gf/v1"
    request_id: str
    resource: Resource
    payload: ExperimentCreate
    project: Name | None = None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("api_version", "api_version", True, _literal("gf/v1")),
        Field("project", "project", False, _decode_Name),
        Field("request_id", "request_id", True, _pattern("^[\\x20-\\x7e]+$")),
        Field("resource", "resource", True, _record(Resource)),
        Field("payload", "payload", True, _record(ExperimentCreate)),
    )


@dataclass(frozen=True, kw_only=True)
class ExperimentUpdateRequest(Payload):
    """The ExperimentUpdateRequest schema."""

    api_version: Literal["gf/v1"] = "gf/v1"
    request_id: str
    resource: Resource
    payload: ExperimentUpdate
    project: Name | None = None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("api_version", "api_version", True, _literal("gf/v1")),
        Field("project", "project", False, _decode_Name),
        Field("request_id", "request_id", True, _pattern("^[\\x20-\\x7e]+$")),
        Field("resource", "resource", True, _record(Resource)),
        Field("payload", "payload", True, _record(ExperimentUpdate)),
    )


@dataclass(frozen=True, kw_only=True)
class ExperimentRunCreateRequest(Payload):
    """The ExperimentRunCreateRequest schema."""

    api_version: Literal["gf/v1"] = "gf/v1"
    request_id: str
    resource: Resource
    payload: ExperimentRunCreate
    project: Name | None = None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("api_version", "api_version", True, _literal("gf/v1")),
        Field("project", "project", False, _decode_Name),
        Field("request_id", "request_id", True, _pattern("^[\\x20-\\x7e]+$")),
        Field("resource", "resource", True, _record(Resource)),
        Field("payload", "payload", True, _record(ExperimentRunCreate)),
    )


@dataclass(frozen=True, kw_only=True)
class PredictorUpdateRequest(Payload):
    """The PredictorUpdateRequest schema."""

    api_version: Literal["gf/v1"] = "gf/v1"
    request_id: str
    resource: Resource
    payload: PredictorUpdate
    project: Name | None = None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("api_version", "api_version", True, _literal("gf/v1")),
        Field("project", "project", False, _decode_Name),
        Field("request_id", "request_id", True, _pattern("^[\\x20-\\x7e]+$")),
        Field("resource", "resource", True, _record(Resource)),
        Field("payload", "payload", True, _record(PredictorUpdate)),
    )


@dataclass(frozen=True, kw_only=True)
class PredictorDeployRequest(Payload):
    """The PredictorDeployRequest schema."""

    api_version: Literal["gf/v1"] = "gf/v1"
    request_id: str
    resource: Resource
    payload: PredictorDeploy
    project: Name | None = None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("api_version", "api_version", True, _literal("gf/v1")),
        Field("project", "project", False, _decode_Name),
        Field("request_id", "request_id", True, _pattern("^[\\x20-\\x7e]+$")),
        Field("resource", "resource", True, _record(Resource)),
        Field("payload", "payload", True, _record(PredictorDeploy)),
    )


@dataclass(frozen=True, kw_only=True)
class EstimateQueryRequest(Payload):
    """The EstimateQueryRequest schema."""

    api_version: Literal["gf/v1"] = "gf/v1"
    request_id: str
    resource: Resource
    payload: EstimateQuery | FineTuneEstimateQuery
    project: Name | None = None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("api_version", "api_version", True, _literal("gf/v1")),
        Field("project", "project", False, _decode_Name),
        Field("request_id", "request_id", True, _pattern("^[\\x20-\\x7e]+$")),
        Field("resource", "resource", True, _record(Resource)),
        Field(
            "payload",
            "payload",
            True,
            _union(_record(EstimateQuery), _record(FineTuneEstimateQuery)),
        ),
    )


@dataclass(frozen=True, kw_only=True)
class SourceCreateRequest(Payload):
    """The SourceCreateRequest schema."""

    api_version: Literal["gf/v1"] = "gf/v1"
    request_id: str
    resource: Resource
    payload: SourceCreate
    project: Name | None = None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("api_version", "api_version", True, _literal("gf/v1")),
        Field("project", "project", False, _decode_Name),
        Field("request_id", "request_id", True, _pattern("^[\\x20-\\x7e]+$")),
        Field("resource", "resource", True, _record(Resource)),
        Field("payload", "payload", True, _record(SourceCreate)),
    )


@dataclass(frozen=True, kw_only=True)
class SourcePreviewRequest(Payload):
    """The SourcePreviewRequest schema."""

    api_version: Literal["gf/v1"] = "gf/v1"
    request_id: str
    resource: Resource
    payload: SourcePreview
    project: Name | None = None

    FIELDS: ClassVar[tuple[Field, ...]] = (
        Field("api_version", "api_version", True, _literal("gf/v1")),
        Field("project", "project", False, _decode_Name),
        Field("request_id", "request_id", True, _pattern("^[\\x20-\\x7e]+$")),
        Field("resource", "resource", True, _record(Resource)),
        Field("payload", "payload", True, _record(SourcePreview)),
    )


ROUTES: tuple[Route, ...] = (
    Route(
        "org.predictors.predict",
        "POST",
        "/v1/predictors/{name}/predict",
        QueriesRequest,
        ResultReply,
        "application/json",
    ),
    Route(
        "predictors.predict",
        "POST",
        "/v1/projects/{project}/predictors/{name}/predict",
        QueriesRequest,
        ResultReply,
        "application/json",
    ),
    Route(
        "org.predict",
        "POST",
        "/v1/predict",
        ManifestRequest,
        ResultReply,
        "application/json",
    ),
    Route(
        "predict",
        "POST",
        "/v1/projects/{project}/predict",
        ManifestRequest,
        ResultReply,
        "application/json",
    ),
    Route(
        "org.predictions.get",
        "GET",
        "/v1/predictions/{id}",
        None,
        ResultReply,
        None,
    ),
    Route(
        "predictions.get",
        "GET",
        "/v1/projects/{project}/predictions/{id}",
        None,
        ResultReply,
        None,
    ),
    Route(
        "org.environments.list",
        "GET",
        "/v1/predictors/{name}/environments",
        None,
        EnvironmentListReply,
        None,
    ),
    Route(
        "environments.list",
        "GET",
        "/v1/projects/{project}/predictors/{name}/environments",
        None,
        EnvironmentListReply,
        None,
    ),
    Route(
        "org.environments.get",
        "GET",
        "/v1/predictors/{name}/environments/{environment}",
        None,
        EnvironmentReply,
        None,
    ),
    Route(
        "environments.get",
        "GET",
        "/v1/projects/{project}/predictors/{name}/environments/{environment}",
        None,
        EnvironmentReply,
        None,
    ),
    Route(
        "org.environments.promote",
        "POST",
        "/v1/predictors/{name}/environments/{environment}/promote",
        PromoteRequest,
        EnvironmentReply,
        "application/json",
    ),
    Route(
        "environments.promote",
        "POST",
        "/v1/projects/{project}/predictors/{name}/environments/{environment}/promote",
        PromoteRequest,
        EnvironmentReply,
        "application/json",
    ),
    Route(
        "org.environments.rollback",
        "POST",
        "/v1/predictors/{name}/environments/{environment}/rollback",
        PromoteRequest,
        EnvironmentReply,
        "application/json",
    ),
    Route(
        "environments.rollback",
        "POST",
        "/v1/projects/{project}/predictors/{name}/environments/{environment}/rollback",
        PromoteRequest,
        EnvironmentReply,
        "application/json",
    ),
    Route(
        "org.environments.metrics",
        "GET",
        "/v1/predictors/{name}/environments/{environment}/metrics",
        None,
        MetricsReply,
        None,
    ),
    Route(
        "environments.metrics",
        "GET",
        "/v1/projects/{project}/predictors/{name}/environments/{environment}/metrics",
        None,
        MetricsReply,
        None,
    ),
    Route(
        "org.environments.logs",
        "GET",
        "/v1/predictors/{name}/environments/{environment}/logs",
        None,
        LogsReply,
        None,
    ),
    Route(
        "environments.logs",
        "GET",
        "/v1/projects/{project}/predictors/{name}/environments/{environment}/logs",
        None,
        LogsReply,
        None,
    ),
    Route(
        "org.environments.logs.histogram",
        "GET",
        "/v1/predictors/{name}/environments/{environment}/logs/histogram",
        None,
        LogHistogramReply,
        None,
    ),
    Route(
        "environments.logs.histogram",
        "GET",
        "/v1/projects/{project}/predictors/{name}/environments/{environment}/logs/histogram",
        None,
        LogHistogramReply,
        None,
    ),
    Route(
        "org.environments.requests",
        "GET",
        "/v1/predictors/{name}/environments/{environment}/requests",
        None,
        RequestsTodayReply,
        None,
    ),
    Route(
        "environments.requests",
        "GET",
        "/v1/projects/{project}/predictors/{name}/environments/{environment}/requests",
        None,
        RequestsTodayReply,
        None,
    ),
    Route(
        "org.environments.request",
        "GET",
        "/v1/predictors/{name}/environments/{environment}/requests/{request_id}",
        None,
        RequestTelemetryReply,
        None,
    ),
    Route(
        "environments.request",
        "GET",
        "/v1/projects/{project}/predictors/{name}/environments/{environment}/requests/{request_id}",
        None,
        RequestTelemetryReply,
        None,
    ),
    Route(
        "org.predictors.delete",
        "POST",
        "/v1/predictors/{name}/delete",
        EmptyRequest,
        PredictorDeletedReply,
        "application/json",
    ),
    Route(
        "predictors.delete",
        "POST",
        "/v1/projects/{project}/predictors/{name}/delete",
        EmptyRequest,
        PredictorDeletedReply,
        "application/json",
    ),
    Route("org.contexts.list", "GET", "/v1/contexts", None, ContextListReply, None),
    Route(
        "org.contexts.create",
        "POST",
        "/v1/contexts",
        ContextCreateRequest,
        ContextReply,
        "application/json",
    ),
    Route(
        "contexts.list",
        "GET",
        "/v1/projects/{project}/contexts",
        None,
        ContextListReply,
        None,
    ),
    Route(
        "contexts.create",
        "POST",
        "/v1/projects/{project}/contexts",
        ContextCreateRequest,
        ContextReply,
        "application/json",
    ),
    Route("org.contexts.get", "GET", "/v1/contexts/{name}", None, ContextReply, None),
    Route(
        "contexts.get",
        "GET",
        "/v1/projects/{project}/contexts/{name}",
        None,
        ContextReply,
        None,
    ),
    Route(
        "org.contexts.versions",
        "GET",
        "/v1/contexts/{name}/versions",
        None,
        ContextVersionsReply,
        None,
    ),
    Route(
        "org.contexts.upload",
        "POST",
        "/v1/contexts/{name}/versions",
        ContextUploadRequest,
        ContextReply,
        "application/json",
    ),
    Route(
        "contexts.versions",
        "GET",
        "/v1/projects/{project}/contexts/{name}/versions",
        None,
        ContextVersionsReply,
        None,
    ),
    Route(
        "contexts.upload",
        "POST",
        "/v1/projects/{project}/contexts/{name}/versions",
        ContextUploadRequest,
        ContextReply,
        "application/json",
    ),
    Route(
        "org.contexts.bytes",
        "POST",
        "/v1/contexts/{name}/versions/{version}/bytes",
        None,
        ReceivedReply,
        "application/octet-stream",
    ),
    Route(
        "contexts.bytes",
        "POST",
        "/v1/projects/{project}/contexts/{name}/versions/{version}/bytes",
        None,
        ReceivedReply,
        "application/octet-stream",
    ),
    Route(
        "org.contexts.refresh",
        "POST",
        "/v1/contexts/{name}/refresh",
        EmptyRequest,
        ContextReply,
        "application/json",
    ),
    Route(
        "contexts.refresh",
        "POST",
        "/v1/projects/{project}/contexts/{name}/refresh",
        EmptyRequest,
        ContextReply,
        "application/json",
    ),
    Route(
        "org.contexts.append",
        "POST",
        "/v1/contexts/{name}/append",
        LiveContextAppendRequest,
        ReceiptReply,
        "application/json",
    ),
    Route(
        "contexts.append",
        "POST",
        "/v1/projects/{project}/contexts/{name}/append",
        LiveContextAppendRequest,
        ReceiptReply,
        "application/json",
    ),
    Route(
        "org.contexts.label",
        "POST",
        "/v1/contexts/{name}/label",
        LiveContextLabelRequest,
        ReceiptReply,
        "application/json",
    ),
    Route(
        "contexts.label",
        "POST",
        "/v1/projects/{project}/contexts/{name}/label",
        LiveContextLabelRequest,
        ReceiptReply,
        "application/json",
    ),
    Route(
        "org.contexts.rows",
        "GET",
        "/v1/contexts/{name}/rows",
        None,
        RowsReply,
        None,
    ),
    Route(
        "contexts.rows",
        "GET",
        "/v1/projects/{project}/contexts/{name}/rows",
        None,
        RowsReply,
        None,
    ),
    Route(
        "org.contexts.delete",
        "POST",
        "/v1/contexts/{name}/delete",
        EmptyRequest,
        DeletedReply,
        "application/json",
    ),
    Route(
        "contexts.delete",
        "POST",
        "/v1/projects/{project}/contexts/{name}/delete",
        EmptyRequest,
        DeletedReply,
        "application/json",
    ),
    Route(
        "org.contexts.code",
        "GET",
        "/v1/contexts/{name}/code",
        None,
        CodeReply,
        None,
    ),
    Route(
        "contexts.code",
        "GET",
        "/v1/projects/{project}/contexts/{name}/code",
        None,
        CodeReply,
        None,
    ),
    Route(
        "org.experiments.list",
        "GET",
        "/v1/experiments",
        None,
        ExperimentListReply,
        None,
    ),
    Route(
        "org.experiments.create",
        "POST",
        "/v1/experiments",
        ExperimentCreateRequest,
        ExperimentCreatedReply,
        "application/json",
    ),
    Route(
        "experiments.list",
        "GET",
        "/v1/projects/{project}/experiments",
        None,
        ExperimentListReply,
        None,
    ),
    Route(
        "experiments.create",
        "POST",
        "/v1/projects/{project}/experiments",
        ExperimentCreateRequest,
        ExperimentCreatedReply,
        "application/json",
    ),
    Route(
        "org.experiments.get",
        "GET",
        "/v1/experiments/{name}",
        None,
        ExperimentReply,
        None,
    ),
    Route(
        "experiments.get",
        "GET",
        "/v1/projects/{project}/experiments/{name}",
        None,
        ExperimentReply,
        None,
    ),
    Route(
        "org.experiments.update",
        "POST",
        "/v1/experiments/{name}/update",
        ExperimentUpdateRequest,
        ExperimentReply,
        "application/json",
    ),
    Route(
        "experiments.update",
        "POST",
        "/v1/projects/{project}/experiments/{name}/update",
        ExperimentUpdateRequest,
        ExperimentReply,
        "application/json",
    ),
    Route(
        "org.experiments.runs",
        "GET",
        "/v1/experiments/{name}/runs",
        None,
        ExperimentRunListReply,
        None,
    ),
    Route(
        "org.experiments.run",
        "POST",
        "/v1/experiments/{name}/runs",
        ExperimentRunCreateRequest,
        ExperimentRunCreatedReply,
        "application/json",
    ),
    Route(
        "experiments.runs",
        "GET",
        "/v1/projects/{project}/experiments/{name}/runs",
        None,
        ExperimentRunListReply,
        None,
    ),
    Route(
        "experiments.run",
        "POST",
        "/v1/projects/{project}/experiments/{name}/runs",
        ExperimentRunCreateRequest,
        ExperimentRunCreatedReply,
        "application/json",
    ),
    Route(
        "org.experiments.runs.get",
        "GET",
        "/v1/experiments/{name}/runs/{number}",
        None,
        ExperimentRunReply,
        None,
    ),
    Route(
        "experiments.runs.get",
        "GET",
        "/v1/projects/{project}/experiments/{name}/runs/{number}",
        None,
        ExperimentRunReply,
        None,
    ),
    Route(
        "org.experiments.cancel",
        "POST",
        "/v1/experiments/{name}/runs/{number}/cancel",
        EmptyRequest,
        ExperimentRunReply,
        "application/json",
    ),
    Route(
        "experiments.cancel",
        "POST",
        "/v1/projects/{project}/experiments/{name}/runs/{number}/cancel",
        EmptyRequest,
        ExperimentRunReply,
        "application/json",
    ),
    Route(
        "org.experiments.rows",
        "GET",
        "/v1/experiments/{name}/runs/{number}/rows",
        None,
        HeldRowsReply,
        None,
    ),
    Route(
        "experiments.rows",
        "GET",
        "/v1/projects/{project}/experiments/{name}/runs/{number}/rows",
        None,
        HeldRowsReply,
        None,
    ),
    Route(
        "org.experiments.slices",
        "GET",
        "/v1/experiments/{name}/runs/{number}/slices",
        None,
        SliceListReply,
        None,
    ),
    Route(
        "experiments.slices",
        "GET",
        "/v1/projects/{project}/experiments/{name}/runs/{number}/slices",
        None,
        SliceListReply,
        None,
    ),
    Route(
        "org.experiments.telemetry",
        "GET",
        "/v1/experiments/{name}/runs/{number}/telemetry",
        None,
        RunTelemetryReply,
        None,
    ),
    Route(
        "experiments.telemetry",
        "GET",
        "/v1/projects/{project}/experiments/{name}/runs/{number}/telemetry",
        None,
        RunTelemetryReply,
        None,
    ),
    Route(
        "org.experiments.delete",
        "POST",
        "/v1/experiments/{name}/delete",
        EmptyRequest,
        DeletedReply,
        "application/json",
    ),
    Route(
        "experiments.delete",
        "POST",
        "/v1/projects/{project}/experiments/{name}/delete",
        EmptyRequest,
        DeletedReply,
        "application/json",
    ),
    Route(
        "org.experiments.code",
        "GET",
        "/v1/experiments/{name}/code",
        None,
        CodeReply,
        None,
    ),
    Route(
        "experiments.code",
        "GET",
        "/v1/projects/{project}/experiments/{name}/code",
        None,
        CodeReply,
        None,
    ),
    Route(
        "org.predictors.list",
        "GET",
        "/v1/predictors",
        None,
        PredictorInfoListReply,
        None,
    ),
    Route(
        "org.predictors.create",
        "POST",
        "/v1/predictors",
        PredictorCreateRequest,
        DeployReply,
        "application/json",
    ),
    Route(
        "predictors.list",
        "GET",
        "/v1/projects/{project}/predictors",
        None,
        PredictorInfoListReply,
        None,
    ),
    Route(
        "predictors.create",
        "POST",
        "/v1/projects/{project}/predictors",
        PredictorCreateRequest,
        DeployReply,
        "application/json",
    ),
    Route(
        "org.predictors.get",
        "GET",
        "/v1/predictors/{name}",
        None,
        PredictorInfoReply,
        None,
    ),
    Route(
        "predictors.get",
        "GET",
        "/v1/projects/{project}/predictors/{name}",
        None,
        PredictorInfoReply,
        None,
    ),
    Route(
        "org.predictors.update",
        "POST",
        "/v1/predictors/{name}/update",
        PredictorUpdateRequest,
        DeployReply,
        "application/json",
    ),
    Route(
        "predictors.update",
        "POST",
        "/v1/projects/{project}/predictors/{name}/update",
        PredictorUpdateRequest,
        DeployReply,
        "application/json",
    ),
    Route(
        "org.predictors.deploy",
        "POST",
        "/v1/predictors/{name}/deploy",
        PredictorDeployRequest,
        DeployReply,
        "application/json",
    ),
    Route(
        "predictors.deploy",
        "POST",
        "/v1/projects/{project}/predictors/{name}/deploy",
        PredictorDeployRequest,
        DeployReply,
        "application/json",
    ),
    Route(
        "org.revisions.list",
        "GET",
        "/v1/predictors/{name}/revisions",
        None,
        RevisionListReply,
        None,
    ),
    Route(
        "revisions.list",
        "GET",
        "/v1/projects/{project}/predictors/{name}/revisions",
        None,
        RevisionListReply,
        None,
    ),
    Route(
        "org.revisions.get",
        "GET",
        "/v1/predictors/{name}/revisions/{number}",
        None,
        RevisionReply,
        None,
    ),
    Route(
        "revisions.get",
        "GET",
        "/v1/projects/{project}/predictors/{name}/revisions/{number}",
        None,
        RevisionReply,
        None,
    ),
    Route(
        "org.predictors.code",
        "GET",
        "/v1/predictors/{name}/code",
        None,
        CodeReply,
        None,
    ),
    Route(
        "predictors.code",
        "GET",
        "/v1/projects/{project}/predictors/{name}/code",
        None,
        CodeReply,
        None,
    ),
    Route(
        "org.predictors.batch",
        "POST",
        "/v1/predictors/{name}/batches",
        BatchCreateRequest,
        BatchReply,
        "application/json",
    ),
    Route(
        "org.predictors.batches",
        "GET",
        "/v1/predictors/{name}/batches",
        None,
        BatchListReply,
        None,
    ),
    Route(
        "predictors.batch",
        "POST",
        "/v1/projects/{project}/predictors/{name}/batches",
        BatchCreateRequest,
        BatchReply,
        "application/json",
    ),
    Route(
        "predictors.batches",
        "GET",
        "/v1/projects/{project}/predictors/{name}/batches",
        None,
        BatchListReply,
        None,
    ),
    Route(
        "org.predictors.batch_get",
        "GET",
        "/v1/predictors/{name}/batches/{batch}",
        None,
        BatchReply,
        None,
    ),
    Route(
        "predictors.batch_get",
        "GET",
        "/v1/projects/{project}/predictors/{name}/batches/{batch}",
        None,
        BatchReply,
        None,
    ),
    Route(
        "org.predictors.batch_cancel",
        "POST",
        "/v1/predictors/{name}/batches/{batch}/cancel",
        EmptyRequest,
        BatchReply,
        "application/json",
    ),
    Route(
        "predictors.batch_cancel",
        "POST",
        "/v1/projects/{project}/predictors/{name}/batches/{batch}/cancel",
        EmptyRequest,
        BatchReply,
        "application/json",
    ),
    Route(
        "org.estimate",
        "POST",
        "/v1/estimate",
        EstimateQueryRequest,
        EstimateReply,
        "application/json",
    ),
    Route(
        "estimate",
        "POST",
        "/v1/projects/{project}/estimate",
        EstimateQueryRequest,
        EstimateReply,
        "application/json",
    ),
    Route("org.sources.list", "GET", "/v1/sources", None, SourceListReply, None),
    Route(
        "org.sources.create",
        "POST",
        "/v1/sources",
        SourceCreateRequest,
        SourceReply,
        "application/json",
    ),
    Route(
        "sources.list",
        "GET",
        "/v1/projects/{project}/sources",
        None,
        SourceListReply,
        None,
    ),
    Route(
        "sources.create",
        "POST",
        "/v1/projects/{project}/sources",
        SourceCreateRequest,
        SourceReply,
        "application/json",
    ),
    Route("org.sources.get", "GET", "/v1/sources/{source}", None, SourceReply, None),
    Route(
        "sources.get",
        "GET",
        "/v1/projects/{project}/sources/{source}",
        None,
        SourceReply,
        None,
    ),
    Route(
        "org.sources.tables",
        "GET",
        "/v1/sources/{source}/tables",
        None,
        SourceTablesReply,
        None,
    ),
    Route(
        "sources.tables",
        "GET",
        "/v1/projects/{project}/sources/{source}/tables",
        None,
        SourceTablesReply,
        None,
    ),
    Route(
        "org.sources.preview",
        "POST",
        "/v1/sources/{source}/preview",
        SourcePreviewRequest,
        SourcePreviewReply,
        "application/json",
    ),
    Route(
        "sources.preview",
        "POST",
        "/v1/projects/{project}/sources/{source}/preview",
        SourcePreviewRequest,
        SourcePreviewReply,
        "application/json",
    ),
    Route(
        "org.sources.test",
        "POST",
        "/v1/sources/{source}/test",
        EmptyRequest,
        SourceReply,
        "application/json",
    ),
    Route(
        "sources.test",
        "POST",
        "/v1/projects/{project}/sources/{source}/test",
        EmptyRequest,
        SourceReply,
        "application/json",
    ),
    Route(
        "org.sources.delete",
        "POST",
        "/v1/sources/{source}/delete",
        EmptyRequest,
        DeletedReply,
        "application/json",
    ),
    Route(
        "sources.delete",
        "POST",
        "/v1/projects/{project}/sources/{source}/delete",
        EmptyRequest,
        DeletedReply,
        "application/json",
    ),
    Route(
        "org.keys.delete",
        "POST",
        "/v1/keys/{key}/delete",
        KeyRefRequest,
        KeyDeletedReply,
        "application/json",
    ),
    Route(
        "keys.delete",
        "POST",
        "/v1/projects/{project}/keys/{key}/delete",
        KeyRefRequest,
        KeyDeletedReply,
        "application/json",
    ),
    Route("org.models.list", "GET", "/v1/models", None, ModelListReply, None),
    Route(
        "models.list",
        "GET",
        "/v1/projects/{project}/models",
        None,
        ModelListReply,
        None,
    ),
    Route("org.models.get", "GET", "/v1/models/{model}", None, ModelReply, None),
    Route(
        "models.get",
        "GET",
        "/v1/projects/{project}/models/{model}",
        None,
        ModelReply,
        None,
    ),
    Route("ready", "GET", "/readyz", None, Health, None),
    Route("live", "GET", "/livez", None, Health, None),
    Route("projects.list", "GET", "/v1/projects", None, ProjectsReply, None),
    Route(
        "projects.create",
        "POST",
        "/v1/projects",
        ProjectCreateRequest,
        ProjectReply,
        "application/json",
    ),
    Route("org.keys.list", "GET", "/v1/keys", None, KeyListReply, None),
    Route(
        "org.keys.create",
        "POST",
        "/v1/keys",
        KeyCreateRequest,
        KeyReply,
        "application/json",
    ),
    Route("keys.list", "GET", "/v1/projects/{project}/keys", None, KeyListReply, None),
    Route(
        "keys.create",
        "POST",
        "/v1/projects/{project}/keys",
        KeyCreateRequest,
        KeyReply,
        "application/json",
    ),
    Route(
        "org.keys.revoke",
        "POST",
        "/v1/keys/{key}/revoke",
        KeyRefRequest,
        KeyRevokedReply,
        "application/json",
    ),
    Route(
        "keys.revoke",
        "POST",
        "/v1/projects/{project}/keys/{key}/revoke",
        KeyRefRequest,
        KeyRevokedReply,
        "application/json",
    ),
    Route(
        "org.keys.rotate",
        "POST",
        "/v1/keys/{key}/rotate",
        KeyRefRequest,
        KeyReply,
        "application/json",
    ),
    Route(
        "keys.rotate",
        "POST",
        "/v1/projects/{project}/keys/{key}/rotate",
        KeyRefRequest,
        KeyReply,
        "application/json",
    ),
    Route("org.secrets.list", "GET", "/v1/secrets", None, SecretListReply, None),
    Route(
        "org.secrets.create",
        "POST",
        "/v1/secrets",
        SecretCreateRequest,
        SecretReply,
        "application/json",
    ),
    Route(
        "secrets.list",
        "GET",
        "/v1/projects/{project}/secrets",
        None,
        SecretListReply,
        None,
    ),
    Route(
        "secrets.create",
        "POST",
        "/v1/projects/{project}/secrets",
        SecretCreateRequest,
        SecretReply,
        "application/json",
    ),
    Route("org.secrets.get", "GET", "/v1/secrets/{secret}", None, SecretReply, None),
    Route(
        "secrets.get",
        "GET",
        "/v1/projects/{project}/secrets/{secret}",
        None,
        SecretReply,
        None,
    ),
    Route(
        "org.secrets.rotate",
        "POST",
        "/v1/secrets/{secret}/rotate",
        SecretRotateRequest,
        SecretReply,
        "application/json",
    ),
    Route(
        "secrets.rotate",
        "POST",
        "/v1/projects/{project}/secrets/{secret}/rotate",
        SecretRotateRequest,
        SecretReply,
        "application/json",
    ),
    Route(
        "org.secrets.delete",
        "POST",
        "/v1/secrets/{secret}/delete",
        SecretRefRequest,
        SecretDeletedReply,
        "application/json",
    ),
    Route(
        "secrets.delete",
        "POST",
        "/v1/projects/{project}/secrets/{secret}/delete",
        SecretRefRequest,
        SecretDeletedReply,
        "application/json",
    ),
    Route(
        "org.sources.prepare",
        "POST",
        "/v1/sources:prepare",
        SourcePrepareRequest,
        SourcePreparedReply,
        "application/json",
    ),
    Route(
        "sources.prepare",
        "POST",
        "/v1/projects/{project}/sources:prepare",
        SourcePrepareRequest,
        SourcePreparedReply,
        "application/json",
    ),
    Route("org.snapshots.list", "GET", "/v1/snapshots", None, SnapshotListReply, None),
    Route(
        "org.snapshots.create",
        "POST",
        "/v1/snapshots",
        SnapshotCreateRequest,
        SnapshotReply,
        "application/json",
    ),
    Route(
        "org.snapshots.put",
        "PUT",
        "/v1/snapshots",
        None,
        HeldSnapshotReply,
        "application/vnd.apache.arrow.stream",
    ),
    Route(
        "snapshots.list",
        "GET",
        "/v1/projects/{project}/snapshots",
        None,
        SnapshotListReply,
        None,
    ),
    Route(
        "snapshots.create",
        "POST",
        "/v1/projects/{project}/snapshots",
        SnapshotCreateRequest,
        SnapshotReply,
        "application/json",
    ),
    Route(
        "snapshots.put",
        "PUT",
        "/v1/projects/{project}/snapshots",
        None,
        HeldSnapshotReply,
        "application/vnd.apache.arrow.stream",
    ),
    Route(
        "org.snapshots.create_synthetic",
        "POST",
        "/v1/snapshots/synthetic",
        SyntheticBatchCreateRequest,
        SyntheticBatchCreatedReply,
        "application/json",
    ),
    Route(
        "snapshots.create_synthetic",
        "POST",
        "/v1/projects/{project}/snapshots/synthetic",
        SyntheticBatchCreateRequest,
        SyntheticBatchCreatedReply,
        "application/json",
    ),
    Route(
        "org.snapshots.synthetic",
        "GET",
        "/v1/snapshots/synthetic/{name}",
        None,
        SyntheticBatchReply,
        None,
    ),
    Route(
        "snapshots.synthetic",
        "GET",
        "/v1/projects/{project}/snapshots/synthetic/{name}",
        None,
        SyntheticBatchReply,
        None,
    ),
    Route(
        "org.snapshots.get",
        "GET",
        "/v1/snapshots/{snapshot}",
        None,
        SnapshotReply,
        None,
    ),
    Route(
        "snapshots.get",
        "GET",
        "/v1/projects/{project}/snapshots/{snapshot}",
        None,
        SnapshotReply,
        None,
    ),
    Route(
        "org.snapshots.update",
        "POST",
        "/v1/snapshots/{snapshot}/update",
        SnapshotUpdateRequest,
        SnapshotReply,
        "application/json",
    ),
    Route(
        "snapshots.update",
        "POST",
        "/v1/projects/{project}/snapshots/{snapshot}/update",
        SnapshotUpdateRequest,
        SnapshotReply,
        "application/json",
    ),
    Route(
        "org.snapshots.delete",
        "POST",
        "/v1/snapshots/{snapshot}/delete",
        EmptyRequest,
        SnapshotReply,
        "application/json",
    ),
    Route(
        "snapshots.delete",
        "POST",
        "/v1/projects/{project}/snapshots/{snapshot}/delete",
        EmptyRequest,
        SnapshotReply,
        "application/json",
    ),
    Route(
        "org.snapshots.bytes",
        "POST",
        "/v1/snapshots/{snapshot}/bytes",
        None,
        SnapshotReceivedReply,
        "application/octet-stream",
    ),
    Route(
        "snapshots.bytes",
        "POST",
        "/v1/projects/{project}/snapshots/{snapshot}/bytes",
        None,
        SnapshotReceivedReply,
        "application/octet-stream",
    ),
    Route("org.runs.list", "GET", "/v1/runs", None, RunListReply, None),
    Route(
        "org.runs.create",
        "POST",
        "/v1/runs",
        RunCreateRequest,
        RunReply,
        "application/json",
    ),
    Route("runs.list", "GET", "/v1/projects/{project}/runs", None, RunListReply, None),
    Route(
        "runs.create",
        "POST",
        "/v1/projects/{project}/runs",
        RunCreateRequest,
        RunReply,
        "application/json",
    ),
    Route("org.runs.get", "GET", "/v1/runs/{run}", None, RunReply, None),
    Route("runs.get", "GET", "/v1/projects/{project}/runs/{run}", None, RunReply, None),
    Route(
        "org.runs.cancel",
        "POST",
        "/v1/runs/{run}/cancel",
        RunCancelRequest,
        RunReply,
        "application/json",
    ),
    Route(
        "runs.cancel",
        "POST",
        "/v1/projects/{project}/runs/{run}/cancel",
        RunCancelRequest,
        RunReply,
        "application/json",
    ),
    Route(
        "org.runs.lineage",
        "GET",
        "/v1/runs/{run}/lineage",
        None,
        RunLineageReply,
        None,
    ),
    Route(
        "runs.lineage",
        "GET",
        "/v1/projects/{project}/runs/{run}/lineage",
        None,
        RunLineageReply,
        None,
    ),
    Route("auth.status", "GET", "/v1/auth/status", None, AuthStatusReply, None),
    Route(
        "auth.logout",
        "POST",
        "/v1/auth/logout",
        EmptyRequest,
        LoggedOutReply,
        "application/json",
    ),
    Route("workspace.get", "GET", "/v1/workspace", None, ProjectListReply, None),
    Route(
        "organizations.list",
        "GET",
        "/v1/organizations",
        None,
        OrganizationListReply,
        None,
    ),
    Route(
        "organizations.create",
        "POST",
        "/v1/organizations",
        OrganizationCreateRequest,
        OrganizationReply,
        "application/json",
    ),
    Route("org.sso.get", "GET", "/v1/sso", None, SsoReply, None),
    Route(
        "org.sso.configure",
        "POST",
        "/v1/sso",
        SsoConfigureRequest,
        SsoReply,
        "application/json",
    ),
    Route("sso.get", "GET", "/v1/projects/{project}/sso", None, SsoReply, None),
    Route(
        "sso.configure",
        "POST",
        "/v1/projects/{project}/sso",
        SsoConfigureRequest,
        SsoReply,
        "application/json",
    ),
    Route("org.audit.list", "GET", "/v1/audit", None, AuditLogReply, None),
    Route(
        "audit.list",
        "GET",
        "/v1/projects/{project}/audit",
        None,
        AuditLogReply,
        None,
    ),
    Route(
        "device.start",
        "POST",
        "/v1/device-logins",
        DeviceLoginStart,
        DeviceLoginGrant,
        "application/json",
    ),
    Route(
        "device.token",
        "POST",
        "/v1/device-logins/token",
        DeviceLoginPoll,
        DeviceLoginToken,
        "application/json",
    ),
    Route("onboarding.get", "GET", "/v1/onboarding", None, OnboardingReply, None),
    Route(
        "signup.submit",
        "POST",
        "/v1/signup",
        SignupSubmitRequest,
        OnboardingReply,
        "application/json",
    ),
    Route("workspaces.list", "GET", "/v1/workspaces", None, WorkspaceListReply, None),
    Route(
        "workspaces.create",
        "POST",
        "/v1/workspaces",
        WorkspaceCreateRequest,
        WorkspaceCreatedReply,
        "application/json",
    ),
    Route(
        "organization.get",
        "GET",
        "/v1/organization",
        None,
        WorkspaceDetailsReply,
        None,
    ),
    Route(
        "organization.update",
        "POST",
        "/v1/organization",
        WorkspaceRenameRequest,
        WorkspaceSummaryReply,
        "application/json",
    ),
    Route(
        "organization.plan",
        "GET",
        "/v1/organization/plan",
        None,
        OrganizationPlanReply,
        None,
    ),
    Route("pricing.get", "GET", "/v1/pricing", None, Pricing, None),
    Route(
        "workspaces.get",
        "GET",
        "/v1/workspaces/{workspace}",
        None,
        WorkspaceDetailsReply,
        None,
    ),
    Route(
        "workspaces.update",
        "POST",
        "/v1/workspaces/{workspace}",
        WorkspaceRenameRequest,
        WorkspaceSummaryReply,
        "application/json",
    ),
    Route(
        "workspaces.join",
        "POST",
        "/v1/workspaces/{workspace}/join",
        WorkspaceRefRequest,
        WorkspaceJoinReply,
        "application/json",
    ),
    Route(
        "organization.members.list",
        "GET",
        "/v1/organization/members",
        None,
        WorkspaceMemberListReply,
        None,
    ),
    Route(
        "workspaces.members",
        "GET",
        "/v1/workspaces/{workspace}/members",
        None,
        WorkspaceMemberListReply,
        None,
    ),
    Route(
        "organization.members.role",
        "POST",
        "/v1/organization/members/role",
        MemberRoleChangeRequest,
        MemberRoleChangedReply,
        "application/json",
    ),
    Route(
        "members.update",
        "POST",
        "/v1/workspaces/{workspace}/members/role",
        MemberRoleChangeRequest,
        MemberRoleChangedReply,
        "application/json",
    ),
    Route(
        "organization.members.remove",
        "POST",
        "/v1/organization/members/remove",
        MemberRemoveRequest,
        MemberRemovedReply,
        "application/json",
    ),
    Route(
        "members.remove",
        "POST",
        "/v1/workspaces/{workspace}/members/remove",
        MemberRemoveRequest,
        MemberRemovedReply,
        "application/json",
    ),
    Route(
        "organization.invitations.list",
        "GET",
        "/v1/organization/invitations",
        None,
        InvitationListReply,
        None,
    ),
    Route(
        "organization.invitations.create",
        "POST",
        "/v1/organization/invitations",
        InvitationCreateRequest,
        InvitationCreatedReply,
        "application/json",
    ),
    Route(
        "invitations.list",
        "GET",
        "/v1/workspaces/{workspace}/invitations",
        None,
        InvitationListReply,
        None,
    ),
    Route(
        "invitations.create",
        "POST",
        "/v1/workspaces/{workspace}/invitations",
        InvitationCreateRequest,
        InvitationCreatedReply,
        "application/json",
    ),
    Route(
        "organization.invitations.revoke",
        "POST",
        "/v1/organization/invitations/{id}/revoke",
        InvitationRevokeRequest,
        InvitationViewReply,
        "application/json",
    ),
    Route(
        "invitations.revoke",
        "POST",
        "/v1/workspaces/{workspace}/invitations/{id}/revoke",
        InvitationRevokeRequest,
        InvitationViewReply,
        "application/json",
    ),
    Route(
        "organization.join_requests.list",
        "GET",
        "/v1/organization/join-requests",
        None,
        JoinRequestListReply,
        None,
    ),
    Route(
        "requests.list",
        "GET",
        "/v1/workspaces/{workspace}/join-requests",
        None,
        JoinRequestListReply,
        None,
    ),
    Route(
        "organization.join_requests.approve",
        "POST",
        "/v1/organization/join-requests/{id}/approve",
        JoinRequestApproveRequest,
        JoinRequestApprovedReply,
        "application/json",
    ),
    Route(
        "requests.approve",
        "POST",
        "/v1/workspaces/{workspace}/join-requests/{id}/approve",
        JoinRequestApproveRequest,
        JoinRequestApprovedReply,
        "application/json",
    ),
    Route(
        "organization.join_requests.deny",
        "POST",
        "/v1/organization/join-requests/{id}/deny",
        JoinRequestDenyRequest,
        JoinRequestDeniedReply,
        "application/json",
    ),
    Route(
        "requests.deny",
        "POST",
        "/v1/workspaces/{workspace}/join-requests/{id}/deny",
        JoinRequestDenyRequest,
        JoinRequestDeniedReply,
        "application/json",
    ),
    Route(
        "organization.domains.list",
        "GET",
        "/v1/organization/domains",
        None,
        JoinDomainListReply,
        None,
    ),
    Route(
        "organization.domains.configure",
        "POST",
        "/v1/organization/domains",
        JoinDomainConfigureRequest,
        JoinDomainConfiguredReply,
        "application/json",
    ),
    Route(
        "domains.list",
        "GET",
        "/v1/workspaces/{workspace}/domains",
        None,
        JoinDomainListReply,
        None,
    ),
    Route(
        "domains.configure",
        "POST",
        "/v1/workspaces/{workspace}/domains",
        JoinDomainConfigureRequest,
        JoinDomainConfiguredReply,
        "application/json",
    ),
    Route(
        "invitations.preview",
        "POST",
        "/v1/invitations/preview",
        InvitationTokenRequest,
        InvitationPreviewReply,
        "application/json",
    ),
    Route(
        "invitations.accept",
        "POST",
        "/v1/invitations/accept",
        InvitationTokenRequest,
        InvitationAcceptedReply,
        "application/json",
    ),
    Route(
        "requests.cancel",
        "POST",
        "/v1/join-requests/{id}/cancel",
        JoinRequestRefRequest,
        JoinRequestViewReply,
        "application/json",
    ),
    Route(
        "waitlist.join",
        "POST",
        "/v1/waitlist",
        WaitlistJoinRequest,
        WaitlistStatusReply,
        "application/json",
    ),
    Route(
        "waitlist.get",
        "GET",
        "/v1/waitlist/{id}",
        None,
        WaitlistEntryViewReply,
        None,
    ),
    Route(
        "waitlist.approve",
        "POST",
        "/v1/waitlist/{id}/approve",
        WaitlistRefRequest,
        WaitlistEntryViewReply,
        "application/json",
    ),
    Route(
        "device.preview",
        "POST",
        "/v1/device-logins/preview",
        DeviceLoginCodeRequest,
        DeviceLoginPreviewReply,
        "application/json",
    ),
    Route(
        "device.approve",
        "POST",
        "/v1/device-logins/approve",
        DeviceLoginApproveRequest,
        DeviceLoginApprovedReply,
        "application/json",
    ),
    Route(
        "device.deny",
        "POST",
        "/v1/device-logins/deny",
        DeviceLoginCodeRequest,
        DeviceLoginDeniedReply,
        "application/json",
    ),
)
