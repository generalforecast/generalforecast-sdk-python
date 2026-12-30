# SPDX-FileCopyrightText: General Forecast, Inc.
# SPDX-License-Identifier: MIT

"""The objects the SDK returns and the specs it takes: frozen dataclasses.

They hold data only; no method makes a network call, except a `Batch`'s,
which acts through the client that returned it. Times are
timezone-aware `datetime`s and money is US dollars (`usd`); what a call is
priced by is cells (`Cells`), a context's rows times its columns and the
queries' rows times their inputs. Every reference a method takes is a name
or the object itself, whose `name` is used.
"""

from __future__ import annotations

import builtins
import math
import re
import types as _types
import typing
import warnings
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import KW_ONLY, MISSING, dataclass, field, fields, is_dataclass
from datetime import UTC, date, datetime, timedelta
from functools import cache
from typing import TYPE_CHECKING, Any, Literal, Union

from generalforecast.errors import InvalidInput

if TYPE_CHECKING:
    import pandas
    import pyarrow

__all__ = [
    "STANDARD_PERMISSIONS",
    "AcceptLimits",
    "Batch",
    "BatchChunkError",
    "BatchPart",
    "BatchTable",
    "Cells",
    "Change",
    "Checkpoint",
    "Column",
    "ColumnType",
    "Context",
    "ContextSource",
    "ContextUse",
    "DataPin",
    "Deploy",
    "Drift",
    "DriftMode",
    "Entitlements",
    "Entry",
    "Environment",
    "EnvironmentFailure",
    "Estimate",
    "Experiment",
    "Extent",
    "FineTuneEstimate",
    "FineTuneRun",
    "FrozenMapping",
    "Holdout",
    "Key",
    "KeyOwner",
    "Limits",
    "Lineage",
    "LogEntry",
    "Logs",
    "Me",
    "Model",
    "NewKey",
    "Organization",
    "Origin",
    "Plan",
    "Precision",
    "Predictions",
    "Predictor",
    "PredictorInfo",
    "PricedModel",
    "Published",
    "ReadKey",
    "ReadWindow",
    "Report",
    "Resolved",
    "Revision",
    "Run",
    "RunEvent",
    "RunEventKind",
    "RunSummary",
    "Selection",
    "Slice",
    "Snapshot",
    "Source",
    "SourceKind",
    "SourceList",
    "SourceState",
    "SourceTable",
    "SourceTables",
    "SyntheticBatch",
    "Task",
    "Timing",
    "TrainedOn",
    "TransportLimits",
    "UploadLimits",
    "WriteReceipt",
]

Task = Literal["classification", "regression", "forecast"]
# What a call's float32 matrix multiplies run at: `fast` lets them take
# TensorFloat-32 on the GPU, `exact` keeps them float32 and is priced higher.
# `fast_half` is the service's experimental one, priced as `fast`: fast's
# matrix multiplies with half-precision attention, kept for measuring until
# it becomes `fast` or goes. A context holds as many rows at each: the
# service caches it in half precision at all of them.
Precision = Literal["fast", "exact", "fast_half"]
DriftMode = Literal["off", "auto", "allow"]
ColumnType = Literal["number", "category", "text", "boolean", "date", "timestamp"]
SourceKind = Literal["bigquery", "gcs", "snowflake", "databricks", "s3", "postgres"]
TASKS: tuple[str, ...] = typing.get_args(Task)
PRECISIONS: tuple[str, ...] = typing.get_args(Precision)
DRIFT_MODES: tuple[str, ...] = typing.get_args(DriftMode)
COLUMN_TYPES: tuple[str, ...] = typing.get_args(ColumnType)
SOURCE_KINDS: tuple[str, ...] = typing.get_args(SourceKind)

STANDARD_PERMISSIONS: tuple[str, ...] = (
    "predictors:read",
    "predictors:write",
    "predictors:predict",
    "contexts:read",
    "contexts:write",
    "snapshots:read",
    "snapshots:write",
    "models:read",
)
"""The permissions the console pre-checks for a new key."""

NAME = re.compile(r"^[a-z][a-z0-9-]{0,62}$")


def instant(value: Any) -> datetime | None:
    """An ISO 8601 string or Unix seconds as an aware datetime."""
    if value is None or value == "":
        return None
    if isinstance(value, datetime):
        return value if value.tzinfo else value.replace(tzinfo=UTC)
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return datetime.fromtimestamp(value, tz=UTC)
    if isinstance(value, str):
        try:
            parsed = datetime.fromisoformat(value)
        except ValueError:
            return None
        return parsed if parsed.tzinfo else parsed.replace(tzinfo=UTC)
    return None


@cache
def _hints(cls: type) -> dict[str, Any]:
    return typing.get_type_hints(cls)


def _empty(kind: Any) -> Any:
    origin = typing.get_origin(kind)
    if origin in (Union, _types.UnionType) and type(None) in typing.get_args(kind):
        return None
    if origin is tuple:
        return ()
    if origin in (Mapping, dict) or kind is Mapping:
        return {}
    return {str: "", int: 0, float: 0.0, bool: False}.get(kind)


def _convert(kind: Any, value: Any) -> Any:
    if kind is Any:
        return value
    origin = typing.get_origin(kind)
    args = typing.get_args(kind)
    if origin in (Union, _types.UnionType):
        if value is None:
            return None
        options = [a for a in args if a is not type(None)]
        for option in options:
            if is_dataclass(option) and isinstance(value, Mapping):
                return load(option, value)
        for option in options:
            if option in (str, int, float, bool) and isinstance(value, option):
                return value
        return _convert(options[0], value)
    if value is None:
        return _empty(kind)
    if origin is Literal:
        return value
    if origin is tuple:
        if len(args) == 2 and args[1] is Ellipsis:
            return tuple(_convert(args[0], item) for item in value or ())
        return tuple(_convert(a, v) for a, v in zip(args, value, strict=False))
    if origin in (Mapping, dict) or kind is Mapping:
        item = args[1] if len(args) == 2 else Any
        return {str(k): _convert(item, v) for k, v in dict(value).items()}
    if is_dataclass(kind):
        return load(kind, value) if isinstance(value, Mapping) else value
    if kind is datetime:
        return instant(value)
    if kind is date:
        return date.fromisoformat(str(value)[:10]) if value else None
    if kind is timedelta:
        return timedelta(seconds=float(value))
    if kind is str:
        if isinstance(value, Mapping):
            return str(value.get("message") or value.get("name") or value)
        return str(value)
    if kind is bool:
        return bool(value)
    if kind is int:
        return int(value)
    if kind is float:
        return float(value)
    return value


def load[T](cls: type[T], data: Mapping[str, Any]) -> T:
    """A dataclass from a service result, leniently.

    A field missing from the result takes its default, or an empty value;
    keys the class does not know are ignored, so a newer service still reads.

    Raises:
        InvalidInput: For a result that is not an object.
    """
    if not isinstance(data, Mapping):
        raise InvalidInput(f"the service sent a {cls.__name__} that is not an object")
    custom = getattr(cls, "_load", None)
    if custom is not None:
        return custom(data)
    hints = _hints(cls)
    values: dict[str, Any] = {}
    for item in fields(typing.cast(Any, cls)):
        if not item.init:
            continue
        key = item.metadata.get("wire", item.name)
        if key in data:
            values[item.name] = _convert(hints[item.name], data[key])
        elif item.name in data:
            values[item.name] = _convert(hints[item.name], data[item.name])
        elif item.default is MISSING and item.default_factory is MISSING:
            values[item.name] = _empty(hints[item.name])
    return cls(**values)


def loads[T](cls: type[T], items: Any) -> builtins.list[T]:
    """A list of dataclasses from a result's list."""
    return [load(cls, item) for item in items or ()]


def money(usd: float | None) -> str:
    """Dollars to two significant figures: `$0.013`, `$0.04`, `$12.50`."""
    if usd is None:
        return ""
    if usd >= 1:
        return f"${usd:,.2f}"
    if usd == 0:
        return "$0"
    text = f"{usd:.2g}"
    if "e" in text:
        text = f"{usd:.6f}".rstrip("0")
    return "$" + text


@dataclass(frozen=True)
class Origin:
    """Where a resource was made: the surface, the notebook tool, the client and who."""

    surface: Literal["console", "cli", "notebook", "script", "api"] = "api"
    notebook: str | None = None
    client: str | None = None
    by: str | None = None


@dataclass(frozen=True)
class Column:
    """A context column's profile."""

    name: str
    type: ColumnType
    missing: int = 0
    distinct: int | None = None


@dataclass(frozen=True)
class ContextSource:
    """The source a context imports from or reads live."""

    source: str
    kind: SourceKind | None = None
    table: str | None = None
    sql: str | None = None


@dataclass(frozen=True, repr=False)
class Context:
    """A context: data a model learns from, uploaded, imported or live.

    `predictors` and `experiments` name what reads it, and `fine_tunes`
    the fine-tuned models made from it, as `acme/credit-default@ft3`.
    `file` names the
    file an uploaded version came from, when it came from one. `unchanged`
    is true on an upload whose rows matched the latest version, which then
    stays the latest.
    """

    name: str
    kind: Literal["snapshot", "live"] = "snapshot"
    state: Literal["uploading", "importing", "ready", "failed"] = "ready"
    version: int | None = None
    versions: int = 0
    digest: str | None = None
    rows: int | None = None
    columns: tuple[Column, ...] = ()
    id: str | None = None
    time: str | None = None
    source: ContextSource | None = None
    freshness: timedelta | None = field(
        default=None, metadata={"wire": "freshness_seconds"}
    )
    read_at: datetime | None = None
    error: str | None = None
    predictors: tuple[str, ...] = ()
    experiments: tuple[str, ...] = ()
    fine_tunes: tuple[str, ...] = ()
    origin: Origin | None = None
    created: datetime | None = None
    updated: datetime | None = None
    url: str | None = None
    file: str | None = None
    unchanged: bool = False

    @property
    def ref(self) -> str:
        """The name pinned to this version, `adult@2`, or the name alone."""
        return f"{self.name}@{self.version}" if self.version else self.name

    def __repr__(self) -> str:
        """`Context adult  snapshot v1  32,561 rows  15 columns`."""
        from generalforecast import _render

        return _render.context_line(self)

    def _repr_html_(self) -> str:
        from generalforecast import _render

        return _render.context_html(self)

    def _mime_(self) -> tuple[str, str]:
        return ("text/html", self._repr_html_())


@dataclass(frozen=True)
class WriteReceipt:
    """Rows accepted into an API-fed live context."""

    context: str
    rows: int = 0
    write_id: str = ""
    sequence: int = 0


_HOLDOUT = re.compile(
    r"^\s*(?:(?P<pct>\d+(?:\.\d+)?)\s*%\s*(?P<rest>.*)|(?P<rows>\d[\d,_]*)\s+rows?"
    r"|until\s+(?P<until>\d{4}-\d{2}-\d{2})|(?P<none>none))\s*$",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class Holdout:
    """How an experiment holds out rows to score on.

    `Holdout.parse` reads the short forms: `"20%"`, `"20% stratified"`,
    `"20% by time"`, `"20% by <column>"`, `"1000 rows"`,
    `"until 2025-06-01"` and `"none"`.
    """

    kind: Literal["random", "group", "time", "none"] = "random"
    fraction: float | None = None
    rows: int | None = None
    column: str | None = None
    until: date | None = None
    stratify: bool = False
    seed: int = 0
    repeats: int = 1

    def __post_init__(self) -> None:
        """Checks the fields agree with the kind."""
        if self.kind not in ("random", "group", "time", "none"):
            raise InvalidInput(f"`{self.kind}` is not a holdout kind")
        if self.fraction is not None and not 0 < self.fraction < 1:
            raise InvalidInput("a holdout fraction is between 0 and 1, exclusive")
        if self.kind == "group" and not self.column:
            raise InvalidInput("a group holdout names its column")

    @classmethod
    def parse(cls, text: str) -> Holdout:
        """A holdout from its short form.

        Raises:
            InvalidInput: For text that is none of the forms.
        """
        found = _HOLDOUT.match(text or "")
        if found is None:
            raise InvalidInput(
                f"`{text}` is not a holdout",
                hint='write "20%", "20% stratified", "20% by time", '
                '"20% by <column>", "1000 rows", "until 2025-06-01" or "none"',
                param="holdout",
            )
        if found["none"]:
            return cls("none")
        if found["until"]:
            return cls("time", until=date.fromisoformat(found["until"]))
        if found["rows"]:
            return cls(
                "random", rows=int(found["rows"].replace(",", "").replace("_", ""))
            )
        fraction = float(found["pct"]) / 100
        rest = (found["rest"] or "").strip()
        if not rest:
            return cls("random", fraction)
        if rest.lower() == "stratified":
            return cls("random", fraction, stratify=True)
        by = re.match(r"^by\s+(\S+)$", rest, re.IGNORECASE)
        if by is None:
            raise InvalidInput(f"`{text}` is not a holdout", param="holdout")
        if by[1].lower() == "time":
            return cls("time", fraction)
        return cls("group", fraction, column=by[1])

    def to_json(self) -> dict[str, Any]:
        """The holdout as an experiment's setup sends it."""
        out: dict[str, Any] = {"kind": self.kind}
        for key in ("fraction", "rows", "column"):
            if getattr(self, key) is not None:
                out[key] = getattr(self, key)
        if self.until is not None:
            out["until"] = self.until.isoformat()
        if self.stratify:
            out["stratify"] = True
        if self.seed:
            out["seed"] = self.seed
        if self.repeats != 1:
            out["repeats"] = self.repeats
        return out

    def __str__(self) -> str:
        """The short form."""
        if self.kind == "none":
            return "none"
        if self.until is not None:
            return f"until {self.until.isoformat()}"
        if self.rows is not None:
            return f"{self.rows} rows"
        pct = f"{(self.fraction or 0.2) * 100:g}%"
        if self.kind == "time":
            return f"{pct} by time"
        if self.kind == "group":
            return f"{pct} by {self.column}"
        return f"{pct} stratified" if self.stratify else pct


@dataclass(frozen=True)
class Cells:
    """The cells a call is priced by, each kind at its model's own rate per million.

    `fresh` are context cells encoded for the call and `cached` context
    cells read from an encoding the service kept: a predictor revision's
    context is fresh on its first answered call and cached on every call
    after. A context's cells are its rows times its input columns and its
    target; `queries` are the queries' rows times their input columns. An
    ensemble's cells are counted once; its price is each member's price for
    them, summed.
    """

    fresh: int = 0
    cached: int = 0
    queries: int = 0

    @property
    def total(self) -> int:
        """Every cell, of each kind."""
        return self.fresh + self.cached + self.queries

    def __add__(self, other: Cells) -> Cells:
        """Two counts together."""
        return Cells(
            self.fresh + other.fresh,
            self.cached + other.cached,
            self.queries + other.queries,
        )


@dataclass(frozen=True)
class PricedModel:
    """A model a price was read for: its price book key, such as `tabicl-v2`, and its members."""

    model: str
    members: int = 1


@dataclass(frozen=True)
class Entry:
    """One model's row on a run's leaderboard: its score, and what its calls cost in dollars."""

    model: str
    short: str = ""
    state: str = "queued"
    score: float | None = None
    interval: tuple[float, float] | None = None
    metrics: Mapping[str, float] = field(default_factory=dict)
    seconds: float = 0.0
    rows: int = 0
    usd: float = 0.0
    cells: Cells = field(default_factory=Cells)
    error: str | None = None


@dataclass(frozen=True, repr=False)
class Run:
    """One run of an experiment: its models scored on the held-out rows; `usd` and `cells` are its calls'."""

    number: int
    state: Literal["queued", "running", "finished", "failed", "cancelled"] = "queued"
    stale: bool = False
    models: tuple[str, ...] = ()
    # What its models' calls ran at, as the service names it: `fast`, `exact`
    # or the service's experimental `fast_half`.
    precision: str | None = None
    metric: str = ""
    lower_is_better: bool = False
    held_rows: int = 0
    context_rows: int = 0
    repeats: int = 1
    leaderboard: tuple[Entry, ...] = ()
    rows: int = 0
    usd: float = 0.0
    cells: Cells = field(default_factory=Cells)
    created: datetime | None = None
    started: datetime | None = None
    finished: datetime | None = None
    origin: Origin | None = None
    error: str | None = None
    experiment: str | None = None

    @property
    def done(self) -> bool:
        """Whether the run has ended."""
        return self.state in ("finished", "failed", "cancelled")

    def __repr__(self) -> str:
        """The leaderboard as aligned text."""
        from generalforecast import _render

        return "\n".join(_render.leaderboard(self))

    def _repr_html_(self) -> str:
        from generalforecast import _render

        return _render.leaderboard_html(self)

    def _mime_(self) -> tuple[str, str]:
        return ("text/html", self._repr_html_())


@dataclass(frozen=True)
class RunSummary:
    """A run as an experiment lists it."""

    number: int
    state: str = "queued"
    models: tuple[str, ...] = ()
    best: str | None = None
    score: float | None = None
    origin: Origin | None = None
    created: datetime | None = None


@dataclass(frozen=True, repr=False)
class Experiment:
    """Models evaluated on one context for one target, run by run."""

    name: str
    title: str | None = None
    context: str = ""
    context_version: int | None = None
    target: str = ""
    task: Task | None = None
    id: str | None = None
    time: str | None = None
    inputs: tuple[str, ...] = ()
    types: Mapping[str, ColumnType] = field(default_factory=dict)
    holdout: Holdout | None = None
    sql: str | None = None
    metric: str = ""
    runs: tuple[RunSummary, ...] = ()
    run: Run | None = None
    origin: Origin | None = None
    created: datetime | None = None
    updated: datetime | None = None
    url: str | None = None

    @property
    def best(self) -> Entry | None:
        """The run's best finished entry by its metric, or None."""
        if self.run is None:
            return None
        scored = [
            e
            for e in self.run.leaderboard
            if e.score is not None and e.state == "finished"
        ]
        if not scored:
            return None
        pick = min if self.run.lower_is_better else max
        return pick(scored, key=lambda e: e.score)  # type: ignore[arg-type, return-value]

    def __repr__(self) -> str:
        """The header line, then the leaderboard, then the console link."""
        from generalforecast import _render

        return _render.experiment_text(self)

    __str__ = __repr__

    def _repr_html_(self) -> str:
        from generalforecast import _render

        return _render.experiment_html(self)

    def _mime_(self) -> tuple[str, str]:
        return ("text/html", self._repr_html_())


@dataclass(frozen=True)
class Slice:
    """How a model scores on the rows where one column takes one value."""

    column: str
    value: str
    rows: int = 0
    score: float = 0.0
    delta: float = 0.0


@dataclass(frozen=True, repr=False)
class Estimate:
    """What calls would cost in dollars, priced without making them, or what calls cost.

    `cells` are what they are priced by, and `usd` the total:
    `fresh_usd`, `cached_usd` and `query_usd` are its parts, each kind of
    cell at its model's rate. `models` are the models priced with their
    members (an ensemble costs its members times as much); `warnings` what
    to know before making the calls. An estimator's `usage_` adds its
    calls up in one.
    """

    calls: int = 0
    rows: int = 0
    cells: Cells = field(default_factory=Cells)
    usd: float = 0.0
    fresh_usd: float = 0.0
    cached_usd: float = 0.0
    query_usd: float = 0.0
    models: tuple[PricedModel, ...] = ()
    warnings: tuple[str, ...] = ()

    def __add__(self, other: Estimate) -> Estimate:
        """Two estimates together."""
        return Estimate(
            calls=self.calls + other.calls,
            rows=self.rows + other.rows,
            cells=self.cells + other.cells,
            usd=round(self.usd + other.usd, 9),
            fresh_usd=round(self.fresh_usd + other.fresh_usd, 9),
            cached_usd=round(self.cached_usd + other.cached_usd, 9),
            query_usd=round(self.query_usd + other.query_usd, 9),
            models=tuple(dict.fromkeys(self.models + other.models)),
            warnings=self.warnings + other.warnings,
        )

    def __repr__(self) -> str:
        """`Estimate(calls=6, rows=19539, usd=191.092)`."""
        return f"Estimate(calls={self.calls}, rows={self.rows}, usd={self.usd:g})"


# The spec's `Selection`, property for property, as api/openapi.yaml's
# `components.schemas.Selection.properties` holds it: the fields
# `gf.Selection` takes, what each holds, and the order `to_json` sends them
# in. tests/test_selection.py checks it equals the pinned spec's, so a re-pin
# that adds a field or changes what one takes fails there until it is copied
# here, and the dataclass below gains the field.
SELECTION_SCHEMA: dict[str, dict[str, Any]] = {
    "strategy": {"type": "string", "enum": ["exact"]},
    "core": {"type": ["number", "null"], "minimum": 0},
    "neighbors": {"type": "number", "minimum": 0},
    "kind": {
        "type": "string",
        "enum": ["stratified", "random", "balanced", "diverse"],
        "default": "stratified",
    },
    "recent": {"type": ["integer", "null"], "minimum": 0},
    "seed": {"type": "integer", "minimum": 0, "maximum": 4294967295, "default": 0},
    "group_by": {"type": "string", "minLength": 1},
    "by": {
        "type": "array",
        "items": {"type": "string", "minLength": 1},
        "minItems": 1,
        "uniqueItems": True,
    },
    "weights": {
        "type": "object",
        "additionalProperties": {"type": "number", "minimum": 0},
        "minProperties": 1,
    },
    "match": {
        "type": "array",
        "items": {"type": "string", "minLength": 1},
        "minItems": 1,
        "uniqueItems": True,
    },
    "before": {"type": "string", "enum": ["time"]},
    "bucket": {
        "oneOf": [
            {"type": "string", "pattern": "^[1-9][0-9]*(s|min|h|d|w)$"},
            {"type": "integer", "minimum": 1},
        ]
    },
    "empty": {"type": "string", "enum": ["skip", "refuse"], "default": "skip"},
    "unkeyed": {"type": "string", "enum": ["nearest", "skip"]},
}

SELECTION_STRATEGIES: tuple[str, ...] = tuple(SELECTION_SCHEMA["strategy"]["enum"])

# What a refusal suggests for a field, where its schema alone says too little.
_SELECTION_HINTS = {
    "core": "a whole number of rows such as int(len(df) * 0.1), or a share of the labeled rows "
    "from 0 to 1 such as 0.25",
    "neighbors": "a whole number of rows such as int(len(df) * 0.1), or a share of the labeled "
    "rows from 0 to 1 such as 0.75",
    "by": 'a list of input columns, such as by=["age", "income"]',
    "match": 'a list of columns, such as match=["store"]',
    "weights": 'a mapping of input columns to weights of 0 or more, such as weights={"age": 2}',
    "bucket": "a span such as 1d, 7d, 12h or 30min, or a whole number of a numeric time column's units",
}

_JSON_TYPES = {
    "string": "text",
    "number": "a number",
    "integer": "a whole number",
    "null": "None",
    "array": "a list",
    "object": "a mapping",
    "boolean": "true or false",
}


def _json_type(value: Any, kind: str) -> bool:
    """Whether a value is of a JSON Schema type, as JSON would carry it."""
    if kind == "string":
        return isinstance(value, str)
    if kind == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if kind == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if kind == "null":
        return value is None
    if kind == "array":
        return isinstance(value, (list, tuple))
    if kind == "object":
        return isinstance(value, Mapping)
    if kind == "boolean":
        return isinstance(value, bool)
    raise AssertionError(f"the schema names a type the SDK does not check: {kind}")


# The JSON Schema words a selection's schema may use; one past these fails the
# contract test, rather than going unchecked.
SCHEMA_WORDS = frozenset(
    {"type", "enum", "default", "description", "minimum", "maximum", "minLength",
     "pattern", "items", "minItems", "uniqueItems", "additionalProperties",
     "minProperties", "oneOf"}
)  # fmt: skip


def schema_problem(
    schema: Mapping[str, Any], value: Any, where: str
) -> tuple[str, str] | None:
    """Where and how a value departs from a schema of the spec's, or None where it keeps to it."""
    unknown = set(schema) - SCHEMA_WORDS
    if unknown:
        raise AssertionError(
            f"the schema uses words the SDK does not check: {sorted(unknown)}"
        )
    if "oneOf" in schema:
        fits = [s for s in schema["oneOf"] if schema_problem(s, value, where) is None]
        if len(fits) == 1:
            return None
        found = [schema_problem(s, value, where) for s in schema["oneOf"]]
        return where, " or ".join(p[1] for p in found if p is not None)
    kinds = schema.get("type")
    if kinds is not None:
        kinds = [kinds] if isinstance(kinds, str) else list(kinds)
        if not any(_json_type(value, k) for k in kinds):
            return where, "expected " + " or ".join(_JSON_TYPES[k] for k in kinds)
    if value is None:
        return None
    if "enum" in schema and value not in schema["enum"]:
        return where, "expected " + ", ".join(f"`{v}`" for v in schema["enum"])
    if "minimum" in schema and value < schema["minimum"]:
        return where, f"expected at least {schema['minimum']}"
    if "maximum" in schema and value > schema["maximum"]:
        return where, f"expected at most {schema['maximum']}"
    if "minLength" in schema and len(value) < schema["minLength"]:
        return where, "expected text that is not empty"
    if "pattern" in schema and re.search(schema["pattern"], value) is None:
        return where, f"expected text matching {schema['pattern']}"
    if "minItems" in schema and len(value) < schema["minItems"]:
        return where, f"expected at least {schema['minItems']} item"
    if schema.get("uniqueItems") and len(set(value)) < len(value):
        return where, "expected items that differ"
    if "minProperties" in schema and len(value) < schema["minProperties"]:
        return where, f"expected at least {schema['minProperties']} entry"
    for index, item in enumerate(value if "items" in schema else ()):
        found = schema_problem(schema["items"], item, f"{where}[{index}]")
        if found is not None:
            return found
    if isinstance(schema.get("additionalProperties"), Mapping):
        for key, item in value.items():
            if not isinstance(key, str):
                return where, "expected text keys"
            found = schema_problem(
                schema["additionalProperties"], item, f"{where}.{key}"
            )
            if found is not None:
                return found
    return None


# The largest float32, past which a weight is no finite number to the service.
FLOAT32_MAX = 3.4028234663852886e38


def selection_rule(name: str, value: Any) -> tuple[str, str] | None:
    """Where and how a field departs from what the spec's description of `Selection` says, past its schema.

    A count (`core`, `neighbors`) is a whole number of rows, or a number
    with a fraction from 0 to 1, a share: a float past 1, such as `1e3` or
    `len(df) * 0.1`, is neither. A weight is a finite number the service
    holds as a float32.
    """
    import math

    if (
        name in ("core", "neighbors")
        and isinstance(value, float)
        and not 0 <= value <= 1
    ):
        return f"selection.{name}", (
            "a float is a share of the rows, from 0 to 1; a count of rows is a whole number"
        )
    if name == "weights" and isinstance(value, Mapping):
        for key, weight in value.items():
            if isinstance(weight, float) and not (
                math.isfinite(weight) and weight <= FLOAT32_MAX
            ):
                return f"selection.weights.{key}", (
                    "expected a finite number, at most float32's largest"
                )
    return None


class FrozenMapping(Mapping[str, Any]):
    """A mapping that does not change, hashed by its sorted items: a selection's `weights`."""

    __slots__ = ("_items",)

    def __init__(self, items: Mapping[str, Any]) -> None:
        """Keeps a copy of the items."""
        self._items = dict(items)

    def __getitem__(self, key: str) -> Any:
        """The value of a key."""
        return self._items[key]

    def __iter__(self) -> Iterator[str]:
        """The keys, in the order given."""
        return iter(self._items)

    def __len__(self) -> int:
        """How many items."""
        return len(self._items)

    def __eq__(self, other: object) -> bool:
        """Equal to a mapping of the same items."""
        return isinstance(other, Mapping) and self._items == dict(other.items())

    def __hash__(self) -> int:
        """Hashes the items in sorted order, so the order they were given in does not count."""
        return hash(tuple(sorted(self._items.items())))

    def __repr__(self) -> str:
        """As a dict."""
        return repr(self._items)


def _typed(value: Any) -> Any:
    """A value with each number's type beside it, so `1` (one row) and `1.0` (every row) differ."""
    if isinstance(value, Mapping):
        return tuple(sorted((k, _typed(v)) for k, v in value.items()))
    if isinstance(value, (list, tuple)):
        return tuple(_typed(v) for v in value)
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return (type(value).__name__, value)
    return value


def _plain(value: Any) -> Any:
    """A value as JSON carries it: numpy and other numbers as int or float, sequences as tuples."""
    import numbers

    if isinstance(value, bool) or value is None or isinstance(value, str):
        return value
    if isinstance(value, numbers.Integral):
        return int(value)
    if isinstance(value, numbers.Real):
        return float(value)
    if isinstance(value, Mapping):
        return {k: _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)) or (
        isinstance(value, Sequence) and not isinstance(value, (str, bytes))
    ):
        return tuple(_plain(v) for v in value)
    return value


@dataclass(frozen=True)
class Selection:
    """Which context rows each query reads, as the spec's `Selection` holds them, field for field.

    A predictor's spec takes one (`selection=`), and so do a single call
    (`gf.predictors.predict(..., selection=)`, `gf.models.predict(...,
    selection=)`) and a batch (`gf.predictors.batch(..., selection=)`), in
    place of the predictor's own. A field left as None (or `seed` left 0)
    is not sent and takes the service's default; a call's selection
    replaces the predictor's whole, so a field it leaves out takes that
    default, not the predictor's value: `gf.Selection()` reads with every
    default, where `selection=None` keeps the predictor's own. To change
    one field of a stored selection, `dataclasses.replace(stored,
    before="time")`.

    - `core`: rows every query shares, drawn by `kind` with `seed`.
    - `neighbors`: each query's nearest rows outside the core.
      Each count is a whole number of rows, or a number with a fraction
      from 0 to 1 such as `0.25`, a share of the context's labeled rows:
      `1` is one row and `1.0` every row, and a float past 1 is refused:
      pass `int(...)` for rows. Under `group_by` a share is of
      the per-query budget instead (8,192 rows, or the model's
      whole-context limit where fewer). With neither set and no key, a
      context within the model's whole-context limit is read whole.
    - `kind`: how the core is drawn: `stratified` (the default, in
      proportion to each class or target bin), `random`, `balanced` (an
      equal share of each class or bin) or `diverse` (spread over the table
      by farthest-point sampling).
    - `recent`: leans each query's nearest rows to the newest of that many,
      where the context has times.
    - `seed`: draws the core, 0 (the default, not sent) to 4294967295.
    - `strategy`: `exact`, alone, reads every context row or refuses the
      call with `CapacityExceeded` where the context is past the rows the
      model reads whole: never a core or retrieved rows.
    - `group_by`: a column whose value keys each query's context: a query
      reads the core and up to `neighbors` rows of its key, and queries of
      one key share one context.
    - `match`: columns whose values a row must share with the query to be
      among its nearest rows, a context per query. `match` and `group_by`
      both key a query's context; the service takes one.
    - `by`: the inputs nearness is measured in (every input when left out).
    - `weights`: multiplies an input's standardized value in that distance,
      1 for the rest; 0 places no row. Each is a finite number, at most
      float32's largest; the mapping is kept as a `FrozenMapping`.
    - `before`: `time` reads, for each query, only the context rows strictly
      before its own time, in the predictor's time column.
    - `bucket`: rounds each query's time down to its bucket's start, so the
      queries of a bucket read one window, encoded once: a span such as
      `1d`, `7d`, `12h` or `30min`, or a whole number of a numeric time
      column's units.
    - `empty`: what a query gets that no context row comes before, under
      `before`: `skip` (the service's default) answers it with no
      prediction, its row's `skipped` saying `no_earlier_rows`, and every
      other query as though it were not asked; `refuse` refuses the whole
      call (`EmptyContext`). It goes with `before` alone.
    - `unkeyed`: what a query reads whose key no context row holds (before
      its time, under `before`): `nearest`, the whole context's nearest
      rows, or `skip`, no prediction (`skipped: no_key_rows`). Left out, it
      is `nearest` under `group_by` and `skip` under `match`. It goes with
      `group_by` or `match`.

    Each field is checked against the spec's schema for it when the
    selection is made, so a value the service would refuse for its shape is
    refused here, with `param` naming it, as is what the spec's description
    rules out past its schema (`selection_rule`). How fields combine (`empty`
    without `before`, `unkeyed` without a key, `match` with `group_by`) is
    the service's to judge, except
    that `strategy="exact"` takes no field that draws rows (`seed` aside,
    which draws nothing without a core). gf serve and a predictor read in process
    refuse a key and `before`; an ad hoc call refuses `before`, having no
    time column.
    """

    core: float | int | None = None
    neighbors: float | int | None = None
    kind: Literal["stratified", "random", "balanced", "diverse"] | None = None
    recent: int | None = None
    seed: int = 0
    strategy: Literal["exact"] | None = None
    group_by: str | None = None
    _: KW_ONLY
    by: Sequence[str] | None = None
    weights: Mapping[str, float] | None = None
    match: Sequence[str] | None = None
    before: Literal["time"] | None = None
    bucket: str | int | None = None
    empty: Literal["skip", "refuse"] | None = None
    unkeyed: Literal["nearest", "skip"] | None = None

    def __post_init__(self) -> None:
        """Checks each field against the spec's schema for it, and `exact` alone.

        Raises:
            InvalidInput: For a field the service would refuse, `param` naming it.
        """
        for name, schema in SELECTION_SCHEMA.items():
            given = getattr(self, name)
            if isinstance(given, str) and schema.get("type") == "array":
                raise InvalidInput(
                    f"invalid selection `{name}`: a list of column names, not one string",
                    hint=f'write {name}=["{given}"]',
                    param=f"selection.{name}",
                )
            value = _plain(given)
            if name == "seed" and value is None:
                value = 0
            if name == "weights" and isinstance(value, Mapping):
                value = FrozenMapping(value)
            object.__setattr__(self, name, value)
            if value is None:
                # Left out, as `null` is where the spec takes it.
                continue
            found = schema_problem(
                schema, value, f"selection.{name}"
            ) or selection_rule(name, value)
            if found is not None:
                param, problem = found
                raise InvalidInput(
                    f"invalid selection `{param.removeprefix('selection.')}` {value!r}: {problem}",
                    hint=_SELECTION_HINTS.get(name),
                    param=param,
                )
        if self.strategy is None:
            return
        drawn = [
            k
            for k in SELECTION_SCHEMA
            if k not in ("strategy", "seed") and getattr(self, k) is not None
        ]
        if drawn:
            raise InvalidInput(
                f"selection strategy `exact` reads every row, so it takes no `{drawn[0]}`",
                hint='pass gf.Selection(strategy="exact") alone',
                param=f"selection.{drawn[0]}",
            )

    def __eq__(self, other: object) -> bool:
        """Equal to a selection that sends the same: `core=1` (one row) is not `core=1.0` (every row)."""
        if not isinstance(other, Selection):
            return NotImplemented
        return self._key() == other._key()

    def __hash__(self) -> int:
        """Hashes by what it sends, weights in sorted order."""
        return hash(self._key())

    def __repr__(self) -> str:
        """`Selection(core=0.25, match=('store',))`: the fields it sends."""
        given = ", ".join(
            f"{name}={getattr(self, name)!r}"
            for name in SELECTION_SCHEMA
            if name in self.to_json()
        )
        return f"Selection({given})"

    def _key(self) -> tuple[Any, ...]:
        return tuple(_typed(self.to_json().get(name)) for name in SELECTION_SCHEMA)

    @classmethod
    def of(
        cls, value: Selection | Mapping[str, Any], param: str = "selection"
    ) -> Selection:
        """A selection from a `gf.Selection` or a mapping of its fields, as the spec names them.

        Raises:
            InvalidInput: For anything else, a field it does not have, or a value it refuses.
        """
        if isinstance(value, Selection):
            return value
        if not isinstance(value, Mapping):
            raise InvalidInput(
                f"{param} is a gf.Selection or a mapping of its fields", param=param
            )
        for key in value:
            if key not in SELECTION_SCHEMA:
                raise InvalidInput(
                    f"gf.Selection has no field `{key}`",
                    hint="its fields are " + ", ".join(SELECTION_SCHEMA),
                    param=f"{param}.{key}",
                )
        return cls(**value)

    @classmethod
    def _load(cls, data: Mapping[str, Any]) -> Selection:
        """A selection as the service sent it, unchecked, so a newer service still reads."""
        out = object.__new__(cls)
        for name in SELECTION_SCHEMA:
            value = _plain(data.get(name))
            if name == "seed" and value is None:
                value = 0
            if isinstance(value, Mapping):
                value = FrozenMapping(value)
            object.__setattr__(out, name, value)
        return out

    def to_json(self) -> dict[str, Any]:
        """The selection as the spec sends it: each field given, in the spec's order."""
        out: dict[str, Any] = {}
        for name in SELECTION_SCHEMA:
            value = getattr(self, name)
            if value is None or (name == "seed" and value == 0):
                continue
            if isinstance(value, tuple):
                value = list(value)
            elif isinstance(value, Mapping):
                value = dict(value)
            out[name] = value
        return out


# The most quantile levels any model outputs: a regressor's k/1000 grid. A
# forecaster outputs far fewer and refuses more; each model's own limit is
# the service's to check. A regressor's answer also holds at most
# MAX_QUANTILE_CELLS quantile cells, query rows times levels: at 999 levels,
# 9,909 query rows a call.
MAX_QUANTILES = 999
MAX_QUANTILE_CELLS = 9_900_000


def quantile_levels(levels: Sequence[float]) -> tuple[float, ...]:
    """Quantile levels as the spec takes them: 1 to 999, each strictly between 0 and 1.

    Raises:
        InvalidInput: For a level outside (0, 1), or more than MAX_QUANTILES.
    """
    if isinstance(levels, (str, bytes)):
        raise InvalidInput("quantiles are a list of levels", param="quantiles")
    found = tuple(float(q) for q in levels)
    if any(not 0 < q < 1 for q in found):
        raise InvalidInput("quantiles are between 0 and 1", param="quantiles")
    if len(found) > MAX_QUANTILES:
        raise InvalidInput(
            f"{len(found)} quantile levels; a model outputs at most {MAX_QUANTILES}",
            hint="a regressor outputs each k/1000, and a forecaster far fewer",
            param="quantiles",
        )
    return found


PREDICTOR_FIELDS = (
    "context",
    "model",
    "target",
    "task",
    "id",
    "time",
    "inputs",
    "exclude",
    "types",
    "series",
    "frequency",
    "horizon",
    "quantiles",
    "past",
    "future",
    "selection",
    "drift",
)

DRIFT_FIELDS: tuple[str, ...] = (
    "max_append_ratio",
    "max_feature_z",
    "max_target_z",
)


@dataclass(frozen=True)
class Drift:
    """Incremental KV-cache append drift policy for updated contexts.

    Pass `"off"`, `"auto"`, `"allow"`, or `gf.Drift(...)` as `drift=` on a
    `gf.Predictor`. When enabled and a new context version (or live append)
    is an append-only superset of the prior cached context within these
    thresholds, the service incrementally appends only the new rows to the
    GPU KV cache instead of re-prefilling the full table.
    """

    max_append_ratio: float = 0.10
    max_feature_z: float = 0.10
    max_target_z: float = 0.08

    def __post_init__(self) -> None:
        """Validate drift thresholds."""
        set_ = object.__setattr__
        for key in DRIFT_FIELDS:
            raw = getattr(self, key)
            if (
                isinstance(raw, bool)
                or not isinstance(raw, (int, float))
                or not math.isfinite(raw)
                or raw < 0.0
            ):
                raise InvalidInput(
                    f"`drift.{key}` must be a non-negative finite number",
                    param=f"drift.{key}",
                )
            set_(self, key, float(raw))

    @classmethod
    def of(cls, value: DriftMode | Drift | Mapping[str, Any]) -> DriftMode | Drift:
        """Normalizes a drift preset (`off`, `auto`, `allow`), `gf.Drift`, or mapping."""
        if isinstance(value, cls):
            return value
        if isinstance(value, str):
            if value not in DRIFT_MODES:
                raise InvalidInput(
                    f"`drift` must be one of {', '.join(DRIFT_MODES)} or a gf.Drift object",
                    param="drift",
                )
            return typing.cast(DriftMode, value)
        if isinstance(value, Mapping):
            unknown = [k for k in value if k not in DRIFT_FIELDS]
            if unknown:
                raise InvalidInput(
                    f"`drift` has no field `{unknown[0]}`",
                    hint=f"drift takes {', '.join(DRIFT_FIELDS)}",
                    param=f"drift.{unknown[0]}",
                )
            return cls(
                max_append_ratio=value.get("max_append_ratio", 0.10),
                max_feature_z=value.get("max_feature_z", 0.10),
                max_target_z=value.get("max_target_z", 0.08),
            )
        raise InvalidInput(
            f"`drift` must be one of {', '.join(DRIFT_MODES)} or a gf.Drift object",
            param="drift",
        )

    def to_json(self) -> dict[str, float]:
        """The drift thresholds as JSON."""
        return {
            "max_append_ratio": self.max_append_ratio,
            "max_feature_z": self.max_feature_z,
            "max_target_z": self.max_target_z,
        }


def _names(value: Any, what: str) -> tuple[str, ...]:
    if isinstance(value, str):
        raise InvalidInput(
            f"`{what}` is a list of column names, not one string",
            hint=f'write {what}=["{value}"]',
            param=what,
        )
    items = tuple(value)
    for item in items:
        if not isinstance(item, str) or not item:
            raise InvalidInput(f"`{what}` holds column names", param=what)
    return items


def ref_of(value: Any, what: str = "context") -> str:
    """The name, or pinned name, a reference stands for."""
    if isinstance(value, str):
        if not value:
            raise InvalidInput(f"{what} needs a name", param=what)
        return value
    if isinstance(value, Context):
        return value.ref
    name = getattr(value, "name", None)
    if isinstance(name, str) and name:
        return name
    raise InvalidInput(f"{what} must be a name or a {what} object", param=what)


@dataclass(frozen=True)
class Predictor:
    """A predictor's spec; constructing one is local and makes no call.

    `context` is a stored context, `"adult"` (the latest version at each
    deploy) or `"adult@3"` (pinned); `model` a short name or a full id.
    `inputs=None` reads every other column.
    """

    name: str
    _: KW_ONLY
    context: str | Context
    model: str
    target: str
    task: Task | None = None
    id: str | None = None
    time: str | None = None
    inputs: Sequence[str] | None = None
    exclude: Sequence[str] = ()
    types: Mapping[str, ColumnType] | None = None
    series: Sequence[str] = ()
    frequency: str | None = None
    horizon: int | None = None
    quantiles: Sequence[float] = ()
    past: Sequence[str] = ()
    future: Sequence[str] = ()
    selection: Selection | None = None
    drift: DriftMode | Drift | None = None

    def __post_init__(self) -> None:
        """Checks every field and freezes the sequences as tuples.

        Raises:
            InvalidInput: For a name, task, type or field the service would refuse.
        """
        if not isinstance(self.name, str) or not NAME.match(self.name):
            raise InvalidInput(
                f"`{self.name}` is not a predictor name",
                hint="start with a letter, then lowercase letters, digits and hyphens, at most 64",
                param="name",
            )
        ref_of(self.context)
        for key in ("model", "target"):
            if not isinstance(getattr(self, key), str) or not getattr(self, key):
                raise InvalidInput(f"a predictor needs `{key}`", param=key)
        if self.task is not None and self.task not in TASKS:
            raise InvalidInput(f"`{self.task}` is not a task", param="task")
        set_ = object.__setattr__
        if self.inputs is not None:
            set_(self, "inputs", _names(self.inputs, "inputs"))
        for key in ("exclude", "series", "past", "future"):
            set_(self, key, _names(getattr(self, key), key))
        set_(self, "quantiles", quantile_levels(self.quantiles))
        if self.types is not None:
            for column, kind in self.types.items():
                if kind not in COLUMN_TYPES:
                    raise InvalidInput(
                        f"`{kind}` is not a column type for `{column}`",
                        hint="types are " + ", ".join(COLUMN_TYPES),
                        param="types",
                    )
            set_(self, "types", dict(self.types))
        if self.horizon is not None and (
            isinstance(self.horizon, bool)
            or not isinstance(self.horizon, int)
            or self.horizon < 1
        ):
            raise InvalidInput(
                "horizon is a whole number of steps, at least 1", param="horizon"
            )
        if self.selection is not None:
            set_(self, "selection", Selection.of(self.selection))
        if self.drift is not None:
            set_(self, "drift", Drift.of(self.drift))

    def __hash__(self) -> int:
        """Hashes by name and spec."""
        return hash((self.name, repr(self.to_json())))

    def to_json(self) -> dict[str, Any]:
        """The spec as the service takes it, defaults left out."""
        return spec_json(
            {key: getattr(self, key) for key in PREDICTOR_FIELDS}, partial=False
        )

    @classmethod
    def _load(cls, data: Mapping[str, Any]) -> Predictor:
        values: dict[str, Any] = {}
        for key in PREDICTOR_FIELDS:
            value = data.get(key)
            if value is None:
                continue
            if key == "selection":
                value = load(Selection, value)
            elif key == "drift" and isinstance(value, Mapping):
                value = Drift.of(value)
            values[key] = value
        values.setdefault("context", "")
        values.setdefault("model", "")
        values.setdefault("target", "")
        predictor = object.__new__(cls)
        object.__setattr__(predictor, "name", data.get("name") or "")
        for item in fields(cls):
            if item.name in ("name", "_"):
                continue
            default = (
                item.default
                if item.default is not MISSING
                else item.default_factory()
                if item.default_factory is not MISSING
                else None
            )
            value = values.get(item.name, default)
            if isinstance(value, list):
                value = tuple(value)
            object.__setattr__(predictor, item.name, value)
        return predictor


def spec_json(values: Mapping[str, Any], *, partial: bool) -> dict[str, Any]:
    """Predictor fields as JSON; a partial spec keeps `None` to clear a field."""
    out: dict[str, Any] = {}
    for key, value in values.items():
        if key not in PREDICTOR_FIELDS:
            raise InvalidInput(f"gf.Predictor has no field `{key}`", param=key)
        if key == "context" and value is not None:
            value = ref_of(value)
        elif key == "selection" and value is not None:
            value = Selection.of(value).to_json()
        elif key == "drift" and value is not None:
            normalized = Drift.of(value)
            value = normalized if isinstance(normalized, str) else normalized.to_json()
        elif key == "quantiles" and value is not None:
            value = list(quantile_levels(value))
        elif isinstance(value, tuple):
            value = list(value)
        if not partial and value in (None, [], (), {}):
            continue
        out[key] = value
    return out


@dataclass(frozen=True)
class EnvironmentFailure:
    """Why an environment's revision failed to start.

    `request_id` names the deploy or promote that started it, and
    `serving_revision` the revision the environment still serves (None
    when it served none).
    """

    message: str = ""
    request_id: str | None = None
    serving_revision: int | None = None


@dataclass(frozen=True)
class Environment:
    """Where a predictor serves a revision: `production`, `staging` and others.

    `resolved` is what the revision it serves resolved to, None while it
    serves none.
    """

    name: str
    revision: int = 0
    state: Literal["starting", "ready", "failed", "stopped"] = "starting"
    generation: int = 0
    resolved: Resolved | None = None
    calls_today: int = 0
    p50_seconds: float | None = None
    updated: datetime | None = None
    url: str | None = None
    error: EnvironmentFailure | None = None


@dataclass(frozen=True)
class Resolved:
    """A spec as the service resolved it: full model id and digest, context version, task, inputs.

    `base_digest` is, for a derived model (a project's fine-tune), the
    digest of the base it was trained from; None for a catalog model.
    """

    model: str = ""
    short: str = ""
    model_digest: str | None = None
    base_digest: str | None = None
    task: Task | None = None
    context: str = ""
    context_version: int | None = None
    context_digest: str | None = None
    inputs: tuple[str, ...] = ()
    types: Mapping[str, ColumnType] = field(default_factory=dict)
    context_rows: int | None = None
    warnings: tuple[str, ...] = ()


@dataclass(frozen=True)
class Revision:
    """One revision of a predictor: its spec and what it resolved to.

    `status` is where its build stands (`ready` once it can serve; whether
    an environment serves it is the environment's `state`), and
    `lock_digest` the digest of the lock the service keeps beside it.
    """

    number: int
    status: Literal["pending", "building", "ready", "failed", "stopped"] | None = None
    lock_digest: str | None = None
    spec: Predictor | None = None
    resolved: Resolved | None = None
    origin: Origin | None = None
    created: datetime | None = None


@dataclass(frozen=True, repr=False)
class PredictorInfo:
    """A stored predictor: its serving spec, revision and environments."""

    name: str
    spec: Predictor | None = None
    revision: int = 0
    environments: Mapping[str, Environment] = field(default_factory=dict)
    created: datetime | None = None
    url: str | None = None
    resolved: Resolved | None = None

    @classmethod
    def _load(cls, data: Mapping[str, Any]) -> PredictorInfo:
        environments = data.get("environments") or {}
        if isinstance(environments, list):
            environments = {e.get("name"): e for e in environments}
        spec = data.get("spec")
        if isinstance(spec, Mapping):
            spec = load(Predictor, {"name": data.get("name"), **spec})
        return cls(
            name=data.get("name") or "",
            spec=spec,
            revision=int(data.get("revision") or 0),
            environments={
                str(k): load(Environment, {"name": k, **v})
                for k, v in environments.items()
            },
            created=instant(data.get("created")),
            url=data.get("url"),
            resolved=load(Resolved, data["resolved"]) if data.get("resolved") else None,
        )

    def __repr__(self) -> str:
        """A short aligned summary."""
        from generalforecast import _render

        return _render.predictor_text(self)

    def _repr_html_(self) -> str:
        from generalforecast import _render

        return _render.predictor_html(self)

    def _mime_(self) -> tuple[str, str]:
        return ("text/html", self._repr_html_())


@dataclass(frozen=True)
class Change:
    """One field of a predictor's spec, before and after a deploy."""

    field: str
    before: str | None = None
    after: str | None = None


@dataclass(frozen=True)
class Deploy:
    """What deploying one spec did, or with `dry_run` would do.

    `warnings` say how the revision's calls will read fewer context rows
    than it holds.
    """

    predictor: str
    env: str = "production"
    action: Literal["created", "updated", "unchanged"] = "unchanged"
    changes: tuple[Change, ...] = ()
    revision: Revision | None = None
    environment: Environment | None = None
    warnings: tuple[str, ...] = ()


@dataclass(frozen=True)
class Timing:
    """Where a call's time went: waiting in the queue, a cold start, and compute.

    `calls` is the model calls the engine made to answer it, as many as
    the device decoded its queries in. `compile_seconds` is the time the
    call's steps spent compiling or loading programs they waited on, which
    `compute_seconds` leaves out.
    """

    calls: int = 0
    queued_seconds: float = 0.0
    cold_start_seconds: float = 0.0
    compute_seconds: float = 0.0
    compile_seconds: float = 0.0


@dataclass(frozen=True)
class ReadKey:
    """Where a call's queries read their contexts by key (`selection.group_by` or `selection.match`).

    `columns` are the columns whose values key each context; `read` is how
    a key's rows were read: as the key's own rows filled to `neighbors`
    (`rows`, under `group_by`) or as each query's nearest rows among them
    (`nearest`, under `match`). `unkeyed` counts the queries that named no
    key the context holds, which read their nearest rows of the whole
    context instead, and `skipped` those answered with no prediction for it
    (`selection.unkeyed: skip`); 0 where none was.
    """

    columns: tuple[str, ...] = ()
    read: Literal["rows", "nearest"] = "rows"
    unkeyed: int | None = None
    skipped: int = 0


@dataclass(frozen=True)
class ReadWindow:
    """Where each query read only the context rows before its own time (`selection.before`).

    `before`, `bucket` and `empty` are as the selection gave them (`empty`
    only where it is `refuse`); `windows` counts the distinct windows the
    call's queries read, each a context of its own (None where no query read
    one), and `skipped` the queries no context row came before, answered
    with no prediction; 0 where none was.
    """

    before: Literal["time"] = "time"
    bucket: str | int | None = None
    windows: int | None = None
    empty: Literal["refuse"] | None = None
    skipped: int = 0


@dataclass(frozen=True)
class ContextUse:
    """The context a call read and how much of it: the service's `ContextInfo`, with its `Reading`.

    `rows` is the context's rows and `read` those each query read; `how`
    they were drawn: `whole`, a `core` every query shares, or per query a
    core and its nearest rows (`retrieved`). `why` says why `read` is fewer
    than `rows`: `whole_limit` (past the rows the model reads whole),
    `device_fallback` (out of device memory, retried smaller) or `selection`
    (the selection declared it); None where it read every row. `contexts`
    is the distinct contexts encoded for the call, one a `group_by` key or
    a query reading its nearest rows.

    What its selection read, where it read them: `core` rows drawn by
    `kind`, and `neighbors` nearest rows per query; `key` where queries
    read contexts by key, and `window` where each read only the rows before
    its time. `cells` is the context's rows times its input columns, and
    `read_cells` the rows each query read times them. `unread_targets`
    counts a regression's labeled rows left out because their target gives
    no finite number; the answer's `warnings` name each cause. `width` is the context's encoder width in
    model features. `source` is the context's kind (`snapshot`, `request`
    or `live`), `name` and `version` a live context's, `digest` a
    snapshot's, and `as_of` the instant a live context was read as of.
    `used` is the older field beside `how`; a service that sends no `read`
    read the whole context.
    """

    rows: int = 0
    used: Literal["exact", "retrieved"] = "exact"
    core: int | None = None
    cells: int | None = None
    read: int | None = None
    how: Literal["whole", "core", "retrieved"] | None = None
    why: Literal["whole_limit", "device_fallback", "selection"] | None = None
    contexts: int | None = None
    kind: Literal["stratified", "random", "balanced", "diverse"] | None = None
    neighbors: int | None = None
    key: ReadKey | None = None
    window: ReadWindow | None = None
    read_cells: int | None = None
    unread_targets: int | None = None
    width: int | None = None
    source: Literal["snapshot", "request", "live"] | None = None
    name: str | None = None
    version: int | None = None
    digest: str | None = None
    as_of: datetime | None = None

    @property
    def truncated(self) -> bool:
        """Whether each query read fewer rows than the context holds."""
        return self.read is not None and self.read < self.rows


@dataclass(frozen=True, repr=False)
class Predictions:
    """A prediction's answer and its usage.

    `table` has `id` (when the predictor declares one), then `label` and a
    `p_<class>` column per class, or `value` and a `q_<level>` per quantile.
    `usd` is what the call cost and `cells` what it was priced by;
    `fresh_usd`, `cached_usd` and `query_usd` are the parts of `usd`.
    `timing` keeps queueing and cold start apart from compute. `calls` is
    the model calls the engine made, its `timing.calls`, which the usage
    copies. `warnings` say where the call read fewer context rows than it
    was given, or skipped queries; `notes` what else the caller should know
    of the answer.

    A query its selection left nothing to read, no context row before its
    time (`selection.before`) or none holding its key (`selection.unkeyed`
    of `skip`), is not predicted: its row holds its id, nulls, and a
    `skipped` column saying why (`no_earlier_rows` or `no_key_rows`), which
    is null on every row answered. `skipped` counts them; skipped queries
    are not billed.
    """

    predictor: str | None
    revision: int | None
    environment: str | None
    model: str
    task: str | None
    rows: int
    usd: float
    request_id: str | None
    table: pyarrow.Table
    cells: Cells = field(default_factory=Cells)
    fresh_usd: float = 0.0
    cached_usd: float = 0.0
    query_usd: float = 0.0
    timing: Timing | None = None
    context: ContextUse | None = None
    notes: tuple[str, ...] = ()
    calls: int = 0
    warnings: tuple[str, ...] = ()
    explanation: Mapping[str, Any] | None = None

    def to_pandas(self) -> pandas.DataFrame:
        """The predictions as a DataFrame."""
        return self.table.to_pandas()

    @property
    def skipped(self) -> int:
        """How many queries were not predicted, their selection leaving them nothing to read."""
        if "skipped" not in self.table.column_names:
            return 0
        return len(self.table) - self.table.column("skipped").null_count

    def __len__(self) -> int:
        """How many rows were predicted."""
        return self.table.num_rows

    def __repr__(self) -> str:
        """`Predictions 5 rows with tabicl-v2-classifier  390,790 cells, $0.39`."""
        from generalforecast._render import cost, model_name

        model = model_name(self.model)
        return (
            f"Predictions {self.rows:,} rows with {model}  {cost(self.usd, self.cells)}"
        )


@dataclass(frozen=True)
class LogEntry:
    """One line of a predictor environment's log."""

    at: datetime | None = None
    level: str = "info"
    source: str | None = None
    code: str | None = None
    message: str = ""
    request_id: str | None = None
    fields: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Logs:
    """A page of log entries, with cursors to the next and previous pages."""

    entries: tuple[LogEntry, ...] = ()
    next: str | None = None
    previous: str | None = None


SourceState = Literal[
    "untested", "connected", "unauthorized", "not_found", "unavailable", "expired"
]
SOURCE_STATES: tuple[str, ...] = typing.get_args(SourceState)


@dataclass(frozen=True)
class Source:
    """An organization's connection to a warehouse or bucket.

    `access` says how the service reads it: as the organization's
    `service_account`, or with the source's `secret`. `state` is what the
    last test found: `connected`, or why not (`unauthorized`, `not_found`,
    `unavailable`, `expired`), and `untested` before any test. `tables` is
    how many tables that test found, `contexts` how many of the project's
    contexts were made from it.
    """

    name: str
    kind: SourceKind | None = None
    access: Literal["service_account", "secret"] | None = None
    state: SourceState = "untested"
    config: Mapping[str, str] = field(default_factory=dict)
    secret_expires: datetime | None = None
    tested_at: datetime | None = None
    tables: int | None = None
    contexts: int = 0
    error: str | None = None
    origin: Origin | None = None
    created: datetime | None = None
    url: str | None = None


class SourceList(builtins.list[Source]):
    """The project's sources; `available` is False on a service that connects none."""

    available: bool = True

    def __init__(self, sources: Sequence[Source] = (), *, available: bool = True):
        """The sources listed, and whether the service connects any."""
        super().__init__(sources)
        self.available = available


@dataclass(frozen=True)
class SourceTable:
    """A table of a source's location, as the warehouse lists it.

    `type` is the warehouse's kind of table, such as `TABLE`, `VIEW` or
    `MODEL`; `readable` whether a context can be made of it.
    """

    name: str
    type: str = "TABLE"
    readable: bool = True


@dataclass(frozen=True)
class SourceTables:
    """The tables of a source's location: its BigQuery `project` and `dataset`.

    `more` says the warehouse holds more than were listed; a `prefix`
    narrows them. It iterates, indexes and counts as its tables do.
    """

    project: str = ""
    dataset: str = ""
    tables: tuple[SourceTable, ...] = ()
    more: bool = False

    def __iter__(self) -> typing.Iterator[SourceTable]:
        """The tables listed."""
        return iter(self.tables)

    def __len__(self) -> int:
        """How many tables were listed."""
        return len(self.tables)

    def __getitem__(self, index: int) -> SourceTable:
        """A listed table by its position."""
        return self.tables[index]


@dataclass(frozen=True)
class KeyOwner:
    """The signed-in account behind a key: `issuer` and `subject` name it, and stay when its email changes."""

    issuer: str = ""
    subject: str = ""
    email: str | None = None


@dataclass(frozen=True)
class Key:
    """An API key; its token is shown once, in `NewKey`.

    `owner` is the account that made it, None for a `service` key (one the
    service made for its own use) and a `legacy` one (made before keys
    recorded their owners). `machine` names the machine a `gf login` made
    it for.
    """

    id: str
    name: str = ""
    permissions: tuple[str, ...] = ()
    prefix: str | None = None
    state: Literal["active", "expired", "revoked"] = "active"
    created: datetime | None = None
    expires: datetime | None = None
    last_used: datetime | None = None
    owner: KeyOwner | None = None
    service: bool = False
    legacy: bool = False
    machine: str | None = None

    @classmethod
    def _load(cls, data: Mapping[str, Any]) -> Key:
        created = instant(data.get("created_at", data.get("created")))
        expires = instant(data.get("expires_at", data.get("expires")))
        state = data.get("state")
        if state not in ("active", "expired", "revoked"):
            if data.get("revoked_at"):
                state = "revoked"
            elif expires is not None and expires <= datetime.now(UTC):
                state = "expired"
            else:
                state = "active"
        token = data.get("token")
        prefix = data.get("prefix") or (token[:12] if isinstance(token, str) else None)
        owner = data.get("owner")
        return cls(
            id=str(data.get("id") or ""),
            name=str(data.get("name") or ""),
            permissions=tuple(data.get("permissions") or ()),
            prefix=prefix,
            state=state,
            created=created,
            expires=expires,
            last_used=instant(data.get("last_used_at", data.get("last_used"))),
            owner=load(KeyOwner, owner) if isinstance(owner, Mapping) else None,
            service=bool(data.get("service")),
            legacy=bool(data.get("legacy")),
            machine=data.get("machine"),
        )


@dataclass(frozen=True)
class NewKey:
    """A key just created or rotated, with its token; the token is not shown again."""

    key: Key
    token: str = field(repr=False)


@dataclass(frozen=True)
class TrainedOn:
    """What a model saw in training; a note on results, never enforced."""

    rows: int | None = None
    inputs: int | None = None
    classes: int | None = None


@dataclass(frozen=True)
class Extent:
    """A bound in rows and in cells, rows times model features; both hold."""

    rows: int = 0
    cells: int = 0


@dataclass(frozen=True)
class AcceptLimits:
    """What a stored context a predictor deploys on may hold."""

    rows: int = 0
    columns: int = 0
    cells: int = 0
    bytes: int = 0


@dataclass(frozen=True)
class TransportLimits:
    """What one request carries: its bytes, a JSON body's bytes and values, and a call's query rows."""

    bytes: int = 0
    json_bytes: int = 0
    json_values: int = 0
    query_rows: int = 0


@dataclass(frozen=True)
class Limits:
    """What a context may hold and how a model reads it.

    `context_rows` is the rows a predictor's context reads whole and
    `inputs` the input columns. `accept` is what a stored context a
    predictor deploys on may hold; `whole` what is read whole on the device;
    `inline` what a call's own context holds; past `whole` a stored context
    is read by `beyond` (`retrieval`) unless the selection is exact.
    `transport` is what one request carries. A forecaster has `accept` and
    `transport` alone.
    """

    context_rows: int | None = None
    inputs: int | None = None
    accept: AcceptLimits | None = None
    whole: Extent | None = None
    inline: Extent | None = None
    beyond: str | None = None
    retrieved_rows: int | None = None
    transport: TransportLimits | None = None


@dataclass(frozen=True)
class Model:
    """A model `list` and `get` both return: a catalog entry or a published fine-tune version."""

    id: str
    short: str = ""
    task: Task | None = None
    family: str | None = None
    kind: Literal["catalog", "fine-tune"] = "catalog"
    base: str | None = None
    trained_on: TrainedOn | None = None
    hostable: bool = True
    digest: str | None = None
    architecture: Mapping[str, Any] = field(default_factory=dict)
    limits: Limits | None = None


@dataclass(frozen=True)
class UploadLimits:
    """The sizes the service takes data in, which the SDK sizes its requests by.

    One streamed snapshot holds at most `snapshot_rows` rows and
    `snapshot_bytes` bytes; a resumable upload at most `upload_rows` rows
    and `upload_bytes` bytes, or `csv_bytes` for a CSV, in chunks of
    `chunk_bytes` unless the upload names its own; a JSON request body at
    most `request_bytes`.
    """

    snapshot_bytes: int
    snapshot_rows: int
    upload_bytes: int
    upload_rows: int
    csv_bytes: int
    chunk_bytes: int
    request_bytes: int


@dataclass(frozen=True)
class Entitlements:
    """What an organization's plan allows, with any overrides applied.

    `limits` by key: `seats`, `deployed_predictors`, `context_cells` (a
    context holds fewer cells, rows times columns, than this),
    `concurrent_requests`, `fine_tuning_runs`, `experiment_runs`,
    `experiments`, `open_uploads` and `storage_bytes`, each a whole number
    or None for unlimited. `features` by key: `training`, `retrieval`,
    `licensed_models`, `audit_logs` and `hipaa` are true or false,
    `priority` is `standard`, `prioritized` or `dedicated`, and `support`
    `community` or `private`.
    """

    limits: Mapping[str, int | None] = field(default_factory=dict)
    features: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, repr=False)
class Plan:
    """An organization's plan and this month's spend, in dollars: `GET /v1/organization/plan`.

    `plan` is `starter`, `premium` or `enterprise`, and `plan_name` how
    the console names it. `period` is the calendar month (UTC) the spend is
    of, `2026-12`. `included_usd` is the usage the plan includes each
    month, which does not roll over; `spent_usd` what the month has used,
    and `available_usd` what is left before calls are refused, past the
    included usage up to the overage cap, or None for unlimited.
    `entitlements` are the plan's limits and features, and `used` how much
    of each counted limit is taken now (`seats`, `deployed_predictors`,
    `concurrent_requests`, `storage_bytes`, `open_uploads`). `upgrade_url`
    is the console's billing page.
    """

    plan: str
    plan_name: str = ""
    period: str = ""
    included_usd: float = 0.0
    spent_usd: float = 0.0
    available_usd: float | None = None
    entitlements: Entitlements = field(default_factory=Entitlements)
    used: Mapping[str, int] = field(default_factory=dict)
    upgrade_url: str | None = None

    @property
    def limits(self) -> Mapping[str, int | None]:
        """The plan's limits, `entitlements.limits`."""
        return self.entitlements.limits

    @property
    def features(self) -> Mapping[str, Any]:
        """The plan's features, `entitlements.features`."""
        return self.entitlements.features

    def __repr__(self) -> str:
        """`Plan Starter  2026-12  $12.50 of $30.00 included spent, $17.50 available`."""
        parts = [f"Plan {self.plan_name or self.plan}", self.period, spend(self)]
        return "  ".join(part for part in parts if part)


def spend(plan: Plan) -> str:
    """`$12.50 of $30.00 included spent, $17.50 available`, or unlimited past the included usage."""
    text = f"{money(plan.spent_usd)} of {money(plan.included_usd)} included spent"
    if plan.available_usd is None:
        return text + ", no cap"
    return text + f", {money(plan.available_usd)} available"


@dataclass(frozen=True)
class Organization:
    """The organization a credential acts in, the tenant: its `id` (the `ws-` account) and `name`."""

    id: str
    name: str


@dataclass(frozen=True)
class Me:
    """Who the credential acts for, in which organization and project.

    `organization` is the one the service names now, so a rename shows at
    once; None from a server that names none. `trains` says whether the
    service fine-tunes models at all, and `limits` the sizes it takes data
    in; a device login's reply says neither, so they are None there.
    `plan` is the organization's plan and this month's spend where it was
    read beside (`gf whoami` reads it), None elsewhere and from a server
    without plans; `gf.plan()` reads it.
    """

    email: str | None
    organization: Organization | None
    project: str | None
    key: Key | None
    token_expires: datetime | None
    url: str
    trains: bool | None = None
    limits: UploadLimits | None = None
    plan: Plan | None = None

    @property
    def workspace(self) -> str | None:
        """The organization's name: deprecated, kept for one release; read `organization.name`."""
        warnings.warn(
            "Me.workspace is deprecated; read Me.organization.name",
            DeprecationWarning,
            stacklevel=2,
        )
        return self.organization.name if self.organization else None


FINE_TUNE_STATES = ("queued", "running", "finished", "failed", "cancelled")
_RUN_STATES = {
    "setting_up": "running",
    "training": "running",
    "preempted": "running",
    "cancelling": "running",
}
_ARROW_TYPES = {
    "double": "number",
    "float": "number",
    "int64": "number",
    "int32": "number",
    "bool": "boolean",
    "string": "category",
    "timestamp": "timestamp",
    "date32": "date",
}


@dataclass(frozen=True, repr=False)
class Snapshot:
    """A named, immutable training table.

    `target` and `task` are the training metadata a run reads; `weight`
    names the column of each row's weight, never an input, which a
    `weighted` run weighs its losses by. A snapshot
    has no console page: the `url` the service sends with one is where an
    open upload sends its bytes, which `snapshots.create` uses.
    """

    name: str
    digest: str | None = None
    rows: int | None = None
    columns: tuple[Column, ...] = ()
    task: Task | None = None
    target: str | None = None
    weight: str | None = None
    bytes: int | None = None
    tags: tuple[str, ...] = ()
    state: str = "ready"
    origin: Mapping[str, Any] = field(default_factory=dict)
    created: datetime | None = None
    error: str | None = None

    @classmethod
    def _load(cls, data: Mapping[str, Any]) -> Snapshot:
        metadata = data.get("metadata") or {}
        columns = tuple(
            Column(
                str(c.get("name")),
                _ARROW_TYPES.get(str(c.get("type")), c.get("type") or "category"),
                int(c.get("missing") or 0),
                c.get("distinct"),
            )
            for c in data.get("columns") or ()
        )
        error = data.get("error")
        return cls(
            name=str(data.get("name") or ""),
            digest=data.get("digest"),
            rows=data.get("rows"),
            columns=columns,
            task=data.get("task") or metadata.get("task"),
            target=data.get("target") or metadata.get("target"),
            weight=metadata.get("weight"),
            bytes=data.get("bytes"),
            tags=tuple(data.get("tags") or ()),
            state=str(data.get("state") or "ready"),
            origin=dict(data.get("origin") or metadata.get("origin") or {}),
            created=instant(data.get("created")),
            error=error.get("message") if isinstance(error, Mapping) else error,
        )

    def __repr__(self) -> str:
        """`Snapshot credit-2026-01  ready  500,000 rows  12 columns  classification, target defaulted`."""
        from generalforecast import _render

        return _render.snapshot_line(self)


@dataclass(frozen=True)
class BatchTable:
    """One table of a synthetic batch."""

    name: str
    state: str = "pending"
    error: str | None = None


@dataclass(frozen=True, repr=False)
class SyntheticBatch:
    """Synthetic training tables drawn from random causal graphs, each its own snapshot."""

    name: str
    tag: str = ""
    count: int = 1
    seed: int | None = None
    options: Mapping[str, Any] = field(default_factory=dict)
    state: Literal["pending", "done"] = "pending"
    counts: Mapping[str, int] = field(default_factory=dict)
    tables: tuple[BatchTable, ...] = ()
    created: datetime | None = None
    origin: Origin | None = None
    url: str | None = None

    @classmethod
    def _load(cls, data: Mapping[str, Any]) -> SyntheticBatch:
        tables = data.get("tables")
        if tables is None:
            tables = [
                {"name": n, "state": "pending"} for n in data.get("snapshots") or ()
            ]
        known = {"name", "tag", "count", "seed", "state", "counts", "tables", "snapshots",
                 "created", "origin", "url", "options", "tags", "schema_from"}  # fmt: skip
        options = data.get("options")
        if options is None:
            options = {k: v for k, v in data.items() if k not in known}
        return cls(
            name=str(data.get("name") or ""),
            tag=str(data.get("tag") or f"synthetic-{data.get('name')}"),
            count=int(data.get("count") or len(tables) or 1),
            seed=data.get("seed"),
            options=dict(options),
            state="done" if data.get("state") == "done" else "pending",
            counts=dict(data.get("counts") or {}),
            tables=tuple(load(BatchTable, t) for t in tables),
            created=instant(data.get("created")),
            origin=load(Origin, data["origin"]) if data.get("origin") else None,
            url=data.get("url"),
        )

    def __repr__(self) -> str:
        """`SyntheticBatch credit-warmup  pending  64 tables  12 ready, 52 pending`."""
        from generalforecast import _render

        return _render.batch_line(self)


@dataclass(frozen=True)
class Report:
    """A published version scored against its base on rows that chose nothing.

    In a weighted run the losses, `delta` and `interval` are weighted by
    the rows' weights, and `unweighted` holds them as plain means.
    """

    metric: str = "loss"
    base: float = 0.0
    tuned: float = 0.0
    delta: float = 0.0
    interval: tuple[float, float] | None = None
    rows: int = 0
    unweighted: Report | None = None

    @classmethod
    def _load(cls, data: Mapping[str, Any]) -> Report:
        nested = data.get("data")
        table: Mapping[str, Any] = nested if isinstance(nested, Mapping) else data
        interval = table.get("ci95", table.get("interval"))
        plain = table.get("unweighted")
        return cls(
            metric=str(table.get("metric") or "loss"),
            base=float(table.get("base") or 0.0),
            tuned=float(table.get("kept", table.get("tuned")) or 0.0),
            delta=float(table.get("gain", table.get("delta")) or 0.0),
            interval=tuple(interval) if interval else None,  # type: ignore[arg-type]
            rows=int(table.get("rows") or 0),
            unweighted=cls._load({**plain, "rows": table.get("rows")})
            if isinstance(plain, Mapping)
            else None,
        )


@dataclass(frozen=True)
class Checkpoint:
    """A retained training step. Pass `model` to a predictor to serve this step."""

    step: int
    model: str
    digest: str


@dataclass(frozen=True)
class Published:
    """The version a run published: its model, weights' digest, kept step and report."""

    model: str
    digest: str | None = None
    kept_step: int | None = None
    validation_loss: float | None = None
    base_validation_loss: float | None = None
    report: Report | None = None
    unweighted_validation_loss: float | None = None
    base_unweighted_validation_loss: float | None = None
    checkpoints: tuple[Checkpoint, ...] = ()

    def checkpoint(self, step: int) -> Checkpoint:
        """Look up a step on this publication, including the automatic selection.

        Raises:
            InvalidInput: If the run did not retain this step.
        """
        if type(step) is int:
            for saved in self.checkpoints:
                if saved.step == step:
                    return saved
            if step == self.kept_step and self.digest:
                return Checkpoint(step, self.model, self.digest)
        raise InvalidInput(
            f"{self.model} has no checkpoint at step {step}",
            param="step",
            hint="Choose a step in run.checkpoints or use run.model for the automatic selection.",
        )


@dataclass(frozen=True)
class DataPin:
    """One table a run reads, pinned to its digest: a snapshot, or a context's version."""

    name: str
    kind: Literal["snapshot", "context"] = "snapshot"
    version: int | None = None
    digest: str | None = None
    phase: str | None = None

    @classmethod
    def _load(cls, data: Mapping[str, Any]) -> DataPin:
        context = data.get("context")
        return cls(
            name=str(context or data.get("name") or ""),
            kind="context" if context else "snapshot",
            version=data.get("version"),
            digest=data.get("digest"),
            phase=data.get("phase"),
        )


RunEventKind = Literal[
    "created",
    "data",
    "attempt",
    "state",
    "metrics",
    "resumed",
    "published",
    "failure",
    "calibration",
    "kept_nothing",
    "orphaned",
]


@dataclass(frozen=True)
class RunEvent:
    """One event of a run's lineage, as the service records it.

    `kind` says what happened: `created`, the run as created; `data`, the
    data a waiting run pinned; `attempt`, an attempt started; `state`, a
    change of state; `metrics`, a chunk of training; `resumed`, an attempt
    picked up again; `published`, the version it published; `failure`,
    why it failed; `calibration`, the losses it started from;
    `kept_nothing`, a run that ended publishing nothing, with what the
    trainer kept; `orphaned`, an attempt its trainer stopped answering for.
    """

    at: datetime | None = None
    kind: RunEventKind = "state"
    body: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Lineage:
    """Every change to a run, oldest first: the version it is for and its events."""

    model: str
    events: tuple[RunEvent, ...] = ()


@dataclass(frozen=True)
class FineTuneEstimate:
    """What a fine-tuning run's steps are estimated to cost: `cells` at the base's training rate, in dollars.

    A run trains on `rows_per_step` rows of `columns` columns at each of
    its `steps`, so `cells` is their product.
    """

    cells: int = 0
    usd: float = 0.0
    steps: int = 0
    rows_per_step: int | None = None
    columns: int | None = None


@dataclass(frozen=True, repr=False)
class FineTuneRun:
    """A fine-tuning run: the one that publishes version `<name>@ft<version>`.

    `weighted` runs weigh their losses by their snapshots' weight columns:
    `loss`, `validation_loss` and `base_validation_loss` are weighted, and
    `unweighted_validation_loss` and `base_unweighted_validation_loss` are
    the held-out losses as plain means, None for a run without weights.
    `curve` holds `(step, loss, validation_loss)` points for the loss chart,
    read from the run's metrics events. In the API, CLI and console it is a run.

    `attempt` counts the run's attempts (a preempted one starts another).
    `cells` are the training cells its budget counts, charged or still
    pending; `charged_cells` those of attempts that ended charged,
    `pending_cells` those not yet settled, and `voided_cells` those lost on
    the service's side, never charged. `usd` is what `cells` cost, in
    dollars. `estimate` is what its plan's steps are estimated to cost,
    None for a base the price book has no training price for.
    """

    model: str
    name: str = ""
    version: int = 0
    base: str = ""
    target: str | None = None
    weighted: bool = False
    state: Literal["queued", "running", "finished", "failed", "cancelled"] = "queued"
    waiting: int | None = None
    phase: str | None = None
    step: int = 0
    steps: int | None = None
    loss: float | None = None
    validation_loss: float | None = None
    base_validation_loss: float | None = None
    unweighted_validation_loss: float | None = None
    base_unweighted_validation_loss: float | None = None
    kept_step: int | None = None
    published: Published | None = None
    data: tuple[DataPin, ...] = ()
    data_digest: str | None = None
    method: Mapping[str, Any] = field(default_factory=dict)
    plan: Mapping[str, Any] = field(default_factory=dict)
    phases: tuple[Mapping[str, Any], ...] = ()
    architecture: tuple[Mapping[str, Any], ...] = ()
    evaluation: Mapping[str, Any] = field(default_factory=dict)
    budget: Mapping[str, Any] = field(default_factory=dict)
    seed: int | None = None
    tags: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()
    attempt: int = 0
    cells: int = 0
    charged_cells: int = 0
    voided_cells: int = 0
    pending_cells: int = 0
    usd: float = 0.0
    estimate: FineTuneEstimate | None = None
    error: str | None = None
    origin: Origin | None = None
    created: datetime | None = None
    started: datetime | None = None
    finished: datetime | None = None
    url: str | None = None
    curve: tuple[tuple[int, float, float | None], ...] = ()
    unweighted_curve: tuple[tuple[int, float | None], ...] = ()

    @property
    def checkpoints(self) -> tuple[Checkpoint, ...]:
        """Retained steps for serving, empty until the run publishes."""
        return self.published.checkpoints if self.published else ()

    def checkpoint(self, step: int) -> Checkpoint:
        """Get a retained step or the automatic selection for a predictor.

        Raises:
            InvalidInput: If the run has not published or did not retain this step.
        """
        if self.published is None:
            raise InvalidInput(
                f"{self.model} has no published checkpoints",
                param="step",
                hint="Check the run state with gf.runs.get(run) before choosing a step.",
            )
        return self.published.checkpoint(step)

    @property
    def done(self) -> bool:
        """Whether the run has ended."""
        return self.state in ("finished", "failed", "cancelled")

    @classmethod
    def _load(cls, data: Mapping[str, Any]) -> FineTuneRun:
        progress = data.get("progress") or {}
        published = data.get("published")
        found = load(Published, published) if isinstance(published, Mapping) else None
        usage = data.get("usage") or {}
        plan = dict(data.get("plan") or {})
        steps = plan.get("steps")
        if steps is None and data.get("phases"):
            steps = (
                sum(
                    int((p.get("plan") or {}).get("steps") or 0) for p in data["phases"]
                )
                or None
            )
        waiting = data.get("waiting")
        if isinstance(waiting, Mapping):
            waiting = waiting.get("pending")
        state = str(data.get("state") or "queued")
        error = data.get("error") or (data.get("reason") if state == "failed" else None)
        cells = int(usage.get("cells") or 0)
        charged = int(usage.get("charged_cells") or 0)
        estimate = data.get("estimate")
        warnings = tuple(
            str(w.get("code") or w.get("message") or w)
            if isinstance(w, Mapping)
            else str(w)
            for w in data.get("warnings") or ()
        )
        model = str(data.get("model") or "")
        return cls(
            model=model,
            name=str(data.get("name") or model.split("/")[-1].split("@ft")[0]),
            version=int(data.get("version") or 0),
            base=str(data.get("base") or ""),
            target=data.get("target"),
            weighted=bool(data.get("weighted")),
            state=typing.cast(Any, _RUN_STATES.get(state, state)),
            waiting=waiting,
            phase=progress.get("phase") or data.get("phase"),
            step=int(progress.get("step", data.get("step")) or 0),
            steps=steps,
            loss=progress.get("loss", data.get("loss")),
            validation_loss=(found.validation_loss if found else None)
            if data.get("validation_loss") is None
            else data["validation_loss"],
            base_validation_loss=(found.base_validation_loss if found else None)
            if data.get("base_validation_loss") is None
            else data["base_validation_loss"],
            unweighted_validation_loss=(
                found.unweighted_validation_loss if found else None
            )
            if data.get("unweighted_validation_loss") is None
            else data["unweighted_validation_loss"],
            base_unweighted_validation_loss=(
                found.base_unweighted_validation_loss if found else None
            )
            if data.get("base_unweighted_validation_loss") is None
            else data["base_unweighted_validation_loss"],
            kept_step=found.kept_step if found else data.get("kept_step"),
            published=found,
            data=tuple(load(DataPin, d) for d in data.get("data") or ()),
            data_digest=data.get("data_digest"),
            method=dict(data.get("method") or {}),
            plan=plan,
            phases=tuple(dict(p) for p in data.get("phases") or ()),
            architecture=tuple(dict(a) for a in data.get("architecture") or ()),
            evaluation=dict(data.get("evaluation") or {}),
            budget=dict(data.get("budget") or {}),
            seed=data.get("seed"),
            tags=tuple(data.get("tags") or ()),
            warnings=warnings,
            attempt=int(data.get("attempt") or 0),
            cells=cells,
            charged_cells=charged,
            voided_cells=int(usage.get("voided_cells") or 0),
            pending_cells=max(cells - charged, 0),
            usd=float(usage.get("usd") or 0.0),
            estimate=load(FineTuneEstimate, estimate)
            if isinstance(estimate, Mapping)
            else None,
            error=error.get("message") if isinstance(error, Mapping) else error,
            origin=load(Origin, data["origin"])
            if isinstance(data.get("origin"), Mapping)
            else None,
            created=instant(data.get("created")),
            started=instant(data.get("started")),
            finished=instant(data.get("finished")),
            url=data.get("url"),
        )

    def __repr__(self) -> str:
        """One aligned status line."""
        from generalforecast import _render

        return _render.run_line(self)

    def _repr_html_(self) -> str:
        from generalforecast import _render

        return _render.run_html(self)

    def _mime_(self) -> tuple[str, str]:
        return ("text/html", self._repr_html_())


BATCH_ENDED = ("done", "failed", "cancelled")


@dataclass(frozen=True)
class BatchPart:
    """One Parquet part of a done batch's answers."""

    part: int = 0
    rows: int = 0
    bytes: int = 0
    url: str = ""


@dataclass(frozen=True)
class BatchChunkError:
    """A chunk's latest failure, the tries it took, and the queries it holds."""

    chunk: int = 0
    rows: int = 0
    attempts: int = 0
    code: str = ""
    message: str = ""
    reason: str | None = None
    hint: str | None = None


@dataclass(frozen=True, repr=False)
class Batch:
    """A batch job: a predictor's queries scored in chunks behind calls, kept 7 days after it ends.

    `state` is `planning`, `running`, `assembling`, then `done`, `failed`
    or `cancelled`. `rows_done` of `rows` are answered, in `chunks_done` of
    `chunks` (None while it is planned); `usd` is what the answered chunks
    cost, in dollars, and `cells` what they were priced by. `errors` are the latest chunk failures,
    and `error` why a failed batch failed. `parts` are its results, Parquet parts
    once it is done, ordered by `key`, the queries' id column (`row`, each
    query's row number, when the batch named none).

    `wait`, `refresh`, `cancel` and `results` act through the client that
    returned the batch; from an `AsyncClient` they are awaited.
    """

    id: str
    predictor: str = ""
    environment: str = "production"
    state: Literal[
        "planning", "running", "assembling", "done", "failed", "cancelled"
    ] = "planning"
    queries: Mapping[str, Any] = field(default_factory=dict)
    key: str = "row"
    precision: str = "fast"
    rows: int = 0
    rows_done: int = 0
    chunks: int | None = None
    chunks_done: int = 0
    chunks_running: int = 0
    usd: float = 0.0
    cells: Cells = field(default_factory=Cells)
    errors: tuple[BatchChunkError, ...] = ()
    error: str | None = None
    parts: tuple[BatchPart, ...] = ()
    created: datetime | None = None
    finished: datetime | None = None
    expires: datetime | None = None
    request_id: str | None = None
    _client: Any = field(default=None, init=False, repr=False, compare=False)

    @classmethod
    def _load(cls, data: Mapping[str, Any]) -> Batch:
        progress = data.get("progress") or {}
        chunks = progress.get("chunks") or {}
        rows = progress.get("rows") or {}
        cost = data.get("cost") or {}
        error = data.get("error")
        if isinstance(error, Mapping):
            error = error.get("message") or str(error)
        return cls(
            id=str(data.get("id") or ""),
            predictor=str(data.get("predictor") or ""),
            environment=str(data.get("environment") or "production"),
            state=data.get("state") or "planning",
            queries=dict(data.get("queries") or {}),
            key=str(data.get("key") or "row"),
            precision=str(data.get("precision") or "fast"),
            rows=int(rows.get("total") or (data.get("queries") or {}).get("rows") or 0),
            rows_done=int(rows.get("done") or 0),
            chunks=chunks.get("total"),
            chunks_done=int(chunks.get("done") or 0),
            chunks_running=int(chunks.get("running") or 0),
            usd=float(cost.get("usd") or 0.0),
            cells=load(Cells, cost["cells"])
            if isinstance(cost.get("cells"), Mapping)
            else Cells(),
            errors=tuple(loads(BatchChunkError, data.get("errors"))),
            error=error if isinstance(error, str) else None,
            parts=tuple(loads(BatchPart, data.get("results"))),
            created=instant(data.get("created")),
            finished=instant(data.get("finished")),
            expires=instant(data.get("expires")),
        )

    @property
    def done(self) -> bool:
        """Whether the batch has ended: done, failed or cancelled."""
        return self.state in BATCH_ENDED

    def _bound(self, client: Any) -> Batch:
        object.__setattr__(self, "_client", client)
        return self

    def _call(self, op: Any) -> Any:
        if self._client is None:
            raise InvalidInput(
                f"batch {self.id} was not returned by a client",
                hint="read it with gf.predictors.get_batch(predictor, id)",
            )
        client = self._client
        result = client._run(op)
        if hasattr(result, "__await__"):

            async def bound() -> Any:
                return _rebind(await result, client)

            return bound()
        return _rebind(result, client)

    def refresh(self) -> Batch:
        """The batch as the service has it now."""
        from generalforecast import _ops

        return self._call(_ops.batch_get(self.predictor, self.id))

    def wait(self, timeout: float | None = None, *, poll: float | None = None) -> Batch:
        """Polls until the batch ends, every `poll` seconds.

        Raises:
            Error: When the batch failed, with why.
            Timeout: Past `timeout` seconds; the batch carries on.
        """
        from generalforecast import _ops

        return self._call(_ops.batch_wait(self, timeout=timeout, poll=poll))

    def cancel(self) -> Batch:
        """Cancels the chunks still to be answered; those already answered stay metered."""
        from generalforecast import _ops

        return self._call(_ops.batch_cancel(self.predictor, self.id))

    def results(self, path: Any = None) -> Any:
        """A done batch's answers: one Arrow table, or with `path` a Parquet file written a part at a time.

        Raises:
            Conflict: For a batch that is not done.
        """
        from generalforecast import _ops

        return self._call(_ops.batch_results(self, path))

    def __repr__(self) -> str:
        """`Batch batch-5d0c... running  74,000 of 250,000 rows  $0.15`."""
        from generalforecast._render import cost

        text = f"Batch {self.id} {self.state}  {self.rows_done:,} of {self.rows:,} rows"
        return text + f"  {cost(self.usd, self.cells)}"


def _rebind(value: Any, client: Any) -> Any:
    """A result with every `Batch` in it bound to the client."""
    if isinstance(value, Batch):
        return value._bound(client)
    if isinstance(value, list):
        for item in value:
            if isinstance(item, Batch):
                item._bound(client)
    return value
