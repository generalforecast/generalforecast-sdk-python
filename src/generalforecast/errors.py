# SPDX-FileCopyrightText: General Forecast, Inc.
# SPDX-License-Identifier: MIT

"""The errors the SDK raises, one class per category.

Every error has `message`, `hint`, `code`, `reason` and `request_id`, and
`recoverable`: true when the caller can fix the cause (bad input, a missing
resource, a conflict, a login, a payment) or waiting lets it pass (the
service is busy or starting), false for real failures (the service failed,
or a run, training or deploy did). The service says which with each error's
`class`: `caller`, `capacity` or `fault`. The CLI colours by it.

A request past a limit is one record: `limit` and `actual`, what they count
(`unit`), the model whose limit it is (`model`), and where a table past it
is uploaded instead (`upload_route`). A plan's limits are records too: a
402 `plan_limit_reached` is `PlanLimitReached`, and a 429
`concurrency_limit_reached`, past the requests a plan runs at once, is
`CapacityExceeded` with `Retry-After`, which the client waits out and sends
again.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any, ClassVar

__all__ = [
    "AmbiguousReference",
    "CapacityExceeded",
    "Conflict",
    "ContextWarning",
    "Error",
    "Internal",
    "InvalidInput",
    "ModelNotReady",
    "NotFound",
    "PaymentRequired",
    "PlanLimitReached",
    "Timeout",
    "Unauthorized",
    "Unavailable",
    "Unsupported",
]

_ESCAPES = re.compile(
    r"\x1b(?:\[[0-?]*[ -/]*[@-~]|\][^\x07\x1b]*(?:\x07|\x1b\\)|[@-Z\\-_])|\x9b[0-?]*[ -/]*[@-~]"
)


def printable(message: str) -> str:
    """Removes terminal escapes and non-printable characters from a message."""
    return "".join(
        " " if character in "\t\n\r" else character
        for character in _ESCAPES.sub("", message)
        if character in "\t\n\r" or character.isprintable()
    ).strip()


class ContextWarning(UserWarning):
    """A prediction read fewer context rows than it was given, or a deploy's calls will.

    The SDK raises it through `warnings.warn` for each of an answer's
    `warnings`, so `warnings.filterwarnings("error", category=gf.ContextWarning)`
    makes a truncated read fail and `"ignore"` silences it; the warnings stay
    on `Predictions.warnings` either way.
    """


UNITS = ("rows", "cells", "columns", "bytes", "items", "seconds")
# What a plan's counted limit counts, by the `param` that names it: a count
# of `items` reads as these rather than as items.
COUNTED = {
    "seats": "seats",
    "deployed_predictors": "deployed predictors",
    "fine_tuning_runs": "fine-tuning runs",
    "experiment_runs": "experiment runs",
    "experiments": "experiments",
    "open_uploads": "open uploads",
    "concurrent_requests": "concurrent requests",
}


def amount(value: Any, unit: str | None) -> str:
    """A limit's or an actual value's text: `1,048,576 rows`, `32.0 MiB`, `40 items`."""
    if not isinstance(value, int) or isinstance(value, bool):
        return str(value)
    if unit == "bytes":
        size = float(value)
        for name in ("B", "KiB", "MiB", "GiB", "TiB"):
            if size < 1024 or name == "TiB":
                return f"{value:,} B" if name == "B" else f"{size:.1f} {name}"
            size /= 1024
    word = unit or ""
    if value == 1 and word.endswith("s"):
        word = word[:-1]
    return f"{value:,} {word}".rstrip()


# The upload routes a refusal names, as the SDK and the CLI write them.
UPLOADS = {
    "contexts": (
        'gf.contexts.create("NAME", data=...)',
        "gf contexts create NAME --file F",
    ),
    "snapshots": (
        'gf.snapshots.create("NAME", data, target=..., task=...)',
        "gf snapshots create NAME --file F",
    ),
}


def upload_text(route: str, *, cli: bool) -> str:
    """Where a table past a limit goes instead, as a call or a command, from the error's `upload_route`."""
    tail = route.rstrip("/").rsplit("/", 1)[-1]
    known = UPLOADS.get(tail)
    if known is None:
        return f"upload the table at `{route}`, then name it in the call"
    return f"upload the table with `{known[1] if cli else known[0]}`, then predict with it by name"


def reason_of(code: str) -> str:
    """A code's snake case `reason`, as the service spells it."""
    return re.sub(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])", "_", code).lower()


class Error(Exception):
    """A General Forecast error.

    Attributes:
        message: One lowercase line naming the problem.
        hint: What to do about it, if there is a short answer.
        note: The cause, when the message alone does not say it.
        code: The stable code, such as `ValidationError` or `NotFound`.
        reason: The finer reason in snake case, such as `context_in_use`.
        request_id: The service's request id, when a request failed.
        status: The HTTP status, when a request failed.
        param: The field or column the error is about, if any.
        limit: The bound a capacity error enforces, if any.
        actual: The value past that bound, if any.
        unit: What `limit` and `actual` count: rows, cells, columns, bytes or items.
        model: The model whose limit it is, when it is a model's.
        upload_route: Where a table past the limit is uploaded instead.
        error_class: Who acts on it, as the service says: `caller` (change the
            request), `capacity` (wait and send it again) or `fault` (the
            service failed); None when the service did not say.
        retry_after: The seconds the service asked to wait, on a capacity answer.
        partial: For a prediction sent in parts, the parts answered before
            this one failed, as `Predictions`; None otherwise.
        recoverable: Whether the caller can fix it and try again.
    """

    code: str = "Error"
    recoverable: bool = True
    status: int | None = None
    _default_status: ClassVar[int | None] = None

    def __init__(
        self,
        message: str,
        *,
        hint: str | None = None,
        note: str | None = None,
        code: str | None = None,
        reason: str | None = None,
        request_id: str | None = None,
        status: int | None = None,
        param: str | None = None,
        limit: Any = None,
        actual: Any = None,
        unit: str | None = None,
        model: str | None = None,
        upload_route: str | None = None,
        error_class: str | None = None,
        retry_after: float | None = None,
        recoverable: bool | None = None,
    ) -> None:
        """Keeps every field; `code` defaults to the class's, `recoverable` to what `error_class` says, else the class's."""
        super().__init__(message)
        self.message = printable(str(message))
        self.hint = hint
        self.note = note
        self.code = code or type(self).code
        self.reason = reason
        self.request_id = request_id
        self.status = status if status is not None else self._default_status
        self.param = param
        self.limit = limit
        self.actual = actual
        self.unit = unit
        self.model = model
        self.upload_route = upload_route
        self.error_class = error_class
        self.retry_after = retry_after
        self.partial: Any = None
        if recoverable is None and error_class is not None:
            recoverable = error_class != "fault"
        if recoverable is not None:
            self.recoverable = recoverable

    @property
    def bound(self) -> str | None:
        """`limit 1,048,576 rows, actual 1,200,000 rows (mitra-2)`, for an error with a limit.

        A plan's count reads by what it counts: `limit 1 deployed predictor`.
        """
        if self.limit is None:
            return None
        unit = self.unit
        if unit == "items" and self.param in COUNTED:
            unit = COUNTED[self.param]
        text = f"limit {amount(self.limit, unit)}"
        if self.actual is not None:
            text += f", actual {amount(self.actual, unit)}"
        return text + (f" ({self.model})" if self.model else "")

    def __str__(self) -> str:
        """The message, then its notes and help on their own lines."""
        lines = [self.message]
        if self.note:
            lines.append(f"note: {self.note}")
        if self.bound:
            lines.append(f"note: {self.bound}")
        if self.hint:
            lines.append(f"help: {self.hint}")
        if self.upload_route:
            lines.append(f"help: {upload_text(self.upload_route, cli=False)}")
        if self.request_id:
            lines.append(f"request: {self.request_id}")
        return "\n".join(lines)

    def __repr__(self) -> str:
        """The class and message."""
        return f"{type(self).__name__}({self.message!r})"

    def to_dict(self) -> dict[str, Any]:
        """The fields that are set, as `--json` prints an error."""
        fields = {
            "code": self.code,
            "message": self.message,
            "reason": self.reason,
            "hint": self.hint,
            "note": self.note,
            "param": self.param,
            "limit": self.limit,
            "actual": self.actual,
            "unit": self.unit,
            "model": self.model,
            "upload_route": self.upload_route,
            "class": self.error_class,
            "retry_after": self.retry_after,
            "request_id": self.request_id,
            "recoverable": self.recoverable,
        }
        return {key: value for key, value in fields.items() if value is not None}

    def __reduce__(self) -> tuple[Any, ...]:
        """Pickles by class and fields."""
        state = dict(vars(self))
        message = state.pop("message")
        return (_restore, (type(self), message, state))


def _restore(cls: type[Error], message: str, state: dict[str, Any]) -> Error:
    error = cls.__new__(cls)
    Exception.__init__(error, message)
    error.message = message
    error.__dict__.update(state)
    return error


class InvalidInput(Error):
    """An argument, a table or a spec the service cannot take as given."""

    code = "ValidationError"
    _default_status = 422


class NotFound(Error):
    """No resource by that name in the project."""

    code = "NotFound"
    _default_status = 404


class Unauthorized(Error):
    """Not logged in, or the key lacks the permission."""

    code = "Unauthorized"
    _default_status = 401


class CapacityExceeded(Error):
    """Past a size the service or this client holds, a quota, or a rate limit.

    A refusal past a limit carries `limit`, `actual`, `unit`, and `model`
    when the limit is a model's; a rate limit carries `retry_after`.
    """

    code = "CapacityExceeded"
    _default_status = 429


class ModelNotReady(Error):
    """A model or deployment is not ready yet; trying later works."""

    code = "ModelNotReady"
    _default_status = 503


class AmbiguousReference(Error):
    """A name that matches more than one thing, such as a short model name with no task."""

    code = "AmbiguousReference"
    _default_status = 422


class Conflict(Error):
    """The resource's state forbids the change, such as deleting a context a predictor serves."""

    code = "Conflict"
    _default_status = 409


class Unavailable(Error):
    """The service could not be reached or did not answer."""

    code = "Unavailable"
    recoverable = False
    _default_status = 503


class Unsupported(Error):
    """The service does not offer this here."""

    code = "Unsupported"
    _default_status = 501


class PaymentRequired(Error):
    """The organization's plan or this month's spend does not cover the call.

    `reason` says which: `plan_required`, a feature the plan lacks, which
    `param` names (`training`, `retrieval` or `licensed_models`), or
    `spend_limit_reached`, this month's included usage and its overage cap
    used up, or the included usage alone where no payment method is on
    file. A plan's counted limit is `PlanLimitReached`. The console's
    billing settings, `BILLING_PATH` under the server's URL, upgrade the
    plan.
    """

    code = "PaymentRequired"
    _default_status = 402


class PlanLimitReached(PaymentRequired):
    """A counted limit of the organization's plan: reason `plan_limit_reached`.

    `param` names the limit: `seats`, `deployed_predictors`,
    `context_cells` (a context's rows times its columns),
    `fine_tuning_runs`, `experiment_runs`, `experiments`, `open_uploads` or
    `storage_bytes`. `limit` is the plan's, `actual` what the request would
    make it, and `unit` what they count: `items`, `cells` or `bytes`.
    `hint` says what to do; a larger plan lifts the limit.
    """


class Internal(Error):
    """The service failed; the request id lets support find it."""

    code = "Internal"
    recoverable = False
    _default_status = 500


class Timeout(Error):
    """A wait ran past its timeout; the work carries on on the service."""

    code = "Timeout"


# Where the console upgrades an organization's plan, under the server's URL.
BILLING_PATH = "/#/settings/billing"

_BY_CODE: dict[str, type[Error]] = {
    "ValidationError": InvalidInput,
    "InvalidInput": InvalidInput,
    "NotFound": NotFound,
    "Unauthorized": Unauthorized,
    "CapacityExceeded": CapacityExceeded,
    "ModelNotReady": ModelNotReady,
    "AmbiguousReference": AmbiguousReference,
    "Conflict": Conflict,
    "AlreadyExists": Conflict,
    "ContextInUse": Conflict,
    "Unavailable": Unavailable,
    "Unsupported": Unsupported,
    "PaymentRequired": PaymentRequired,
    "Internal": Internal,
    "InternalError": Internal,
    "Timeout": Timeout,
}
# The reasons a finer class stands for, whatever the code they come with.
_BY_REASON: dict[str, type[Error]] = {
    "plan_limit_reached": PlanLimitReached,
    "plan_required": PaymentRequired,
    "spend_limit_reached": PaymentRequired,
    "concurrency_limit_reached": CapacityExceeded,
}


def category(
    code: str | None, status: int | None = None, reason: str | None = None
) -> type[Error]:
    """The class an error with this reason, else this wire code, else this status, belongs to."""
    if reason in _BY_REASON:
        return _BY_REASON[reason]
    if code in _BY_CODE:
        return _BY_CODE[code]
    if status == 404 or (code or "").endswith("NotFound"):
        return NotFound
    if status in (401, 403):
        return Unauthorized
    if status == 402:
        return PaymentRequired
    if status == 409:
        return Conflict
    if status == 429:
        return CapacityExceeded
    if status == 501:
        return Unsupported
    if status in (502, 503, 504):
        return Unavailable
    if status is not None and status >= 500:
        return Internal
    return InvalidInput


def from_wire(
    body: Mapping[str, Any] | None,
    status: int | None,
    request_id: str | None = None,
) -> Error:
    """The error a service's error object describes."""
    body = body if isinstance(body, Mapping) else {}
    code = body.get("code") if isinstance(body.get("code"), str) else None
    message = body.get("message")
    if not isinstance(message, str) or not message:
        message = f"the service answered {status}" if status else "the request failed"
    text = {
        key: body[key] if isinstance(body.get(key), str) else None
        for key in ("hint", "reason", "param", "unit", "model", "upload_route", "class")
    }
    cls = category(code, status, text["reason"])
    note = body.get("note", body.get("because"))
    return cls(
        message[:512],
        hint=text["hint"],
        note=note if isinstance(note, str) else None,
        code=code or cls.code,
        reason=text["reason"],
        request_id=body.get("request_id")
        if isinstance(body.get("request_id"), str)
        else request_id,
        status=status,
        param=text["param"],
        limit=body.get("limit"),
        actual=body.get("actual"),
        unit=text["unit"],
        model=text["model"],
        upload_route=text["upload_route"],
        error_class=text["class"]
        if text["class"] in ("caller", "capacity", "fault")
        else None,
    )


def failed(
    what: str,
    error: Any,
    *,
    code: str,
    request_id: str | None = None,
    hint: str | None = None,
) -> Error:
    """A run, training or deploy that ended `failed`: not recoverable by the caller.

    `what` is the message. The resource's `error`, a message or an error
    object, is the note; an object's code picks the class, and its hint
    comes before `hint`.
    """
    cause = from_wire(error, None, request_id) if isinstance(error, Mapping) else None
    if cause is None:
        note = error if isinstance(error, str) and error else None
        return Error(
            what,
            note=note,
            hint=hint,
            code=code,
            request_id=request_id,
            recoverable=False,
        )
    cls = _BY_REASON.get(str(cause.reason), _BY_CODE.get(str(error.get("code")), Error))
    return cls(
        what,
        note=cause.message,
        hint="; ".join(h for h in (cause.hint, hint) if h) or None,
        code=cause.code if cls is not Error else code,
        reason=cause.reason,
        request_id=cause.request_id,
        recoverable=False,
    )
