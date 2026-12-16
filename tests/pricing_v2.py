# SPDX-FileCopyrightText: General Forecast, Inc.
# SPDX-License-Identifier: MIT

"""gfi's pricing v2 contract, laid over a pinned spec that predates it, for the fake and its checks.

Pricing v2 moves the hosted plane from credits to dollars: a call's usage,
an estimate, a batch's cost and an experiment's entries are priced in
`usd` by the cells they read (`cells: {fresh, cached, queries}`), a
fine-tuning run's usage and estimate by its training cells, a run's budget
is `{"usd": "50"}`, and `GET /v1/organization/plan` reads a workspace's
plan, its limits and this month's spend. Until `api/openapi.yaml` is synced
to the gfi commit that serves it, `applied` rewrites the loaded spec to say
so: the schemas above lose `credits`, `large_context` and GPU seconds and
gain the dollar and cell fields, the plan route is added, and the
examples are rewritten to match. A spec
that already has pricing v2 is returned as it is, so this module goes once
the pin moves past it.
"""

from __future__ import annotations

import copy
from typing import Any

SCHEMAS = "#/components/schemas/"
# What the rewritten examples price a fine-tune's training cells at: tabicl-v2's
# rate in the contract's price book, $0.020 per million.
TRAIN_USD_PER_CELL = 0.020 / 1e6
# What priced objects carried under credits, which pricing v2 drops.
LEGACY = ("credits", "context_credits", "query_credits", "large_context", "gpu_seconds")
MONEY = {"type": "number", "minimum": 0}
WHOLE = {"type": "integer", "minimum": 0}

CELLS = {
    "type": "object",
    "description": "the cells a price is for: a context's fresh and cached cells, and the queries'",
    "required": ["fresh", "cached", "queries"],
    "additionalProperties": False,
    "properties": {"fresh": WHOLE, "cached": WHOLE, "queries": WHOLE},
}
LIMITS = {
    "type": "object",
    "additionalProperties": {"anyOf": [WHOLE, {"type": "null"}]},
}
PLAN = {
    "type": "object",
    "description": "a workspace's plan, its terms and what is used of them, and this month's spend in dollars",
    "required": ["plan", "plan_name", "period", "included_usd", "spent_usd", "available_usd",
                 "entitlements", "used", "upgrade_url"],
    "additionalProperties": False,
    "properties": {
        "plan": {"type": "string", "enum": ["starter", "premium", "enterprise"]},
        "plan_name": {"type": "string"},
        "period": {"type": "string", "pattern": "^[0-9]{4}-[0-9]{2}$"},
        "included_usd": MONEY,
        "spent_usd": MONEY,
        "available_usd": {"anyOf": [MONEY, {"type": "null"}]},
        "entitlements": {
            "type": "object",
            "required": ["limits", "features"],
            "additionalProperties": False,
            "properties": {
                "limits": LIMITS,
                "features": {
                    "type": "object",
                    "additionalProperties": {"type": ["boolean", "string"]},
                },
            },
        },
        "used": {"type": "object", "additionalProperties": WHOLE},
        "upgrade_url": {"type": "string"},
    },
}  # fmt: skip
STARTER = {
    "plan": "starter", "plan_name": "Starter", "period": "2026-12",
    "included_usd": 30.0, "spent_usd": 12.5, "available_usd": 17.5,
    "entitlements": {
        "limits": {"seats": 3, "deployed_predictors": 1, "context_cells": 50000,
                   "concurrent_requests": 8, "fine_tuning_runs": 0, "experiment_runs": 40,
                   "experiments": 2000, "open_uploads": 2, "storage_bytes": 10000000000},
        "features": {"training": False, "retrieval": False, "licensed_models": False,
                     "audit_logs": False, "hipaa": False, "priority": "standard",
                     "support": "community"},
    },
    "used": {"seats": 2, "deployed_predictors": 1, "concurrent_requests": 0,
             "storage_bytes": 123456789, "open_uploads": 0},
    "upgrade_url": "https://app.generalforecast.com/#/settings/billing",
}  # fmt: skip
PLAN_ROUTE = {
    "get": {
        "operationId": "organization.plan",
        "tags": ["hosted"],
        "summary": "the workspace's plan, its limits and what is used of them, and this month's spend",
        "responses": {
            "200": {
                "description": "the plan",
                "content": {
                    "application/json": {
                        "schema": {"$ref": SCHEMAS + "PlanReply"},
                        "examples": {
                            "starter": {
                                "value": {
                                    "api_version": "gf/v1",
                                    "project": "acme",
                                    "request_id": "r-5b1c0e7a9d3f42e6b8a0c2d4f6e8a1b3",
                                    "resource": {"kind": "workspace", "name": "plan"},
                                    "result": STARTER,
                                }
                            }
                        },
                    }
                },
            }
        },
    }
}


def _usage(old: dict[str, Any], required: list[str]) -> dict[str, Any]:
    """A usage-shaped schema in dollars: the old one without credits, with cells and the parts of `usd`."""
    schema = copy.deepcopy(old)
    properties = schema["properties"]
    for key in LEGACY:
        properties.pop(key, None)
    properties.update(
        cells={"$ref": SCHEMAS + "Cells"},
        usd=MONEY,
        fresh_usd=MONEY,
        cached_usd=MONEY,
        query_usd=MONEY,
        price_book={"anyOf": [WHOLE, {"$ref": SCHEMAS + "PriceBookVersion"}]},
    )
    schema["required"] = required
    return schema


def _priced(old: dict[str, Any]) -> dict[str, Any]:
    """An entry or a run priced in dollars: the old one without credits, with its cells."""
    schema = copy.deepcopy(old)
    schema["properties"].pop("credits")
    schema["properties"]["cells"] = {"$ref": SCHEMAS + "Cells"}
    schema["required"] = [key for key in schema["required"] if key != "credits"]
    return schema


def _example(value: Any) -> None:
    """An example's priced objects in dollars, in place: credits dropped, a fine-tune's estimate in cells."""
    if isinstance(value, list):
        for item in value:
            _example(item)
        return
    if not isinstance(value, dict):
        return
    if "credits" in value:
        for key in LEGACY:
            value.pop(key, None)
        if "step_seconds" in value:
            for key in ("compile_seconds", "step_seconds", "rate"):
                value.pop(key)
            value["cells"] = round(value["usd"] / TRAIN_USD_PER_CELL)
    for item in value.values():
        _example(item)


def applied(spec: dict[str, Any]) -> dict[str, Any]:
    """The spec with pricing v2 laid over it, or the spec itself where it already has pricing v2."""
    schemas = spec["components"]["schemas"]
    if "credits" not in schemas["Usage"]["properties"]:
        return spec
    usage = _usage(schemas["Usage"], ["rows", "usd"])
    estimate = _usage(schemas["Estimate"], ["calls", "rows", "usd"])
    cost = _usage(schemas["Usage"], ["usd"])
    cost["description"] = (
        "what the batch's answered chunks cost, in dollars, and the cells they read"
    )
    schemas.update(
        Cells=CELLS,
        Usage=usage,
        Estimate=estimate,
        BatchCost=cost,
        Entry=_priced(schemas["Entry"]),
        ExperimentRun=_priced(schemas["ExperimentRun"]),
        RunUsage={
            "type": "object",
            "description": "the training cells the run metered and what they cost, in dollars",
            "required": ["cells", "usd", "charged_cells", "voided_cells"],
            "additionalProperties": False,
            "properties": {"cells": WHOLE, "usd": MONEY, "charged_cells": WHOLE, "voided_cells": WHOLE},
        },
        FineTuneEstimate={
            "type": "object",
            "required": ["cells", "usd", "steps"],
            "additionalProperties": False,
            "properties": {
                "cells": WHOLE, "usd": MONEY, "steps": {"type": "integer", "minimum": 1},
                "rows_per_step": WHOLE, "columns": WHOLE,
                "price_book": {"anyOf": [WHOLE, {"$ref": SCHEMAS + "PriceBookVersion"}]},
            },
        },
        Plan=PLAN,
        PlanReply={
            "allOf": [
                {"$ref": SCHEMAS + "Envelope"},
                {"type": "object", "required": ["result"],
                 "properties": {"result": {"$ref": SCHEMAS + "Plan"}}},
            ]
        },
    )  # fmt: skip
    del schemas["LargeContext"]
    schemas["RunCreate"]["properties"]["budget"] = {
        "type": "object",
        "description": "where the run stops and publishes its best kept step, in dollars",
        "required": ["usd"],
        "additionalProperties": False,
        "properties": {"usd": {"type": "string", "pattern": "^[0-9]+(\\.[0-9]+)?$"}},
    }
    spec["paths"]["/v1/organization/plan"] = PLAN_ROUTE
    _example(spec["paths"])
    return spec
