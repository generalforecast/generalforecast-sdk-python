# SPDX-FileCopyrightText: General Forecast, Inc.
# SPDX-License-Identifier: MIT

import asyncio
import inspect

import pandas as pd

import generalforecast as gf
from generalforecast import resources


def test_every_sync_method_has_an_async_twin():
    pairs = [
        (resources.Contexts, resources.AsyncContexts),
        (resources.Experiments, resources.AsyncExperiments),
        (resources.Predictors, resources.AsyncPredictors),
        (resources.Sources, resources.AsyncSources),
        (resources.Keys, resources.AsyncKeys),
        (resources.Models, resources.AsyncModels),
        (resources.Snapshots, resources.AsyncSnapshots),
        (resources.Runs, resources.AsyncRuns),
    ]
    for sync, asynchronous in pairs:
        for name, method in inspect.getmembers(sync, inspect.isfunction):
            if name.startswith("_"):
                continue
            twin = getattr(asynchronous, name)
            ours, theirs = inspect.signature(twin), inspect.signature(method)
            assert ours.parameters == theirs.parameters, (sync.__name__, name)
            if name == "watch":
                continue
            assert inspect.iscoroutinefunction(twin), (sync.__name__, name)
            assert ours.return_annotation == theirs.return_annotation, (
                sync.__name__,
                name,
            )


def test_the_async_client_runs_the_same_operations(fake):
    async def go():
        async with gf.AsyncClient() as client:
            frame = pd.DataFrame({"age": [1, 2, 3], "income": ["a", "b", "a"]})
            ctx = await client.contexts.create("adult", data=frame)
            exp = await client.experiments.create(context=ctx, target="income")
            p = await client.predictors.create(
                "adult-income", context="adult", model=exp.best.model, target="income"
            )
            out = await client.predictors.predict(p, frame.drop(columns="income"))
            direct = await client.models.predict(
                "tabicl-v2",
                context=frame,
                queries=frame.drop(columns="income"),
                target="income",
            )
            return ctx, exp, p, out, direct

    ctx, exp, p, out, direct = asyncio.run(go())
    assert ctx.state == "ready" and exp.run.state == "finished"
    assert p.environments["production"].state == "ready"
    assert out.rows == 3 and direct.rows == 3


def test_the_async_client_sends_each_calls_precision(fake):
    async def go():
        async with gf.AsyncClient() as client:
            frame = pd.DataFrame({"age": [1, 2, 3], "income": ["a", "b", "a"]})
            await client.contexts.create("adult", data=frame)
            p = await client.predictors.create(
                "adult-income", context="adult", model="tabicl-v2", target="income"
            )
            queries = frame.drop(columns="income")
            await client.predictors.predict(p, queries, precision="exact")
            await client.models.predict(
                "tabicl-v2",
                context=frame,
                queries=queries,
                target="income",
                precision="exact",
            )
            exp = await client.experiments.create(
                context="adult", target="income", precision="exact"
            )
            return exp

    exp = asyncio.run(go())
    predicted = fake.calls_to("POST", r".*/predictors/adult-income/predict")[-1]
    assert predicted.envelope["payload"]["precision"] == "exact"
    assert fake.last_prediction["precision"] == "exact"
    assert exp.run.precision == "exact"
