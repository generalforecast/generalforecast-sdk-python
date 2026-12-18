# General Forecast

The Python SDK for [General Forecast](https://generalforecast.com): contexts,
experiments and predictors on tabular and time series foundation models, run
on the hosted service.

- Docs: https://docs.generalforecast.com
- API reference: https://docs.generalforecast.com/api

```sh
uv pip install generalforecast
```

Python 3.12 or later. The package is pure Python; every prediction runs on the
service.

## Quickstart: UCI Adult in a notebook

```python
import generalforecast as gf
import pandas as pd

gf.login()
# Open https://app.generalforecast.com/device and enter the code WXHG-PTRB
# Logged in as maya@acme.com, project acme. This notebook holds a token until 21:14.

cols = ["age", "workclass", "fnlwgt", "education", "education_num", "marital_status",
        "occupation", "relationship", "race", "sex", "capital_gain", "capital_loss",
        "hours_per_week", "native_country", "income"]
adult = pd.read_csv("https://archive.ics.uci.edu/ml/machine-learning-databases/adult/adult.data",
                    names=cols, skipinitialspace=True)

ctx = gf.contexts.create("adult", data=adult)
ctx        # Context adult  snapshot v1  32,561 rows  15 columns

gf.experiments.estimate(context="adult", target="income",
                        models=["kumo-medium", "tabicl-v2", "mitra-2"])
# Estimate(calls=6, rows=19539, usd=191.092)

exp = gf.experiments.create(context="adult", target="income", holdout="20%",
                            models=["kumo-medium", "tabicl-v2", "mitra-2"])
exp        # leaderboard, as HTML in Jupyter, Colab, Hex, marimo
print(exp)
# Experiment adult-income  run 1  classification, target income, 6,513 held-out rows
#      Model        AUROC  Interval        Time  Cost
#   1  tabicl-v2    0.931  0.925 to 0.937  38s   $0.4
#   2  kumo-medium  0.929  0.923 to 0.935  51s   $0.6
#   3  mitra-2      0.918  0.911 to 0.925  44s   $190.09
#   https://app.generalforecast.com/?project=acme#/experiments/adult-income

gf.experiments.slices(exp, model=exp.best.model)[:3]     # error by slice
gf.experiments.run(exp, models=["kumo-large"])           # run 2, same setup

p = gf.predictors.create("adult-income", context="adult",
                         model=exp.best.model, target="income")
p.environments["production"].state                        # 'ready'

out = gf.predictors.predict("adult-income", adult.drop(columns="income").head(5))
out.to_pandas()            # label, p_<=50K, p_>50K
out.usd                    # 0.024428, priced by out.cells
out.cells                  # Cells(fresh=0, cached=488415, queries=70)

clf = gf.Classifier("tabicl-v2").fit(adult.drop(columns="income")[:26048],
                                     adult.income[:26048])
clf.estimate(adult.drop(columns="income")[26048:])       # Estimate(calls=2, rows=6513, ...)
```

The experiment appears in the console under Experiments with origin
`notebook`.

Every prediction takes `precision`: `fast` (the default) or `exact`, which
keeps the model's matrix multiplies in float32 and is priced higher.
`gf.predictors.predict(..., precision="exact")`, `gf.models.predict(...,
precision="exact")`, `gf.Classifier("tabicl-v2", precision="exact")` and
`gf.experiments.create(..., precision="exact")` all take it, and so do the
CLI's `predictors predict`, `models predict` and `experiments` commands as
`--precision exact`. `fast_half` is the service's experimental precision,
priced as `fast`: fast's matrix multiplies with half-precision attention,
kept for measuring until it becomes `fast` or goes. A context holds as many
rows at each precision. An unknown precision is refused before anything is
sent.

## Logging in

`gf.login()` holds a 12-hour token in memory and never writes a file. Outside
a notebook, set `GF_API_KEY`. Credentials resolve in this order:
`gf.Client(api_key=...)`, `gf.login()` in this process, `GF_API_KEY`, then
the credentials file `gf login` writes; `GF_URL` overrides the server.

A key acts in its own organization and project, so nothing else needs
naming: `gf.whoami()` and `gf whoami` show both as the service names them
now. `GF_PROJECT`, or `project=` (deprecated), names a project, which the
service refuses unless it is the key's; a `gf serve` server, whose routes
name a project, needs one.

Requests honour `HTTPS_PROXY` and the system CA bundle, so the SDK works behind
a corporate proxy; `gf.Client(trust_env=False)` opts out.

## Deploying from code

`predictors.deploy` is idempotent: per spec it creates the predictor, makes a
revision when the resolved spec differs from what the environment serves, or
does nothing.

```python
import generalforecast as gf

adult = gf.Predictor(
    "adult-income", context="adult", model="tabicl-v2", target="income"
)
churn = gf.Predictor(
    "churn",
    context="customers",
    model="kumo-medium",
    target="churned",
    id="customer_id",
    exclude=["signup_date"],
)

for deploy in gf.predictors.deploy(adult, churn, env="staging"):
    print(deploy.predictor, deploy.action)
gf.predictors.promote("churn", from_env="staging", env="production")
```

## The `gf` command

`gf <resource> <verb> [NAME] [flags]` is the Python API from a shell, word for
word: `gf experiments wait adult-income --run 2` calls
`gf.experiments.wait("adult-income", run=2)`. Status lines go to stderr and
results to stdout; `--json` prints the result as one JSON object.

```console
$ gf login
$ gf contexts create adult --file adult.csv
   Uploading adult.csv  32,561 rows, 15 columns, 1.1 MiB
     Created context adult version 1  32,561 rows, 15 columns in 3.4s
        View https://app.generalforecast.com/?project=acme#/data/contexts/adult
$ gf experiments create --context adult --target income
$ gf deploy predictors.py --env staging
```

`gf deploy FILE` runs a Python file of `gf.Predictor` definitions and deploys
each, printing the plan first; it never prompts and never deletes a predictor
the file leaves out. In CI:

```yaml
- run: uvx --from generalforecast gf contexts upload customers data/customers.parquet
- run: uvx --from generalforecast gf deploy predictors.py --env staging
- run: uvx --from generalforecast gf predictors promote churn --from staging --env production
```

`gf help <command>` lists a command's flags. Exit codes: 0 done (nothing to
change included), 1 failed, 2 a command line `gf` cannot read or a question
declined, 130 Ctrl-C, 141 a closed pipe.

## Contexts

A context is uploaded (`data=`), imported from a source (`source=` with
`table=` or `sql=`), read live from a source (`live=True`), or fed through the
API (`live=True` with `columns=`, then `append` and `label`). Uploads add a
version only when the rows changed, so a CI re-run is a no-op. Any reference
can pin a version: `"adult@2"`.

An upload takes a table of up to 64 GiB: a Parquet or Arrow file goes up as
it is, and a CSV, a frame or an iterator of record batches is written to
Parquet a batch at a time, so none is held whole. The service picks the
route by size, one request or resumable chunks, and a chunk that fails is
sent again from the bytes the service holds. An upload of a file keeps its
session in `.<file>.gf-upload` beside it, so `gf contexts upload NAME FILE`
run again after a crash goes on from where it stopped, and shows how far it
is as it goes.

## Models and estimators

`gf.models.predict(model, context=..., queries=..., target=...)` sends the
context once, named by its digest: as one Arrow snapshot within the sizes the
service publishes for one request, and past them in resumable chunks as the
context `adhoc-<digest>`. The queries go as Arrow in parts of at most 8 MiB
and 100,000 rows, so no request the SDK sends is past the 32 MiB one request
carries: past that the hosted service's edge answers with a page of its own,
which the SDK raises as `CapacityExceeded` with where to upload instead. A
call reads at most `limits.inline` rows of its own context, however it is
sent: past that, uploading it again does not help, and the refusal says to
deploy a predictor on the context, which reads a core or retrieved rows of
any size. `Classifier`, `Regressor` and `Forecaster` are hosted and
in-context: `fit` uploads your rows and trains nothing; `predict` reads them
as context. A context past what an upload holds fails at `fit`, at once,
with `CapacityExceeded`.

```python
clf = gf.Classifier("tabicl-v2").fit(X_train, y_train)
clf        # Classifier(model='tabicl-v2')  # 26,048 context rows uploaded; nothing trained
clf.estimate(X_test)      # Estimate(calls=2, rows=6513, usd=0.399838)
clf.predict(X_test)
# Predicted 6,513 rows with tabicl-v2-classifier from 26,048 context rows: 2 calls, 481,902 cells, $0.40 in 9.4s
clf.usage_                # every call since fit; clf.last_usage_ is the last one's
```

Calls are priced in dollars by the cells they read, at each model's rate:
a context's rows times its input columns and target, `fresh` the first time
the context is encoded and `cached` on every call after, and the queries'
rows times their inputs. A prediction's or an estimate's `usd` is the total,
`fresh_usd`, `cached_usd` and `query_usd` its parts, and `cells` the cells
of each kind.

Rows go up once, named by their digest, so `cross_val_score` and
`GridSearchCV` send each fold's rows only the first time; `verbose=False`
keeps the estimators quiet.

## Predictions: what was read, and sending again

A prediction says how much of its context it read: `out.context.rows` is the
context's rows, `out.context.read` those each query read, `out.context.how`
how they were drawn (`whole`, `core` or `retrieved`) and `out.context.why`
why fewer. When a call read fewer rows than it was given, `out.warnings` says
so and each warning is raised as `gf.ContextWarning`; `gf predictors
predict` prints them as `warning:` lines. A deploy's `warnings` say the same
of its revision's calls. `gf.Selection(strategy="exact")` refuses a call
rather than read fewer rows than the context holds. Where a selection read a
core and neighbors, `out.context` says so too: `core`, `kind`, `neighbors`,
`key` (the columns queries read their contexts by) and `window` (where each
read only the rows before its time), with `cells`, `read_cells`, `width` and
`unread_targets`.

## Selections: which context rows each query reads

`gf.Selection` is the spec's `Selection`, field for field: `core`,
`neighbors`, `kind`, `recent`, `seed`, `strategy`, `group_by`, `match`, `by`,
`weights`, `before`, `bucket`, `empty` and `unkeyed`. Each field is checked against the spec's
schema for it when the selection is made, so a value the service would
refuse for its shape is refused before anything is sent. A predictor's spec
takes one, and so does a single call or a batch, in place of the
predictor's own:

```python
nearby = gf.Selection(core=0.1, neighbors=512, match=["store"], by=["price", "week"],
                      weights={"price": 2})
gf.predictors.predict("demand", queries, selection=nearby)
gf.predictors.predict("demand", queries, selection={"before": "time", "bucket": "7d"})
gf.predictors.batch("demand", "items.parquet", key="item_id", selection=nearby)
gf.models.predict("tabicl-v2", context=rows, queries=queries, target="sold",
                  selection={"core": 1024, "kind": "diverse"})
```

A call's selection replaces the predictor's whole: a field it leaves out
takes the service's default, not the predictor's value. `selection=None`
(the default) keeps the predictor's own, and `gf.Selection()`, sent as
`{}`, reads with every default instead. To change one field of the stored
selection, replace it in a copy:

```python
import dataclasses

stored = gf.predictors.get("demand").spec.selection
gf.predictors.predict("demand", queries,
                      selection=dataclasses.replace(stored, before="time"))
```

Under `before`, a query no context row comes before is skipped
(`empty="skip"`, the default) or refuses the call (`empty="refuse"`). A
query whose key no row holds reads the whole context's nearest rows or is
skipped, as `unkeyed` says: `nearest` by default under `group_by`, `skip`
under `match`. A skipped query is not predicted and not billed: its row of
`out.table` holds its id, nulls and why in the `skipped` column
(`no_earlier_rows` or `no_key_rows`), and `out.skipped` counts them.

A count is a whole number of rows, or a float from 0 to 1, a share of the
labeled rows: `1` is one row and `1.0` every row, and a float past 1, such
as `len(df) * 0.1`, is refused; pass `int(len(df) * 0.1)`. In `gf`,
`--selection` takes `core=0.1,neighbors=512,match=store+dept,weights=price:2`
or the same as a JSON object, which a column whose name holds `+` or `,`
needs, on `predictors predict`, `predictors batch` and `models predict`.

Every part of a prediction carries a request id made from the call's. A part
whose final answer is a 503 or 504 is sent again under its id, which the
service attaches to the try still running. A part that still fails raises
with the parts answered before it as `error.partial`; the same queries sent
again with `request_id=` the call's id are answered from those parts, billed
once.

## Batch jobs

For more queries than a call answers in time, 100,000 to 10,000,000, a batch
job scores them in chunks behind calls and keeps its results 7 days:

```python
batch = gf.predictors.batch("churn", "accounts.parquet", key="account_id")
batch = batch.wait()          # Batch batch-5d0c... done  250,000 of 250,000 rows  2,433,890 cells, $0.63
batch.results("scores.parquet")
gf.predictors.batches("churn")       # newest first
batch.cancel()
```

```console
$ gf predictors batch churn --queries accounts.parquet --key account_id --out scores.parquet
$ gf predictors batches churn
$ gf predictors cancel-batch churn batch-5d0c4a1e9b7f3a2c8e6d4b1a
```

Rows go up once as the context `adhoc-<digest>`; a training snapshot or a
context can be named instead.

## Fine-tuning

`gf.snapshots` holds training snapshots and synthetic batches, and `gf.runs`
the runs that train on them. Each run of a name publishes its next version,
`<name>@ft<n>`, trained afresh from the same base; a published version works
anywhere a model goes. Settings are dicts, as the service takes them; results
are typed.

```python
snap = gf.snapshots.create("credit-2026-01", rows, target="defaulted",
                           task="classification")
warmup = gf.snapshots.create_synthetic("credit-warmup", count=64, seed=0,
                                       task="classification",
                                       rows={"min": 1024, "max": 8192})
run = gf.runs.create("credit-default", base="tabicl-v2",
                     method={"type": "lora", "rank": 16},
                     data=[{"tag": warmup.tag}, snap.name,
                           {"context": "credit", "version": 3}],
                     target="defaulted", plan={"steps": 1000})
run = gf.runs.wait(run)
run        # credit-default@ft1  finished  step 1,000/1,000  loss 0.410  ...
```

`run.published.model` serves the automatic selection. To compare retained
steps on your own validation data, pass a checkpoint's model ID to a predictor.

```python
published = run.published
for checkpoint in published.checkpoints:
    print(checkpoint.step, checkpoint.model)

# If the run retained step 980
selected = published.checkpoint(980)
gf.predictors.create("credit-980", context="credit",
                     model=selected.model, target="defaulted")
```

By default, the trainer saves a recovery checkpoint after every intermediate
chunk and retains the last two. Set `plan={"steps": 200, "eval_steps": 20,
"save_steps": 20, "save_total_limit": 10}` to keep every 20-step
checkpoint in a 200-step run. With saving enabled, a completed run also
exports its final finite step. Set `save_total_limit=0` to keep only the
automatic selection. A version's report describes that selection.

`snapshots.create` uploads in chunks; `snapshots.stream` sends a small table
as one Arrow stream. A run's `data` names snapshots, `{"tag": T}` for every
snapshot carrying a tag, and `{"context": NAME, "version": N}` for a context's
version, which needs `target=`. `phases=[{"name", "data", "plan"}, ...]`
trains a curriculum, and `architecture` and `evaluation` take the service's
settings. `budget={"usd": "50"}` (or `budget=50`) stops a run once its
training has cost that and publishes its best kept step; budgets in credits or
GPU hours are gone. A run is priced by its training cells: `run.usd` and
`run.cells` are what it has cost, and `run.estimate` what its plan's steps
are estimated to cost. `runs.watch` yields a run's events as they happen,
`runs.lineage` lists them all, and `runs.cancel(run, save=True)` publishes
what a training run has kept.

## Clients and errors

`gf.Client` and `gf.AsyncClient` carry the same resources: `contexts`,
`experiments`, `predictors`, `snapshots`, `runs`, `sources`, `keys` and
`models`. Every error is a `gf.Error` with `message`, `hint`, `code`,
`reason`, `request_id` and `recoverable`, and the service's `error_class`:
`caller` (change the request), `capacity` (wait and send it again) or `fault`
(the service failed). A refusal past a limit carries `limit`, `actual`,
`unit`, the `model` whose limit it is and the `upload_route` past it, which
`str(error)` and `gf` show as notes. An answer is sent again, up to
`retries` times, if and only if it carries `Retry-After`, which the service
sends on its capacity answers; a lost connection is tried again only for a
request that may run twice.

## Plans and billing

The hosted service bills in dollars on the Starter, Premium and Enterprise
plans, each with its month's included usage and its limits. `gf.plan()`
reads the organization's plan, its limits and what is used of them, and this
month's spend; `gf plan` shows them, and `gf whoami` the plan and the month's
spend. A 402 is `gf.PaymentRequired`: `reason` is `plan_required` for a
feature the plan lacks (`param` names it: `training`, `retrieval` or
`licensed_models`) and `spend_limit_reached` once the month's included usage
and its overage cap are used up. `gf.PlanLimitReached`, a `PaymentRequired`,
is a counted limit: `param` names it (`seats`, `deployed_predictors`,
`context_cells`, `fine_tuning_runs` and so on), with its `limit` and
`actual`. Past the requests a plan runs at once, a 429
`concurrency_limit_reached` is a `CapacityExceeded` with `Retry-After`, sent
again like any capacity answer. `gf` ends each of these with where to
upgrade: https://app.generalforecast.com/#/settings/billing.

## The API spec

`api/openapi.yaml` is a copy of gfi's `gf/api/openapi.yaml`, pinned by commit
and SHA-256 in `api/pin.json`; CI checks the copy against the pin and, with
`GFI_READ_TOKEN`, against gfi, and a release requires a pin on gfi's main.
Refresh it, and the generated types, with:

```sh
uv run python api/sync.py --gfi ../gfi                       # gfi's origin/main
uv run python api/sync.py --gfi ../gfi --ref origin/x --merge origin/y
```

## License

MIT; see [LICENSE](LICENSE).
