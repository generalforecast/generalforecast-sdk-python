# Changelog

## 0.3.5

- Remove the `8 GiB` (`256 MiB`/part) parallel composite upload cap by streaming
  composite parts from disk in bounded `8 MiB` chunks so multi-GB (`10–64 GiB`)
  Parquet uploads run at full parallel line rate with bounded client RAM.
- Update model cell-limit fixtures and CLI goldens to `10B` cells and fix
  query-chunk documentation (`16,384` rows).

## 0.3.4

- Add predictor drift policies (`gf.Drift` and `off`/`auto`/`allow` presets)
  for live contexts.
- Auto-chunk large and wide prediction queries into parts of at most `16,384`
  rows (`8 MiB`) per request.
- Use parallel GCS composite uploads and `:compose` verification for multi-part
  context and snapshot uploads, keeping resumable upload fallback only before
  `:compose` is invoked.
- Show accepted cell limits (`Cells`) in `gf models list` and `gf models get`.

## 0.3.3

- List retained steps with `run.checkpoints` and serve a step with
  `run.checkpoint(180).model`. The methods on `run.published` still work.

## 0.3.2

- List retained fine-tuning steps with `run.published.checkpoints`. Pass
  `run.published.checkpoint(180).model` to a predictor to serve step 180.
  `run.published.model` serves the automatic selection.

## 0.3.1

The organization is the tenant, as on the plane since gfi#1009: a key acts
in its own organization and project, and the SDK names neither unless asked.

- Product routes go unprefixed, `/v1/contexts` where they went to
  `/v1/projects/{project}/contexts`, which the hosted plane answers as
  deprecated. The key implies its project, so `GF_PROJECT` is optional and
  a client with a key asks nothing before its first call (it used to read
  `auth/status` for the key's project). A project that is named, by
  `GF_PROJECT`, the login or `project=`, goes in `X-GF-Project` and the
  envelope, and the service refuses it unless it is the key's; a client
  without one leaves the project out of the envelope. `project=` on
  `gf.Client`, `gf.AsyncClient` and `gf.login` is deprecated and still works.
- A server that answers an unprefixed route `route not found` gets the old
  form from then on, its project in each path: `gf serve`, whose gf-server
  routes nothing outside `/v1/projects/{project}/`, and a plane from before
  unprefixed routes. A key's project is read from `auth/status` there; `gf
  serve` answers none, so it needs `GF_PROJECT` or `project=`, which the
  error says. A body past 32 MiB names `POST /v1/contexts` as where to
  upload, or the project's route on such a server.
- `gf.types.Me` has `organization`, a `gf.types.Organization` (`id`, the
  `ws-` account, and `name`), read from `auth/status` and a device login's
  token as `organization`, or as `workspace` from a plane before it.
  `Me.workspace`, the name alone, is a deprecated alias for one release,
  and so is `workspace` in `gf whoami --json`.
- `gf whoami` shows `Organization` where it showed `Workspace`, with the
  name the service gives now, so a rename shows at once. `gf login` no
  longer keeps the organization's name in `credentials.toml`; a file that
  has one still reads.
- `gf.sources.preview` builds its frame from the reply's `columns` and
  `sample`, as the plane answers it; it read `rows`, the table's row count
  on the plane, and so showed no rows. A reply that holds no `sample` is
  read from `rows` as before.
- Docstrings and `gf` say organization where they said workspace: plans,
  sources and a source's service account.

## 0.3.0

The hosted service bills in dollars, and its plans are Starter, Premium and
Enterprise. Credits (one credit was $0.001) are gone from every result, and
a run's budget is in dollars.

- Every priced result reads in dollars and the cells it is priced by.
  `gf.types.Estimate` is `calls`, `rows`, `cells` (`gf.types.Cells`:
  `fresh`, `cached` and `queries`), `usd` and its parts `fresh_usd`,
  `cached_usd` and `query_usd`, the `models` priced (`gf.types.PricedModel`)
  and `warnings`; its repr is `Estimate(calls=6, rows=19539, usd=0.0391)`.
  `credits` and `large_context` are gone, and so is
  `gf.types.LargeContext`.
- `Predictions` drops `credits` and `gpu_seconds` and gains `cells`,
  `fresh_usd`, `cached_usd` and `query_usd` beside `usd`. A predict's line
  reads `1 call, 1,230 cells, $0.00056`.
- An experiment run and each leaderboard entry carry `usd` and `cells`;
  the fallback that took `usd` from `credits / 1000` is gone. A batch's
  cost is `usd` and `cells`.
- A fine-tuning run is priced by its training cells: `cells`,
  `charged_cells`, `pending_cells`, `voided_cells` and `usd` replace the
  GPU seconds and `credits`, and `estimate` (`gf.types.FineTuneEstimate`)
  is what its plan's steps are estimated to cost. `gf runs get` shows both.
- `gf.runs.create(..., budget=)` takes dollars: `{"usd": "50"}`, `50` or
  `"$50"`, sent as `{"usd": "50"}`. A budget in credits or GPU hours is
  refused before anything is sent. `gf runs create --budget` takes `50`, `$50`
  or `50usd`.
- `gf.plan()` (and `Client.plan()`, `AsyncClient.plan()`) reads `GET
  /v1/organization/plan` as `gf.types.Plan`: the plan, the month, the
  included, spent and available dollars, its limits and features, what is
  used of them and where to upgrade. `gf plan` shows them, and `gf whoami`
  shows the plan and the month's spend, and still reads from a service
  that has no plan route.
- `gf.PlanLimitReached`, a `PaymentRequired`, is a 402
  `plan_limit_reached`: a counted limit of the plan, which `param` names,
  with its `limit` and `actual`. `PaymentRequired` also stands for
  `plan_required` (a feature the plan lacks, named by `param`) and
  `spend_limit_reached`, which replaces `credits_exhausted`. A 429
  `concurrency_limit_reached` is a `CapacityExceeded` and, carrying
  `Retry-After`, is waited out and sent again. `gf` ends each of these
  with where to upgrade, https://app.generalforecast.com/#/settings/billing.

## 0.2.12

The spec is pinned to gfi's main, gfi#973 included, and selections need no
raw HTTP.

The service changed with gfi#973; these reach existing predictors without
any change on your side:

- A predictor reading with `before` now answers a call in part: a query no
  context row comes before is skipped (`skipped: "no_earlier_rows"`) and the
  rest are predicted, where the whole call was refused before.
  `gf.Selection(..., empty="refuse")` keeps the refusal.
- `match` now skips a query whose key no context row holds (`skipped:
  "no_key_rows"`), where it read the whole context's nearest rows.
  `unkeyed="nearest"` restores that fallback. `group_by` still reads the
  nearest rows by default.
- `before` now reads with `group_by` and `match`; skipped queries are not
  billed; quantiles take up to 999 levels; a time column may also be an
  input.

- `gf.Selection` takes every field of the spec's `Selection`: `match`, `by`,
  `weights`, `before` and `bucket` beside `core`, `neighbors`, `kind`
  (now also `balanced` and `diverse`), `recent`, `seed`, `strategy` and
  `group_by`, and gfi#973's `empty` (`skip` or `refuse`) and `unkeyed`
  (`nearest` or `skip`). Each is checked against the spec's schema for it when the
  selection is made, with `param` naming the field, and `to_json` sends
  each field given, as given: `1` is one row and `1.0` every row. A float
  `core` or `neighbors` past 1 (`1e3`, `len(df) * 0.1`) is refused before
  anything is sent, as neither a share nor a count: pass `int(...)` for
  rows. A weight that is NaN, infinite or past float32's largest is refused
  too. The fields after `group_by` are keyword-only.
- `seed` still defaults to 0 and is not sent when 0. `strategy="exact"` now
  takes a `seed`, as the service does; 0.2.11 refused it.
- `weights` is kept as a `gf.types.FrozenMapping`, so a selection cannot
  change once checked. Equal selections hash equal whatever order their
  weights were given in, and `core=1` (one row) no longer equals
  `core=1.0` (every row).
- `gf.Selection()` sends `{}`: a call or batch given it reads with every
  default, in place of the predictor's stored selection, where
  `selection=None` keeps the predictor's own. To change one field of the
  stored one, `dataclasses.replace(stored, before="time")`.
- A call takes its own selection: `gf.predictors.predict(...,
  selection=)`, `gf.predictors.batch(..., selection=)` and
  `gf.models.predict(..., selection=)`, a `gf.Selection` or a mapping of its
  fields, read in place of the predictor's. `gf predictors predict` and `gf
  predictors batch` take `--selection`, as pairs
  (`match=store+dept,weights=age:2`) or a JSON object, which a column whose
  name holds `+` or `,` needs. A text field keeps its text
  (`group_by=2024`), and a key given twice is refused.
- A skipped query's row of `Predictions.table`, from a JSON or an Arrow
  answer, holds its id, nulls in the prediction columns and why in a
  `skipped` column, null on the rows answered; `Predictions.skipped` counts
  them. `ReadKey.skipped` and `ReadWindow.skipped` count them by cause, and
  `ReadWindow.empty` says `refuse` where the selection did.
- `quantiles` takes 1 to 999 levels, each strictly between 0 and 1, and more
  are refused before anything is sent. Each model's own limit (999 for a
  regressor, far fewer for a forecaster) and a regressor's 9,900,000
  quantile cells a call (9,909 query rows at 999 levels) are the service's
  to check.
- `gf --selection` takes `empty=` and `unkeyed=` as it takes every field.
- An answer's `context` (`gf.types.ContextUse`) reads the spec's new fields:
  `kind`, `neighbors`, `key` (`gf.types.ReadKey`), `window`
  (`gf.types.ReadWindow`), `read_cells`, `unread_targets` and `width`, and
  the context's `source`, `name`, `version`, `digest` and `as_of`. Its
  `warnings` carry the service's new ones too, such as a regression target's
  extreme values and the rows left out for a target with no finite number.
