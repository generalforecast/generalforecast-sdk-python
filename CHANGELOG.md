# Changelog

## 0.2.13

- A table whose rows are a whole number of the digest's batches now goes
  up: 65,536 rows a batch for up to 64 columns (so 65,536, 131,072 or
  524,288 rows), fewer for wider tables. `gf.contexts.create`,
  `gf.contexts.upload` and `gf.models.predict` refused it with
  `ArrowInvalid: Must pass at least one table` before sending anything,
  from a frame, a table, record batches or a Parquet or Arrow file alike.
  Its digest is the engine's, as for any other table.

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
