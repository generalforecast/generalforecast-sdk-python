# Changelog

## 0.2.12

The spec is pinned to gfi's main at `ad19de210633`, and selections need no
raw HTTP.

- `gf.Selection` takes every field of the spec's `Selection`: `match`, `by`,
  `weights`, `before` and `bucket` beside `core`, `neighbors`, `kind`
  (now also `balanced` and `diverse`), `recent`, `seed`, `strategy` and
  `group_by`. Each is checked against the spec's schema for it when the
  selection is made, with `param` naming the field, and `to_json` sends
  each field given, as given: `1` is one row and `1.0` every row. `seed`
  now defaults to None, sent only when given (the service's default is
  still 0). The fields after `group_by` are keyword-only.
- A call takes its own selection: `gf.predictors.predict(...,
  selection=)`, `gf.predictors.batch(..., selection=)` and
  `gf.models.predict(..., selection=)`, a `gf.Selection` or a mapping of its
  fields, read in place of the predictor's. `gf predictors predict` and `gf
  predictors batch` take `--selection`, as pairs
  (`match=store+dept,weights=age:2`) or a JSON object.
- An answer's `context` (`gf.types.ContextUse`) reads the spec's new fields:
  `kind`, `neighbors`, `key` (`gf.types.ReadKey`), `window`
  (`gf.types.ReadWindow`), `read_cells`, `unread_targets` and `width`, and
  the context's `source`, `name`, `version`, `digest` and `as_of`. Its
  `warnings` carry the service's new ones too, such as a regression target's
  extreme values and the rows left out for a target with no finite number.
