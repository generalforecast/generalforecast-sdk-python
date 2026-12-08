# Changelog

## 0.2.12

The spec is pinned to gfi's main at `ad19de210633`, and selections need no
raw HTTP.

- `gf.Selection` takes every field of the spec's `Selection`: `match`, `by`,
  `weights`, `before` and `bucket` beside `core`, `neighbors`, `kind`
  (now also `balanced` and `diverse`), `recent`, `seed`, `strategy` and
  `group_by`. Each is checked against the spec's schema for it when the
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
- An answer's `context` (`gf.types.ContextUse`) reads the spec's new fields:
  `kind`, `neighbors`, `key` (`gf.types.ReadKey`), `window`
  (`gf.types.ReadWindow`), `read_cells`, `unread_targets` and `width`, and
  the context's `source`, `name`, `version`, `digest` and `as_of`. Its
  `warnings` carry the service's new ones too, such as a regression target's
  extreme values and the rows left out for a target with no finite number.
