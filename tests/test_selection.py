# SPDX-FileCopyrightText: General Forecast, Inc.
# SPDX-License-Identifier: MIT

"""`gf.Selection` is the spec's `Selection`, field for field, and every call that takes one sends it."""

import asyncio
import dataclasses
import json
import pickle

import pandas as pd
import pytest
from jsonschema import Draft202012Validator, validators

import generalforecast as gf
from generalforecast import _api
from generalforecast.types import (
    SCHEMA_WORDS,
    SELECTION_SCHEMA,
    Selection,
    selection_rule,
)
from tests import contract
from tests.test_cli import gf_cli


def spec_selection() -> dict:
    return contract.spec()["components"]["schemas"]["Selection"]


# Every field given, each as the spec takes it: `strategy` goes alone, so it
# is sent on its own below.
EVERY = {
    "core": 0.25,
    "neighbors": 200,
    "kind": "diverse",
    "recent": 800,
    "seed": 7,
    "group_by": "store",
    "by": ["age", "income"],
    "weights": {"age": 2, "income": 0.5},
    "match": ["store", "dept"],
    "before": "time",
    "bucket": "1d",
    "empty": "refuse",
    "unkeyed": "nearest",
}

# JSON Schema counts 5.0 an integer; the SDK sends a number as it is given,
# and the service reads an integer field as a whole number, so here an
# integer is a whole number alone, as the generated `_api` decoders take it.
Strict = validators.extend(
    Draft202012Validator,
    type_checker=Draft202012Validator.TYPE_CHECKER.redefine(
        "integer", lambda _, v: isinstance(v, int) and not isinstance(v, bool)
    ),
)

# Values of every shape and edge the spec's fields draw lines at.
CANDIDATES = [
    None, True, False, 0, 1, 7, -1, 0.0, 0.25, 1.0, 1.5, -0.5, 4294967295, 4294967296,
    "", "x", "exact", "nearest", "stratified", "random", "balanced", "diverse",
    "time", "skip", "refuse", "1d", "7d", "12h", "30min", "1w", "45s", "0d", "1y", "d", "1.5h",
    [], ["age"], ["age", "income"], ["age", "age"], [""], [1],
    {}, {"age": 2}, {"age": 0}, {"age": -1}, {"age": "x"}, {"age": 1.5, "x": 0.0},
    1e3, 100.0, float("nan"), float("inf"), {"age": float("nan")}, {"age": float("inf")},
    {"age": 3.0e38}, {"age": 3.5e38},
]  # fmt: skip


def test_the_sdk_holds_the_specs_selection_property_for_property():
    # The schema the SDK checks against is the pinned spec's, word for word:
    # a re-pin that adds a field or changes what one takes fails here until
    # SELECTION_SCHEMA is copied from the spec and the dataclass follows.
    spec = spec_selection()
    assert spec["additionalProperties"] is False
    assert SELECTION_SCHEMA == spec["properties"]
    # Positionally as before 0.2.12; the fields since are keyword-only.
    assert [f.name for f in dataclasses.fields(Selection)] == [
        "core", "neighbors", "kind", "recent", "seed", "strategy", "group_by",
        "by", "weights", "match", "before", "bucket", "empty", "unkeyed",
    ]  # fmt: skip
    assert {f.name for f in dataclasses.fields(Selection)} == set(spec["properties"])
    # Every word of it is one the SDK checks.
    for schema in SELECTION_SCHEMA.values():
        assert set(schema) <= SCHEMA_WORDS
    # The generated types carry the same fields.
    assert {f.key for f in _api.Selection.FIELDS} == set(spec["properties"])


@pytest.mark.parametrize("name", list(SELECTION_SCHEMA))
def test_each_field_takes_what_the_spec_takes_and_refuses_what_it_refuses(name):
    schema = spec_selection()["properties"][name]
    checked = Strict(schema)
    for value in CANDIDATES:
        if value is None:
            continue
        # What the spec's schema takes, less what its description rules out
        # past it: a float count past 1, a weight that is no finite float32.
        spec_takes = checked.is_valid(value) and selection_rule(name, value) is None
        try:
            made = Selection(**{name: value})
        except gf.InvalidInput as error:
            assert not spec_takes, (
                f"{name}={value!r} is the spec's, but refused: {error}"
            )
            assert error.param.startswith(f"selection.{name}")
            continue
        assert spec_takes, f"{name}={value!r} is not the spec's, but taken"
        sent = made.to_json()
        if name == "seed" and value == 0:
            # The default, not sent.
            assert sent == {}
            continue
        assert sent == {name: value}
        assert type(sent[name]) is type(value)
        assert _api.Selection.from_payload(sent).to_payload() == sent


def test_every_field_goes_to_the_wire_and_comes_back_as_given():
    every = Selection(**EVERY)
    sent = every.to_json()
    assert sent == EVERY
    # In the spec's order, and the spec's whole, `strategy` aside.
    assert list(sent) == [n for n in SELECTION_SCHEMA if n != "strategy"]
    assert contract._problems({"$ref": "#/components/schemas/Selection"}, sent) == []
    assert Selection.of(json.loads(json.dumps(sent))) == every
    assert Selection._load(json.loads(json.dumps(sent))) == every
    # `1` is one row and `1.0` every row: each goes as it was given.
    assert json.dumps(Selection(core=1, neighbors=1.0).to_json()) == (
        '{"core": 1, "neighbors": 1.0}'
    )
    assert Selection(strategy="exact").to_json() == {"strategy": "exact"}
    # Left out is not sent, nor a seed of 0; a selection of no fields is the
    # service's defaults.
    assert Selection().to_json() == {} == Selection(seed=0).to_json()
    assert Selection().seed == 0


def test_equal_selections_hash_equal_and_none_changes_past_its_checks():
    every = Selection(**EVERY)
    turned = Selection(**{**EVERY, "weights": dict(reversed(EVERY["weights"].items()))})
    assert turned == every and hash(turned) == hash(every)
    assert len({every, turned, Selection.of(EVERY)}) == 1
    # One row is not every row.
    assert Selection(core=1) != Selection(core=1.0)
    assert Selection(core=0.25) != Selection(core=0.5)
    with pytest.raises(TypeError):
        every.weights["age"] = -1  # type: ignore[index]
    with pytest.raises(dataclasses.FrozenInstanceError):
        every.core = 1e9  # type: ignore[misc]
    assert pickle.loads(pickle.dumps(every)) == every
    assert repr(Selection(core=0.25, weights={"age": 2})) == (
        "Selection(core=0.25, weights={'age': 2})"
    )
    # One field of a stored selection changed, the rest kept, checked again.
    stored = Selection(core=0.1, neighbors=512, match=["store"])
    assert dataclasses.replace(stored, before="time").to_json() == {
        "core": 0.1,
        "neighbors": 512,
        "match": ["store"],
        "before": "time",
    }
    with pytest.raises(gf.InvalidInput):
        dataclasses.replace(stored, core=512.0)


def test_a_float_count_past_one_and_a_weight_past_float32_are_refused():
    np = pytest.importorskip("numpy")
    for count in (1e3, np.float64(1000), len(range(1000)) * 0.1, 1.5, float("nan")):
        for name in ("core", "neighbors"):
            with pytest.raises(gf.InvalidInput) as error:
                Selection(**{name: count})
            assert error.value.param == f"selection.{name}"
            assert "int(" in error.value.hint
    assert Selection(core=1.0, neighbors=0.0).to_json() == {
        "core": 1.0,
        "neighbors": 0.0,
    }
    assert Selection(core=int(len(range(1000)) * 0.1)).to_json() == {"core": 100}
    for weight in (float("nan"), float("inf"), -float("inf"), 3.5e38, np.float64(1e39)):
        with pytest.raises(gf.InvalidInput) as error:
            Selection(weights={"age": 1, "income": weight})
        assert error.value.param == "selection.weights.income"
    assert Selection(weights={"age": 3.0e38}).weights["age"] == 3.0e38


def test_a_selection_takes_numpy_numbers_and_any_list_of_columns():
    np = pytest.importorskip("numpy")
    made = Selection(
        core=np.int64(64),
        neighbors=np.float32(0.5),
        by=("age",),
        weights={"age": np.float64(2)},
    )
    assert made.to_json() == {
        "core": 64,
        "neighbors": 0.5,
        "by": ["age"],
        "weights": {"age": 2.0},
    }
    assert type(made.core) is int and made.by == ("age",)


def test_a_selection_refuses_a_field_it_does_not_have_and_one_string_for_a_list():
    with pytest.raises(gf.InvalidInput) as error:
        Selection.of({"core": 10, "neighbours": 5})
    assert error.value.param == "selection.neighbours"
    assert "neighbors" in error.value.hint
    with pytest.raises(gf.InvalidInput) as error:
        Selection(match="store")
    assert error.value.param == "selection.match"
    assert error.value.hint == 'write match=["store"]'
    with pytest.raises(gf.InvalidInput) as error:
        Selection(by=["age", ""])
    assert error.value.param == "selection.by[1]"
    with pytest.raises(gf.InvalidInput) as error:
        Selection(weights={"age": -1})
    assert error.value.param == "selection.weights.age"
    with pytest.raises(gf.InvalidInput) as error:
        Selection(bucket="1 day")
    assert error.value.param == "selection.bucket" and "1d" in error.value.hint
    with pytest.raises(gf.InvalidInput):
        Selection.of(["core"])


def test_exact_goes_alone_and_other_combinations_are_the_services_to_judge():
    for name, value in EVERY.items():
        if name == "seed":
            continue
        with pytest.raises(gf.InvalidInput) as error:
            Selection(strategy="exact", **{name: value})
        assert error.value.param == f"selection.{name}"
    # A seed draws nothing without a core, and the service takes it with `exact`.
    assert Selection(strategy="exact", seed=0).to_json() == {"strategy": "exact"}
    assert Selection(strategy="exact", seed=7).to_json() == {
        "strategy": "exact",
        "seed": 7,
    }
    # How the rest combine is the service's: `before` reads by key, and
    # `empty` and `unkeyed` go with `before` and a key, as it says.
    Selection(group_by="store", before="time", bucket="7d", empty="refuse")
    Selection(match=["store"], unkeyed="nearest", before="time")
    Selection(match=["store"], group_by="store")


@pytest.fixture
def sales(fake):
    frame = pd.DataFrame(
        {
            "store": ["a", "b", "a", "b"],
            "age": [30, 40, 50, 60],
            "sold": ["low", "high", "low", "high"],
        }
    )
    gf.contexts.create("sales", data=frame)
    gf.predictors.create("demand", context="sales", model="tabicl-v2", target="sold")
    return fake


def queries(rows: int) -> pd.DataFrame:
    return pd.DataFrame({"store": ["a"] * rows, "age": range(rows)})


def wire(value) -> str:
    """JSON as sent, so `1` (one row) and `1.0` (every row) differ."""
    return json.dumps(value, sort_keys=True)


def sent_selections(fake, pattern: str) -> list:
    return [
        c.payload.get("selection", "absent") for c in fake.calls_to("POST", pattern)
    ]


def test_a_predictor_call_sends_its_own_selection_and_reads_what_it_read(sales):
    out = gf.predictors.predict("demand", queries(3), selection=gf.Selection(**EVERY))
    gf.predictors.predict(
        "demand", queries(3), selection={"match": ["store"], "before": "time"}
    )
    gf.predictors.predict("demand", queries(3), selection=gf.Selection())
    gf.predictors.predict("demand", queries(3))
    assert wire(sent_selections(sales, r".*/predictors/demand/predict")) == wire(
        [
            EVERY,
            {"match": ["store"], "before": "time"},
            {},  # the service's defaults, in place of the predictor's selection
            "absent",  # the predictor's own
        ]
    )
    reading = out.context
    assert (reading.why, reading.how, reading.kind) == (
        "selection",
        "retrieved",
        "diverse",
    )
    assert (reading.core, reading.neighbors, reading.read) == (6512, 200, 6712)
    assert reading.key == gf.types.ReadKey(columns=("store",), read="rows", unkeyed=0)
    assert reading.window == gf.types.ReadWindow(before="time", bucket="1d", windows=3)
    assert (reading.cells, reading.read_cells, reading.width) == (
        26048 * 14,
        6712 * 14,
        14,
    )
    assert reading.source == "snapshot" and reading.digest.startswith("sha256:")
    assert reading.truncated


def test_a_refused_selection_sends_nothing(sales):
    before = len(sales.calls)
    with pytest.raises(gf.InvalidInput) as error:
        gf.predictors.predict("demand", queries(3), selection={"kind": "nearest"})
    assert error.value.param == "selection.kind"
    with pytest.raises(gf.InvalidInput):
        gf.predictors.batch("demand", queries(30), selection={"bucket": 0})
    # A float count past 1, refused before the call or the batch's upload.
    with pytest.raises(gf.InvalidInput) as error:
        gf.predictors.predict("demand", queries(3), selection={"core": 1e3})
    assert error.value.param == "selection.core"
    with pytest.raises(gf.InvalidInput):
        gf.predictors.batch(
            "demand", queries(40), selection={"neighbors": 4 * 0.5 * 100}
        )
    with pytest.raises(gf.InvalidInput):
        gf.models.predict(
            "tabicl-v2", context=queries(4), queries=queries(2), target="age",
            selection={"seed": -1},
        )  # fmt: skip
    assert len(sales.calls) == before


def test_a_batch_sends_its_selection_for_every_chunk(sales):
    gf.predictors.batch(
        "demand", queries(30), selection={"group_by": "store", "neighbors": 64}
    )
    gf.predictors.batch("demand", queries(30))
    assert wire(sent_selections(sales, r".*/predictors/demand/batches")) == wire(
        [
            {"neighbors": 64, "group_by": "store"},
            "absent",
        ]
    )


def test_an_ad_hoc_call_sends_its_selection_in_the_manifest(fake):
    context = pd.DataFrame({"store": ["a", "b"] * 4, "age": range(8), "y": [0, 1] * 4})
    out = gf.models.predict(
        "tabicl-v2", context=context, queries=context.drop(columns="y").head(2), target="y",
        selection={"core": 4, "neighbors": 2, "match": ["store"], "by": ["age"]},
    )  # fmt: skip
    assert wire(fake.last_prediction["selection"]) == wire(
        {
            "core": 4,
            "neighbors": 2,
            "by": ["age"],
            "match": ["store"],
        }
    )
    assert out.context.key.columns == ("store",) and out.context.key.read == "nearest"


def test_an_answer_reads_unread_targets_and_says_each_warning(sales):
    sales.context_fields = {"unread_targets": 3}
    said = "3 rows of the target `price` give no finite number (text such as `N/A`) and were left out"
    sales.answer_warnings = [said]
    with pytest.warns(gf.ContextWarning, match="no finite number"):
        out = gf.predictors.predict("demand", queries(2))
    assert out.context.unread_targets == 3 and out.warnings == (said,)


def test_a_predictors_selection_round_trips_through_its_spec(sales):
    gf.predictors.update("demand", selection=EVERY)
    sent = sales.calls_to("POST", r".*/predictors/demand/update")[0].payload
    assert sent["spec"]["selection"] == EVERY
    spec = gf.Predictor(
        "demand", context="sales", model="tabicl-v2", target="sold", selection=EVERY
    )
    assert spec.selection == gf.Selection(**EVERY)
    assert spec.to_json()["selection"] == EVERY
    loaded = gf.types.Predictor._load({"name": "demand", **spec.to_json()})
    assert loaded.selection == spec.selection


def test_the_async_client_sends_a_calls_selection(sales):
    async def main():
        async with gf.AsyncClient() as client:
            return await client.predictors.predict(
                "demand", queries(2), selection=gf.Selection(core=8, kind="balanced")
            )

    out = asyncio.run(main())
    assert out.context.kind == "balanced"
    assert wire(sent_selections(sales, r".*/predictors/demand/predict")[-1]) == wire(
        {
            "core": 8,
            "kind": "balanced",
        }
    )


def test_the_cli_takes_a_calls_selection_as_pairs_or_json(monkeypatch, sales, tmp_path):
    path = tmp_path / "q.csv"
    queries(2).to_csv(path, index=False)
    pairs = "match=store+dept,before=time,bucket=1d,core=1,neighbors=1.0,weights=age:2+income:0.5"
    code, _, err = gf_cli(
        monkeypatch,
        "predictors",
        "predict",
        "demand",
        "--queries",
        str(path),
        "--selection",
        pairs,
    )
    assert code == 0, err
    as_json = json.dumps({"by": ["age"], "weights": {"age": 2}, "recent": 100})
    code, _, err = gf_cli(
        monkeypatch, "predictors", "batch", "demand", "--queries", str(path),
        "--selection", as_json, "--no-wait",
    )  # fmt: skip
    assert code == 0, err
    assert wire(sent_selections(sales, r".*/predictors/demand/predict")[-1]) == wire(
        {
            "core": 1,
            "neighbors": 1.0,
            "weights": {"age": 2, "income": 0.5},
            "match": ["store", "dept"],
            "before": "time",
            "bucket": "1d",
        }
    )
    assert wire(sent_selections(sales, r".*/predictors/demand/batches")[-1]) == wire(
        {
            "recent": 100,
            "by": ["age"],
            "weights": {"age": 2},
        }
    )
    code, _, err = gf_cli(
        monkeypatch, "predictors", "predict", "demand", "--queries", str(path),
        "--selection", "kind=nearest",
    )  # fmt: skip
    assert code != 0 and "selection" in err


@pytest.mark.parametrize(
    ("text", "sent"),
    [
        # A text field keeps its text: the column named 2024.
        ("group_by=2024,neighbors=64", {"neighbors": 64, "group_by": "2024"}),
        ("kind=random,core=0.5", {"core": 0.5, "kind": "random"}),
        # A column whose name holds `:` takes its weight after the last one.
        ("by=a:b+age,weights=a:b:2+age:1.5", {"by": ["a:b", "age"], "weights": {"a:b": 2, "age": 1.5}}),
        ('{"by": ["a+b", "c,d"], "core": 1.0}', {"core": 1.0, "by": ["a+b", "c,d"]}),
    ],
)  # fmt: skip
def test_the_cli_reads_each_field_as_its_type(monkeypatch, sales, tmp_path, text, sent):
    path = tmp_path / "q.csv"
    queries(2).to_csv(path, index=False)
    code, _, err = gf_cli(
        monkeypatch, "predictors", "predict", "demand", "--queries", str(path),
        "--selection", text,
    )  # fmt: skip
    assert code == 0, err
    got = sent_selections(sales, r".*/predictors/demand/predict")[-1]
    assert wire(got) == wire(sent)


@pytest.mark.parametrize(
    ("text", "said"),
    [
        ("core=1e3", "a float is a share of the rows"),
        ("weights=age", "weight `age` has no weight"),
        ("core=10,core=20", "gives `core` twice"),
        ('{"core": 10, "core": 20}', "gives `core` twice"),
        ("weights=age:2+age:3", "gives `age` twice"),
    ],
)
def test_the_cli_refuses_a_selection_before_any_call(
    monkeypatch, sales, tmp_path, text, said
):
    path = tmp_path / "q.csv"
    queries(2).to_csv(path, index=False)
    before = len(sales.calls)
    code, _, err = gf_cli(
        monkeypatch, "predictors", "predict", "demand", "--queries", str(path),
        "--selection", text,
    )  # fmt: skip
    assert code != 0 and said in err, err
    assert len(sales.calls) == before


def test_skipped_queries_have_their_id_nulls_and_why_in_arrow_and_json(sales):
    sales.skip_rows = {0: "no_earlier_rows", 2: "no_key_rows"}
    out = gf.predictors.predict(
        "demand", queries(4), selection={"match": ["store"], "before": "time"}
    )
    table = out.table
    assert table.column_names[-1] == "skipped"
    assert table.column("skipped").to_pylist() == [
        "no_earlier_rows",
        None,
        "no_key_rows",
        None,
    ]
    assert table.column("id").to_pylist() == [0, 1, 2, 3]
    assert table.column("label").to_pylist()[0] is None
    assert table.column("label").to_pylist()[1] is not None
    assert out.skipped == 2
    assert out.context.window.skipped == 1 and out.context.key.skipped == 1
    # The same skips answered as JSON, from a poll, read the same.
    sales.accept_predictions = 1
    polled = gf.predictors.predict("demand", queries(4), selection={"before": "time"})
    assert (
        polled.table.column("skipped").to_pylist()
        == table.column("skipped").to_pylist()
    )
    assert polled.table.column_names == table.column_names
    assert polled.skipped == 2
    # A call that skips nothing has no `skipped` column, and counts none.
    sales.skip_rows = {}
    assert gf.predictors.predict("demand", queries(2)).skipped == 0


def test_skipped_rows_join_across_parts(sales, monkeypatch):
    from generalforecast import _data

    monkeypatch.setattr(_data, "QUERY_PART_BYTES", 200)
    sales.skip_rows = {0: "no_earlier_rows"}
    out = gf.predictors.predict("demand", queries(60), selection={"before": "time"})
    assert len(sales.calls_to("POST", r".*/predictors/demand/predict")) > 1
    assert out.table.num_rows == 60
    # The first query of each part is skipped; the rest are answered.
    assert out.skipped == len(sales.calls_to("POST", r".*/predictors/demand/predict"))


def test_quantiles_take_up_to_999_levels():
    levels = [k / 1000 for k in range(1, 1000)]
    spec = gf.Predictor(
        "price", context="sales", model="tabicl-v2", target="sold", quantiles=levels
    )
    assert len(spec.to_json()["quantiles"]) == 999
    with pytest.raises(gf.InvalidInput) as error:
        gf.Predictor(
            "price", context="sales", model="tabicl-v2", target="sold",
            quantiles=[*levels, 0.9995],
        )  # fmt: skip
    assert error.value.param == "quantiles" and "999" in error.value.message
    with pytest.raises(gf.InvalidInput):
        gf.types.spec_json({"quantiles": [0.5, 1.0]}, partial=True)
    assert gf.types.MAX_QUANTILE_CELLS == 9_900_000


def test_the_cli_takes_empty_and_unkeyed(monkeypatch, sales, tmp_path):
    path = tmp_path / "q.csv"
    queries(2).to_csv(path, index=False)
    code, _, err = gf_cli(
        monkeypatch, "predictors", "predict", "demand", "--queries", str(path),
        "--selection", "match=store,before=time,empty=refuse,unkeyed=nearest",
    )  # fmt: skip
    assert code == 0, err
    assert wire(sent_selections(sales, r".*/predictors/demand/predict")[-1]) == wire(
        {"match": ["store"], "before": "time", "empty": "refuse", "unkeyed": "nearest"}
    )
