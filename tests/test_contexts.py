# SPDX-FileCopyrightText: General Forecast, Inc.
# SPDX-License-Identifier: MIT

import pandas as pd
import pytest

import generalforecast as gf


def adult(rows=200):
    return pd.DataFrame(
        {
            "age": [20 + i % 50 for i in range(rows)],
            "workclass": ["State-gov" if i % 3 else "Private" for i in range(rows)],
            "income": ["<=50K" if i % 4 else ">50K" for i in range(rows)],
        }
    )


@pytest.mark.parametrize("signed", [True, False], ids=["signed-url", "bytes-route"])
def test_create_uploads_in_chunks_and_waits_until_ready(fake, signed):
    fake.chunk_bytes, fake.signed_uploads = 512, signed
    ctx = gf.contexts.create("adult", data=adult())
    assert ctx.state == "ready" and ctx.version == 1 and ctx.rows == 200
    assert [c.name for c in ctx.columns] == ["age", "workclass", "income"]
    assert ctx.url.endswith("#/data/contexts/adult")
    assert repr(ctx) == "Context adult  snapshot v1  200 rows  3 columns"
    created = fake.calls_to("POST", r".*/contexts")[0].payload
    assert created["kind"] == "snapshot" and created["data"]["format"] == "parquet"
    assert created["data"]["digest"].startswith("sha256:")
    if signed:
        # The signed URL's query names the upload session, so every chunk keeps it.
        chunks = fake.calls_to("PUT", r"/uploads/contexts/adult")
        assert {c.query["upload_id"] for c in chunks} == {"adult-1"}
        offsets = [
            int(c.headers["content-range"].split()[1].split("-")[0]) for c in chunks
        ]
    else:
        chunks = fake.calls_to("POST", r".*/versions/1/bytes")
        offsets = [int(c.query["offset"]) for c in chunks]
    assert len(chunks) > 1 and all(len(c.body) <= 512 for c in chunks)
    assert offsets[:2] == [0, 512]


def test_an_upload_naming_no_chunk_size_is_sent_in_the_services_chunks(fake):
    # Never the whole file in one request: the service's own chunk size.
    fake.context_chunks, fake.single_bytes = False, 0
    fake.limits.update(chunk_bytes=300)
    gf.contexts.create("adult", data=adult())
    chunks = fake.calls_to("PUT", r"/uploads/contexts/adult") or fake.calls_to(
        "POST", r".*/versions/1/bytes"
    )
    assert len(chunks) > 1 and all(len(c.body) <= 300 for c in chunks)
    # The spec has every opening name its chunk size: this one breaks it on
    # purpose, as an older or broken plane might.
    fake.errors.clear()


def dated(rows=200):
    """Rows with a date, a category and missing numbers, which the service normalizes before it hashes them."""
    return adult(rows).assign(
        signed=pd.date_range("2026-01-01", periods=rows, freq="h"),
        workclass=lambda f: f["workclass"].astype("category"),
        hours=[None if i % 5 == 0 else 40.0 for i in range(rows)],
    )


@pytest.mark.parametrize("rows", [adult, dated], ids=["plain", "dates"])
def test_the_same_rows_again_are_unchanged_and_send_no_bytes(fake, rows):
    gf.contexts.create("adult", data=rows())
    sent = len(fake.calls_to("PUT", r"/uploads/.*"))
    again = gf.contexts.upload("adult", rows())
    assert again.unchanged and again.version == 1
    assert repr(again).endswith("unchanged")
    assert len(fake.calls_to("PUT", r"/uploads/.*")) == sent
    changed = gf.contexts.upload(again, rows(300))
    assert changed.version == 2 and not changed.unchanged


def test_a_chunk_is_sent_again_from_where_the_session_holds_bytes(fake):
    # The session keeps all but 100 bytes of each chunk; its 308's Range says so.
    fake.chunk_bytes, fake.chunk_loss = 512, 100
    ctx = gf.contexts.create("adult", data=adult())
    assert ctx.state == "ready" and ctx.rows == 200
    chunks = fake.calls_to("PUT", r"/uploads/contexts/adult")
    starts = [int(c.headers["content-range"].split()[1].split("-")[0]) for c in chunks]
    assert starts[:3] == [0, 412, 824]


def test_upload_creates_a_context_it_does_not_find(fake):
    first = gf.contexts.upload("adult", adult())
    assert first.state == "ready" and first.version == 1 and first.rows == 200
    assert fake.calls_to("POST", r".*/contexts")[0].payload["kind"] == "snapshot"
    again = gf.contexts.upload("adult", adult())
    assert again.unchanged and again.version == 1
    assert len(fake.calls_to("POST", r".*/contexts")) == 1


def test_a_path_is_read_and_named(fake, tmp_path):
    path = tmp_path / "adult.csv"
    adult().to_csv(path, index=False)
    ctx = gf.contexts.create("adult", data=str(path))
    assert (
        fake.calls_to("POST", r".*/contexts")[0].payload["data"]["file"] == "adult.csv"
    )
    assert ctx.file == "adult.csv"


def as_workbook(frame, path):
    """`frame` as the first sheet of an XLSX file, with a second sheet not read."""
    import openpyxl

    book = openpyxl.Workbook()
    sheet = book.active
    sheet.append(list(frame.columns))
    for row in frame.itertuples(index=False):
        sheet.append(list(row))
    book.create_sheet("Notes").append(["not read"])
    book.save(path)


@pytest.mark.parametrize("suffix", [".csv", ".tsv", ".parquet", ".xlsx"])
def test_each_table_file_goes_up_as_the_same_rows(fake, tmp_path, suffix):
    path = tmp_path / f"adult{suffix}"
    frame = adult()
    if suffix == ".parquet":
        frame.to_parquet(path, index=False)
    elif suffix == ".xlsx":
        as_workbook(frame, path)
    else:
        frame.to_csv(path, index=False, sep="\t" if suffix == ".tsv" else ",")
    ctx = gf.contexts.create("adult", data=str(path))
    [created] = fake.calls_to("POST", r".*/contexts")
    assert created.payload["data"]["file"] == f"adult{suffix}"
    assert ctx.file == f"adult{suffix}"
    assert created.payload["data"]["digest"] == gf_digest(frame)


def gf_digest(frame):
    from generalforecast import _data

    return _data.table_digest(_data.normalized(_data.table(frame)))


def test_an_xlsx_sheet_is_typed_by_its_cells(tmp_path):
    import datetime as dt

    import openpyxl
    import pyarrow as pa

    from generalforecast import _data

    path = tmp_path / "people.XLSX"
    book = openpyxl.Workbook()
    sheet = book.active
    for row in (
        ["id", "score", "joined", "active", "code", None],
        [1, 2.5, dt.date(2026, 1, 2), True, "A1"],
        [None, None, None, None, None],
        [2, None, dt.date(2026, 1, 3), False, 345],
    ):
        sheet.append(row)
    book.save(path)
    read = _data.table(path)
    assert read.column_names == ["id", "score", "joined", "active", "code"]
    assert read.schema.field("id").type == pa.int64()
    assert read.column("score").to_pylist() == [2.5, None]
    assert read.column("joined").to_pylist() == [
        dt.date(2026, 1, 2),
        dt.date(2026, 1, 3),
    ]
    assert read.column("active").to_pylist() == [True, False]
    assert read.column("code").to_pylist() == ["A1", "345"]


def test_a_workbook_column_needs_a_name(tmp_path):
    import openpyxl

    path = tmp_path / "unnamed.xlsx"
    book = openpyxl.Workbook()
    book.active.append(["id", None])
    book.active.append([1, 2])
    book.save(path)
    with pytest.raises(gf.InvalidInput, match="no name"):
        gf.contexts.create("unnamed", data=str(path))
    (tmp_path / "broken.xlsx").write_bytes(b"not a workbook")
    with pytest.raises(gf.InvalidInput, match="cannot read"):
        gf.contexts.create("broken", data=str(tmp_path / "broken.xlsx"))


def test_a_source_import_polls_until_ready(fake):
    ctx = gf.contexts.create(
        "customers",
        source="bigquery-acme",
        table="acme.analytics.customers",
        id="customer_id",
    )
    assert ctx.state == "ready" and ctx.rows == 48210
    payload = fake.calls_to("POST", r".*/contexts")[0].payload
    assert payload["source"] == {
        "source": "bigquery-acme",
        "table": "acme.analytics.customers",
    }
    assert payload["id"] == "customer_id" and payload["kind"] == "snapshot"
    refreshed = gf.contexts.refresh("customers")
    assert refreshed.state == "ready"


def test_live_contexts_from_a_source_and_from_the_api(fake):
    gf.contexts.create(
        "events",
        source="snowflake-prod",
        sql="select 1",
        live=True,
        freshness="5m",
        time="event_at",
    )
    events = fake.calls_to("POST", r".*/contexts")[0].payload
    assert events["kind"] == "live" and events["freshness_seconds"] == 300
    assert events["source"] == {"source": "snowflake-prod", "sql": "select 1"}
    signups = gf.contexts.create(
        "signups",
        live=True,
        columns={"plan": "category", "seats": "number", "converted": "boolean"},
        id="account_id",
        targets=["converted"],
    )
    assert signups.kind == "live"
    receipt = gf.contexts.append(
        "signups", pd.DataFrame({"account_id": [1, 2], "plan": ["team", "free"]})
    )
    assert receipt.rows == 2 and receipt.sequence > 0
    # Rows go as Arrow, at most 10,000 a write: more go in parts, each its own write id.
    many = gf.contexts.append(
        "signups",
        pd.DataFrame({"account_id": range(25_000), "plan": ["team"] * 25_000}),
        idempotency_key="rows-1",
    )
    assert many.rows == 25_000
    assert [len(w["rows"]) for w in fake.writes[-3:]] == [10_000, 10_000, 5_000]
    assert all(w["arrow"] for w in fake.writes[-3:])
    assert [w["write_id"] for w in fake.writes[-3:]] == [
        "rows-1-1",
        "rows-1-2",
        "rows-1-3",
    ]
    with pytest.raises(gf.InvalidInput):
        gf.contexts.append("signups", pd.DataFrame({"account_id": []}))
    labeled = gf.contexts.label(
        signups,
        pd.DataFrame({"account_id": [1], "converted": [True]}),
        target="converted",
        idempotency_key="labels-1",
    )
    assert labeled.write_id == "labels-1"
    assert fake.writes[-1]["labels"] == [{"id": 1, "value": True}]


def test_seeding_a_live_context_infers_columns_and_appends(fake):
    gf.contexts.create("seeded", live=True, data=adult(5), id="age")
    payload = fake.calls_to("POST", r".*/contexts")[0].payload
    assert payload["columns"] == {
        "age": "number",
        "workclass": "category",
        "income": "category",
    }
    assert len(fake.writes[0]["rows"]) == 5


@pytest.mark.parametrize(
    "kwargs",
    [
        {},
        {"data": adult(), "source": "bq"},
        {"source": "bq"},
        {"source": "bq", "table": "t", "sql": "s"},
        {"table": "t"},
        {"live": True},
        {"data": adult(), "targets": ["income"]},
        {"source": "bq", "table": "t", "live": True, "freshness": "30s"},
    ],
)
def test_create_takes_exactly_one_origin(fake, kwargs):
    with pytest.raises(gf.InvalidInput) as error:
        gf.contexts.create("x", **kwargs)
    assert error.value.recoverable
    assert not fake.calls_to("POST", r".*/contexts")


def test_get_pins_versions_and_rows_page(fake):
    gf.contexts.create("adult", data=adult())
    gf.contexts.upload("adult", adult(300))
    assert gf.contexts.get("adult@1").version == 1
    assert gf.contexts.get("adult", version=1).rows == 200
    assert gf.contexts.get("adult").version == 2
    rows = gf.contexts.rows("adult", limit=5)
    assert list(rows.columns) == ["age", "workclass", "income"] and len(rows) == 5
    assert [c.name for c in gf.contexts.list()] == ["adult"]
    with pytest.raises(gf.InvalidInput):
        gf.contexts.get("adult@latest")


def test_delete_is_refused_while_a_predictor_serves_it(fake):
    gf.contexts.create("adult", data=adult())
    fake.contexts["adult"]["predictors"] = ["adult-income"]
    with pytest.raises(gf.Conflict) as error:
        gf.contexts.delete("adult")
    assert error.value.reason == "context_in_use" and error.value.request_id
    fake.contexts["adult"]["predictors"] = []
    gf.contexts.delete("adult")
    with pytest.raises(gf.NotFound):
        gf.contexts.get("adult")


def test_context_waits_check_every_poll_seconds(fake, monkeypatch):
    from generalforecast import _ops

    slept = []
    real = _ops._poll
    monkeypatch.setattr(
        _ops, "_poll", lambda a, p=None, *rest: slept.append(real(a, p)) or 0
    )
    gf.contexts.create(
        "customers", source="bigquery-acme", table="acme.analytics.customers", poll=0.5
    )
    gf.contexts.refresh("customers", poll=0.5)
    assert slept and set(slept) == {0.5}
    with pytest.raises(gf.InvalidInput) as error:
        gf.contexts.upload("adult", adult(), poll=-1)
    assert error.value.param == "poll"
