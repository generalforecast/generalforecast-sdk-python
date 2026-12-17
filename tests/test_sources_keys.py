# SPDX-FileCopyrightText: General Forecast, Inc.
# SPDX-License-Identifier: MIT

from datetime import timedelta

import pytest

import generalforecast as gf


def test_sources_take_the_config_keys_of_their_kind(fake):
    source = gf.sources.create(
        "pg-replica",
        kind="postgres",
        secret="pw",
        host="10.2.0.4",
        port="5432",
        database="app",
    )
    assert (
        source.kind == "postgres" and source.state == "connected" and source.tested_at
    )
    assert source.access == "secret" and source.tables == 3 and source.contexts == 0
    sent = fake.calls_to("POST", r".*/sources")[0].payload
    assert sent["secret"] == "pw" and sent["config"]["port"] == "5432"
    with pytest.raises(gf.InvalidInput) as error:
        gf.sources.create("bq", kind="bigquery", projcet="acme")
    assert error.value.hint == "a similar name exists: `project`"
    with pytest.raises(gf.InvalidInput):
        gf.sources.create("x", kind="mysql")
    listed = gf.sources.list()
    assert [s.name for s in listed] == ["pg-replica"] and listed.available
    assert gf.sources.test(source).name == "pg-replica"
    tables = gf.sources.tables("pg-replica", prefix="customers")
    assert (tables.project, tables.dataset, tables.more) == (
        "acme-prod",
        "analytics",
        False,
    )
    assert [(t.name, t.type, t.readable) for t in tables][2] == (
        "customers_model",
        "MODEL",
        False,
    )
    assert len(tables) == 3 and tables[0].name == "customers"
    preview = gf.sources.preview("pg-replica", table="customers")
    assert list(preview.columns) == ["customer_id", "churned"]
    with pytest.raises(gf.InvalidInput):
        gf.sources.preview("pg-replica")
    gf.sources.delete("pg-replica")


def test_a_preview_is_its_columns_and_sample_not_its_row_count(fake):
    # The plane answers `rows` as the table's count, `columns` as
    # `{name, type, mode}`, and the rows in `sample`, in column order.
    from tests import samples

    samples._sources(fake)
    frame = gf.sources.preview("bigquery-acme", table="customers")
    assert list(frame.columns) == ["customer_id", "churned"]
    assert frame.to_dict("records")[:2] == [
        {"customer_id": "C-100481", "churned": "false"},
        {"customer_id": "C-100482", "churned": "true"},
    ]
    assert frame["churned"].isna().tolist() == [False, False, True]
    assert fake.calls[-1].path == "/v1/sources/bigquery-acme/preview"
    assert fake.calls[-1].payload == {"table": "customers"}


def test_a_preview_without_a_sample_reads_its_rows(fake, monkeypatch):
    from tests import contract
    from tests import fake as service

    # As the contract's `RowsReply` writes it: rows as objects by name.
    monkeypatch.setattr(
        service, "source_preview",
        lambda fake, call, name: service.ok(contract.example("sources.preview")),
    )  # fmt: skip
    frame = gf.sources.preview("bigquery-acme", table="customers")
    assert frame.to_dict("records") == [{"customer_id": "C-100481", "churned": False}]
    assert gf.sources.list() == []


def test_keys_by_id_or_name(fake):
    new = gf.keys.create("ci-deploy")
    assert new.token.startswith("gf_live_") and "token" not in repr(new)
    assert new.key.state == "active" and new.key.expires is not None
    assert new.key.owner.email == "maya@acme.com" and new.key.owner.subject
    assert not new.key.service and not new.key.legacy and new.key.machine is None
    sent = fake.calls_to("POST", r".*/keys")[0].payload
    assert sent["expires_in"] == 90 * 86400 and "models:read" in sent["permissions"]
    never = gf.keys.create("forever", expires=None, permissions=["predictors:predict"])
    assert never.key.expires is None
    gf.keys.create("week", expires=timedelta(days=7))
    rotated = gf.keys.rotate("ci-deploy")
    assert rotated.token != new.token
    with pytest.raises(gf.Conflict):
        gf.keys.delete(new.key)
    revoked = gf.keys.revoke(new.key.id)
    assert revoked.state == "revoked"
    gf.keys.delete("ci-deploy")
    assert {k.name for k in gf.keys.list()} == {"forever", "week"}
    with pytest.raises(gf.NotFound) as error:
        gf.keys.revoke("forevr")
    assert error.value.hint == "a similar name exists: `forever`"
    with pytest.raises(gf.InvalidInput):
        gf.keys.create("bad", expires="soon")
    # A permission only a browser session uses is not a key's to hold.
    with pytest.raises(gf.InvalidInput) as error:
        gf.keys.create("sso", permissions=["sso:read"])
    assert error.value.param == "permissions"
