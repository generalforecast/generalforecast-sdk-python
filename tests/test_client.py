# SPDX-FileCopyrightText: General Forecast, Inc.
# SPDX-License-Identifier: MIT

import asyncio
import pickle
import ssl

import certifi
import pytest

import generalforecast as gf
from generalforecast import _auth, _http, _ops, _origin, client, errors
from tests.fake import TOKEN


def test_a_keys_requests_go_unprefixed_name_no_project_and_say_their_origin(fake):
    # The key implies its project: nothing is asked first, nothing names one.
    gf.contexts.list()
    (listing,) = fake.calls
    assert listing.path == "/v1/contexts" and "x-gf-project" not in listing.headers
    origin = listing.headers["x-gf-origin"]
    assert origin.startswith("script; client=generalforecast/")
    assert listing.headers["user-agent"].startswith("generalforecast-python/")
    gf.keys.create("ci")
    created = fake.calls[-1]
    assert created.path == "/v1/keys" and "project" not in created.envelope
    assert client.default().project is None
    # An auth status says the key's project and the service's limits, and
    # the project is still left to the key.
    gf.whoami()
    assert client.default().project == "acme"
    assert client.default()._state.limits.request_bytes == fake.limits["request_bytes"]
    gf.contexts.list()
    assert "x-gf-project" not in fake.calls[-1].headers


def test_a_project_named_goes_in_x_gf_project_and_the_envelope(fake, env):
    env.setenv("GF_PROJECT", "acme")
    gf.contexts.list()
    gf.keys.create("ci")
    listing, created = fake.calls
    assert listing.path == "/v1/contexts" and listing.headers["x-gf-project"] == "acme"
    assert created.envelope["project"] == "acme"
    # The service refuses a project the key is not of.
    with (
        gf.Client(project="other") as other,
        pytest.raises(gf.InvalidInput, match="project header/path mismatch"),
    ):
        other.contexts.list()


def test_a_server_with_only_project_routes_is_sent_them(fake, env):
    # gf serve, and a plane from before unprefixed routes, answer one
    # `route not found`: the client names the project in each path from then on.
    fake.unprefixed = False
    env.setenv("GF_PROJECT", "acme")
    with gf.Client() as c:
        assert c.contexts.list() == []
        assert c.contexts.list() == []
    assert [call.path for call in fake.calls] == [
        "/v1/contexts",
        "/v1/projects/acme/contexts",
        "/v1/projects/acme/contexts",
    ]
    assert fake.calls[-1].headers["x-gf-project"] == "acme"


def test_a_key_on_a_plane_with_only_project_routes_names_its_own_project(fake):
    fake.unprefixed = False
    assert gf.contexts.list() == []
    gf.keys.create("ci")
    assert [call.path for call in fake.calls] == [
        "/v1/contexts",
        "/v1/auth/status",
        "/v1/projects/acme/contexts",
        "/v1/projects/acme/keys",
    ]
    assert fake.calls[-1].envelope["project"] == "acme"


def test_gf_serve_needs_a_project_named(fake):
    # gf serve answers no auth status, so a key's project cannot be learned.
    fake.unprefixed = fake.status_route = False
    with pytest.raises(gf.InvalidInput, match="no project chosen") as refused:
        gf.models.list()
    assert "gf serve" in refused.value.hint


def test_an_async_client_names_the_project_in_paths_where_the_server_needs_it(fake):
    fake.unprefixed = False

    async def go():
        async with gf.AsyncClient() as c:
            return await c.contexts.list(), await c.contexts.list()

    assert asyncio.run(go()) == ([], [])
    assert [call.path for call in fake.calls] == [
        "/v1/contexts",
        "/v1/auth/status",
        "/v1/projects/acme/contexts",
        "/v1/projects/acme/contexts",
    ]


def test_notebook_origin_names_the_tool(monkeypatch):
    monkeypatch.setattr(_origin, "_in_ipython", lambda: True)
    for env, tool in (
        ({"COLAB_RELEASE_TAG": "x"}, "colab"),
        ({"DATABRICKS_RUNTIME_VERSION": "15"}, "databricks"),
        ({"VSCODE_PID": "1"}, "vscode"),
        ({}, "jupyter"),
    ):
        found = _origin.detect(env)
        assert found == _origin.Detected("notebook", tool)
        assert found.header("generalforecast/1.0.0") == (
            f"notebook; notebook={tool}; client=generalforecast/1.0.0"
        )


def test_credentials_resolve_in_order(env, tmp_path):
    env.setenv("GF_URL", "http://127.0.0.1:9")
    assert _auth.resolve(None, None, None).source == "none"
    store = _auth.CredentialStore()
    store.save(
        _auth.Stored("http://127.0.0.1:9", "key-1", project="acme", key="from-file")
    )
    found = _auth.resolve(None, None, None)
    assert (found.token, found.project, found.source) == (
        "from-file",
        "acme",
        "credentials",
    )
    env.setenv("GF_API_KEY", "from-env")
    assert _auth.resolve(None, None, None).token == "from-env"
    env.setattr(
        _auth, "SESSION", _auth.Session("http://127.0.0.1:9", "from-login", "beta")
    )
    found = _auth.resolve(None, None, None)
    assert (found.token, found.project) == ("from-login", "beta")
    env.setenv("GF_PROJECT", "gamma")
    assert _auth.resolve(None, None, None).project == "gamma"
    assert _auth.resolve("explicit", "delta", None).token == "explicit"
    assert (
        store.remove("http://127.0.0.1:9") and store.load("http://127.0.0.1:9") is None
    )


def test_not_logged_in_says_how(env):
    env.setenv("GF_URL", "http://127.0.0.1:9")
    with pytest.raises(gf.Unauthorized) as error:
        gf.contexts.list()
    assert error.value.message == "not logged in"
    assert error.value.hint == "run gf.login(), or set GF_API_KEY for unattended use"


def test_an_answer_is_retried_if_and_only_if_it_carries_retry_after(fake):
    # A capacity answer carries Retry-After and did no work: any request goes again.
    fake.fail["contexts_list"] = 2
    assert gf.contexts.list() == []
    assert len(fake.calls_to("GET", r".*/contexts")) == 3
    fake.fail["keys_create"] = 1
    assert gf.keys.create("ci").token
    assert len(fake.calls_to("POST", r".*/keys")) == 2
    # A fault carries none, so it is not sent again, even a read.
    fake.faults["contexts_list"] = 1
    with pytest.raises(gf.Unavailable) as error:
        gf.contexts.list()
    assert not error.value.recoverable and error.value.error_class == "fault"
    assert error.value.retry_after is None
    assert len(fake.calls_to("GET", r".*/contexts")) == 4
    # Past the client's retries, the capacity answer is raised with its wait.
    fake.fail["contexts_list"] = 9
    with gf.Client(retries=1) as client, pytest.raises(gf.Unavailable) as busy:
        client.contexts.list()
    assert busy.value.error_class == "capacity" and busy.value.recoverable
    assert busy.value.retry_after == 0


def test_a_429_is_retried_only_when_it_carries_retry_after(fake):
    fake.throttle["runs_list"] = ["rate_limited"]
    assert gf.runs.list() == []
    assert len(fake.calls_to("GET", r".*/runs")) == 2
    # A standing limit lifts only once the caller ends a run or deletes data.
    for reason in ("run_limit_reached", "quota_exceeded", "snapshot_quota_exceeded"):
        fake.throttle["runs_list"] = [reason]
        with pytest.raises(gf.CapacityExceeded) as error:
            gf.runs.list()
        assert error.value.reason == reason and error.value.limit == 1
        assert error.value.error_class == "caller"
    assert len(fake.calls_to("GET", r".*/runs")) == 5


def test_past_the_plans_concurrent_requests_a_call_waits_its_retry_after_and_is_sent_again(
    fake,
):
    fake.throttle["runs_list"] = ["concurrency_limit_reached"]
    assert gf.runs.list() == []
    assert len(fake.calls_to("GET", r".*/runs")) == 2
    fake.throttle["runs_list"] = ["concurrency_limit_reached"] * 2
    with gf.Client(retries=1) as client, pytest.raises(gf.CapacityExceeded) as error:
        client.runs.list()
    busy = error.value
    assert busy.reason == "concurrency_limit_reached" and busy.error_class == "capacity"
    assert (
        busy.recoverable
        and busy.retry_after == 0
        and busy.param == "concurrent_requests"
    )
    assert busy.bound == "limit 8 concurrent requests, actual 9 concurrent requests"


def test_plan_reads_the_organizations_plan_its_limits_and_this_months_spend(fake):
    plan = gf.plan()
    assert (plan.plan, plan.plan_name, plan.period) == ("premium", "Premium", "2026-11")
    assert (plan.included_usd, plan.spent_usd, plan.available_usd) == (
        200.0,
        12.5,
        187.5,
    )
    assert plan.limits["deployed_predictors"] == 5 and plan.features["training"] is True
    assert repr(plan) == (
        "Plan Premium  2026-11  $12.50 of $200.00 included spent, $187.50 available"
    )
    assert fake.calls_to("GET", "/v1/organization/plan")
    fake.plans = False
    with pytest.raises(gf.NotFound):
        gf.plan()


@pytest.mark.parametrize(
    ("status", "code", "reason", "cls"),
    [
        (402, "PaymentRequired", "plan_limit_reached", gf.PlanLimitReached),
        (402, "PaymentRequired", "plan_required", gf.PaymentRequired),
        (402, "PaymentRequired", "spend_limit_reached", gf.PaymentRequired),
        (429, "CapacityExceeded", "concurrency_limit_reached", gf.CapacityExceeded),
        # A plan limit is one whatever code it comes with.
        (402, None, "plan_limit_reached", gf.PlanLimitReached),
    ],
)
def test_a_plans_refusals_are_read_by_their_reason(status, code, reason, cls):
    body = {"message": "refused", "reason": reason, "param": "seats", "limit": 3}
    error = errors.from_wire({**body, "code": code} if code else body, status)
    assert type(error) is cls and error.reason == reason
    assert error.param == "seats" and error.limit == 3


def test_proxies_from_the_environment_are_honoured_unless_trust_env_is_false(fake, env):
    env.setenv("GF_PROJECT", "acme")
    env.setenv("HTTP_PROXY", "http://127.0.0.1:9")
    with gf.Client(retries=0) as proxied, pytest.raises(gf.Unavailable):
        proxied.contexts.list()
    with gf.Client(trust_env=False) as direct:
        assert direct.contexts.list() == []


def test_the_system_ca_bundle_and_named_bundles_are_trusted(env):
    env.setenv("SSL_CERT_FILE", certifi.where())
    context = _http.ssl_context(True)
    assert context.verify_mode == ssl.CERT_REQUIRED and context.check_hostname
    assert context.cert_store_stats()["x509_ca"] > 0


@pytest.mark.parametrize(
    "url", ["http://example.com", "ftp://x", "https://u:p@x.com", "nope"]
)
def test_credentials_never_go_in_clear(url):
    with pytest.raises(gf.InvalidInput):
        _http.server(url)


def test_errors_carry_recoverable_and_survive_pickling():
    for cls in (gf.InvalidInput, gf.NotFound, gf.Conflict, gf.Unauthorized, gf.PaymentRequired,
                gf.CapacityExceeded, gf.ModelNotReady, gf.AmbiguousReference, gf.Unsupported,
                gf.Timeout):  # fmt: skip
        assert cls("x").recoverable
    assert not gf.Internal("x").recoverable and not gf.Unavailable("x").recoverable
    error = errors.from_wire(
        {
            "code": "Conflict",
            "message": "in use",
            "reason": "context_in_use",
            "hint": "h",
        },
        409,
        "r-1",
    )
    assert isinstance(error, gf.Conflict) and error.request_id == "r-1"
    assert str(error) == "in use\nhelp: h\nrequest: r-1"
    copy = pickle.loads(pickle.dumps(error))
    assert isinstance(copy, gf.Conflict) and copy.reason == "context_in_use"
    assert isinstance(errors.from_wire({"code": "Weird"}, 503), gf.Unavailable)
    assert isinstance(errors.from_wire(None, 404), gf.NotFound)
    assert errors.from_wire(None, 418).message == "the service answered 418"
    failed = errors.failed(
        "run 1 failed", {"code": "CapacityExceeded", "message": "oom"}, code="RunFailed"
    )
    assert isinstance(failed, gf.CapacityExceeded) and not failed.recoverable


def test_login_runs_the_device_flow_and_holds_the_token_in_memory(
    fake, env, capsys, tmp_path
):
    env.delenv("GF_API_KEY")
    me = gf.login()
    out = capsys.readouterr().out
    assert f"Open {fake.url}/device and enter the code WXHG-PTRB" in out
    assert (
        "Logged in as maya@acme.com, project acme. This session holds a token until"
        in out
    )
    assert me.email == "maya@acme.com"
    assert me.organization == gf.types.Organization("ws-acme", "Acme Analytics")
    with pytest.warns(DeprecationWarning, match="organization.name"):
        assert me.workspace == "Acme Analytics"
    assert me.token_expires is not None and me.project == "acme"
    assert _auth.SESSION.token == TOKEN and _auth.SESSION.minted
    assert not (tmp_path / "config").exists()
    assert gf.whoami().email == "maya@acme.com"
    assert fake.calls_to("GET", "/v1/auth/status")[-1].headers.get("authorization")
    gf.logout()
    assert _auth.SESSION is None and fake.calls_to("POST", "/v1/auth/logout")


def test_a_failed_revoke_on_logout_is_raised_once_the_login_is_forgotten(fake, env):
    env.delenv("GF_API_KEY")
    gf.login()
    fake.faults["auth_logout"] = 1
    with pytest.raises(gf.Unavailable):
        gf.logout()
    assert _auth.SESSION is None


def test_whoami_names_the_organization_as_the_service_does_now(fake):
    assert gf.whoami().organization == gf.types.Organization(
        "ws-acme", "Acme Analytics"
    )
    # Renamed in the console: the next answer says so.
    fake.organization = {"id": "ws-acme", "display_name": "Acme Labs"}
    assert gf.whoami().organization.name == "Acme Labs"
    # A plane from before organizations names it `workspace` alone.
    fake.names_organization = False
    assert gf.whoami().organization == gf.types.Organization("ws-acme", "Acme Labs")


def test_an_organization_is_read_by_name_or_display_name():
    me_of = _ops.me_of
    named = {"organization": {"id": "ws-1", "name": "Acme"}, "workspace": None}
    assert me_of(named, "https://x").organization.name == "Acme"
    # `organization` named, even as null, is not looked past for `workspace`.
    alone = {"organization": None, "workspace": {"id": "ws-1", "display_name": "Old"}}
    assert me_of(alone, "https://x").organization is None
    assert me_of({}, "https://x").organization is None


def test_a_key_that_never_expires_reads_as_one(fake):
    me = gf.whoami()
    assert me.key.name == "notebook-maya-mbp" and me.key.expires is None
    assert me.token_expires is None and me.key.state == "active"
    assert me.trains and me.limits.snapshot_rows == fake.limits["snapshot_rows"]


def test_an_interrupted_login_asks_for_a_key(fake, env, monkeypatch, capsys):
    env.delenv("GF_API_KEY")

    def interrupted(_):
        raise KeyboardInterrupt

    monkeypatch.setattr(client.time, "sleep", interrupted)
    asked = []
    monkeypatch.setattr(
        client.getpass, "getpass", lambda prompt: asked.append(prompt) or TOKEN
    )
    me = gf.login(project="acme")
    assert asked == ["Paste an API key instead: "]
    assert me.project == "acme" and not _auth.SESSION.minted
    gf.logout()
    assert not fake.calls_to("POST", "/v1/auth/logout")


def test_login_with_a_key_skips_the_flow(fake, env, capsys):
    env.delenv("GF_API_KEY")
    gf.login(key=TOKEN)
    assert not fake.calls_to("POST", "/v1/device-logins")
    assert gf.contexts.list() == []
    assert capsys.readouterr().out == "Logged in as maya@acme.com, project acme.\n"


def test_a_closed_client_refuses_calls(fake):
    c = gf.Client()
    c.close()
    with pytest.raises(gf.InvalidInput):
        c.contexts.list()
    assert repr(c).startswith("Client(url='http://127.0.0.1:")


def test_the_edges_413_page_reads_as_a_body_past_32_mib_with_where_to_upload():
    # Cloud Run refuses a body past 32 MiB with an HTML page the service
    # never saw: the SDK says it as the service would, and how to send it.
    page = b"<html><body>Error: Request Entity Too Large</body></html>"
    google = {"content-type": "text/html", "server": "Google Frontend"}
    with pytest.raises(gf.CapacityExceeded) as refused:
        _http.interpret(413, google, page, "r-1", 40 << 20)
    error = refused.value
    assert error.message == "a request body is at most 32 MiB; this one is 40.0 MiB"
    assert (error.limit, error.actual, error.unit, error.reason) == (
        _http.MAX_BODY_BYTES,
        40 << 20,
        "bytes",
        "body_too_large",
    )
    assert error.upload_route == "POST /v1/contexts"
    assert error.hint == (
        'upload the table with `gf.contexts.create("NAME", data=...)`, then predict '
        "with it by name; or send fewer rows a call"
    )
    # A proxy's own 413 says so, with the size it was given and no limit of
    # the service's it never reached.
    with pytest.raises(gf.CapacityExceeded) as proxied:
        _http.interpret(413, {"content-type": "text/html"}, page, "r-1", 12 << 20)
    assert proxied.value.message == (
        "a proxy between this client and the service refused a request body of "
        "12.0 MiB (413), before the service saw it"
    )
    assert proxied.value.limit is None and proxied.value.actual == 12 << 20
    # The service's own 413 is read as it says.
    sent = (
        b'{"error":{"code":"CapacityExceeded","message":"the request body is 2 MiB"}}'
    )
    with pytest.raises(gf.CapacityExceeded) as own:
        _http.interpret(413, {"content-type": "application/json"}, sent, "r-2")
    assert own.value.message == "the request body is 2 MiB"


# The headers of staging's own 413 for a 33 MiB body, as observed: Cloud
# Run's `run.app` URL, and the load balancer in front of it.
RUN_APP_413 = {"content-type": "text/html; charset=UTF-8", "server": "Google Frontend"}
LOAD_BALANCER_413 = RUN_APP_413 | {"via": "1.1 google"}


@pytest.mark.parametrize(
    "headers",
    [RUN_APP_413, LOAD_BALANCER_413, {"content-type": "text/html", "server": "gfe"}],
    ids=["run.app", "load balancer", "gfe"],
)
def test_the_front_ends_413_is_known_by_its_headers(headers):
    with pytest.raises(gf.CapacityExceeded) as refused:
        _http.interpret(413, headers, b"<html>Request Entity Too Large</html>", "r-1")
    assert refused.value.limit == _http.MAX_BODY_BYTES


def test_a_body_past_32_mib_is_refused_before_it_is_sent(fake):
    connection = gf.Client(project="acme")._connection
    large = _http.Request(
        "POST", "/snapshots", scoped=False, body=b"x" * (_http.MAX_BODY_BYTES + 1)
    )
    with pytest.raises(gf.CapacityExceeded) as refused:
        connection.prepare(large, "r-big")
    assert refused.value.actual == _http.MAX_BODY_BYTES + 1
    assert (
        refused.value.message
        == "a request body is at most 32 MiB; this one is 32.0 MiB"
    )
    assert refused.value.upload_route == "POST /v1/contexts"
    # A server whose routes name the project is told where under it.
    connection.project_paths = True
    with pytest.raises(gf.CapacityExceeded) as refused:
        connection.prepare(large, "r-big")
    assert refused.value.upload_route == "POST /v1/projects/acme/contexts"
    # A signed upload URL takes chunks of any size: it is not the service's.
    chunk = _http.Request(
        "PUT", "", url="https://storage.example/upload", envelope=False,
        body=b"x" * (_http.MAX_BODY_BYTES + 1),
    )  # fmt: skip
    assert connection.prepare(chunk, "r-chunk")[3] is not None
