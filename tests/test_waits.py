# SPDX-FileCopyrightText: General Forecast, Inc.
# SPDX-License-Identifier: MIT

"""Every wait has a deadline, notices work that stopped moving, and rides out an outage.

The operations run here with no service and no client: a driver answers
each request from a script and moves a virtual clock by each sleep, so an
hour's wait takes no time.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pytest

import generalforecast as gf
from generalforecast import _http, _ops

# Seconds the clock moves for each request sent.
REQUEST_SECONDS = 0.2


class Driver:
    """Runs an operation, answering its requests with `answer` and moving the clock by its sleeps."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, answer: Callable[..., Any]):
        self.now = 0.0
        self.answer = answer
        self.sent: list[_http.Request] = []
        self.said: list[str] = []
        monkeypatch.setattr(_ops, "clock", lambda: self.now)

    def run(self, op: _ops.Op) -> Any:
        step = next(op)
        while True:
            try:
                if isinstance(step, _http.Request):
                    self.sent.append(step)
                    self.now += REQUEST_SECONDS
                    answer = self.answer(step, self)
                    if isinstance(answer, gf.Error):
                        step = op.throw(answer)
                        continue
                    step = op.send(answer)
                elif isinstance(step, _ops.Sleep):
                    self.now += step.seconds
                    step = op.send(None)
                else:
                    if isinstance(step, _ops.Say) and step.text:
                        self.said.append(step.text)
                    step = op.send(None)
            except StopIteration as stop:
                return stop.value


def reply(result: Any, status: int = 200, **headers: str) -> _http.Reply:
    return _http.Reply(status, result, headers, request_id="r-poll")


def context(state: str, **more: Any) -> dict[str, Any]:
    return {"name": "adult", "state": state, "version": 2, **more}


def busy() -> gf.Unavailable:
    return gf.Unavailable("the service is busy", status=503, request_id="r-busy")


def test_an_upload_stuck_in_uploading_says_the_service_may_be_stuck(monkeypatch):
    driver = Driver(monkeypatch, lambda request, _: reply(context("uploading")))
    with pytest.raises(gf.Timeout) as error:
        driver.run(_ops.context_refresh("adult"))
    assert error.value.message == (
        "context adult has been uploading for 15m; the service may be stuck"
    )
    assert error.value.request_id == "r-poll"
    assert error.value.hint.startswith("gf.contexts.get('adult') shows its state")
    assert _ops.UPLOAD_STALL <= driver.now < _ops.UPLOAD_STALL + 10


def test_a_wait_has_a_deadline_when_the_caller_gives_none(monkeypatch):
    # An import that keeps reading rows is moving, so only the deadline ends it.
    def answer(request, driver):
        return reply(context("importing", rows=int(driver.now)))

    driver = Driver(monkeypatch, answer)
    with pytest.raises(gf.Timeout) as error:
        driver.run(_ops.context_refresh("adult"))
    assert error.value.message == "context adult is still importing after 30m"
    assert error.value.recoverable
    assert _ops.UPLOAD_TIMEOUT <= driver.now < _ops.UPLOAD_TIMEOUT + 10
    # The caller's timeout, in seconds or as a duration, comes first.
    for timeout in (60, "1m"):
        driver.now = 0.0
        with pytest.raises(gf.Timeout) as error:
            driver.run(_ops.context_refresh("adult", timeout=timeout))
        assert error.value.message == "context adult is still importing after 1m"


def test_a_wait_rides_out_an_outage_and_says_so(monkeypatch):
    polls = iter(
        [busy(), gf.Internal("boom", status=500), busy(), reply(context("ready"))]
    )

    def answer(request, driver):
        if request.method == "POST":
            return reply(context("importing"))
        return next(polls)

    driver = Driver(monkeypatch, answer)
    found = driver.run(_ops.context_refresh("adult"))
    assert found.state == "ready"
    assert "Verifying adult  the service is not answering, retrying" in driver.said


def test_an_outage_past_its_budget_raises_the_failure(monkeypatch):
    def answer(request, driver):
        return reply(context("importing")) if request.method == "POST" else busy()

    driver = Driver(monkeypatch, answer)
    with pytest.raises(gf.Unavailable) as error:
        driver.run(_ops.context_refresh("adult"))
    assert error.value.request_id == "r-busy"
    assert _ops.OUTAGE_SECONDS <= driver.now < _ops.OUTAGE_SECONDS + 10


def test_a_refusal_or_a_failed_run_ends_the_wait_at_once(monkeypatch):
    driver = Driver(monkeypatch, lambda request, _: gf.NotFound("no experiment"))
    with pytest.raises(gf.NotFound):
        driver.run(_ops.experiment_wait("adult-income"))
    assert len(driver.sent) == 1
    # A run that failed with the engine's Internal error is not an outage.
    failed = {"code": "Internal", "message": "the engine crashed"}
    run = {"number": 1, "state": "failed", "error": failed}
    driver = Driver(monkeypatch, lambda request, _: reply({"name": "x", "run": run}))
    with pytest.raises(gf.Error) as error:
        driver.run(_ops.experiment_wait("x"))
    assert error.value.message == "run 1 of x failed" and len(driver.sent) == 1


def test_a_queued_run_may_wait_past_the_stall_but_not_past_the_deadline(monkeypatch):
    run = {"number": 3, "state": "queued", "models": ["a"]}
    driver = Driver(monkeypatch, lambda request, _: reply({"name": "x", "run": run}))
    with pytest.raises(gf.Timeout) as error:
        driver.run(_ops.experiment_wait("x"))
    assert error.value.message == "run 3 of x is still queued after 2h"
    assert error.value.hint == "gf.experiments.wait('x') picks it up again"
    # Running with no model finishing for RUN_STALL is stuck.
    run = {"number": 3, "state": "running", "models": ["a"]}
    driver = Driver(monkeypatch, lambda request, _: reply({"name": "x", "run": run}))
    with pytest.raises(gf.Timeout) as error:
        driver.run(_ops.experiment_wait("x"))
    assert (
        error.value.message
        == "run 3 of x has been running for 30m; the service may be stuck"
    )


def test_a_training_run_that_moves_is_waited_for_until_it_ends(monkeypatch):
    def answer(request, driver):
        if request.path.endswith("/lineage"):
            return reply({"model": "acme/a@ft1", "events": []})
        step = int(driver.now // 600)
        state = "finished" if step >= 30 else "running"
        return reply({"model": "acme/a@ft1", "name": "a", "state": state, "step": step})

    driver = Driver(monkeypatch, answer)
    found = driver.run(_ops.run_wait("a", None, 60.0, None))
    assert found.state == "finished" and driver.now > 5 * 3600


def test_a_device_login_rides_out_an_outage_until_its_code_expires(monkeypatch):
    grant = {"device_code": "d", "user_code": "U", "verification_uri": "https://x",
             "interval": 5, "expires_in": 600}  # fmt: skip
    tokens = iter([gf.InvalidInput("pending", reason="authorization_pending"), busy(),
                   reply({"access_token": "gf_t"})])  # fmt: skip

    def answer(request, driver):
        return reply(grant) if request.path == "/v1/device-logins" else next(tokens)

    driver = Driver(monkeypatch, answer)
    assert driver.run(_ops.device_login("cli")) == {"access_token": "gf_t"}

    def pending(request, driver):
        if request.path == "/v1/device-logins":
            return reply(grant)
        return gf.InvalidInput("pending", reason="authorization_pending")

    driver = Driver(monkeypatch, pending)
    with pytest.raises(gf.Timeout) as error:
        driver.run(_ops.device_login("cli"))
    assert error.value.message == "the login code expired"
    assert 600 <= driver.now < 610


def test_a_prediction_answered_later_is_followed_within_a_deadline(monkeypatch):
    accepted = reply({"id": "p1", "state": "starting"}, 202, location="/predictions/p1")
    driver = Driver(monkeypatch, lambda request, _: accepted)
    request = _http.predict({}, None)
    with pytest.raises(gf.Timeout) as error:
        driver.run(_ops._answered(request, "Predicting", "Predicting"))
    assert error.value.message == "the prediction is still starting after 30m"
