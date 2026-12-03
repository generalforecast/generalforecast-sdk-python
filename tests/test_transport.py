# SPDX-FileCopyrightText: General Forecast, Inc.
# SPDX-License-Identifier: MIT

"""The retry policy: what is sent again, after how long, and for how long in all."""

import email.utils
import time

import httpx
import pyarrow as pa
import pytest

import generalforecast as gf
from generalforecast import _http


class Wire:
    """An httpx client that answers from a script: an exception to raise, or a reply."""

    def __init__(self, *script):
        self.script = list(script)
        self.sent = []

    def request(self, method, url, headers=None, content=None, params=None):
        self.sent.append((method, url, dict(headers or {}), content))
        step = self.script.pop(0)
        if isinstance(step, Exception):
            raise step
        return step

    def close(self):
        pass


def ok(**headers):
    return httpx.Response(200, json={"result": {}}, headers=headers)


def transport(*script, retries=8):
    connection = _http.Connection(
        "http://127.0.0.1:9", "gf_x", "acme", "test", retries=retries
    )
    sending = _http.Transport(connection)
    sending._client.close()
    sending._client = Wire(*script)
    slept = []
    sending.sleep = slept.append
    return sending, slept


def test_a_connect_that_never_left_is_retried_even_for_a_write():
    sending, slept = transport(httpx.ConnectError("refused"), ok())
    sending.send(_http.keys_create({"name": "ci"}))
    assert len(sending._client.sent) == 2 and len(slept) == 1


def test_a_write_that_may_have_landed_is_retried_only_where_the_plane_replays_it():
    lost = httpx.ReadError("connection reset")
    sending, _ = transport(lost)
    with pytest.raises(gf.Unavailable) as error:
        sending.send(_http.keys_create({"name": "ci"}))
    assert error.value.message == "lost the connection to 127.0.0.1:9"
    assert error.value.note == "connection reset"
    assert len(sending._client.sent) == 1
    # contexts.create is replayed by request id on every plane, so it may go again.
    sending, _ = transport(lost, ok())
    sending.send(_http.contexts_create({"name": "adult", "kind": "snapshot"}))
    first, second = sending._client.sent
    assert first[2]["X-GF-Request-ID"] == second[2]["X-GF-Request-ID"]
    assert first[3] == second[3]


def test_every_write_is_retried_once_the_plane_says_it_replays_every_write():
    sending, _ = transport(
        ok(**{"X-GF-Replay": "request-id"}),
        httpx.Response(502, text="bad gateway"),
        ok(),
    )
    sending.send(_http.keys_list())
    sending.send(_http.keys_create({"name": "ci"}))
    assert len(sending._client.sent) == 3
    # A plane rolled back to one without the replay says so in its next reply.
    sending, _ = transport(
        ok(**{"X-GF-Replay": "request-id"}),
        ok(),
        httpx.Response(502, text="bad gateway"),
    )
    sending.send(_http.keys_list())
    sending.send(_http.keys_list())
    with pytest.raises(gf.Unavailable):
        sending.send(_http.keys_create({"name": "ci"}))


def test_retries_wait_tens_of_seconds_in_all_then_give_up():
    busy = [httpx.Response(503, text="") for _ in range(100)]
    sending, slept = transport(*busy, retries=100)
    with pytest.raises(gf.Unavailable):
        sending.send(_http.contexts_list())
    assert sum(slept) == pytest.approx(_http.RETRY_SECONDS)
    assert 20 <= _http.RETRY_SECONDS <= 120
    assert max(slept) <= _http.RETRY_MOST
    # The default retries ride out a typical restart rather than 3.5 seconds.
    sending, slept = transport(*busy)
    with pytest.raises(gf.Unavailable):
        sending.send(_http.contexts_list())
    assert len(slept) == 8 and sum(slept) > 20


def test_retry_after_is_honoured_in_seconds_or_as_a_date():
    when = email.utils.formatdate(time.time() + 12, usegmt=True)
    sending, slept = transport(
        httpx.Response(503, headers={"Retry-After": "3"}),
        httpx.Response(503, headers={"Retry-After": when}),
        httpx.Response(503, headers={"Retry-After": "3600"}),
        ok(),
    )
    sending.send(_http.contexts_list())
    assert slept[0] == 3
    assert 10 < slept[1] <= 12
    # Retry-After is held to MAX_RETRY_AFTER, and every wait to the budget left.
    assert slept[2] == pytest.approx(_http.RETRY_SECONDS - slept[0] - slept[1])


def test_a_reply_this_client_cannot_read_is_an_internal_error_with_its_request_id():
    garbled = httpx.Response(
        200, content=b"garbage", headers={"Content-Type": _http.ARROW}
    )
    sending, _ = transport(garbled)
    with pytest.raises(gf.Internal) as error:
        sending.send(_http.predict({}, pa.table({"a": [1]})))
    assert error.value.message == "the service sent a reply this client cannot read"
    assert error.value.request_id and error.value.request_id.startswith("r-")
    assert error.value.note.startswith("ArrowInvalid")
    assert not error.value.recoverable


def test_the_fake_retries_a_write_it_replays(fake):
    fake.fail["keys_create"] = 1
    with pytest.raises(gf.Unavailable):
        gf.keys.create("ci")
    fake.replays = True
    gf.contexts.list()
    fake.fail["keys_create"] = 1
    gf.keys.create("ci")
    tries = fake.calls_to("POST", r".*/keys")[-2:]
    assert tries[0].envelope["request_id"] == tries[1].envelope["request_id"]
