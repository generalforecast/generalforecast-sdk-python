# SPDX-FileCopyrightText: General Forecast, Inc.
# SPDX-License-Identifier: MIT

"""`Client`, `AsyncClient`, the module's default client, and login.

A client resolves its server, credential and project once (see
`generalforecast._auth`), sends every request with `X-GF-Origin`, and runs
the operations in `generalforecast._ops`: `Client` in the calling thread,
`AsyncClient` on an event loop. While a call waits it shows one updating
line on stderr, by default only in a notebook or on a terminal.
"""

from __future__ import annotations

import asyncio
import getpass
import sys
import threading
import time
from collections.abc import AsyncIterator, Callable, Iterator
from typing import Any, Protocol, Self

from generalforecast import _auth, _http, _ops, _origin
from generalforecast.errors import Error, InvalidInput, NotFound, Timeout, Unauthorized
from generalforecast.types import Me, Plan

__all__ = ["AsyncClient", "Client", "login", "logout", "plan", "whoami"]


class Progress(Protocol):
    """What shows an operation's progress: its `Say` steps, and the steps it reaches.

    A client's own is `_Line`; the CLI puts one in its place that prints a
    line for each step reached.
    """

    def start(self) -> None:
        """An operation starts."""

    def say(self, step: _ops.Say) -> None:
        """Shows a step's text, or clears the line for None."""

    def reached(self, value: Any) -> None:
        """A step of the operation is done."""

    def clear(self) -> None:
        """The operation ended."""


class _Line:
    """One progress line on stderr, redrawn in place, with the time waited."""

    def __init__(self, enabled: bool) -> None:
        self.enabled = enabled
        self.shown = 0
        self.started = time.monotonic()

    def start(self) -> None:
        self.started = time.monotonic()

    def say(self, step: _ops.Say) -> None:
        if not self.enabled:
            return
        if step.text is None:
            self.clear()
            return
        text = step.text
        waited = time.monotonic() - self.started
        if waited >= 1:
            from generalforecast.term import duration

            text = f"{text}  {duration(waited)}"
        pad = " " * max(0, self.shown - len(text))
        sys.stderr.write(f"\r{text}{pad}")
        sys.stderr.flush()
        self.shown = len(text)

    def reached(self, value: Any) -> None:
        pass

    def clear(self) -> None:
        if self.enabled and self.shown:
            sys.stderr.write("\r" + " " * self.shown + "\r")
            sys.stderr.flush()
        self.shown = 0


def _not_logged_in() -> Unauthorized:
    return Unauthorized(
        "not logged in",
        hint="run gf.login(), or set GF_API_KEY for unattended use",
    )


class _Base:
    """What both clients share: the resolved connection and what they remember."""

    def __init__(
        self,
        *,
        api_key: str | None,
        project: str | None,
        url: str | None,
        timeout: float,
        retries: int,
        progress: bool | None,
        trust_env: bool,
        origin: str | None,
    ) -> None:
        if (
            isinstance(timeout, bool)
            or not isinstance(timeout, (int, float))
            or timeout <= 0
        ):
            raise InvalidInput(
                "timeout is a positive number of seconds", param="timeout"
            )
        if isinstance(retries, bool) or not isinstance(retries, int) or retries < 0:
            raise InvalidInput("retries is a whole number, 0 or more", param="retries")
        resolved = _auth.resolve(api_key, project, url)
        from generalforecast import __version__

        self._connection = _http.Connection(
            url=resolved.url,
            token=resolved.token,
            project=resolved.project,
            origin=origin or _origin.detect().header(),
            timeout=float(timeout),
            retries=retries,
            trust_env=trust_env,
            user_agent=f"generalforecast-python/{__version__}",
        )
        self.credential_source = resolved.source
        self._line: Progress = _Line(
            _origin.interactive() if progress is None else progress
        )
        self._state = _ops.State(
            where=lambda: f"{self._connection.url} {self._connection.project or ''}"
        )
        # The key's own project, as an auth status last said it.
        self._key_project: str | None = None
        self._sleep: Callable[[float], Any] = time.sleep
        # The keys runs hold against each other (`_ops.Exclusive`), such as a
        # context while a version of it uploads.
        self._locks: dict[str, Any] = {}
        self._locks_lock = threading.Lock()

    def __deepcopy__(self, memo: dict[int, Any]) -> Self:
        """The client itself: a connection is shared, so scikit-learn's `clone` keeps it."""
        return self

    @property
    def url(self) -> str:
        """The server this client talks to."""
        return self._connection.url

    @property
    def project(self) -> str | None:
        """The project named, else the key's once an auth status has said it.

        A key implies its own project, so None until then is no error:
        requests go without one and the service takes the key's.
        """
        return self._connection.project or self._key_project

    def _check(self, request: _http.Request) -> bool:
        """Whether the key's project must be learned before sending.

        Only a route that names its project in its path, on a server that
        has no other form (`gf serve`), needs one before it is sent.
        """
        if request.url is not None or (not request.envelope and not request.scoped):
            return False
        if not self._connection.token:
            raise _not_logged_in()
        return self._needs_project(request)

    def _needs_project(self, request: _http.Request) -> bool:
        connection = self._connection
        return request.scoped and connection.project_paths and not connection.project

    def _learned(self, reply: _http.Reply) -> None:
        """Keeps what an auth status says: the sizes the service takes data in, and the key's project."""
        me = _ops.me_of(reply.result or {}, self._connection.url)
        self._state.limits = me.limits
        self._key_project = me.project or self._key_project

    def _scoped(self, reply: _http.Reply | None) -> None:
        """Names the key's project, from its auth status, in routes that name one in their path.

        `reply` is None from a server that answers no auth status, as
        `gf serve` does, whose routes then take a project named.
        """
        if reply is not None:
            self._learned(reply)
        self._connection.project = self._connection.project or self._key_project
        if not self._connection.project:
            raise _http.no_project()


class Client(_Base):
    """A connection to General Forecast; its resources make every call.

    Credentials resolve in order: `api_key=`, `gf.login()` in this process,
    `GF_API_KEY`, then the credentials file `gf login` writes. A key
    implies its own organization and project, so neither need be named:
    `project=` is deprecated, and it or `GF_PROJECT` names a project only
    for a `gf serve` server, whose routes take one, or to have the service
    check it is the key's. `GF_URL` overrides the server. Requests honour
    `HTTPS_PROXY` and the system CA bundle unless `trust_env=False`. A
    refusal is sent again, up to `retries` times, if and only if it carries
    `Retry-After`, which the service sends on its capacity answers (busy,
    starting, rate limited); a lost connection is tried again only for a
    request that may run twice. A prediction part whose final answer is a
    503 or 504 is sent again under its request id, which the service
    attaches to the part still running. Use it as a context manager, or
    call `close`.
    """

    def __init__(
        self,
        *,
        api_key: str | None = None,
        project: str | None = None,
        url: str | None = None,
        timeout: float = 40.0,
        retries: int = 3,
        progress: bool | None = None,
        trust_env: bool = True,
        origin: str | None = None,
    ) -> None:
        """Resolves the connection; nothing is sent until a resource is called."""
        super().__init__(
            api_key=api_key,
            project=project,
            url=url,
            timeout=timeout,
            retries=retries,
            progress=progress,
            trust_env=trust_env,
            origin=origin,
        )
        from generalforecast import resources

        self._transport = _http.Transport(self._connection)
        self.contexts = resources.Contexts(self)
        self.experiments = resources.Experiments(self)
        self.predictors = resources.Predictors(self)
        self.sources = resources.Sources(self)
        self.keys = resources.Keys(self)
        self.models = resources.Models(self)
        self.snapshots = resources.Snapshots(self)
        self.runs = resources.Runs(self)

    def __enter__(self) -> Self:
        """Returns the client."""
        return self

    def __exit__(self, *_: object) -> None:
        """Closes the client."""
        self.close()

    def close(self) -> None:
        """Closes the connection pool; later calls raise `InvalidInput`."""
        self._transport.close()

    def __repr__(self) -> str:
        """The server and project."""
        return f"Client(url={self.url!r}, project={self.project!r})"

    def plan(self) -> Plan:
        """The organization's plan, its limits with what is used of them, and this month's spend in dollars.

        Raises:
            NotFound: From a server from before plans.
        """
        return self._run(_ops.organization_plan())

    def _status(self) -> _http.Reply | None:
        try:
            return self._transport.send(_http.auth_status())
        except NotFound:
            return None

    def _send(self, request: _http.Request) -> _http.Reply:
        if self._check(request):
            self._scoped(self._status())
        try:
            reply = self._transport.send(request)
        except NotFound as error:
            if not self._connection.fall_back(request, error):
                raise
            if self._needs_project(request):
                self._scoped(self._status())
            reply = self._transport.send(request)
        if request.path == _http.AUTH_STATUS:
            self._learned(reply)
        return reply

    def _hold(self, step: _ops.Exclusive, held: list[str]) -> None:
        """Takes or lets go of a key for one run; another thread's run waits for it."""
        with self._locks_lock:
            lock = self._locks.setdefault(step.key, threading.Lock())
        if step.release:
            if step.key in held:
                held.remove(step.key)
                lock.release()
        elif step.key not in held:
            lock.acquire()
            held.append(step.key)

    def _step(self, step: Any, held: list[str] | None = None) -> Any:
        if isinstance(step, _http.Request):
            return self._send(step)
        if isinstance(step, _ops.Parallel):
            import concurrent.futures

            workers = min(max(1, step.concurrency), max(1, len(step.requests)))
            with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
                return list(
                    pool.map(
                        lambda item: self._send(item() if callable(item) else item),
                        step.requests,
                    )
                )
        if isinstance(step, _ops.Exclusive):
            self._hold(step, held if held is not None else [])
        elif isinstance(step, _ops.Sleep):
            self._sleep(step.seconds)
        elif isinstance(step, _ops.Say):
            self._line.say(step)
        elif isinstance(step, _ops.Reached):
            self._line.reached(step.value)
        elif isinstance(step, _ops.Notify):
            step.callback(step.value)
        else:
            raise TypeError(f"unknown step {step!r}")
        return None

    def _run(self, op: _ops.Op) -> Any:
        """Runs an operation to its result."""
        self._line.start()
        held: list[str] = []
        try:
            step = next(op)
            while True:
                if isinstance(step, _ops.Emit):
                    raise TypeError("an iterating operation needs _iterate")
                try:
                    result = self._step(step, held)
                except Error as error:
                    step = op.throw(error)
                    continue
                step = op.send(result)
        except StopIteration as stop:
            return stop.value
        finally:
            self._let_go(held)
            self._line.clear()

    def _let_go(self, held: list[str]) -> None:
        for key in list(held):
            self._hold(_ops.Exclusive(key, release=True), held)

    def _iterate(self, op: _ops.Op) -> Iterator[Any]:
        """Runs an operation, yielding each item it emits."""
        held: list[str] = []
        try:
            step = next(op)
            while True:
                if isinstance(step, _ops.Emit):
                    yield step.item
                    step = op.send(None)
                    continue
                try:
                    result = self._step(step, held)
                except Error as error:
                    step = op.throw(error)
                    continue
                step = op.send(result)
        except StopIteration:
            return
        finally:
            self._let_go(held)
            self._line.clear()


class AsyncClient(_Base):
    """`Client` for asyncio: the same resources, every method `async`."""

    def __init__(
        self,
        *,
        api_key: str | None = None,
        project: str | None = None,
        url: str | None = None,
        timeout: float = 40.0,
        retries: int = 3,
        progress: bool | None = None,
        trust_env: bool = True,
        origin: str | None = None,
    ) -> None:
        """Resolves the connection; nothing is sent until a resource is awaited."""
        super().__init__(
            api_key=api_key,
            project=project,
            url=url,
            timeout=timeout,
            retries=retries,
            progress=progress,
            trust_env=trust_env,
            origin=origin,
        )
        from generalforecast import resources

        self._transport = _http.AsyncTransport(self._connection)
        self._sleep = asyncio.sleep
        self.contexts = resources.AsyncContexts(self)
        self.experiments = resources.AsyncExperiments(self)
        self.predictors = resources.AsyncPredictors(self)
        self.sources = resources.AsyncSources(self)
        self.keys = resources.AsyncKeys(self)
        self.models = resources.AsyncModels(self)
        self.snapshots = resources.AsyncSnapshots(self)
        self.runs = resources.AsyncRuns(self)

    async def __aenter__(self) -> Self:
        """Returns the client."""
        return self

    async def __aexit__(self, *_: object) -> None:
        """Closes the client."""
        await self.close()

    async def close(self) -> None:
        """Closes the connection pool."""
        await self._transport.close()

    def __repr__(self) -> str:
        """The server and project."""
        return f"AsyncClient(url={self.url!r}, project={self.project!r})"

    async def plan(self) -> Plan:
        """See `Client.plan`."""
        return await self._run(_ops.organization_plan())

    async def _status(self) -> _http.Reply | None:
        try:
            return await self._transport.send(_http.auth_status())
        except NotFound:
            return None

    async def _send(self, request: _http.Request) -> _http.Reply:
        if self._check(request):
            self._scoped(await self._status())
        try:
            reply = await self._transport.send(request)
        except NotFound as error:
            if not self._connection.fall_back(request, error):
                raise
            if self._needs_project(request):
                self._scoped(await self._status())
            reply = await self._transport.send(request)
        if request.path == _http.AUTH_STATUS:
            self._learned(reply)
        return reply

    async def _hold(self, step: _ops.Exclusive, held: list[str]) -> None:
        """Takes or lets go of a key for one run; another task's run waits for it."""
        if step.key not in self._locks:
            self._locks[step.key] = asyncio.Lock()
        lock = self._locks[step.key]
        if step.release:
            if step.key in held:
                held.remove(step.key)
                lock.release()
        elif step.key not in held:
            await lock.acquire()
            held.append(step.key)

    def _let_go(self, held: list[str]) -> None:
        for key in list(held):
            held.remove(key)
            self._locks[key].release()

    async def _step(self, step: Any, held: list[str] | None = None) -> Any:
        if isinstance(step, _http.Request):
            return await self._send(step)
        if isinstance(step, _ops.Parallel):
            sem = asyncio.Semaphore(max(1, step.concurrency))

            async def _run_one(item: Any) -> Any:
                async with sem:
                    req = item() if callable(item) else item
                    return await self._send(req)

            tasks = [asyncio.create_task(_run_one(r)) for r in step.requests]
            try:
                return list(await asyncio.gather(*tasks))
            except BaseException:
                for task in tasks:
                    if not task.done():
                        task.cancel()
                await asyncio.gather(*tasks, return_exceptions=True)
                raise
        if isinstance(step, _ops.Exclusive):
            await self._hold(step, held if held is not None else [])
        elif isinstance(step, _ops.Sleep):
            await self._sleep(step.seconds)
        elif isinstance(step, _ops.Say):
            self._line.say(step)
        elif isinstance(step, _ops.Reached):
            self._line.reached(step.value)
        elif isinstance(step, _ops.Notify):
            outcome = step.callback(step.value)
            if asyncio.iscoroutine(outcome):
                await outcome
        else:
            raise TypeError(f"unknown step {step!r}")
        return None

    async def _run(self, op: _ops.Op) -> Any:
        """Runs an operation to its result."""
        self._line.start()
        held: list[str] = []
        try:
            step = next(op)
            while True:
                try:
                    result = await self._step(step, held)
                except Error as error:
                    step = op.throw(error)
                    continue
                step = op.send(result)
        except StopIteration as stop:
            return stop.value
        finally:
            self._let_go(held)
            self._line.clear()

    async def _iterate(self, op: _ops.Op) -> AsyncIterator[Any]:
        """Runs an operation, yielding each item it emits."""
        held: list[str] = []
        try:
            step = next(op)
            while True:
                if isinstance(step, _ops.Emit):
                    yield step.item
                    step = op.send(None)
                    continue
                try:
                    result = await self._step(step, held)
                except Error as error:
                    step = op.throw(error)
                    continue
                step = op.send(result)
        except StopIteration:
            return
        finally:
            self._let_go(held)
            self._line.clear()


_LOCK = threading.Lock()
_DEFAULT: Client | None = None


def default() -> Client:
    """The module's client, built on first use."""
    global _DEFAULT
    with _LOCK:
        if _DEFAULT is None:
            _DEFAULT = Client()
        return _DEFAULT


def reset() -> None:
    """Closes the module's client, so the next use resolves credentials again."""
    global _DEFAULT
    with _LOCK:
        if _DEFAULT is not None:
            _DEFAULT.close()
        _DEFAULT = None


def _drive(
    transport: _http.Transport,
    op: _ops.Op,
    *,
    say: Callable[[_ops.Say], Any] = lambda step: None,
    reached: Callable[[Any], Any] = lambda value: None,
) -> Any:
    """Runs an operation with no client: its requests and sleeps, `say` and `reached` for its steps."""
    try:
        step = next(op)
        while True:
            result = None
            try:
                if isinstance(step, _http.Request):
                    result = transport.send(step)
                elif isinstance(step, _ops.Parallel):
                    import concurrent.futures

                    workers = min(max(1, step.concurrency), max(1, len(step.requests)))
                    with concurrent.futures.ThreadPoolExecutor(
                        max_workers=workers
                    ) as pool:
                        result = list(
                            pool.map(
                                lambda item: transport.send(
                                    item() if callable(item) else item
                                ),
                                step.requests,
                            )
                        )
                elif isinstance(step, _ops.Sleep):
                    time.sleep(step.seconds)
                elif isinstance(step, _ops.Say):
                    say(step)
                elif isinstance(step, _ops.Reached):
                    reached(step.value)
            except Error as error:
                step = op.throw(error)
                continue
            step = op.send(result)
    except StopIteration as stop:
        return stop.value


def connection(
    server: str, token: str | None, project: str | None, origin: str | None = None
) -> _http.Connection:
    from generalforecast import __version__

    return _http.Connection(
        url=server,
        token=token,
        project=project,
        origin=origin or _origin.detect().header(),
        user_agent=f"generalforecast-python/{__version__}",
    )


def login(
    *, project: str | None = None, key: str | None = None, url: str | None = None
) -> Me:
    """Logs this process in, holding the credential in memory only.

    Without `key`, runs the device flow: prints a link and a code to
    approve in a signed-in browser, waits, and keeps a token that lasts 12
    hours. If the wait is interrupted or the code expires, asks for an API
    key instead. Nothing is written to disk. The token acts in the project
    of the organization approved in the browser; `project` is deprecated.

    Raises:
        Unauthorized: When the login is denied or the key is refused.
    """
    import os

    server = _http.server(url or os.environ.get(_auth.URL_ENV) or _http.DEFAULT_URL)
    expires: Any = None
    minted = False
    if key is None:
        transport = _http.Transport(connection(server, None, None))
        try:
            granted = _drive(
                transport,
                _ops.device_login("notebook"),
                reached=lambda grant: print(
                    f"Open {grant['verification_uri']} and enter the code "
                    f"{grant['user_code']}"
                ),
            )
            key = str(granted.get("access_token") or "")
            expires = granted.get("expires_at")
            project = project or granted.get("project")
            minted = True
        except (KeyboardInterrupt, Timeout):
            print()
            key = getpass.getpass("Paste an API key instead: ").strip()
        finally:
            transport.close()
    if not key:
        raise Unauthorized(
            "no key was given", hint="run gf.login() again, or pass key="
        )
    transport = _http.Transport(connection(server, key, project))
    try:
        me = _drive(transport, _ops.whoami(server))
    finally:
        transport.close()
    if expires is not None:
        from dataclasses import replace

        from generalforecast.types import instant

        me = replace(me, token_expires=instant(expires))
    project = project or me.project
    if project != me.project:
        from dataclasses import replace

        me = replace(me, project=project, url=f"{server}/?project={project}")
    _auth.SESSION = _auth.Session(
        server, key, project, me.email, me.token_expires, minted
    )
    reset()
    line = f"Logged in as {me.email or 'this key'}, project {project}."
    if me.token_expires is not None:
        holder = "notebook" if _origin.detect().surface == "notebook" else "session"
        until = me.token_expires.astimezone().strftime("%H:%M")
        line += f" This {holder} holds a token until {until}."
    print(line)
    return me


def logout() -> None:
    """Forgets this process's login; a token `gf.login()` minted is revoked too.

    Raises:
        Error: When the service did not revoke the token, which stays valid
            until it expires; the login is forgotten all the same.
    """
    session = _auth.SESSION
    _auth.SESSION = None
    reset()
    if session is None or not session.minted:
        return
    transport = _http.Transport(connection(session.url, session.token, session.project))
    try:
        transport.send(_http.auth_logout())
    finally:
        transport.close()


def whoami() -> Me:
    """Who the module's client acts for."""
    client = default()
    return client._run(_ops.whoami(client.url))


def plan() -> Plan:
    """The module's client's organization's plan and this month's spend; see `Client.plan`."""
    return default().plan()
