"""SSEClient must not stop streaming silently: failures are retried with
jittered backoff (like the TS SDK), client errors are reported, and a dead
thread can be restarted."""
import asyncio
import threading
import time
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from aiohttp import web
from aiohttp.client_exceptions import ClientResponseError, ServerDisconnectedError

from growthbook.growthbook import SSEClient


def make_client(**kwargs):
    defaults = dict(api_host="https://cdn.example.com", client_key="sdk-key", on_event=MagicMock())
    return SSEClient(**{**defaults, **kwargs})


def response_error(status):
    return ClientResponseError(request_info=MagicMock(), history=(), status=status, message="err")


def fake_session(client, outcomes):
    """Patch target for aiohttp.ClientSession. Each GET takes the next outcome:
    an int status to raise from raise_for_status, an exception to raise from
    get(), or None for a 200 whose stream ends and stops the client."""
    calls = []

    def get(url):
        outcome = outcomes[len(calls)]
        calls.append(outcome)
        if isinstance(outcome, BaseException):
            raise outcome
        response = MagicMock()
        if isinstance(outcome, int):
            response.raise_for_status = MagicMock(side_effect=response_error(outcome))
        return AsyncMock(
            __aenter__=AsyncMock(return_value=response),
            __aexit__=AsyncMock(return_value=False),
        )

    session = AsyncMock()
    session.__aenter__ = AsyncMock(return_value=session)
    session.__aexit__ = AsyncMock(return_value=False)
    session.get = MagicMock(side_effect=get)

    async def stop(response):
        client.is_running = False

    return session, calls, stop


@pytest.fixture(autouse=True)
def no_jitter():
    """Pin the jitter to its lower bound so delays are exact."""
    with patch("growthbook.growthbook.random.random", return_value=0.0):
        yield


async def run_session(client, outcomes, process=None):
    session, calls, stop = fake_session(client, outcomes)
    client.is_running = True
    with patch("aiohttp.ClientSession", return_value=session), \
            patch.object(client, "_process_response", side_effect=process or stop), \
            patch("asyncio.sleep", new=AsyncMock()) as sleep:
        await client._init_session()
    return calls, sleep


def sleeps(sleep):
    return [c.args[0] for c in sleep.await_args_list]


@pytest.mark.asyncio
@pytest.mark.parametrize("status", [429, 500, 502, 503])
async def test_transient_http_status_is_retried(status):
    client = make_client()

    calls, sleep = await run_session(client, [status, None])

    assert len(calls) == 2
    sleep.assert_awaited_once()
    assert not client.is_running


@pytest.mark.asyncio
@pytest.mark.parametrize("status", [401, 403, 404, 408])
async def test_client_error_is_retried_and_says_streaming_is_inactive(status):
    # Like the TS SDK. Stopping would not stick: every new
    # GrowthBook(streaming=True) calls connect() again, without backoff.
    client = make_client()

    with patch("growthbook.growthbook.logger") as log:
        calls, sleep = await run_session(client, [status, None])

    assert len(calls) == 2
    sleep.assert_awaited_once()
    messages = " ".join(str(c) for c in log.error.call_args_list)
    assert "not active" in messages and str(status) in messages


@pytest.mark.asyncio
async def test_repeated_client_errors_back_off():
    client = make_client(reconnect_delay=5)

    _, sleep = await run_session(client, [401, 401, 401, None])

    assert sleeps(sleep) == [5, 10, 20]


@pytest.mark.asyncio
async def test_connect_timeout_is_retried():
    # aiohttp raises asyncio.TimeoutError, which `except TimeoutError` misses
    # before Python 3.11 and used to kill the thread.
    client = make_client()

    calls, _ = await run_session(client, [asyncio.TimeoutError(), None])

    assert len(calls) == 2


@pytest.mark.asyncio
async def test_unexpected_error_is_retried():
    client = make_client()

    calls, _ = await run_session(
        client, [ServerDisconnectedError(), RuntimeError("boom"), None]
    )

    assert len(calls) == 3


@pytest.mark.asyncio
async def test_malformed_stream_is_retried():
    client = make_client()
    session, calls, _ = fake_session(client, [None, None])
    attempts = []

    async def process(response):
        attempts.append(response)
        if len(attempts) == 1:
            b"\xff".decode("utf-8")
        client.is_running = False

    client.is_running = True
    with patch("aiohttp.ClientSession", return_value=session), \
            patch.object(client, "_process_response", side_effect=process), \
            patch("asyncio.sleep", new=AsyncMock()):
        await client._init_session()

    assert len(attempts) == 2


def test_reconnect_delay_doubles_and_is_capped():
    client = make_client(reconnect_delay=5)

    delays = [client._next_reconnect_delay() for _ in range(9)]

    # The base stops at half the 300s ceiling; jitter (pinned to 0 here)
    # spreads the capped retries between 150s and 300s.
    assert delays == [5, 10, 20, 40, 80, 150, 150, 150, 150]


def test_reconnect_delay_cap_never_undercuts_the_base_delay():
    client = make_client(reconnect_delay=600)

    assert client._next_reconnect_delay() == 600


def test_reconnect_delay_is_jittered_within_double_and_capped():
    client = make_client(reconnect_delay=5)

    with patch("growthbook.growthbook.random.random", return_value=0.99):
        delays = [client._next_reconnect_delay() for _ in range(9)]

    assert delays[0] == pytest.approx(9.95)
    assert delays[-1] == pytest.approx(298.5)


def test_capped_retries_keep_their_jitter():
    # Once the backoff tops out, different random values must still give
    # different delays, or a fleet retries in lockstep every 5 minutes.
    client = make_client(reconnect_delay=5)
    client._failures = 20

    capped = []
    for r in (0.0, 0.5, 0.99):
        with patch("growthbook.growthbook.random.random", return_value=r):
            capped.append(client._next_reconnect_delay())

    assert capped == pytest.approx([150, 225, 298.5])
    assert all(d <= SSEClient.MAX_RECONNECT_DELAY for d in capped)


@pytest.mark.asyncio
async def test_backoff_resets_after_a_connection_that_delivered_an_event():
    client = make_client(reconnect_delay=5)
    streams = []

    async def process(response):
        streams.append(response)
        if len(streams) == 1:
            client._received_event = True  # an event arrived, then the server hung up
        else:
            client.is_running = False

    _, sleep = await run_session(client, [503, 503, None, 503, None], process)

    assert sleeps(sleep) == [5, 10, 5, 10]


@pytest.mark.asyncio
async def test_backoff_resets_after_a_long_lived_connection():
    client = make_client(reconnect_delay=5)
    streams = []

    async def process(response):
        streams.append(response)
        if len(streams) == 2:
            client.is_running = False

    with patch.object(SSEClient, "STABLE_CONNECTION_SECONDS", 0):
        _, sleep = await run_session(client, [503, 503, None, None], process)

    assert sleeps(sleep) == [5, 10, 5]


@pytest.mark.asyncio
async def test_stream_closed_without_events_backs_off():
    # A 200 that ends at once used to reconnect immediately, in a tight loop,
    # and a bare 2xx used to reset the backoff.
    client = make_client(reconnect_delay=5)
    streams = []

    async def process(response):
        streams.append(response)
        if len(streams) == 4:
            client.is_running = False

    calls, sleep = await run_session(client, [None, None, 503, None, None], process)

    assert len(calls) == 5
    assert sleeps(sleep) == [5, 10, 20, 40]


def test_dead_thread_releases_is_running_so_connect_can_restart():
    client = make_client()
    started = []

    async def crash():
        started.append(True)
        raise SystemError("unexpected")

    with patch.object(client, "_init_session", side_effect=crash), \
            patch("atexit.register"):
        client.connect()
        client._sse_thread.join(timeout=5)
        assert not client.is_running

        client.connect()
        client._sse_thread.join(timeout=5)

    assert len(started) == 2


def test_connect_registers_the_exit_handler_once():
    client = make_client()

    with patch.object(client, "_run_sse_channel"), \
            patch("atexit.register") as register:
        client.connect()
        client.is_running = False  # the thread died
        client.connect()

    register.assert_called_once_with(client.disconnect)


def test_exiting_thread_only_closes_its_own_loop():
    client = make_client()
    newer_loop = asyncio.new_event_loop()
    crashes = []

    async def replaced_by_a_newer_thread():
        client._loop = newer_loop  # connect() started another thread meanwhile

    previous_hook = threading.excepthook
    threading.excepthook = crashes.append
    try:
        with patch.object(client, "_init_session", side_effect=replaced_by_a_newer_thread):
            old = threading.Thread(target=client._run_sse_channel)
            old.start()
            old.join(timeout=5)
        assert not newer_loop.is_closed()
    finally:
        threading.excepthook = previous_hook
        newer_loop.close()

    assert crashes == []


def test_stale_thread_does_not_clear_a_newer_connection():
    client = make_client()
    client.is_running = True
    client._sse_thread = MagicMock()  # connect() already started another thread

    async def finish():
        return None

    with patch.object(client, "_init_session", side_effect=finish):
        stale = threading.Thread(target=client._run_sse_channel)
        stale.start()
        stale.join(timeout=5)

    assert client.is_running


def test_streaming_recovers_from_a_real_503():
    requests = []
    ready = threading.Event()
    done = threading.Event()
    port = []

    async def handler(request):
        requests.append(request.path)
        if len(requests) == 1:
            return web.Response(status=503)
        resp = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
        await resp.prepare(request)
        await resp.write(b'event: features\ndata: {"features":{}}\n\n')
        while not done.is_set():
            await asyncio.sleep(0.02)
        return resp

    loop = asyncio.new_event_loop()

    def serve():
        asyncio.set_event_loop(loop)
        app = web.Application()
        app.router.add_get("/sub/{key}", handler)
        runner = web.AppRunner(app)
        loop.run_until_complete(runner.setup())
        site = web.TCPSite(runner, "127.0.0.1", 0)
        loop.run_until_complete(site.start())
        port.append(site._server.sockets[0].getsockname()[1])
        ready.set()
        loop.run_forever()
        loop.run_until_complete(runner.cleanup())
        loop.close()

    server = threading.Thread(target=serve, daemon=True)
    server.start()
    assert ready.wait(5)

    events = []
    client = make_client(
        api_host=f"http://127.0.0.1:{port[0]}", on_event=events.append, reconnect_delay=0.05
    )
    try:
        with patch("atexit.register"):
            client.connect()
        deadline = time.time() + 5
        while not events and time.time() < deadline:
            time.sleep(0.02)
    finally:
        client.disconnect(timeout=5)
        done.set()
        loop.call_soon_threadsafe(loop.stop)
        server.join(timeout=5)

    assert len(requests) == 2
    assert events and events[0]["type"] == "features"


def test_disconnect_returns_once_the_session_is_stopped():
    # The loop used to stop as soon as the streaming task ended, leaving the
    # _stop_session() task that disconnect() waits on unfinished, so every
    # disconnect blocked for its whole timeout and then logged a warning.
    client = make_client()
    loop_started = threading.Event()

    async def stream_forever():
        loop_started.set()
        await asyncio.sleep(60)

    with patch.object(client, "_init_session", side_effect=stream_forever), \
            patch("atexit.register"):
        client.connect()
        assert loop_started.wait(5)

        with patch("growthbook.growthbook.logger") as log:
            started = time.monotonic()
            client.disconnect(timeout=3)
            elapsed = time.monotonic() - started

    assert elapsed < 1
    assert not client._sse_thread.is_alive()
    log.warning.assert_not_called()


def test_thread_exits_cleanly_when_disconnect_stops_the_loop_mid_drain():
    # After its own timeout, disconnect() stops the loop. If that lands while
    # the thread is waiting for leftover tasks, the thread must still exit
    # without raising.
    client = make_client()
    draining = threading.Event()
    crashes = []
    cancelled = []

    async def stubborn():
        draining.set()
        try:
            await asyncio.sleep(60)
        except asyncio.CancelledError:
            cancelled.append(True)
            raise

    async def leave_a_task_behind():
        asyncio.get_running_loop().create_task(stubborn())

    previous_hook = threading.excepthook
    threading.excepthook = crashes.append
    try:
        with patch.object(client, "_init_session", side_effect=leave_a_task_behind), \
                patch.object(SSEClient, "DRAIN_TIMEOUT", 30), \
                patch("atexit.register"):
            client.connect()
            assert draining.wait(5)
            client._loop.call_soon_threadsafe(client._loop.stop)
            client._sse_thread.join(timeout=5)
    finally:
        threading.excepthook = previous_hook

    assert not client._sse_thread.is_alive()
    assert crashes == []
    # Leftover tasks are cancelled rather than destroyed while still pending.
    assert cancelled == [True]
