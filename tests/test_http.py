from __future__ import annotations

import threading
from datetime import timedelta

import httpx
import pytest

from pointseries.http import Call, FetchError, HttpClient
from pointseries.ratelimit import RateLimiter, WaitTooLong, Window
from pointseries.retry import RetryPolicy

URL = "https://api.example.org/data"
SECRET = "s3cr3t-key-value"


class Server:
    """A MockTransport handler that plays back a list of answers and records requests."""

    def __init__(self, *answers):
        self.answers = list(answers)
        self.requests: list[httpx.Request] = []
        self.lock = threading.Lock()

    def __call__(self, request: httpx.Request) -> httpx.Response:
        with self.lock:
            self.requests.append(request)
            answer = self.answers.pop(0) if len(self.answers) > 1 else self.answers[0]
        if isinstance(answer, Exception):
            raise answer
        if callable(answer):
            return answer(request)
        return answer


class FakeLimiter:
    def __init__(self, raise_after: int | None = None):
        self.costs: list[float] = []
        self.raise_after = raise_after

    def acquire(self, cost: float = 1.0) -> float:
        if self.raise_after is not None and len(self.costs) >= self.raise_after:
            raise WaitTooLong(999.0, Window(1, timedelta(days=1)))
        self.costs.append(cost)
        return 0.0


def client(server: Server, sleeps: list[float] | None = None) -> HttpClient:
    record = sleeps.append if sleeps is not None else (lambda s: None)
    return HttpClient(transport=httpx.MockTransport(server), sleep=record)


FAST = RetryPolicy(attempts=3, base_delay=0.0, max_delay=1.0)


class TestGet:
    def test_returns_body_unchanged(self):
        body = b'{"a": 1}\n\x00\xff'
        server = Server(httpx.Response(200, content=body))
        with client(server) as http:
            assert http.get(URL) == body

    def test_sends_params_and_secrets(self):
        server = Server(httpx.Response(200, content=b"ok"))
        with client(server) as http:
            http.get(URL, params={"lat": "26.87"}, secret_params={"apikey": SECRET})
        q = server.requests[0].url.params
        assert q["lat"] == "26.87" and q["apikey"] == SECRET

    def test_user_agent(self):
        server = Server(httpx.Response(200, content=b"ok"))
        with client(server) as http:
            http.get(URL)
        assert server.requests[0].headers["user-agent"].startswith("pointseries/")

    def test_retries_then_succeeds(self):
        sleeps: list[float] = []
        server = Server(httpx.Response(503), httpx.Response(502), httpx.Response(200, content=b"ok"))
        with client(server, sleeps) as http:
            assert http.get(URL, policy=FAST) == b"ok"
        assert len(server.requests) == 3
        assert len(sleeps) == 2
        assert all(0.0 <= s <= 1.0 for s in sleeps)

    def test_retries_transport_errors(self):
        server = Server(httpx.ConnectError("refused"), httpx.Response(200, content=b"ok"))
        with client(server) as http:
            assert http.get(URL, policy=FAST) == b"ok"

    def test_attempts_exhausted(self):
        server = Server(httpx.Response(503))
        with client(server) as http:
            with pytest.raises(FetchError) as info:
                http.get(URL, policy=FAST)
        err = info.value
        assert err.status == 503 and err.attempts == 3
        assert "3" in err.reason
        assert len(server.requests) == 3

    def test_timeouts_exhausted_have_no_status(self):
        server = Server(httpx.ReadTimeout("slow"))
        with client(server) as http:
            with pytest.raises(FetchError) as info:
                http.get(URL, policy=FAST)
        assert info.value.status is None and info.value.attempts == 3

    def test_non_retryable_fails_at_once(self):
        server = Server(httpx.Response(404))
        with client(server) as http:
            with pytest.raises(FetchError) as info:
                http.get(URL, policy=FAST)
        assert info.value.status == 404 and info.value.attempts == 1
        assert "404" in info.value.reason
        assert len(server.requests) == 1

    def test_default_policy_is_used(self):
        sleeps: list[float] = []
        server = Server(httpx.Response(500))
        with client(server, sleeps) as http:
            with pytest.raises(FetchError) as info:
                http.get(URL)
        assert info.value.attempts == RetryPolicy().attempts
        assert len(sleeps) == RetryPolicy().attempts - 1

    def test_honours_retry_after(self):
        sleeps: list[float] = []
        server = Server(httpx.Response(429, headers={"Retry-After": "1"}), httpx.Response(200, content=b"ok"))
        with client(server, sleeps) as http:
            assert http.get(URL, policy=FAST) == b"ok"
        assert sleeps == [1.0]

    def test_retry_after_above_max_delay_gives_up(self):
        sleeps: list[float] = []
        server = Server(httpx.Response(429, headers={"Retry-After": "3600"}))
        with client(server, sleeps) as http:
            with pytest.raises(FetchError) as info:
                http.get(URL, policy=FAST)
        assert sleeps == []
        assert info.value.status == 429 and info.value.attempts == 1
        assert "3600" in info.value.reason

    def test_limiter_charged_before_every_try(self):
        server = Server(httpx.Response(503), httpx.Response(200, content=b"ok"))
        lim = FakeLimiter()
        with client(server) as http:
            http.get(URL, policy=FAST, limiter=lim, cost=1.5)
        assert lim.costs == [1.5, 1.5]

    def test_wait_too_long_is_not_wrapped(self):
        server = Server(httpx.Response(200, content=b"ok"))
        with client(server) as http:
            with pytest.raises(WaitTooLong):
                http.get(URL, limiter=FakeLimiter(raise_after=0))
        assert server.requests == []

    def test_works_with_a_real_limiter(self):
        server = Server(httpx.Response(200, content=b"ok"))
        lim = RateLimiter("t", [Window(5, timedelta(minutes=1))])
        with client(server) as http:
            http.get(URL, limiter=lim, cost=2)
        assert list(lim.remaining().values()) == [pytest.approx(3.0)]


class TestSecrets:
    def test_secret_never_in_error(self):
        server = Server(httpx.Response(401))
        with client(server) as http:
            with pytest.raises(FetchError) as info:
                http.get(URL, params={"lat": "1"}, secret_params={"apikey": SECRET})
        err = info.value
        assert SECRET not in str(err)
        assert SECRET not in err.url
        assert "apikey=***" in err.url
        assert "lat=1" in err.url

    def test_fetch_error_fields(self):
        err = FetchError("https://x/?k=***", 500, 5, "5 attempts exhausted")
        assert (err.url, err.status, err.attempts, err.reason) == ("https://x/?k=***", 500, 5, "5 attempts exhausted")
        assert isinstance(err, RuntimeError)
        assert "5 attempts exhausted" in str(err)


class TestGetMany:
    def test_order_and_partial_failure(self):
        def answer(request: httpx.Request) -> httpx.Response:
            n = request.url.params["n"]
            if n == "2":
                return httpx.Response(404)
            return httpx.Response(200, content=n.encode())

        server = Server(answer)
        calls = [Call(URL, params={"n": str(i)}, policy=FAST) for i in range(6)]
        with client(server) as http:
            out = http.get_many(calls, max_workers=3)
        assert out[:2] == [b"0", b"1"]
        assert isinstance(out[2], FetchError)
        assert out[3:] == [b"3", b"4", b"5"]

    def test_wait_too_long_returned(self):
        server = Server(httpx.Response(200, content=b"ok"))
        lim = FakeLimiter(raise_after=1)
        calls = [Call(URL, limiter=lim), Call(URL, limiter=lim)]
        with client(server) as http:
            out = http.get_many(calls, max_workers=1)
        assert out[0] == b"ok"
        assert isinstance(out[1], WaitTooLong)

    def test_empty(self):
        with client(Server(httpx.Response(200))) as http:
            assert http.get_many([]) == []

    def test_max_workers_below_one(self):
        with client(Server(httpx.Response(200))) as http:
            with pytest.raises(ValueError):
                http.get_many([Call(URL)], max_workers=0)


class TestLifecycle:
    def test_close_twice(self):
        http = client(Server(httpx.Response(200)))
        http.close()
        http.close()

    def test_context_manager_returns_client(self):
        http = client(Server(httpx.Response(200)))
        with http as inside:
            assert inside is http
