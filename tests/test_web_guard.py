"""SSRF guard tests for koda/tools/web.py and web_fetch. No real network or DNS."""

from __future__ import annotations

import httpx
import pytest

from coding_agent import tools
from koda.tools import web


def _dns(monkeypatch, mapping: dict[str, str]):
    def fake(host, port, *a, **k):
        ip = mapping[host]
        fam = 10 if ":" in ip else 2
        return [(fam, 1, 6, "", (ip, 0))]

    monkeypatch.setattr(web.socket, "getaddrinfo", fake)


@pytest.fixture
def http_calls(monkeypatch):
    calls: list[str] = []

    def fake_get(url, **kw):
        calls.append(url)
        return httpx.Response(
            200,
            text="PUBLIC",
            headers={"content-type": "text/plain"},
            request=httpx.Request("GET", url),
        )

    monkeypatch.setattr(httpx, "get", fake_get)
    return calls


# Each blocked address class gets its own test via the parametrize id.
BLOCKED = {
    "localhost": ("localhost", "127.0.0.1"),
    "loopback-127-0-0-0-8": ("loop.test", "127.8.9.10"),
    "private-10-0-0-0-8": ("ten.test", "10.1.2.3"),
    "private-172-16-0-0-12": ("one72.test", "172.20.0.5"),
    "private-192-168-0-0-16": ("one92.test", "192.168.1.1"),
    "metadata-169-254-169-254": ("meta.test", "169.254.169.254"),
    "ipv6-loopback": ("v6.test", "::1"),
}


@pytest.mark.parametrize("host,ip", BLOCKED.values(), ids=BLOCKED.keys())
def test_validate_blocks_address_class(monkeypatch, host, ip):
    _dns(monkeypatch, {host: ip})
    err = web._validate_public_url(f"http://{host}/x")
    assert err and err.startswith("Error: refusing")


@pytest.mark.parametrize("host,ip", BLOCKED.values(), ids=BLOCKED.keys())
def test_read_webpage_blocks_without_http_call(monkeypatch, http_calls, host, ip):
    _dns(monkeypatch, {host: ip})
    out = web.read_webpage.invoke({"url": f"https://{host}/"})
    assert out.startswith("Error: refusing")
    assert http_calls == []


@pytest.mark.parametrize("host,ip", BLOCKED.values(), ids=BLOCKED.keys())
def test_web_fetch_blocks_without_http_call(monkeypatch, http_calls, host, ip):
    _dns(monkeypatch, {host: ip})
    out = tools.web_fetch.invoke({"url": f"http://{host}/"})
    assert out.startswith("[error]") and "refusing" in out
    assert http_calls == []


@pytest.mark.parametrize("host,ip", BLOCKED.values(), ids=BLOCKED.keys())
def test_web_fetch_blocks_redirect_to_address_class(monkeypatch, host, ip):
    """A public URL that redirects to an internal address must not be followed."""
    _dns(monkeypatch, {"public.test": "93.184.216.34", host: ip})
    seen: list[str] = []

    def fake_get(url, **kw):
        seen.append(url)
        assert kw.get("follow_redirects") is False
        if url.startswith("http://public.test"):
            return httpx.Response(302, headers={"location": f"http://{host}/admin"})
        return httpx.Response(200, text="INTERNAL-DATA")

    monkeypatch.setattr(httpx, "get", fake_get)
    out = tools.web_fetch.invoke({"url": "http://public.test/start"})
    assert out.startswith("[error]") and "refusing" in out
    assert "INTERNAL-DATA" not in out
    assert seen == ["http://public.test/start"]


def test_web_fetch_follows_safe_redirect(monkeypatch):
    _dns(monkeypatch, {"a.test": "93.184.216.34", "b.test": "93.184.216.35"})

    def fake_get(url, **kw):
        req = httpx.Request("GET", url)
        if url.endswith("/x"):
            return httpx.Response(301, headers={"location": "/next"}, request=req)
        return httpx.Response(
            200, text="DONE", headers={"content-type": "text/plain"}, request=req
        )

    monkeypatch.setattr(httpx, "get", fake_get)
    assert "DONE" in tools.web_fetch.invoke({"url": "http://a.test/x"})


def test_web_fetch_redirect_loop_stops(monkeypatch):
    _dns(monkeypatch, {"a.test": "93.184.216.34"})
    monkeypatch.setattr(
        httpx, "get", lambda url, **kw: httpx.Response(302, headers={"location": "/again"})
    )
    assert "too many redirects" in tools.web_fetch.invoke({"url": "http://a.test/"})


def test_validate_rejects_non_http_scheme_and_missing_host():
    assert "only http/https" in web._validate_public_url("file:///etc/passwd")
    assert "only http/https" in web._validate_public_url("ftp://x/")
    assert "missing host" in web._validate_public_url("http:///x")


def test_validate_unresolvable_host_refused(monkeypatch):
    def boom(*a, **k):
        raise web.socket.gaierror("nope")

    monkeypatch.setattr(web.socket, "getaddrinfo", boom)
    assert "cannot resolve" in web._validate_public_url("http://nx.test/")


def test_any_blocked_address_among_many_refuses(monkeypatch):
    def fake(host, port, *a, **k):
        return [(2, 1, 6, "", ("93.184.216.34", 0)), (2, 1, 6, "", ("10.0.0.1", 0))]

    monkeypatch.setattr(web.socket, "getaddrinfo", fake)
    assert web._validate_public_url("http://mixed.test/")


def test_public_address_allowed_and_fetched(monkeypatch, http_calls):
    _dns(monkeypatch, {"ok.test": "93.184.216.34"})
    assert web._validate_public_url("https://ok.test/") is None
    assert web.read_webpage.invoke({"url": "https://ok.test/"}) == "PUBLIC"
    assert http_calls == ["https://r.jina.ai/https://ok.test/"]
