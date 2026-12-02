"""Unit tests for SSRF-safe web fetching (safe_fetch.py)."""

import socket
from typing import List
import httpx
import pytest

from gtm_copilot.web.safe_fetch import (
    MAX_REDIRECTS,
    SafeFetchError,
    is_blocked_ip,
    safe_fetch,
)


def _public_dns(hostname: str, port: int) -> List[str]:
    return ["93.184.216.34"]


@pytest.mark.parametrize(
    "bad_url",
    [
        "",
        "   ",
        "file:///etc/passwd",
        "ftp://example.com/data",
        "javascript:alert(1)",
        "gopher://127.0.0.1:70/",
        "https://user:pass@example.com/",
        "http://localhost/secret",
        "https://api.localhost:8080/health",
        "http://127.0.0.1/",
        "http://127.255.0.1/",
        "http://10.0.0.1/internal",
        "http://172.16.0.1/metrics",
        "http://172.31.255.254/metrics",
        "http://192.168.1.1/router",
        "http://169.254.169.254/latest/meta-data/",
        "http://[::1]/",
        "http://[fc00::1]/",
        "http://[fd12:3456:789a::1]/",
        "http://[fe80::1]/",
        "http://[::ffff:127.0.0.1]/",
        "http://[::ffff:169.254.169.254]/",
        "http://0.0.0.0/",
    ],
)
@pytest.mark.asyncio
async def test_safe_fetch_blocks_unsafe_schemes_and_addresses(bad_url: str):
    called_urls: List[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        called_urls.append(str(request.url))
        return httpx.Response(200, text="should never execute")

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    with pytest.raises(SafeFetchError) as exc_info:
        await safe_fetch(bad_url, http_client=client, dns_resolver=_public_dns)

    assert exc_info.value.code == "blocked_url"
    assert called_urls == []


def test_is_blocked_ip_allows_public_and_blocks_private():
    assert is_blocked_ip("93.184.216.34") is False
    assert is_blocked_ip("8.8.8.8") is False
    assert is_blocked_ip("2606:4700:4700::1111") is False
    assert is_blocked_ip("172.32.0.1") is False  # Just outside 172.16/12

    assert is_blocked_ip("127.0.0.1") is True
    assert is_blocked_ip("10.1.2.3") is True
    assert is_blocked_ip("172.16.5.4") is True
    assert is_blocked_ip("192.168.0.10") is True
    assert is_blocked_ip("169.254.169.254") is True
    assert is_blocked_ip("::1") is True
    assert is_blocked_ip("fc00::1") is True


@pytest.mark.asyncio
async def test_safe_fetch_blocks_dns_resolving_to_private_ip():
    called = False

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal called
        called = True
        return httpx.Response(200, text="secret")

    def evil_dns(hostname: str, port: int) -> List[str]:
        return ["93.184.216.34", "10.0.0.5"]  # Mixed public + private must block

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    with pytest.raises(SafeFetchError) as exc_info:
        await safe_fetch("https://rebind.example.com", http_client=client, dns_resolver=evil_dns)

    assert exc_info.value.code == "blocked_url"
    assert called is False


@pytest.mark.asyncio
async def test_safe_fetch_dns_failure():
    def failing_dns(hostname: str, port: int) -> List[str]:
        raise socket.gaierror("Name or service not known")

    client = httpx.AsyncClient(transport=httpx.MockTransport(lambda r: httpx.Response(200)))
    with pytest.raises(SafeFetchError) as exc_info:
        await safe_fetch("https://does-not-exist.invalid", http_client=client, dns_resolver=failing_dns)

    assert exc_info.value.code == "dns_failure"


@pytest.mark.asyncio
async def test_safe_fetch_blocks_redirect_to_private_address():
    visited: List[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        visited.append(str(request.url))
        if request.url.host == "public.example.com":
            return httpx.Response(
                302,
                headers={"Location": "http://169.254.169.254/latest/meta-data/"},
            )
        return httpx.Response(200, text="AWS_SECRET")

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    with pytest.raises(SafeFetchError) as exc_info:
        await safe_fetch("https://public.example.com", http_client=client, dns_resolver=_public_dns)

    assert exc_info.value.code == "blocked_url"
    assert visited == ["https://public.example.com"]


@pytest.mark.asyncio
async def test_safe_fetch_blocks_redirect_to_private_dns_domain():
    visited: List[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        visited.append(str(request.url))
        if request.url.host == "public.example.com":
            return httpx.Response(301, headers={"Location": "https://internal.corp/admin"})
        return httpx.Response(200, text="internal admin")

    def mixed_dns(hostname: str, port: int) -> List[str]:
        if hostname == "internal.corp":
            return ["192.168.10.20"]
        return ["93.184.216.34"]

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    with pytest.raises(SafeFetchError) as exc_info:
        await safe_fetch("https://public.example.com", http_client=client, dns_resolver=mixed_dns)

    assert exc_info.value.code == "blocked_url"
    assert visited == ["https://public.example.com"]


@pytest.mark.asyncio
async def test_safe_fetch_follows_up_to_3_redirects_and_blocks_4th():
    def handler(request: httpx.Request) -> httpx.Response:
        step = int(request.url.path.strip("/") or "0")
        if step < 4:
            return httpx.Response(302, headers={"Location": f"/{step + 1}"})
        return httpx.Response(200, text="<html>final</html>", headers={"Content-Type": "text/html"})

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))

    # Starting at /1 -> /2 -> /3 -> /4 equals 3 redirects (should succeed)
    res = await safe_fetch(
        "https://public.example.com/1",
        http_client=client,
        dns_resolver=_public_dns,
        max_redirects=MAX_REDIRECTS,
    )
    assert res.url == "https://public.example.com/4"
    assert res.redirects == 3
    assert "final" in res.text

    # Starting at /0 -> /1 -> /2 -> /3 -> /4 requires 4 redirects (must block)
    with pytest.raises(SafeFetchError) as exc_info:
        await safe_fetch(
            "https://public.example.com/0",
            http_client=client,
            dns_resolver=_public_dns,
            max_redirects=MAX_REDIRECTS,
        )
    assert exc_info.value.code == "blocked_url"
    assert "redirect" in exc_info.value.message.lower()


@pytest.mark.asyncio
async def test_safe_fetch_enforces_max_size_timeout_and_content_type():
    def large_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            content=b"a" * 200,
            headers={"Content-Type": "text/html"},
        )

    client_large = httpx.AsyncClient(transport=httpx.MockTransport(large_handler))
    with pytest.raises(SafeFetchError) as exc_large:
        await safe_fetch(
            "https://example.com",
            http_client=client_large,
            dns_resolver=_public_dns,
            max_bytes=100,
        )
    assert exc_large.value.code == "response_too_large"

    def pdf_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            content=b"%PDF-1.4",
            headers={"Content-Type": "application/pdf"},
        )

    client_pdf = httpx.AsyncClient(transport=httpx.MockTransport(pdf_handler))
    with pytest.raises(SafeFetchError) as exc_pdf:
        await safe_fetch("https://example.com/deck.pdf", http_client=client_pdf, dns_resolver=_public_dns)
    assert exc_pdf.value.code == "not_html"

    def timeout_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("timed out")

    client_timeout = httpx.AsyncClient(transport=httpx.MockTransport(timeout_handler))
    with pytest.raises(SafeFetchError) as exc_timeout:
        await safe_fetch("https://example.com", http_client=client_timeout, dns_resolver=_public_dns)
    assert exc_timeout.value.code == "timeout"

    def forbidden_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(403, text="Forbidden")

    client_403 = httpx.AsyncClient(transport=httpx.MockTransport(forbidden_handler))
    with pytest.raises(SafeFetchError) as exc_403:
        await safe_fetch("https://example.com", http_client=client_403, dns_resolver=_public_dns)
    assert exc_403.value.code == "http_403_blocked"
