"""SSRF-safe async HTTP fetching for external website retrieval.

Enforces http/https schemes, DNS resolution and blocking of private/loopback/
link-local/metadata addresses (before every request and after every redirect),
a maximum of 3 redirects, 10s request timeouts, a 2 MB response size cap, and
HTML/text content-type restrictions.
"""

import asyncio
from dataclasses import dataclass
import inspect
import ipaddress
import logging
import socket
from typing import Awaitable, Callable, Iterable, List, Optional, Tuple, Union
from urllib.parse import urljoin, urlsplit

import httpx

from gtm_copilot.config import WEB_FETCH_TIMEOUT_SECONDS

logger = logging.getLogger(__name__)

MAX_RESPONSE_BYTES = 2 * 1024 * 1024  # 2 MB
MAX_REDIRECTS = 3
DEFAULT_TIMEOUT_SECONDS = WEB_FETCH_TIMEOUT_SECONDS  # 10.0s default
PAGE_ALLOWED_CONTENT_TYPES = ("text/html", "application/xhtml+xml", "text/plain")
XML_ALLOWED_CONTENT_TYPES = ("application/xml", "text/xml", "text/plain")

DnsResolver = Callable[[str, int], Union[List[str], Awaitable[List[str]]]]

_BLOCKED_V4_NETWORKS = (
    ipaddress.ip_network("127.0.0.0/8"),
    ipaddress.ip_network("10.0.0.0/8"),
    ipaddress.ip_network("172.16.0.0/12"),
    ipaddress.ip_network("192.168.0.0/16"),
    ipaddress.ip_network("169.254.0.0/16"),  # Includes 169.254.169.254 cloud metadata
    ipaddress.ip_network("100.64.0.0/10"),   # Carrier-grade NAT
    ipaddress.ip_network("0.0.0.0/8"),
)

_BLOCKED_V6_NETWORKS = (
    ipaddress.ip_network("::1/128"),
    ipaddress.ip_network("fc00::/7"),
    ipaddress.ip_network("fe80::/10"),
    ipaddress.ip_network("::/128"),
)


@dataclass
class FetchResult:
    """Result returned by safe_fetch upon a successful 200 response."""

    url: str
    status_code: int
    content_type: str
    text: str
    redirects: int = 0


class SafeFetchError(Exception):
    """Structured error raised when safe_fetch rejects or fails to retrieve a URL."""

    def __init__(self, code: str, message: str, status_code: Optional[int] = None):
        super().__init__(message)
        self.code = code
        self.message = message
        self.status_code = status_code


def is_blocked_ip(ip_str: str) -> bool:
    """Return True if IP is private, loopback, link-local, metadata, reserved, or unspecified."""
    clean_ip = ip_str.strip().split("%", 1)[0]
    try:
        ip_obj = ipaddress.ip_address(clean_ip)
    except ValueError:
        return True

    if isinstance(ip_obj, ipaddress.IPv6Address) and ip_obj.ipv4_mapped is not None:
        if is_blocked_ip(str(ip_obj.ipv4_mapped)):
            return True

    if (
        ip_obj.is_private
        or ip_obj.is_loopback
        or ip_obj.is_link_local
        or ip_obj.is_multicast
        or ip_obj.is_reserved
        or ip_obj.is_unspecified
    ):
        return True

    if isinstance(ip_obj, ipaddress.IPv4Address):
        return any(ip_obj in net for net in _BLOCKED_V4_NETWORKS)
    return any(ip_obj in net for net in _BLOCKED_V6_NETWORKS)


async def default_dns_resolve(hostname: str, port: int) -> List[str]:
    """Resolve hostname to a list of IP address strings via the event loop resolver."""
    loop = asyncio.get_running_loop()
    infos = await loop.getaddrinfo(hostname, port, type=socket.SOCK_STREAM)
    ips: List[str] = []
    for info in infos:
        sockaddr = info[4]
        if sockaddr:
            ips.append(str(sockaddr[0]))
    return ips


async def validate_and_resolve_url(
    url: str,
    dns_resolver: Optional[DnsResolver] = None,
) -> Tuple[str, List[str]]:
    """Validate URL scheme/host and resolve DNS, blocking internal/private network targets.

    Raises:
        SafeFetchError: with code 'blocked_url' or 'dns_failure'.
    """
    if not url or not url.strip():
        raise SafeFetchError("blocked_url", "URL is empty or invalid.")

    cleaned = url.strip()
    try:
        parsed = urlsplit(cleaned)
    except ValueError as exc:
        raise SafeFetchError("blocked_url", f"Malformed URL cannot be fetched: {exc}") from exc

    scheme = (parsed.scheme or "").lower()
    if scheme not in ("http", "https"):
        raise SafeFetchError(
            "blocked_url",
            f"Unsupported URL scheme '{scheme or 'none'}': only http and https URLs are allowed.",
        )

    if parsed.username or parsed.password:
        raise SafeFetchError(
            "blocked_url",
            "URLs containing embedded credentials are blocked for security.",
        )

    hostname = (parsed.hostname or "").rstrip(".").lower()
    if not hostname:
        raise SafeFetchError("blocked_url", "URL does not contain a valid hostname.")

    if hostname == "localhost" or hostname.endswith(".localhost"):
        raise SafeFetchError(
            "blocked_url",
            f"Access to local or internal host '{hostname}' is blocked.",
        )

    port = parsed.port or (443 if scheme == "https" else 80)

    # Reject raw IP literals immediately before any DNS lookup
    try:
        ip_literal = ipaddress.ip_address(hostname.split("%", 1)[0])
    except ValueError:
        ip_literal = None

    if ip_literal is not None:
        if is_blocked_ip(str(ip_literal)):
            raise SafeFetchError(
                "blocked_url",
                f"Access to private, loopback, or metadata IP '{hostname}' is blocked.",
            )
        return cleaned, [str(ip_literal)]

    resolver = dns_resolver or default_dns_resolve
    try:
        resolved = resolver(hostname, port)
        if inspect.isawaitable(resolved):
            ips = await resolved
        else:
            ips = list(resolved)
    except (socket.gaierror, OSError) as exc:
        raise SafeFetchError(
            "dns_failure",
            f"Could not resolve domain '{hostname}' (DNS lookup failed).",
        ) from exc

    if not ips:
        raise SafeFetchError(
            "dns_failure",
            f"Domain '{hostname}' did not resolve to any IP addresses.",
        )

    for ip_str in ips:
        if is_blocked_ip(ip_str):
            raise SafeFetchError(
                "blocked_url",
                f"Domain '{hostname}' resolves to a blocked internal/private IP address.",
            )

    return cleaned, ips


def _build_default_headers(headers: Optional[dict[str, str]]) -> dict[str, str]:
    default = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/124.0.0.0 Safari/537.36"
        ),
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
        "Accept-Language": "en-US,en;q=0.9",
        "Upgrade-Insecure-Requests": "1",
    }
    if headers:
        default.update(headers)
    return default


async def _fetch_hop(
    client: httpx.AsyncClient,
    current_url: str,
    headers: dict[str, str],
    timeout: float,
    max_bytes: int,
    allowed_types: Tuple[str, ...],
) -> Tuple[Optional[str], Optional[FetchResult]]:
    """Execute one HTTP GET hop with streaming size check. Returns (redirect_url, result)."""
    async with client.stream(
        "GET",
        current_url,
        headers=headers,
        timeout=timeout,
        follow_redirects=False,
    ) as response:
        if response.status_code in (301, 302, 303, 307, 308):
            location = (response.headers.get("location") or "").strip()
            if not location:
                raise SafeFetchError(
                    "blocked_url",
                    f"Redirect response (HTTP {response.status_code}) from {current_url} omitted a Location header.",
                )
            return urljoin(current_url, location), None

        if response.status_code == 403:
            raise SafeFetchError(
                "http_403_blocked",
                f"403 Forbidden: access denied when fetching {current_url} "
                "(the site is blocking automated requests or protected by Cloudflare).",
                status_code=403,
            )

        if response.status_code == 404:
            raise SafeFetchError(
                "http_404_not_found",
                f"Page not found (HTTP 404) at {current_url}. Please check that the URL is correct.",
                status_code=404,
            )

        if response.status_code != 200:
            raise SafeFetchError(
                "http_error",
                f"The target site ({current_url}) returned HTTP {response.status_code}.",
                status_code=response.status_code,
            )

        raw_ct = response.headers.get("content-type", "")
        media_type = raw_ct.split(";", 1)[0].strip().lower()
        if media_type not in allowed_types:
            raise SafeFetchError(
                "not_html",
                f"Expected HTML or text content, but {current_url} returned '{media_type or 'unknown'}'.",
            )

        cl_header = response.headers.get("content-length")
        if cl_header:
            try:
                if int(cl_header) > max_bytes:
                    raise SafeFetchError(
                        "response_too_large",
                        f"Response from {current_url} exceeded maximum allowed size ({max_bytes} bytes).",
                    )
            except ValueError:
                pass

        chunks: List[bytes] = []
        total_bytes = 0
        async for chunk in response.aiter_bytes():
            total_bytes += len(chunk)
            if total_bytes > max_bytes:
                raise SafeFetchError(
                    "response_too_large",
                    f"Response from {current_url} exceeded maximum allowed size ({max_bytes} bytes).",
                )
            chunks.append(chunk)

        encoding = response.encoding or "utf-8"
        body_text = b"".join(chunks).decode(encoding, errors="replace")
        return None, FetchResult(
            url=current_url,
            status_code=response.status_code,
            content_type=media_type,
            text=body_text,
        )


async def safe_fetch(
    url: str,
    *,
    http_client: Optional[httpx.AsyncClient] = None,
    dns_resolver: Optional[DnsResolver] = None,
    timeout: float = DEFAULT_TIMEOUT_SECONDS,
    max_bytes: int = MAX_RESPONSE_BYTES,
    max_redirects: int = MAX_REDIRECTS,
    allowed_content_types: Iterable[str] = PAGE_ALLOWED_CONTENT_TYPES,
    headers: Optional[dict[str, str]] = None,
) -> FetchResult:
    """Safely fetch an external HTTP/HTTPS URL with SSRF, redirect, size, timeout, and MIME checks."""
    allowed_types = tuple(ct.lower() for ct in allowed_content_types)
    req_headers = _build_default_headers(headers)
    current_url = url.strip()

    for hop in range(max_redirects + 1):
        current_url, _ = await validate_and_resolve_url(current_url, dns_resolver=dns_resolver)

        try:
            if http_client is not None:
                redirect_target, result = await _fetch_hop(
                    http_client,
                    current_url,
                    req_headers,
                    timeout,
                    max_bytes,
                    allowed_types,
                )
            else:
                async with httpx.AsyncClient(timeout=timeout, follow_redirects=False) as client:
                    redirect_target, result = await _fetch_hop(
                        client,
                        current_url,
                        req_headers,
                        timeout,
                        max_bytes,
                        allowed_types,
                    )
        except SafeFetchError:
            raise
        except httpx.TimeoutException as exc:
            raise SafeFetchError(
                "timeout",
                f"Connection to {current_url} timed out after {timeout}s (the server is unresponsive or blocking connections).",
            ) from exc
        except httpx.HTTPError as exc:
            raise SafeFetchError(
                "fetch_error",
                f"Failed to fetch {current_url}: {exc}",
            ) from exc

        if redirect_target is not None:
            if hop >= max_redirects:
                raise SafeFetchError(
                    "blocked_url",
                    f"Too many redirects (maximum {max_redirects} allowed) while fetching {url.strip()}.",
                )
            logger.debug("Redirect hop %d: %s -> %s", hop + 1, current_url, redirect_target)
            current_url = redirect_target
            continue

        assert result is not None
        result.redirects = hop
        return result

    raise SafeFetchError("blocked_url", f"Too many redirects (maximum {max_redirects} allowed).")
