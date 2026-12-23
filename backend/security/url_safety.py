"""SSRF guard and safe redirect-validating HTTP fetcher."""

from __future__ import annotations

import ipaddress
import socket
from urllib.parse import urljoin, urlparse

import httpx

ALLOWED_SCHEMES = {"http", "https"}
BLOCKED_HOSTNAMES = {
    "localhost",
    "localhost.localdomain",
    "ip6-localhost",
    "ip6-loopback",
    "metadata.google.internal",
    "metadata.goog",
}


class UnsafeURLError(ValueError):
    """Raised when a URL fails SSRF safety checks."""


def _is_ip_blocked(ip: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        ip = ip.ipv4_mapped
    return (
        ip.is_private
        or ip.is_loopback
        or ip.is_link_local
        or ip.is_reserved
        or ip.is_multicast
        or ip.is_unspecified
    )


def validate_url(url: str) -> str:
    """Validate URL scheme, hostname, and resolved IP addresses against SSRF."""
    if not url or not isinstance(url, str):
        raise UnsafeURLError("URL must be a non-empty string.")

    cleaned = url.strip()
    if any(ch in cleaned for ch in ("\r", "\n", "\x00")):
        raise UnsafeURLError("URL contains illegal control characters.")

    parsed = urlparse(cleaned)
    if parsed.scheme.lower() not in ALLOWED_SCHEMES:
        raise UnsafeURLError(f"Unsupported URL scheme '{parsed.scheme}'. Only http and https are allowed.")

    hostname = (parsed.hostname or "").strip().lower().rstrip(".")
    if not hostname:
        raise UnsafeURLError("URL is missing a hostname.")

    if parsed.username or parsed.password:
        raise UnsafeURLError("URLs with embedded credentials are not allowed.")

    if hostname in BLOCKED_HOSTNAMES or hostname.endswith(".local") or hostname.endswith(".internal"):
        raise UnsafeURLError(f"Blocked hostname: {hostname}")

    # Direct IP literal check
    try:
        ip_obj = ipaddress.ip_address(hostname)
    except ValueError:
        ip_obj = None

    if ip_obj is not None:
        if _is_ip_blocked(ip_obj):
            raise UnsafeURLError(f"Access to private/local IP address '{hostname}' is blocked.")
        return cleaned

    # DNS resolution check (resolve all A/AAAA records)
    port = parsed.port or (443 if parsed.scheme.lower() == "https" else 80)
    try:
        addr_infos = socket.getaddrinfo(hostname, port, type=socket.SOCK_STREAM)
    except socket.gaierror as exc:
        raise UnsafeURLError(f"Could not resolve hostname '{hostname}': {exc}") from exc

    if not addr_infos:
        raise UnsafeURLError(f"Hostname '{hostname}' did not resolve to any IP address.")

    for info in addr_infos:
        raw_ip = info[4][0]
        try:
            resolved = ipaddress.ip_address(raw_ip)
        except ValueError as exc:
            raise UnsafeURLError(f"Invalid resolved IP '{raw_ip}' for '{hostname}'.") from exc
        if _is_ip_blocked(resolved):
            raise UnsafeURLError(
                f"Hostname '{hostname}' resolves to blocked private/local IP '{raw_ip}'."
            )

    return cleaned


def safe_fetch_bytes(
    url: str,
    *,
    timeout: float = 30.0,
    max_bytes: int = 15 * 1024 * 1024,
    max_redirects: int = 5,
    headers: dict[str, str] | None = None,
) -> tuple[bytes, str, str]:
    """Fetch URL bytes while validating every redirect hop against SSRF.

    Returns (body_bytes, content_type, final_url).
    """
    current_url = validate_url(url)
    req_headers = {
        "User-Agent": "MultimodalRAGBot/1.0 (+local-research)",
        **(headers or {}),
    }

    with httpx.Client(follow_redirects=False, timeout=timeout) as client:
        for _ in range(max_redirects + 1):
            with client.stream("GET", current_url, headers=req_headers) as resp:
                if resp.status_code in {301, 302, 303, 307, 308}:
                    location = resp.headers.get("location")
                    if not location:
                        raise UnsafeURLError(f"Redirect response ({resp.status_code}) missing Location header.")
                    next_url = urljoin(current_url, location)
                    current_url = validate_url(next_url)
                    continue

                resp.raise_for_status()
                content_length = resp.headers.get("content-length")
                if content_length and content_length.isdigit() and int(content_length) > max_bytes:
                    raise ValueError(f"Remote content exceeds maximum allowed size ({max_bytes} bytes).")

                chunks: list[bytes] = []
                total = 0
                for chunk in resp.iter_bytes(chunk_size=65536):
                    total += len(chunk)
                    if total > max_bytes:
                        raise ValueError(f"Remote content exceeds maximum allowed size ({max_bytes} bytes).")
                    chunks.append(chunk)

                content_type = resp.headers.get("content-type", "")
                return b"".join(chunks), content_type, current_url

    raise UnsafeURLError(f"Exceeded maximum number of redirects ({max_redirects}).")
