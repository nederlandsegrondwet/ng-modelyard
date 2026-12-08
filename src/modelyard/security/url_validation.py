"""SSRF protection: static base-URL validation and connect-time address checks."""

from __future__ import annotations

import asyncio
import ipaddress
import socket
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Final
from urllib.parse import SplitResult, urlsplit

from modelyard.exceptions import UnsafeURLError

__all__ = [
    "IPAddress",
    "IPNetwork",
    "UrlPolicy",
    "check_address",
    "is_loopback_host",
    "resolve_and_check",
    "validate_base_url",
]

IPAddress = ipaddress.IPv4Address | ipaddress.IPv6Address
IPNetwork = ipaddress.IPv4Network | ipaddress.IPv6Network

_LOOPBACK_NAMES: Final = frozenset({"localhost", "localhost.localdomain", "ip6-localhost"})
_METADATA_NAMES: Final = frozenset(
    {
        "metadata",
        "metadata.google.internal",
        "metadata.goog",
        "instance-data",
        "instance-data.ec2.internal",
        "metadata.azure.com",
        "metadata.platformequinix.com",
    }
)
_NAT64_PREFIX: Final = ipaddress.IPv6Network("64:ff9b::/96")
_POLICY_SUBJECT: Final = "outbound"


@dataclass(frozen=True, slots=True)
class UrlPolicy:
    """Outbound request policy.

    Args:
        allowed_hosts: Hostnames that may resolve to non-public addresses.
        allowed_networks: Networks that are reachable even though they are not public.
    """

    allowed_hosts: frozenset[str] = field(default_factory=frozenset)
    allowed_networks: tuple[IPNetwork, ...] = ()

    def host_allowlisted(self, host: str) -> bool:
        """Return True when ``host`` was explicitly allowlisted."""
        return _normalize_host(host) in self.allowed_hosts

    def network_allowlisted(self, address: IPAddress) -> bool:
        """Return True when ``address`` is inside an allowlisted network."""
        return any(
            address.version == network.version and address in network
            for network in self.allowed_networks
        )


def _normalize_host(host: str) -> str:
    return host.strip("[]").rstrip(".").lower()


def _parse_ip(host: str) -> IPAddress | None:
    try:
        return ipaddress.ip_address(_normalize_host(host).split("%", 1)[0])
    except ValueError:
        return None


def _embedded_ipv4(address: IPAddress) -> ipaddress.IPv4Address | None:
    if not isinstance(address, ipaddress.IPv6Address):
        return None
    if address.ipv4_mapped is not None:
        return address.ipv4_mapped
    if address.sixtofour is not None:
        return address.sixtofour
    if address.teredo is not None:
        return address.teredo[1]
    if address in _NAT64_PREFIX:
        return ipaddress.IPv4Address(int(address) & 0xFFFFFFFF)
    return None


def is_loopback_host(host: str) -> bool:
    """Return True for ``localhost`` names and loopback IP literals."""
    normalized = _normalize_host(host)
    if normalized in _LOOPBACK_NAMES:
        return True
    address = _parse_ip(normalized)
    return address is not None and address.is_loopback


def check_address(host: str, address: IPAddress, policy: UrlPolicy) -> None:
    """Allow ``address`` for ``host`` only if it is public, allowlisted or explicit loopback.

    Raises:
        UnsafeURLError: If the address is private, link-local, reserved or a metadata endpoint.
    """
    embedded = _embedded_ipv4(address)
    effective: IPAddress = embedded if embedded is not None else address
    if policy.network_allowlisted(effective) or policy.host_allowlisted(host):
        return
    if effective.is_loopback and is_loopback_host(host):
        return
    if effective.is_global and not effective.is_multicast:
        return
    raise UnsafeURLError(
        f"Refusing to connect to non-public address {effective} for host '{host}'. "
        "Add it to network.allowed_hosts or network.allowed_networks to permit it.",
        provider=_POLICY_SUBJECT,
    )


def _split(url: str) -> SplitResult:
    try:
        parts = urlsplit(url)
        _ = parts.port
    except ValueError as error:
        raise UnsafeURLError(f"Invalid URL: {error}", provider=_POLICY_SUBJECT) from error
    return parts


def validate_base_url(url: str, policy: UrlPolicy) -> str:
    """Validate a provider base URL at configuration time and return it without trailing slash.

    Rules: https only (http only for loopback hosts), no embedded credentials, no query or
    fragment, no cloud-metadata hostnames, and IP literals must pass :func:`check_address`.

    Raises:
        UnsafeURLError: If any rule is violated.
    """
    if any(character.isspace() or ord(character) < 0x20 for character in url):
        raise UnsafeURLError(
            "URL contains whitespace or control characters.", provider=_POLICY_SUBJECT
        )
    parts = _split(url)
    host = parts.hostname
    if not host:
        raise UnsafeURLError("URL must include a host.", provider=_POLICY_SUBJECT)
    if parts.scheme == "http" and not is_loopback_host(host):
        raise UnsafeURLError(
            "Plain http is only allowed for loopback hosts; use https.", provider=_POLICY_SUBJECT
        )
    if parts.scheme not in ("http", "https"):
        raise UnsafeURLError("URL scheme must be https.", provider=_POLICY_SUBJECT)
    if parts.username is not None or parts.password is not None:
        raise UnsafeURLError("Credentials must not be embedded in URLs.", provider=_POLICY_SUBJECT)
    if parts.query or parts.fragment:
        raise UnsafeURLError(
            "Base URLs must not contain a query or fragment.", provider=_POLICY_SUBJECT
        )
    normalized = _normalize_host(host)
    if normalized in _METADATA_NAMES and not policy.host_allowlisted(normalized):
        raise UnsafeURLError(
            f"Host '{host}' is a cloud metadata endpoint.", provider=_POLICY_SUBJECT
        )
    literal = _parse_ip(normalized)
    if literal is not None:
        check_address(normalized, literal, policy)
    return url.rstrip("/")


def _addresses(infos: Iterable[tuple[object, ...]]) -> list[IPAddress]:
    found: list[IPAddress] = []
    for info in infos:
        sockaddr = info[4]
        if isinstance(sockaddr, tuple) and sockaddr and isinstance(sockaddr[0], str):
            address = _parse_ip(sockaddr[0])
            if address is not None and address not in found:
                found.append(address)
    return found


async def resolve_and_check(host: str, port: int, policy: UrlPolicy) -> list[IPAddress]:
    """Resolve ``host`` and return its addresses after every one passes :func:`check_address`.

    Raises:
        UnsafeURLError: If resolution fails or any resolved address is blocked.
    """
    normalized = _normalize_host(host)
    if normalized in _METADATA_NAMES and not policy.host_allowlisted(normalized):
        raise UnsafeURLError(
            f"Host '{host}' is a cloud metadata endpoint.", provider=_POLICY_SUBJECT
        )
    literal = _parse_ip(normalized)
    if literal is not None:
        check_address(normalized, literal, policy)
        return [literal]
    loop = asyncio.get_running_loop()
    try:
        infos = await loop.getaddrinfo(normalized, port, type=socket.SOCK_STREAM)
    except OSError as error:
        raise UnsafeURLError(
            f"Could not resolve host '{host}'.", provider=_POLICY_SUBJECT
        ) from error
    addresses = _addresses(infos)
    if not addresses:
        raise UnsafeURLError(f"Host '{host}' has no usable addresses.", provider=_POLICY_SUBJECT)
    for address in addresses:
        check_address(normalized, address, policy)
    return addresses
