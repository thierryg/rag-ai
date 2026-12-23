"""API security building blocks: tokens, principal, Host/Origin, rate limit, headers.

Nothing here depends on Starlette: every function can be tested in isolation.

Identity model (v0.2)
---------------------
Two static tokens, read from the environment (variable names given by
``api.token_env`` and ``api.admin_token_env``):

* API token -> ``Principal("api", security.default_groups, admin=False)``;
* admin token -> ``Principal("admin", security.default_groups, admin=True)``.

Without a configured API token (loopback-only listening), the caller is
``Principal("anonymous", security.default_groups)``.

Planned evolution of the token -> groups mapping: a ``security.users.<name>``
table carrying ``token_env`` (name of the variable holding that user's token),
``groups`` and ``admin``. :class:`TokenRegistry` is the only place to change: it
already maps a list of tokens to principals. Delegated authentication (OIDC, or
a header set by a trusted reverse proxy) would replace ``TokenRegistry.resolve``
without touching the routes.
"""

from __future__ import annotations

import hmac
import ipaddress
import threading
import time
from dataclasses import dataclass
from urllib.parse import urlsplit

from ..service import Principal

LOOPBACK_NAMES = frozenset({"localhost", "127.0.0.1", "::1", "[::1]"})

# Strict CSP: no inline script or style, no third-party resource.
CSP = ("default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self'; "
       "connect-src 'self'; font-src 'self'; manifest-src 'self'; object-src 'none'; base-uri 'none'; "
       "form-action 'self'; frame-ancestors 'none'")

SECURITY_HEADERS: list[tuple[bytes, bytes]] = [
    (b"content-security-policy", CSP.encode()),
    (b"x-content-type-options", b"nosniff"),
    (b"referrer-policy", b"no-referrer"),
    (b"x-frame-options", b"DENY"),
    (b"cross-origin-opener-policy", b"same-origin"),
    (b"cross-origin-resource-policy", b"same-origin"),
    (b"permissions-policy", b"camera=(), microphone=(), geolocation=(), interest-cohort=()"),
]


def is_loopback_host(host: str) -> bool:
    """Loopback address or name (``0.0.0.0`` and ``::`` are not)."""
    h = host.strip().strip("[]").lower()
    if h == "localhost":
        return True
    try:
        return ipaddress.ip_address(h).is_loopback
    except ValueError:
        return False


def is_loopback_client(client_host: str | None, headers: dict[str, str]) -> bool:
    """Request sent from the machine itself and not relayed by a proxy.

    A local reverse proxy makes every remote client appear as 127.0.0.1, so the
    presence of ``Forwarded`` or ``X-Forwarded-For`` removes the loopback benefit.
    """
    if not client_host or "forwarded" in headers or "x-forwarded-for" in headers:
        return False
    return is_loopback_host(client_host)


@dataclass(frozen=True)
class _Entry:
    secret: bytes
    principal: Principal


class TokenRegistry:
    """Maps Bearer tokens to principals. Constant-time comparison."""

    def __init__(self, api_token: str | None, admin_token: str | None, default_groups: list[str]) -> None:
        groups = frozenset(default_groups or ["public"])
        self.api_required = bool(api_token)
        self.admin_enabled = bool(admin_token)
        self.anonymous = Principal("anonymous", groups, admin=False)
        self._entries: list[_Entry] = []
        if admin_token:
            self._entries.append(_Entry(admin_token.encode(), Principal("admin", groups, admin=True)))
        if api_token:
            self._entries.append(_Entry(api_token.encode(), Principal("api", groups, admin=False)))

    @staticmethod
    def bearer(authorization: str | None) -> bytes | None:
        if not authorization:
            return None
        scheme, _, value = authorization.partition(" ")
        if scheme.lower() != "bearer" or not value.strip():
            return None
        return value.strip().encode()

    def resolve(self, authorization: str | None) -> Principal | None:
        """Principal of the presented token, or ``None`` if missing or invalid.

        Every token is compared (no early exit) so that response time does not
        reveal which one matched.
        """
        presented = self.bearer(authorization)
        if presented is None:
            return None
        found = None
        for entry in self._entries:
            if hmac.compare_digest(presented, entry.secret) and found is None:
                found = entry.principal
        return found


def allowed_hosts(bind_host: str, port: int, allowed_origins: list[str]) -> set[str]:
    """Accepted values for the ``Host`` header (DNS rebinding protection)."""
    hosts = {"127.0.0.1", "localhost", "[::1]"}
    h = bind_host.strip()
    if h and h not in ("0.0.0.0", "::", "[::]"):
        hosts.add(f"[{h}]" if ":" in h and not h.startswith("[") else h)
    out = set()
    for name in hosts:
        out |= {name.lower(), f"{name.lower()}:{port}"}
    for origin in allowed_origins:
        netloc = urlsplit(origin).netloc.lower()
        if netloc:
            out.add(netloc)
    return out


def allowed_origin_set(hosts: set[str], allowed_origins: list[str]) -> set[str]:
    """Accepted ``Origin`` values: the server itself over HTTP, plus ``api.allowed_origins``."""
    return {f"http://{h}" for h in hosts} | {o.rstrip("/").lower() for o in allowed_origins}


class RateLimiter:
    """Token bucket per IP address: ``per_minute`` requests, same burst size.

    ``per_minute <= 0`` disables limiting. Bounded memory: full, idle buckets are
    purged periodically.
    """

    def __init__(self, per_minute: int, *, clock=time.monotonic) -> None:
        self.capacity = float(per_minute)
        self.rate = per_minute / 60.0
        self.clock = clock
        self._buckets: dict[str, tuple[float, float]] = {}
        self._lock = threading.Lock()
        self._last_purge = clock()

    @property
    def enabled(self) -> bool:
        return self.capacity > 0

    def check(self, key: str) -> float:
        """0 if the request is allowed, otherwise the suggested wait in seconds."""
        if not self.enabled:
            return 0.0
        now = self.clock()
        with self._lock:
            tokens, last = self._buckets.get(key, (self.capacity, now))
            tokens = min(self.capacity, tokens + (now - last) * self.rate)
            if tokens >= 1.0:
                self._buckets[key] = (tokens - 1.0, now)
                wait = 0.0
            else:
                self._buckets[key] = (tokens, now)
                wait = (1.0 - tokens) / self.rate
            if now - self._last_purge > 300:
                self._last_purge = now
                full = [k for k, (t, ts) in self._buckets.items()
                        if t + (now - ts) * self.rate >= self.capacity]
                for k in full:
                    del self._buckets[k]
        return wait
