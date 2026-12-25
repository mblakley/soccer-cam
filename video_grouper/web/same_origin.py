"""Only this computer's own pages may use the web app (DNS rebinding, CSRF)."""

from urllib.parse import urlsplit

from fastapi import FastAPI, Request
from fastapi.responses import PlainTextResponse

# Loopback Host values always accepted by the rebinding-defense middleware,
# regardless of the configured bind. Anything else has to be the explicit bind.
LOOPBACK_HOSTS = frozenset({"localhost", "127.0.0.1", "::1", "[::1]"})

_DEFAULT_PORTS = {"http": 80, "https": 443}


def _origin_of(scheme: str, netloc: str) -> tuple[str, str, int] | None:
    """Normalise ``scheme`` + ``host[:port]`` to a comparable origin.

    Returns ``(scheme, hostname, port)`` with the scheme's default port
    filled in, or None when the value can't be an http(s) origin.
    """
    scheme = scheme.lower()
    if scheme not in _DEFAULT_PORTS or not netloc:
        return None
    parts = urlsplit(f"//{netloc}")
    try:
        port = parts.port
    except ValueError:
        return None
    if not parts.hostname:
        return None
    return (scheme, parts.hostname.lower(), port or _DEFAULT_PORTS[scheme])


def protect(app: FastAPI, bind: str) -> None:
    """Refuse requests under another name, and changes from other origins. *bind*:
    ``[TTT] auth_server_bind``."""
    # HTTP loopback is the right default for a local web app — Docker
    # Desktop, Ollama, Home Assistant, Jellyfin all do this. HTTPS only
    # matters on a non-trusted segment, which the loopback bind avoids.
    # But two threats remain even on loopback:
    #
    #   1. DNS rebinding — `evil.com` resolves to 127.0.0.1 and the
    #      victim's browser issues requests to localhost. Defense:
    #      validate the Host header against an allowlist.
    #   2. CSRF on state-changing endpoints — a malicious page could try to
    #      sign the local pipeline into the attacker's TTT account. Defense:
    #      state-changing endpoints only accept POST with a same-origin
    #      Origin or Referer, and /ttt/callback (a GET, by OAuth design) only
    #      accepts a ``state`` this server just issued for its own /login.
    bind = (bind or "127.0.0.1").strip()
    allowed_hosts = set(LOOPBACK_HOSTS)
    if bind and bind not in {"0.0.0.0", "127.0.0.1", "::1", "[::1]", "localhost"}:
        allowed_hosts.add(bind.lower())

    @app.middleware("http")
    async def host_and_origin_check(request: Request, call_next):
        # Host allowlist (DNS-rebinding defense)
        raw_host = request.headers.get("host") or ""
        host_name = raw_host.split(":")[0].strip("[]").lower()
        if host_name and host_name not in allowed_hosts:
            return PlainTextResponse(
                f"Host header '{raw_host}' is not allowed.\n"
                "If you reach this server via a non-loopback name, set "
                "[TTT].auth_server_bind in config.ini to that name.",
                status_code=403,
            )

        # Origin/Referer check on state-changing methods. Browsers send
        # one or both on every cross-origin request; we require the value
        # to point at us. Requests with neither header (curl, scripts) are
        # also rejected — there is no legitimate non-browser caller of
        # these endpoints, and accepting headerless POSTs would re-open
        # the CSRF gap that <img>-style attacks would otherwise hit.
        if request.method in ("POST", "PUT", "PATCH", "DELETE"):
            origin = request.headers.get("origin")
            referer = request.headers.get("referer")
            check_value = origin or referer
            if not check_value:
                return PlainTextResponse(
                    "Missing Origin/Referer on state-changing request.",
                    status_code=403,
                )
            # Same origin means same scheme, host AND port: another program's
            # page on this machine (http://localhost:3000) shares our host
            # but is a different origin. Our own origin is whatever the
            # request's Host names (the port is configurable), with the
            # scheme a TLS-terminating proxy reports.
            parsed = urlsplit(check_value)
            claimed = _origin_of(parsed.scheme, parsed.netloc)
            own = _origin_of(
                request.headers.get("x-forwarded-proto") or request.url.scheme,
                raw_host,
            )
            if claimed is None or claimed != own or claimed[1] not in allowed_hosts:
                return PlainTextResponse(
                    f"Origin '{check_value}' does not match this server.",
                    status_code=403,
                )

        return await call_next(request)
