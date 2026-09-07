"""Delivery of refresh tokens to browsers as an HttpOnly cookie.

Why
---
The access token is short-lived (``ACCESS_TOKEN_EXPIRE_MINUTES``, 30 by
default) and the SPA keeps it in memory only.  The refresh token is not: it is
good for ``REFRESH_TOKEN_EXPIRE_DAYS`` and mints new access tokens on demand,
so any script that can read it owns the account until the user changes their
password.  Anything JavaScript can read — ``localStorage``, ``sessionStorage``,
a JSON body — one injected script can read too.  Sending it as an ``HttpOnly``
cookie takes it out of the DOM's reach entirely.

The cookie is additionally:

* ``Secure`` outside development, so it never crosses a plain-HTTP hop;
* ``SameSite=Lax`` by default, so a cross-site page cannot make the browser
  attach it to a forged ``POST /auth/refresh``;
* scoped to ``REFRESH_COOKIE_PATH`` (the auth routes), so it is not sent with
  every invoice request that has no use for it.

Deployments whose SPA is on a genuinely different site must set
``REFRESH_COOKIE_SAMESITE=none`` (which forces ``Secure``); the CORS allow-list
still decides who may read the response, and a forged refresh only rotates the
victim's own tokens without revealing them.

Non-browser clients
-------------------
``REFRESH_TOKEN_IN_BODY=true`` restores the old behaviour of returning the
token in the JSON body as well, for scripts and integrations that cannot keep a
cookie jar.  It is off by default because a browser SPA that uses it has given
back everything the cookie bought.
"""

from __future__ import annotations

from fastapi import Request, Response

from app.config import get_settings
from app.exceptions import InvalidTokenError
from app.schemas.user import RefreshRequest, TokenResponse


def attach(response: Response, tokens: TokenResponse) -> TokenResponse:
    """Sets the refresh cookie and returns the body the client should receive.

    Args:
        response: The response FastAPI will send; receives the ``Set-Cookie``.
        tokens: The freshly issued pair.

    Returns:
        ``tokens`` unchanged when ``REFRESH_TOKEN_IN_BODY`` is on, otherwise a
        copy with ``refresh_token`` blanked so it exists only in the cookie.
    """
    settings = get_settings()

    if settings.refresh_cookie_enabled and tokens.refresh_token:
        response.set_cookie(
            key=settings.refresh_cookie_name,
            value=tokens.refresh_token,
            max_age=tokens.refresh_expires_in,
            httponly=True,
            secure=settings.refresh_cookie_is_secure,
            samesite=settings.refresh_cookie_samesite,
            path=settings.refresh_cookie_path,
        )

    if settings.refresh_token_in_body:
        return tokens
    # Blanking a field, not setting a credential.
    return tokens.model_copy(update={"refresh_token": None})  # nosec B105


def clear(response: Response) -> None:
    """Expires the refresh cookie.

    The attributes must match those used in :func:`attach` or the browser keeps
    the original cookie alongside the expired one.
    """
    settings = get_settings()
    response.delete_cookie(
        key=settings.refresh_cookie_name,
        path=settings.refresh_cookie_path,
        httponly=True,
        secure=settings.refresh_cookie_is_secure,
        samesite=settings.refresh_cookie_samesite,
    )


def presented(request: Request, payload: RefreshRequest | None) -> str:
    """The refresh token the caller presented.

    An explicit body wins over the cookie: a caller that named a token meant
    that token, and a browser has no way to put one there anyway.  The cookie
    is the fallback, which is the only path a browser ever takes.

    Args:
        request: The incoming request, whose cookies are the fallback source.
        payload: Optional JSON body, for clients that hold the token themselves.

    Returns:
        The token string.

    Raises:
        InvalidTokenError: When neither source carried one.  Reported as a 401
            rather than a 422 because "your session is over, sign in again" is
            what actually happened.
    """
    if payload is not None and payload.refresh_token:
        return payload.refresh_token
    from_cookie = request.cookies.get(get_settings().refresh_cookie_name)
    if from_cookie:
        return from_cookie
    raise InvalidTokenError("No refresh token was presented.")
