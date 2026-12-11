"""Isolate sessions by browser in local development and by account in production."""
from __future__ import annotations

import hashlib
import hmac
import time
import uuid
from collections import OrderedDict
from contextvars import ContextVar

from fastapi import APIRouter, HTTPException, Request, Response
from pydantic import BaseModel, SecretStr
from starlette.responses import JSONResponse

from config import get_settings

owner_context: ContextVar[str | None] = ContextVar("mlforge_owner", default=None)
router = APIRouter(prefix="/api/auth", tags=["authentication"])
COOKIE = "mlforge_owner"
ACCOUNT_COOKIE_AGE = 24 * 3600
LOCAL_COOKIE_AGE = 365 * 24 * 3600
_request_windows = OrderedDict()


def _account(token):
    for name, stored in get_settings().access_tokens.items():
        if hmac.compare_digest(token.encode(), stored.get_secret_value().encode()):
            return "account-" + hashlib.sha256(name.encode()).hexdigest()
    return None


def _sign(payload):
    return hmac.new(get_settings().secret_key.encode(), payload.encode(), "sha256").hexdigest()


def _read_cookie(cookie):
    if not cookie:
        return None
    try:
        owner, expires, signature = cookie.split(".", 2)
        payload = f"{owner}.{expires}"
        if int(expires) > time.time() and hmac.compare_digest(signature.encode(), _sign(payload).encode()):
            if get_settings().access_tokens:
                owners = {"account-" + hashlib.sha256(name.encode()).hexdigest() for name in get_settings().access_tokens}
                return owner if owner in owners else None
            if owner.startswith("local-"):
                return owner
    except (ValueError, TypeError):
        pass
    return None


def _set_cookie(response, owner):
    max_age = LOCAL_COOKIE_AGE if owner.startswith("local-") else ACCOUNT_COOKIE_AGE
    payload = f"{owner}.{int(time.time()) + max_age}"
    response.set_cookie(
        COOKIE, f"{payload}.{_sign(payload)}", max_age=max_age, httponly=True,
        samesite="strict", secure=get_settings().env == "production",
    )


def _allow_request(bucket, limit):
    now = int(time.monotonic() // 60)
    window, count = _request_windows.get(bucket, (now, 0))
    count = count + 1 if window == now else 1
    _request_windows[bucket] = (now, count)
    _request_windows.move_to_end(bucket)
    if len(_request_windows) > 4096:
        _request_windows.popitem(last=False)
    return count <= limit


async def scope_request(request: Request, call_next):
    if not request.url.path.startswith("/api/"):
        return await call_next(request)
    settings = get_settings()
    origin = request.headers.get("origin")
    own_origin = f"{request.url.scheme}://{request.url.netloc}"
    if request.method not in {"GET", "HEAD", "OPTIONS"} and origin:
        if origin not in [own_origin, *settings.cors_origins_list]:
            return JSONResponse({"detail": "Request origin is not allowed."}, status_code=403)

    authorization = request.headers.get("authorization", "")
    owner = _account(authorization[7:]) if authorization.startswith("Bearer ") else _read_cookie(request.cookies.get(COOKIE))
    provisioned = False
    if not settings.access_tokens and settings.env != "production" and owner is None:
        owner = "local-" + uuid.uuid4().hex
        provisioned = True
    public_route = request.url.path in {"/api/auth/status", "/api/auth/login"}
    if owner is None and not public_route and request.method != "OPTIONS":
        return JSONResponse({"detail": "Sign in to access this workspace."}, status_code=401)
    if request.method != "OPTIONS":
        is_login = request.url.path == "/api/auth/login"
        source = request.client.host if request.client else "unknown"
        bucket = ("login", source) if is_login else ("api", owner or source)
        limit = 12 if is_login else settings.requests_per_minute
        if not _allow_request(bucket, limit):
            return JSONResponse({"detail": "Too many requests. Try again shortly."}, status_code=429,
                                headers={"Retry-After": "60"})
    token = owner_context.set(owner)
    try:
        response = await call_next(request)
        if provisioned:
            _set_cookie(response, owner)
        return response
    finally:
        owner_context.reset(token)


class LoginRequest(BaseModel):
    token: SecretStr


@router.get("/status")
def auth_status():
    return {"authenticated": owner_context.get() is not None}


@router.post("/login")
def login(req: LoginRequest, response: Response):
    owner = _account(req.token.get_secret_value())
    if owner is None:
        raise HTTPException(401, "Invalid workspace access token.")
    _set_cookie(response, owner)
    return {"authenticated": True}


@router.post("/logout")
def logout(response: Response):
    response.delete_cookie(COOKIE, secure=get_settings().env == "production", httponly=True, samesite="strict")
    return {"authenticated": False}
