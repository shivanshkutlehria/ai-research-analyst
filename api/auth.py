"""Resolve a bearer token through the configured Supabase Auth server."""
import os
from uuid import UUID

import httpx
from fastapi import Depends, HTTPException
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

bearer = HTTPBearer(auto_error=False)


def settings():
    url = os.getenv("SUPABASE_URL", "").strip().rstrip("/")
    key = os.getenv("SUPABASE_PUBLISHABLE_KEY", "").strip()
    if not url.startswith("https://") or not key.startswith("sb_publishable_"):
        raise HTTPException(503, "Sign-in is not configured.")
    return url, key


async def current_user(credentials: HTTPAuthorizationCredentials | None = Depends(bearer)) -> UUID:
    unauthorized = HTTPException(401, "Sign in to continue.", headers={"WWW-Authenticate": "Bearer"})
    if not credentials or not credentials.credentials.isascii():
        raise unauthorized
    url, key = settings()
    try:
        async with httpx.AsyncClient(timeout=6) as client:
            response = await client.get(f"{url}/auth/v1/user", headers={
                "apikey": key, "Authorization": f"Bearer {credentials.credentials}",
            })
        if response.status_code in (400, 401, 403):
            raise unauthorized
        response.raise_for_status()
        user = response.json()
        provider = user.get("app_metadata", {}).get("provider")
        if user.get("is_anonymous") or provider not in ("google", "email"):
            raise unauthorized
        if provider == "email" and not user.get("email_confirmed_at"):
            raise unauthorized
        return UUID(user["id"])
    except (httpx.HTTPError, ValueError, KeyError, TypeError, AttributeError) as exc:
        raise HTTPException(503, "Sign-in verification unavailable. Please retry.") from exc
