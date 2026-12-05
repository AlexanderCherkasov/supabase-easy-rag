from __future__ import annotations

import base64
import json
from typing import Any

from postgrest._sync.client import (
    SyncPostgrestClient,  # type: ignore[reportPrivateImportUsage]
)

from supabase_easy_rag.core.exceptions import EasyRagConfigurationError


def _extract_jwt_role(token: str) -> str | None:
    parts = token.strip().split(".")
    if len(parts) != 3:
        return None
    try:
        payload_b64 = parts[1] + "=" * (-len(parts[1]) % 4)
        payload = json.loads(base64.urlsafe_b64decode(payload_b64.encode("ascii")))
        if isinstance(payload, dict):
            role = payload.get("role")
            return str(role) if isinstance(role, str) else None
    except Exception:
        return None
    return None


def assert_not_service_role_key(key: str | None, *, label: str = "supabase_key") -> None:
    """Reject Supabase secret / service_role keys at the SDK boundary."""
    if not key:
        return
    cleaned = key.strip()
    if cleaned.startswith("sb_secret_"):
        raise EasyRagConfigurationError(
            f"{label} must not be a Supabase secret key (sb_secret_*). "
            "supabase-easy-rag is strictly RLS-only: use SUPABASE_PUBLISHABLE_KEY / SUPABASE_ANON_KEY with a user_jwt."
        )
    role = _extract_jwt_role(cleaned)
    if role == "service_role":
        raise EasyRagConfigurationError(
            f"{label} must not be a service_role JWT. "
            "supabase-easy-rag is strictly RLS-only: use SUPABASE_PUBLISHABLE_KEY / SUPABASE_ANON_KEY with a user_jwt."
        )


def _build_rls_headers(supabase_anon_key: str, user_jwt: str | None = None) -> dict[str, str]:
    assert_not_service_role_key(supabase_anon_key, label="supabase_anon_key")
    assert_not_service_role_key(user_jwt, label="user_jwt")
    headers = {
        "apikey": supabase_anon_key,
        "Accept": "application/json",
        "Content-Type": "application/json",
    }
    if user_jwt:
        headers["Authorization"] = f"Bearer {user_jwt}"
    elif not supabase_anon_key.strip().startswith("sb_publishable_"):
        headers["Authorization"] = f"Bearer {supabase_anon_key}"
    return headers


def create_postgrest_client(
    supabase_url: str,
    supabase_key: str,
    schema_name: str = "knowledgebase",
    user_jwt: str | None = None,
) -> SyncPostgrestClient:
    """Create a lightweight PostgREST client strictly enforced by Supabase RLS.

    Uses SUPABASE_PUBLISHABLE_KEY / SUPABASE_ANON_KEY for `apikey` and `user_jwt`
    (from Supabase Auth session) for `Authorization`. Rejects `service_role` and `sb_secret_*` keys.
    """
    if not supabase_url or not supabase_key:
        raise EasyRagConfigurationError(
            "SUPABASE_URL and SUPABASE_PUBLISHABLE_KEY (or SUPABASE_ANON_KEY) are required"
        )

    url = supabase_url.rstrip("/")
    base_rest_url = f"{url}/rest/v1"
    headers = _build_rls_headers(supabase_key, user_jwt=user_jwt)

    return SyncPostgrestClient(
        base_url=base_rest_url,
        schema=schema_name,
        headers=headers,
    )


def create_rls_client(
    supabase_url: str,
    supabase_anon_key: str,
    user_jwt: str,
    schema_name: str = "knowledgebase",
) -> SyncPostgrestClient:
    """Convenience helper for RLS mode with an explicit Supabase Auth user JWT."""
    if not user_jwt or not user_jwt.strip():
        raise EasyRagConfigurationError("user_jwt is required for create_rls_client")
    return create_postgrest_client(
        supabase_url=supabase_url,
        supabase_key=supabase_anon_key,
        schema_name=schema_name,
        user_jwt=user_jwt,
    )


def create_async_postgrest_client(
    supabase_url: str,
    supabase_key: str,
    schema_name: str = "knowledgebase",
    user_jwt: str | None = None,
) -> Any:
    """Create an asynchronous PostgREST client strictly enforced by Supabase RLS."""
    from postgrest._async.client import (
        AsyncPostgrestClient,  # type: ignore[reportPrivateImportUsage]
    )

    if not supabase_url or not supabase_key:
        raise EasyRagConfigurationError(
            "SUPABASE_URL and SUPABASE_PUBLISHABLE_KEY (or SUPABASE_ANON_KEY) are required"
        )

    url = supabase_url.rstrip("/")
    base_rest_url = f"{url}/rest/v1"
    headers = _build_rls_headers(supabase_key, user_jwt=user_jwt)

    return AsyncPostgrestClient(
        base_url=base_rest_url,
        schema=schema_name,
        headers=headers,
    )
