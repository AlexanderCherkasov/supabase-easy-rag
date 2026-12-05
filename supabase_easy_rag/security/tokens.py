from __future__ import annotations

from collections.abc import Sequence
from typing import Any
import uuid

from postgrest._async.client import (
    AsyncPostgrestClient,  # type: ignore[reportPrivateImportUsage]
)
from postgrest._sync.client import (
    SyncPostgrestClient,  # type: ignore[reportPrivateImportUsage]
)

from supabase_easy_rag.core.exceptions import EasyRagAccessError, EasyRagError


def _sanitize_uuid(value: str | uuid.UUID | None, field_name: str) -> str | None:
    if value is None:
        return None
    cleaned = str(value).strip()
    if not cleaned:
        raise ValueError(f"{field_name} must be a non-empty UUID")
    try:
        return str(uuid.UUID(cleaned))
    except ValueError as exc:
        raise ValueError(f"{field_name} must be a valid UUID") from exc


def _create_params(
    name: str,
    *,
    expires_at: str | None = None,
    metadata: dict[str, Any] | None = None,
    tenant_id: str | uuid.UUID | None = None,
    scope_id: str | uuid.UUID | None = None,
    include_global: bool = True,
    allowed_categories: Sequence[str] | None = None,
) -> dict[str, Any]:
    if not name or not name.strip():
        raise ValueError("name must be non-empty")
    return {
        "p_token_name": name.strip(),
        "p_tenant_id": _sanitize_uuid(tenant_id, "tenant_id"),
        "p_scope_id": _sanitize_uuid(scope_id, "scope_id"),
        "p_include_global": include_global,
        "p_allowed_categories": list(allowed_categories) if allowed_categories is not None else None,
        "p_expires_at": expires_at,
        "p_metadata": dict(metadata or {}),
    }


def _wrap_token_error(action: str, exc: Exception) -> EasyRagError:
    msg = str(exc).lower()
    if "forbidden" in msg or "kb admin" in msg or "permission denied" in msg:
        return EasyRagAccessError(f"Access denied while trying to {action}: {exc}")
    return EasyRagError(f"Failed to {action}: {exc}")


class TokenManager:
    """Zero-service_role manager for scoped static RAG API tokens via KB-admin RPCs."""

    def __init__(self, postgrest_client: SyncPostgrestClient, schema_name: str = "knowledgebase"):
        self.client = postgrest_client
        self.schema_name = schema_name

    def _rpc(self, fn: str, params: dict[str, Any], action: str) -> Any:
        try:
            resp = self.client.schema(self.schema_name).rpc(fn, params).execute()
            return getattr(resp, "data", None)
        except Exception as exc:
            raise _wrap_token_error(action, exc) from exc

    def create_token(
        self,
        name: str,
        expires_at: str | None = None,
        metadata: dict[str, Any] | None = None,
        tenant_id: str | uuid.UUID | None = None,
        scope_id: str | uuid.UUID | None = None,
        include_global: bool = True,
        allowed_categories: Sequence[str] | None = None,
    ) -> tuple[str, dict[str, Any]]:
        params = _create_params(
            name,
            expires_at=expires_at,
            metadata=metadata,
            tenant_id=tenant_id,
            scope_id=scope_id,
            include_global=include_global,
            allowed_categories=allowed_categories,
        )
        data = self._rpc("create_access_token", params, "create access token")
        row = (data[0] if isinstance(data, list) and data else data) or {}
        if not isinstance(row, dict) or not row.get("raw_token"):
            raise EasyRagError("create_access_token RPC did not return raw_token")
        raw_token = str(row["raw_token"])
        record = {k: v for k, v in row.items() if k != "raw_token"}
        return raw_token, record

    def revoke_token(self, token_name_or_id: str) -> bool:
        if not token_name_or_id or not str(token_name_or_id).strip():
            return False
        data = self._rpc("revoke_access_token", {"p_target": str(token_name_or_id).strip()}, "revoke access token")
        return bool(data)

    def list_tokens(self, tenant_id: str | uuid.UUID | None = None) -> list[dict[str, Any]]:
        params = {"p_tenant_id": _sanitize_uuid(tenant_id, "tenant_id")}
        data = self._rpc("list_access_tokens", params, "list access tokens")
        return data if isinstance(data, list) else []


class AsyncTokenManager:
    """Async zero-service_role manager for scoped static RAG API tokens via KB-admin RPCs."""

    def __init__(self, postgrest_client: AsyncPostgrestClient, schema_name: str = "knowledgebase"):
        self.client = postgrest_client
        self.schema_name = schema_name

    async def _rpc(self, fn: str, params: dict[str, Any], action: str) -> Any:
        try:
            resp = await self.client.schema(self.schema_name).rpc(fn, params).execute()
            return getattr(resp, "data", None)
        except Exception as exc:
            raise _wrap_token_error(action, exc) from exc

    async def create_token(
        self,
        name: str,
        expires_at: str | None = None,
        metadata: dict[str, Any] | None = None,
        tenant_id: str | uuid.UUID | None = None,
        scope_id: str | uuid.UUID | None = None,
        include_global: bool = True,
        allowed_categories: Sequence[str] | None = None,
    ) -> tuple[str, dict[str, Any]]:
        params = _create_params(
            name,
            expires_at=expires_at,
            metadata=metadata,
            tenant_id=tenant_id,
            scope_id=scope_id,
            include_global=include_global,
            allowed_categories=allowed_categories,
        )
        data = await self._rpc("create_access_token", params, "create access token")
        row = (data[0] if isinstance(data, list) and data else data) or {}
        if not isinstance(row, dict) or not row.get("raw_token"):
            raise EasyRagError("create_access_token RPC did not return raw_token")
        raw_token = str(row["raw_token"])
        record = {k: v for k, v in row.items() if k != "raw_token"}
        return raw_token, record

    async def revoke_token(self, token_name_or_id: str) -> bool:
        if not token_name_or_id or not str(token_name_or_id).strip():
            return False
        data = await self._rpc("revoke_access_token", {"p_target": str(token_name_or_id).strip()}, "revoke access token")
        return bool(data)

    async def list_tokens(self, tenant_id: str | uuid.UUID | None = None) -> list[dict[str, Any]]:
        params = {"p_tenant_id": _sanitize_uuid(tenant_id, "tenant_id")}
        data = await self._rpc("list_access_tokens", params, "list access tokens")
        return data if isinstance(data, list) else []
