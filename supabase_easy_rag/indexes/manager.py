from __future__ import annotations

import logging
from typing import Any
import uuid

from postgrest._async.client import (
    AsyncPostgrestClient,  # type: ignore[reportPrivateImportUsage]
)
from postgrest._sync.client import (
    SyncPostgrestClient,  # type: ignore[reportPrivateImportUsage]
)

from supabase_easy_rag.core.exceptions import EasyRagError

logger = logging.getLogger(__name__)


def _sanitize_tenant_id(tenant_id: str | uuid.UUID | None) -> str | None:
    if tenant_id is None:
        return None
    tid_str = str(tenant_id).strip()
    if not tid_str:
        return None
    try:
        return str(uuid.UUID(tid_str))
    except ValueError as exc:
        raise ValueError(f"tenant_id must be a valid UUID, got '{tenant_id}'") from exc


def _list_params(tenant_id: str | uuid.UUID | None) -> dict[str, Any]:
    clean = _sanitize_tenant_id(tenant_id)
    return {"p_tenant_id": clean} if clean is not None else {}


class IndexManager:
    """Read-only inspection of pgvector HNSW indexes under authenticated RLS.

    Index DDL (`ensure_vector_index` / `drop_vector_index`) is DBA-only via SQL migrations or psql.
    """

    def __init__(self, postgrest_client: SyncPostgrestClient, schema_name: str = "knowledgebase") -> None:
        self.client = postgrest_client
        self.schema_name = schema_name

    def _call(self, fn: str, params: dict[str, Any], err_msg: str) -> Any:
        try:
            resp = self.client.schema(self.schema_name).rpc(fn, params).execute()
            return getattr(resp, "data", None)
        except Exception as exc:
            raise EasyRagError(f"{err_msg}: {exc}") from exc

    def list_vector_indexes(self, tenant_id: str | uuid.UUID | None = None) -> list[dict[str, Any]]:
        data = self._call("list_vector_indexes", _list_params(tenant_id), "Failed to list vector indexes")
        return data if isinstance(data, list) else []


class AsyncIndexManager:
    """Async read-only inspection of pgvector HNSW indexes under authenticated RLS."""

    def __init__(self, postgrest_client: AsyncPostgrestClient, schema_name: str = "knowledgebase") -> None:
        self.client = postgrest_client
        self.schema_name = schema_name

    async def _call(self, fn: str, params: dict[str, Any], err_msg: str) -> Any:
        try:
            resp = await self.client.schema(self.schema_name).rpc(fn, params).execute()
            return getattr(resp, "data", None)
        except Exception as exc:
            raise EasyRagError(f"{err_msg}: {exc}") from exc

    async def list_vector_indexes(self, tenant_id: str | uuid.UUID | None = None) -> list[dict[str, Any]]:
        data = await self._call("list_vector_indexes", _list_params(tenant_id), "Failed to list vector indexes")
        return data if isinstance(data, list) else []
