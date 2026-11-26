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


def _ensure_params(dimension: int, tenant_id: str | uuid.UUID | None, m: int, ef_construction: int) -> dict[str, Any]:
    if dimension <= 0:
        raise ValueError("Dimension must be a positive integer")
    params: dict[str, Any] = {"p_dimension": dimension, "p_m": m, "p_ef_construction": ef_construction}
    clean = _sanitize_tenant_id(tenant_id)
    if clean is not None:
        params["p_tenant_id"] = clean
    return params


def _drop_params(dimension: int, tenant_id: str | uuid.UUID | None) -> dict[str, Any]:
    if dimension <= 0:
        raise ValueError("Dimension must be a positive integer")
    params: dict[str, Any] = {"p_dimension": dimension}
    clean = _sanitize_tenant_id(tenant_id)
    if clean is not None:
        params["p_tenant_id"] = clean
    return params


class IndexManager:
    """Management of dynamic vector indexes in PostgreSQL / pgvector."""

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

    def ensure_vector_index(
        self, dimension: int, tenant_id: str | uuid.UUID | None = None, m: int = 16, ef_construction: int = 64
    ) -> str:
        data = self._call(
            "ensure_vector_index",
            _ensure_params(dimension, tenant_id, m, ef_construction),
            f"Failed to ensure vector index for dimension {dimension}",
        )
        return str(data if data is not None else "")

    def drop_vector_index(self, dimension: int, tenant_id: str | uuid.UUID | None = None) -> str:
        data = self._call(
            "drop_vector_index",
            _drop_params(dimension, tenant_id),
            f"Failed to drop vector index for dimension {dimension}",
        )
        return str(data if data is not None else "")


class AsyncIndexManager:
    """Async management of dynamic vector indexes in PostgreSQL / pgvector."""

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

    async def ensure_vector_index(
        self, dimension: int, tenant_id: str | uuid.UUID | None = None, m: int = 16, ef_construction: int = 64
    ) -> str:
        data = await self._call(
            "ensure_vector_index",
            _ensure_params(dimension, tenant_id, m, ef_construction),
            f"Failed to ensure vector index for dimension {dimension}",
        )
        return str(data if data is not None else "")

    async def drop_vector_index(self, dimension: int, tenant_id: str | uuid.UUID | None = None) -> str:
        data = await self._call(
            "drop_vector_index",
            _drop_params(dimension, tenant_id),
            f"Failed to drop vector index for dimension {dimension}",
        )
        return str(data if data is not None else "")
