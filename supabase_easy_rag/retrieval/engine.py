from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
import logging
from typing import Any

from postgrest._sync.client import (
    SyncPostgrestClient,  # type: ignore[reportPrivateImportUsage]
)

from supabase_easy_rag.core.exceptions import EasyRagAccessError, EasyRagError
from supabase_easy_rag.core.models import SearchResult
from supabase_easy_rag.providers.base import BaseEmbeddingProvider

logger = logging.getLogger(__name__)


def _parse_search_results(data: Any) -> list[SearchResult]:
    if not isinstance(data, list):
        return []
    return [
        SearchResult(
            chunk_id=str(row.get("chunk_id", "")),
            document_id=str(row.get("document_id", "")),
            document_title=str(row.get("document_title", "")),
            section_title=row.get("section_title"),
            chunk_text=str(row.get("chunk_text", "")),
            facet_path=row.get("facet_path"),
            metadata=row.get("metadata") or {},
            vector_score=row.get("vector_score"),
            text_score=row.get("text_score"),
            hybrid_score=row.get("hybrid_score"),
            vector_rank=row.get("vector_rank"),
            text_rank=row.get("text_rank"),
            section_id=str(row.get("section_id")) if row.get("section_id") else None,
        )
        for row in data
        if isinstance(row, dict)
    ]


def _wrap_rpc_error(function_name: str, exc: Exception) -> EasyRagError:
    msg = str(exc).lower()
    if (
        "invalid knowledgebase token" in msg
        or "token is required" in msg
        or "permission denied" in msg
        or "row-level security" in msg
        or "jwt" in msg
    ):
        return EasyRagAccessError(f"Access denied: {exc}")
    return EasyRagError(f"RPC {function_name} failed: {exc}")


def _attach_scope_params(
    params: dict[str, Any],
    *,
    tenant_id: str | None = None,
    scope_id: str | None = None,
    include_global: bool | None = None,
    allowed_categories: Sequence[str] | None = None,
    model_name: str | None = None,
    provider: BaseEmbeddingProvider | None = None,
    include_model: bool = False,
) -> dict[str, Any]:
    if tenant_id is not None:
        params["p_tenant_id"] = tenant_id
    if scope_id is not None:
        params["p_scope_id"] = scope_id
    if include_global is not None:
        params["p_include_global"] = include_global
    if allowed_categories is not None:
        params["p_allowed_categories"] = list(allowed_categories)
    if include_model:
        resolved = model_name if model_name is not None else getattr(provider, "model_name", None)
        if isinstance(resolved, str) and resolved.strip():
            params["p_model_name"] = resolved.strip()
    return params


def _select_rpc(
    base_name: str,
    params: dict[str, Any],
    *,
    kb_token: str | None,
) -> tuple[str, dict[str, Any]]:
    if kb_token:
        return f"{base_name}_by_token", {**params, "p_kb_token": kb_token}
    return f"{base_name}_rls", params


def _apply_context_expansion(
    results: list[SearchResult],
    rows: list[Any] | None,
    mode: str,
) -> list[SearchResult]:
    if mode == "document":
        grouped: dict[str, list[str]] = {}
        for row in rows or []:
            if isinstance(row, dict):
                grouped.setdefault(row["document_id"], []).append(row.get("content", ""))
        merged = {doc_id: "\n\n".join(parts) for doc_id, parts in grouped.items()}
        return [replace(r, expanded_text=merged.get(r.document_id, r.chunk_text)) for r in results]

    if mode == "section":
        grouped_sec: dict[tuple[str, str | None], list[str]] = {}
        for row in rows or []:
            if isinstance(row, dict):
                grouped_sec.setdefault((row["document_id"], row.get("section_id")), []).append(row.get("content", ""))
        merged_sec = {key: "\n\n".join(parts) for key, parts in grouped_sec.items()}
        return [replace(r, expanded_text=merged_sec.get((r.document_id, r.section_id), r.chunk_text)) for r in results]

    return results


class _BaseRetrievalEngine:
    """Shared zero-service_role RPC payload builders for RLS and scoped token retrieval."""

    def __init__(
        self,
        postgrest_client: Any,
        embedding_provider: BaseEmbeddingProvider | None = None,
        schema_name: str = "knowledgebase",
    ):
        self.client = postgrest_client
        self.provider = embedding_provider
        self.schema_name = schema_name

    def _prepare_vector_rpc(
        self,
        query: str,
        *,
        kb_token: str | None,
        match_count: int,
        facet_keys: Sequence[str] | None,
        min_vector_similarity: float | None,
        tenant_id: str | None,
        scope_id: str | None,
        include_global: bool | None,
        allowed_categories: Sequence[str] | None,
        model_name: str | None,
    ) -> tuple[str, dict[str, Any]]:
        if not self.provider:
            raise EasyRagError("Embedding provider is required for vector search")
        params = _attach_scope_params(
            {
                "p_query_embedding": self.provider.embed_query(query),
                "p_match_count": match_count,
                "p_facet_keys": list(facet_keys) if facet_keys else None,
                "p_min_vector_similarity": min_vector_similarity,
            },
            tenant_id=tenant_id,
            scope_id=scope_id,
            include_global=include_global,
            allowed_categories=allowed_categories,
            model_name=model_name,
            provider=self.provider,
            include_model=True,
        )
        return _select_rpc("match_chunks_by_embedding", params, kb_token=kb_token)

    def _prepare_fts_rpc(
        self,
        query: str,
        *,
        kb_token: str | None,
        match_count: int,
        facet_keys: Sequence[str] | None,
        fts_config: str,
        tenant_id: str | None,
        scope_id: str | None,
        include_global: bool | None,
        allowed_categories: Sequence[str] | None,
    ) -> tuple[str, dict[str, Any]]:
        params = _attach_scope_params(
            {
                "p_query": query,
                "p_match_count": match_count,
                "p_facet_keys": list(facet_keys) if facet_keys else None,
                "p_fts_config": fts_config,
            },
            tenant_id=tenant_id,
            scope_id=scope_id,
            include_global=include_global,
            allowed_categories=allowed_categories,
        )
        return _select_rpc("search_chunks_full_text", params, kb_token=kb_token)

    def _prepare_hybrid_rpc(
        self,
        query: str,
        *,
        kb_token: str | None,
        match_count: int,
        facet_keys: Sequence[str] | None,
        candidate_count: int | None,
        rrf_k: int,
        vector_weight: float,
        text_weight: float,
        fts_config: str,
        min_vector_similarity: float | None,
        tenant_id: str | None,
        scope_id: str | None,
        include_global: bool | None,
        allowed_categories: Sequence[str] | None,
        model_name: str | None,
    ) -> tuple[str, dict[str, Any]]:
        query_vector: list[float] | None = None
        if self.provider:
            try:
                query_vector = self.provider.embed_query(query)
            except Exception as exc:
                logger.warning("Embedding generation failed (%s). Falling back to Full-Text Search.", exc)

        params = _attach_scope_params(
            {
                "p_query": query,
                "p_query_embedding": query_vector,
                "p_match_count": match_count,
                "p_facet_keys": list(facet_keys) if facet_keys else None,
                "p_candidate_count": candidate_count,
                "p_rrf_k": rrf_k,
                "p_vector_weight": vector_weight,
                "p_text_weight": text_weight,
                "p_fts_config": fts_config,
                "p_min_vector_similarity": min_vector_similarity,
            },
            tenant_id=tenant_id,
            scope_id=scope_id,
            include_global=include_global,
            allowed_categories=allowed_categories,
            model_name=model_name,
            provider=self.provider,
            include_model=True,
        )
        return _select_rpc("search_chunks_hybrid", params, kb_token=kb_token)


class RetrievalEngine(_BaseRetrievalEngine):
    """Zero-service_role RAG Search Retrieval Engine (RLS + Scoped Token RPCs)."""

    def __init__(
        self,
        postgrest_client: SyncPostgrestClient,
        embedding_provider: BaseEmbeddingProvider | None = None,
        schema_name: str = "knowledgebase",
    ):
        super().__init__(postgrest_client, embedding_provider, schema_name)

    def _rpc(self, function_name: str, params: dict[str, Any]) -> Any:
        try:
            response = self.client.schema(self.schema_name).rpc(function_name, params).execute()
            return getattr(response, "data", None)
        except Exception as exc:
            raise _wrap_rpc_error(function_name, exc) from exc

    def _expand_results_sync(
        self, results: list[SearchResult], mode: str, *, kb_token: str | None = None
    ) -> list[SearchResult]:
        if not results or mode not in ("section", "document"):
            return results
        doc_ids = list({r.document_id for r in results if r.document_id})
        if not doc_ids:
            return results
        if kb_token:
            rows = self._rpc(
                "expand_chunk_context_by_token",
                {"p_kb_token": kb_token, "p_document_ids": doc_ids},
            )
            return _apply_context_expansion(results, rows, mode)
        cols = "document_id,chunk_index,content" if mode == "document" else "document_id,section_id,chunk_index,content"
        resp = (
            self.client.schema(self.schema_name)
            .table("chunks")
            .select(cols)
            .in_("document_id", doc_ids)
            .order("chunk_index")
            .execute()
        )
        return _apply_context_expansion(results, getattr(resp, "data", None), mode)

    def _execute_search(
        self,
        fn_name: str,
        params: dict[str, Any],
        expand_context: str | None,
        *,
        kb_token: str | None = None,
    ) -> list[SearchResult]:
        res = _parse_search_results(self._rpc(fn_name, params))
        return self._expand_results_sync(res, expand_context, kb_token=kb_token) if expand_context else res

    def search_vector(
        self,
        query: str,
        kb_token: str | None = None,
        match_count: int = 5,
        facet_keys: Sequence[str] | None = None,
        min_vector_similarity: float | None = None,
        expand_context: str | None = None,
        tenant_id: str | None = None,
        scope_id: str | None = None,
        include_global: bool | None = None,
        allowed_categories: Sequence[str] | None = None,
        model_name: str | None = None,
    ) -> list[SearchResult]:
        fn, params = self._prepare_vector_rpc(
            query,
            kb_token=kb_token,
            match_count=match_count,
            facet_keys=facet_keys,
            min_vector_similarity=min_vector_similarity,
            tenant_id=tenant_id,
            scope_id=scope_id,
            include_global=include_global,
            allowed_categories=allowed_categories,
            model_name=model_name,
        )
        return self._execute_search(fn, params, expand_context, kb_token=kb_token)

    def search_fts(
        self,
        query: str,
        kb_token: str | None = None,
        match_count: int = 5,
        facet_keys: Sequence[str] | None = None,
        fts_config: str = "english",
        expand_context: str | None = None,
        tenant_id: str | None = None,
        scope_id: str | None = None,
        include_global: bool | None = None,
        allowed_categories: Sequence[str] | None = None,
    ) -> list[SearchResult]:
        fn, params = self._prepare_fts_rpc(
            query,
            kb_token=kb_token,
            match_count=match_count,
            facet_keys=facet_keys,
            fts_config=fts_config,
            tenant_id=tenant_id,
            scope_id=scope_id,
            include_global=include_global,
            allowed_categories=allowed_categories,
        )
        return self._execute_search(fn, params, expand_context, kb_token=kb_token)

    def search_hybrid(
        self,
        query: str,
        kb_token: str | None = None,
        match_count: int = 5,
        facet_keys: Sequence[str] | None = None,
        candidate_count: int | None = None,
        rrf_k: int = 60,
        vector_weight: float = 1.0,
        text_weight: float = 1.0,
        fts_config: str = "english",
        min_vector_similarity: float | None = None,
        expand_context: str | None = None,
        tenant_id: str | None = None,
        scope_id: str | None = None,
        include_global: bool | None = None,
        allowed_categories: Sequence[str] | None = None,
        model_name: str | None = None,
    ) -> list[SearchResult]:
        fn, params = self._prepare_hybrid_rpc(
            query,
            kb_token=kb_token,
            match_count=match_count,
            facet_keys=facet_keys,
            candidate_count=candidate_count,
            rrf_k=rrf_k,
            vector_weight=vector_weight,
            text_weight=text_weight,
            fts_config=fts_config,
            min_vector_similarity=min_vector_similarity,
            tenant_id=tenant_id,
            scope_id=scope_id,
            include_global=include_global,
            allowed_categories=allowed_categories,
            model_name=model_name,
        )
        return self._execute_search(fn, params, expand_context, kb_token=kb_token)

    def get_facets(
        self,
        kb_token: str | None = None,
        facet_type: str | None = None,
    ) -> list[dict[str, Any]]:
        fn, params = _select_rpc("get_navigation_facets", {"p_facet_type": facet_type}, kb_token=kb_token)
        data = self._rpc(fn, params)
        return data if isinstance(data, list) else []


class AsyncRetrievalEngine(_BaseRetrievalEngine):
    """Asynchronous zero-service_role RAG Search Retrieval Engine (RLS + Scoped Token RPCs)."""

    async def _rpc(self, function_name: str, params: dict[str, Any]) -> Any:
        try:
            response = await self.client.schema(self.schema_name).rpc(function_name, params).execute()
            return getattr(response, "data", None)
        except Exception as exc:
            raise _wrap_rpc_error(function_name, exc) from exc

    async def _expand_results_async(
        self, results: list[SearchResult], mode: str, *, kb_token: str | None = None
    ) -> list[SearchResult]:
        if not results or mode not in ("section", "document"):
            return results
        doc_ids = list({r.document_id for r in results if r.document_id})
        if not doc_ids:
            return results
        if kb_token:
            rows = await self._rpc(
                "expand_chunk_context_by_token",
                {"p_kb_token": kb_token, "p_document_ids": doc_ids},
            )
            return _apply_context_expansion(results, rows, mode)
        cols = "document_id,chunk_index,content" if mode == "document" else "document_id,section_id,chunk_index,content"
        resp = await (
            self.client.schema(self.schema_name)
            .table("chunks")
            .select(cols)
            .in_("document_id", doc_ids)
            .order("chunk_index")
            .execute()
        )
        return _apply_context_expansion(results, getattr(resp, "data", None), mode)

    async def _execute_search(
        self,
        fn_name: str,
        params: dict[str, Any],
        expand_context: str | None,
        *,
        kb_token: str | None = None,
    ) -> list[SearchResult]:
        res = _parse_search_results(await self._rpc(fn_name, params))
        return await self._expand_results_async(res, expand_context, kb_token=kb_token) if expand_context else res

    async def search_vector(
        self,
        query: str,
        kb_token: str | None = None,
        match_count: int = 5,
        facet_keys: Sequence[str] | None = None,
        min_vector_similarity: float | None = None,
        expand_context: str | None = None,
        tenant_id: str | None = None,
        scope_id: str | None = None,
        include_global: bool | None = None,
        allowed_categories: Sequence[str] | None = None,
        model_name: str | None = None,
    ) -> list[SearchResult]:
        fn, params = self._prepare_vector_rpc(
            query,
            kb_token=kb_token,
            match_count=match_count,
            facet_keys=facet_keys,
            min_vector_similarity=min_vector_similarity,
            tenant_id=tenant_id,
            scope_id=scope_id,
            include_global=include_global,
            allowed_categories=allowed_categories,
            model_name=model_name,
        )
        return await self._execute_search(fn, params, expand_context, kb_token=kb_token)

    async def search_fts(
        self,
        query: str,
        kb_token: str | None = None,
        match_count: int = 5,
        facet_keys: Sequence[str] | None = None,
        fts_config: str = "english",
        expand_context: str | None = None,
        tenant_id: str | None = None,
        scope_id: str | None = None,
        include_global: bool | None = None,
        allowed_categories: Sequence[str] | None = None,
    ) -> list[SearchResult]:
        fn, params = self._prepare_fts_rpc(
            query,
            kb_token=kb_token,
            match_count=match_count,
            facet_keys=facet_keys,
            fts_config=fts_config,
            tenant_id=tenant_id,
            scope_id=scope_id,
            include_global=include_global,
            allowed_categories=allowed_categories,
        )
        return await self._execute_search(fn, params, expand_context, kb_token=kb_token)

    async def search_hybrid(
        self,
        query: str,
        kb_token: str | None = None,
        match_count: int = 5,
        facet_keys: Sequence[str] | None = None,
        candidate_count: int | None = None,
        rrf_k: int = 60,
        vector_weight: float = 1.0,
        text_weight: float = 1.0,
        fts_config: str = "english",
        min_vector_similarity: float | None = None,
        expand_context: str | None = None,
        tenant_id: str | None = None,
        scope_id: str | None = None,
        include_global: bool | None = None,
        allowed_categories: Sequence[str] | None = None,
        model_name: str | None = None,
    ) -> list[SearchResult]:
        fn, params = self._prepare_hybrid_rpc(
            query,
            kb_token=kb_token,
            match_count=match_count,
            facet_keys=facet_keys,
            candidate_count=candidate_count,
            rrf_k=rrf_k,
            vector_weight=vector_weight,
            text_weight=text_weight,
            fts_config=fts_config,
            min_vector_similarity=min_vector_similarity,
            tenant_id=tenant_id,
            scope_id=scope_id,
            include_global=include_global,
            allowed_categories=allowed_categories,
            model_name=model_name,
        )
        return await self._execute_search(fn, params, expand_context, kb_token=kb_token)

    async def get_facets(
        self,
        kb_token: str | None = None,
        facet_type: str | None = None,
    ) -> list[dict[str, Any]]:
        fn, params = _select_rpc("get_navigation_facets", {"p_facet_type": facet_type}, kb_token=kb_token)
        data = await self._rpc(fn, params)
        return data if isinstance(data, list) else []
