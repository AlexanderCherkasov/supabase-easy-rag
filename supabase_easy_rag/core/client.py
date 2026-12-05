from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any, Self

from supabase_easy_rag.config import EasyRagConfig
from supabase_easy_rag.core.exceptions import EasyRagConfigurationError
from supabase_easy_rag.core.models import SearchResult
from supabase_easy_rag.indexes.manager import AsyncIndexManager, IndexManager
from supabase_easy_rag.ingestion.syncer import DocumentSyncer
from supabase_easy_rag.providers.base import BaseEmbeddingProvider
from supabase_easy_rag.retrieval.engine import RetrievalEngine
from supabase_easy_rag.retrieval.postgrest_client import (
    assert_not_service_role_key,
    create_postgrest_client,
)
from supabase_easy_rag.security.tokens import AsyncTokenManager, TokenManager

_UNSET = object()


class _BaseEasyRagClient:
    """Shared zero-service_role config, key validation, and auth/scope resolution."""

    def __init__(
        self,
        supabase_url: str | None = None,
        supabase_key: str | None = None,
        embedding_provider: BaseEmbeddingProvider | None = None,
        config: EasyRagConfig | None = None,
        user_jwt: str | None = None,
        kb_token: Any = _UNSET,
        tenant_id: Any = _UNSET,
        scope_id: Any = _UNSET,
        include_global: Any = _UNSET,
    ) -> None:
        self.config: EasyRagConfig = config or EasyRagConfig.from_env()
        self.url: str = supabase_url or self.config.supabase_url
        self.user_jwt: str | None = user_jwt if user_jwt is not None else self.config.user_jwt
        if kb_token is not _UNSET:
            self.kb_token: str | None = kb_token or None
        elif self.user_jwt:
            self.kb_token = None
        else:
            self.kb_token = self.config.knowledgebase_access_token or None

        self.tenant_id: str | None = tenant_id if tenant_id is not _UNSET else self.config.tenant_id
        self.scope_id: str | None = scope_id if scope_id is not _UNSET else self.config.scope_id
        self.include_global: bool = include_global if include_global is not _UNSET else self.config.include_global

        resolved_key = supabase_key or self.config.supabase_anon_key
        if not resolved_key:
            raise EasyRagConfigurationError(
                "SUPABASE_PUBLISHABLE_KEY (or SUPABASE_ANON_KEY) is required. "
                "supabase-easy-rag never accepts service_role keys."
            )
        assert_not_service_role_key(resolved_key, label="supabase_key")
        assert_not_service_role_key(self.user_jwt, label="user_jwt")
        self.key: str = resolved_key

        self.provider: BaseEmbeddingProvider | None = embedding_provider

    def for_user(
        self,
        user_jwt: str,
        tenant_id: Any = _UNSET,
        scope_id: Any = _UNSET,
        include_global: Any = _UNSET,
    ) -> Self:
        return type(self)(
            supabase_url=self.url,
            supabase_key=self.key,
            embedding_provider=self.provider,
            config=self.config,
            user_jwt=user_jwt,
            kb_token=None,
            tenant_id=tenant_id if tenant_id is not _UNSET else self.tenant_id,
            scope_id=scope_id if scope_id is not _UNSET else self.scope_id,
            include_global=include_global if include_global is not _UNSET else self.include_global,
        )

    def for_token(
        self,
        kb_token: str,
        tenant_id: Any = _UNSET,
        scope_id: Any = _UNSET,
        include_global: Any = _UNSET,
    ) -> Self:
        if not kb_token or not kb_token.strip():
            raise EasyRagConfigurationError("kb_token must be non-empty")
        return type(self)(
            supabase_url=self.url,
            supabase_key=self.key,
            embedding_provider=self.provider,
            config=self.config,
            user_jwt=None,
            kb_token=kb_token.strip(),
            tenant_id=tenant_id if tenant_id is not _UNSET else self.tenant_id,
            scope_id=scope_id if scope_id is not _UNSET else self.scope_id,
            include_global=include_global if include_global is not _UNSET else self.include_global,
        )

    def _resolve_auth_and_scope(
        self,
        *,
        kb_token: str | None,
        tenant_id: str | None,
        scope_id: str | None,
        include_global: bool | None,
    ) -> dict[str, Any]:
        resolved_token = kb_token if kb_token is not None else (None if self.user_jwt else self.kb_token)
        return {
            "kb_token": resolved_token or None,
            "tenant_id": tenant_id if tenant_id is not None else self.tenant_id,
            "scope_id": scope_id if scope_id is not None else self.scope_id,
            "include_global": include_global if include_global is not None else self.include_global,
        }


class EasyRagClient(_BaseEasyRagClient):
    """Zero-service_role RAG client supporting end-user RLS (user_jwt) and scoped API tokens (kb_token)."""

    def __init__(
        self,
        supabase_url: str | None = None,
        supabase_key: str | None = None,
        embedding_provider: BaseEmbeddingProvider | None = None,
        config: EasyRagConfig | None = None,
        user_jwt: str | None = None,
        kb_token: Any = _UNSET,
        tenant_id: Any = _UNSET,
        scope_id: Any = _UNSET,
        include_global: Any = _UNSET,
    ) -> None:
        super().__init__(
            supabase_url=supabase_url,
            supabase_key=supabase_key,
            embedding_provider=embedding_provider,
            config=config,
            user_jwt=user_jwt,
            kb_token=kb_token,
            tenant_id=tenant_id,
            scope_id=scope_id,
            include_global=include_global,
        )
        self.postgrest = create_postgrest_client(
            supabase_url=self.url,
            supabase_key=self.key,
            schema_name=self.config.schema_name,
            user_jwt=self.user_jwt,
        )
        self.retrieval: RetrievalEngine = RetrievalEngine(
            postgrest_client=self.postgrest,
            embedding_provider=self.provider,
            schema_name=self.config.schema_name,
        )
        self.syncer: DocumentSyncer | None = (
            DocumentSyncer(
                postgrest_client=self.postgrest,
                embedding_provider=self.provider,
                schema_name=self.config.schema_name,
                chunk_size=self.config.chunk_size,
                chunk_overlap=self.config.chunk_overlap,
                enable_chunking=self.config.enable_chunking,
            )
            if self.provider
            else None
        )
        self.tokens: TokenManager = TokenManager(postgrest_client=self.postgrest, schema_name=self.config.schema_name)
        self.indexes: IndexManager = IndexManager(postgrest_client=self.postgrest, schema_name=self.config.schema_name)

    def search_hybrid(
        self,
        query: str,
        kb_token: str | None = None,
        match_count: int = 5,
        facet_keys: Sequence[str] | None = None,
        candidate_count: int | None = None,
        rrf_k: int | None = None,
        vector_weight: float | None = None,
        text_weight: float | None = None,
        fts_config: str | None = None,
        min_vector_similarity: float | None = None,
        expand_context: str | None = None,
        tenant_id: str | None = None,
        scope_id: str | None = None,
        include_global: bool | None = None,
        allowed_categories: Sequence[str] | None = None,
        model_name: str | None = None,
    ) -> list[SearchResult]:
        return self.retrieval.search_hybrid(
            query=query,
            match_count=match_count,
            facet_keys=facet_keys,
            candidate_count=candidate_count if candidate_count is not None else self.config.candidate_count,
            rrf_k=rrf_k if rrf_k is not None else self.config.rrf_k,
            vector_weight=vector_weight if vector_weight is not None else self.config.vector_weight,
            text_weight=text_weight if text_weight is not None else self.config.text_weight,
            fts_config=fts_config if fts_config is not None else self.config.fts_config,
            min_vector_similarity=min_vector_similarity
            if min_vector_similarity is not None
            else self.config.min_vector_similarity,
            expand_context=expand_context,
            allowed_categories=allowed_categories,
            model_name=model_name,
            **self._resolve_auth_and_scope(
                kb_token=kb_token,
                tenant_id=tenant_id,
                scope_id=scope_id,
                include_global=include_global,
            ),
        )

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
        return self.retrieval.search_vector(
            query=query,
            match_count=match_count,
            facet_keys=facet_keys,
            min_vector_similarity=min_vector_similarity
            if min_vector_similarity is not None
            else self.config.min_vector_similarity,
            expand_context=expand_context,
            allowed_categories=allowed_categories,
            model_name=model_name,
            **self._resolve_auth_and_scope(
                kb_token=kb_token,
                tenant_id=tenant_id,
                scope_id=scope_id,
                include_global=include_global,
            ),
        )

    def search_fts(
        self,
        query: str,
        kb_token: str | None = None,
        match_count: int = 5,
        facet_keys: Sequence[str] | None = None,
        fts_config: str | None = None,
        expand_context: str | None = None,
        tenant_id: str | None = None,
        scope_id: str | None = None,
        include_global: bool | None = None,
        allowed_categories: Sequence[str] | None = None,
    ) -> list[SearchResult]:
        return self.retrieval.search_fts(
            query=query,
            match_count=match_count,
            facet_keys=facet_keys,
            fts_config=fts_config if fts_config is not None else self.config.fts_config,
            expand_context=expand_context,
            allowed_categories=allowed_categories,
            **self._resolve_auth_and_scope(
                kb_token=kb_token,
                tenant_id=tenant_id,
                scope_id=scope_id,
                include_global=include_global,
            ),
        )

    def get_facets(self, facet_type: str | None = None, kb_token: str | None = None) -> list[dict[str, Any]]:
        resolved_token = kb_token if kb_token is not None else (None if self.user_jwt else self.kb_token)
        return self.retrieval.get_facets(kb_token=resolved_token or None, facet_type=facet_type)

    def sync_directory(
        self,
        source_dir: Path | str,
        pattern: str | None = None,
        limit: int | None = None,
        batch_size: int = 20,
        owner_id: str | None = None,
        visibility: str = "private",
        enable_chunking: bool | None = None,
        chunk_size: int | None = None,
        chunk_overlap: int | None = None,
        max_workers: int = 4,
        force: bool = False,
        tenant_id: str | None = None,
        scope_id: str | None = None,
    ) -> dict[str, Any]:
        if not self.syncer:
            raise RuntimeError("DocumentSyncer requires an explicit embedding_provider (inject via connectors)")
        return self.syncer.sync_directory(
            source_root=Path(source_dir),
            pattern=pattern,
            limit=limit,
            batch_size=batch_size,
            owner_id=owner_id,
            visibility=visibility,
            enable_chunking=enable_chunking,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            max_workers=max_workers,
            force=force,
            tenant_id=tenant_id if tenant_id is not None else self.tenant_id,
            scope_id=scope_id if scope_id is not None else self.scope_id,
        )


class AsyncEasyRagClient(_BaseEasyRagClient):
    """Asynchronous zero-service_role RAG client (RLS + scoped API tokens)."""

    def __init__(
        self,
        supabase_url: str | None = None,
        supabase_key: str | None = None,
        embedding_provider: BaseEmbeddingProvider | None = None,
        config: EasyRagConfig | None = None,
        user_jwt: str | None = None,
        kb_token: Any = _UNSET,
        tenant_id: Any = _UNSET,
        scope_id: Any = _UNSET,
        include_global: Any = _UNSET,
    ) -> None:
        from supabase_easy_rag.retrieval.engine import AsyncRetrievalEngine
        from supabase_easy_rag.retrieval.postgrest_client import create_async_postgrest_client

        super().__init__(
            supabase_url=supabase_url,
            supabase_key=supabase_key,
            embedding_provider=embedding_provider,
            config=config,
            user_jwt=user_jwt,
            kb_token=kb_token,
            tenant_id=tenant_id,
            scope_id=scope_id,
            include_global=include_global,
        )
        self.postgrest = create_async_postgrest_client(
            supabase_url=self.url,
            supabase_key=self.key,
            schema_name=self.config.schema_name,
            user_jwt=self.user_jwt,
        )
        self.retrieval: AsyncRetrievalEngine = AsyncRetrievalEngine(
            postgrest_client=self.postgrest,
            embedding_provider=self.provider,
            schema_name=self.config.schema_name,
        )
        self.tokens: AsyncTokenManager = AsyncTokenManager(
            postgrest_client=self.postgrest,
            schema_name=self.config.schema_name,
        )
        self.indexes: AsyncIndexManager = AsyncIndexManager(
            postgrest_client=self.postgrest,
            schema_name=self.config.schema_name,
        )

    async def search_hybrid(
        self,
        query: str,
        kb_token: str | None = None,
        match_count: int = 5,
        facet_keys: Sequence[str] | None = None,
        candidate_count: int | None = None,
        rrf_k: int | None = None,
        vector_weight: float | None = None,
        text_weight: float | None = None,
        fts_config: str | None = None,
        min_vector_similarity: float | None = None,
        expand_context: str | None = None,
        tenant_id: str | None = None,
        scope_id: str | None = None,
        include_global: bool | None = None,
        allowed_categories: Sequence[str] | None = None,
        model_name: str | None = None,
    ) -> list[SearchResult]:
        return await self.retrieval.search_hybrid(
            query=query,
            match_count=match_count,
            facet_keys=facet_keys,
            candidate_count=candidate_count if candidate_count is not None else self.config.candidate_count,
            rrf_k=rrf_k if rrf_k is not None else self.config.rrf_k,
            vector_weight=vector_weight if vector_weight is not None else self.config.vector_weight,
            text_weight=text_weight if text_weight is not None else self.config.text_weight,
            fts_config=fts_config if fts_config is not None else self.config.fts_config,
            min_vector_similarity=min_vector_similarity
            if min_vector_similarity is not None
            else self.config.min_vector_similarity,
            expand_context=expand_context,
            allowed_categories=allowed_categories,
            model_name=model_name,
            **self._resolve_auth_and_scope(
                kb_token=kb_token,
                tenant_id=tenant_id,
                scope_id=scope_id,
                include_global=include_global,
            ),
        )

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
        return await self.retrieval.search_vector(
            query=query,
            match_count=match_count,
            facet_keys=facet_keys,
            min_vector_similarity=min_vector_similarity
            if min_vector_similarity is not None
            else self.config.min_vector_similarity,
            expand_context=expand_context,
            allowed_categories=allowed_categories,
            model_name=model_name,
            **self._resolve_auth_and_scope(
                kb_token=kb_token,
                tenant_id=tenant_id,
                scope_id=scope_id,
                include_global=include_global,
            ),
        )

    async def search_fts(
        self,
        query: str,
        kb_token: str | None = None,
        match_count: int = 5,
        facet_keys: Sequence[str] | None = None,
        fts_config: str | None = None,
        expand_context: str | None = None,
        tenant_id: str | None = None,
        scope_id: str | None = None,
        include_global: bool | None = None,
        allowed_categories: Sequence[str] | None = None,
    ) -> list[SearchResult]:
        return await self.retrieval.search_fts(
            query=query,
            match_count=match_count,
            facet_keys=facet_keys,
            fts_config=fts_config if fts_config is not None else self.config.fts_config,
            expand_context=expand_context,
            allowed_categories=allowed_categories,
            **self._resolve_auth_and_scope(
                kb_token=kb_token,
                tenant_id=tenant_id,
                scope_id=scope_id,
                include_global=include_global,
            ),
        )

    async def get_facets(self, facet_type: str | None = None, kb_token: str | None = None) -> list[dict[str, Any]]:
        resolved_token = kb_token if kb_token is not None else (None if self.user_jwt else self.kb_token)
        return await self.retrieval.get_facets(kb_token=resolved_token or None, facet_type=facet_type)
