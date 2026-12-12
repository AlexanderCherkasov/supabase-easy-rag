"""EasyRag clients.

One access model: every call runs as exactly one principal.

* ``kb_token`` (a ``kb_live_`` token) is the principal when present: per call, or the
  client's default. A user JWT sent alongside is ignored by the database.
* Otherwise the Supabase Auth user from ``user_jwt`` is the principal.

Both principals use the same five RPCs (``search_hybrid``, ``search_vector``, ``search_fts``,
``get_facets``, ``expand_context``). What they can read is decided in Postgres by
``knowledgebase.can_read_document_row``; the client never filters for security.

``EasyRagClient`` and ``AsyncEasyRagClient`` share all request building and parsing in
``_ClientCore``; they differ only in how an RPC is executed.
"""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import threading
import uuid
import weakref
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from typing import Any, Literal, Self, TypedDict, Unpack

from postgrest._async.client import AsyncPostgrestClient  # type: ignore[reportPrivateImportUsage]
from postgrest._sync.client import SyncPostgrestClient  # type: ignore[reportPrivateImportUsage]

from supabase_easy_rag.config import EasyRagConfig
from supabase_easy_rag.core.exceptions import (
    EasyRagAccessError,
    EasyRagConfigurationError,
    EasyRagError,
)
from supabase_easy_rag.core.filters import FacetFilterInput, normalize_facet_filter
from supabase_easy_rag.core.models import SearchResult
from supabase_easy_rag.providers.base import BaseEmbeddingProvider

logger = logging.getLogger(__name__)

SearchKind = Literal["hybrid", "vector", "fts"]
ExpandMode = Literal["section", "document"]

_UNSET: Any = object()


class SearchOptions(TypedDict, total=False):
    """Optional search arguments. Filters only narrow what the principal may read."""

    kb_token: str | None
    match_count: int
    facet_filter: FacetFilterInput | None
    candidate_count: int | None
    rrf_k: int
    vector_weight: float
    text_weight: float
    fts_config: str
    min_vector_similarity: float | None
    ef_search: int | None
    tenant_id: str | None
    scope_id: str | None
    include_global: bool
    allowed_categories: Sequence[str] | None
    model_name: str | None
    expand_context: ExpandMode | None


# --------------------------------------------------------------------------- keys


def _jwt_role(token: str) -> str | None:
    parts = token.strip().split(".")
    if len(parts) != 3:
        return None
    try:
        payload = json.loads(base64.urlsafe_b64decode(parts[1] + "=" * (-len(parts[1]) % 4)))
    except Exception:
        return None
    role = payload.get("role") if isinstance(payload, dict) else None
    return role if isinstance(role, str) else None


def assert_not_service_role_key(key: str | None, *, label: str = "supabase_key") -> None:
    """Reject Supabase secret / service_role keys: easy-rag never runs with them."""
    if not key:
        return
    if key.strip().startswith("sb_secret_") or _jwt_role(key) == "service_role":
        raise EasyRagConfigurationError(
            f"{label} must not be a Supabase secret/service_role key. "
            "Use SUPABASE_PUBLISHABLE_KEY with a user JWT or a kb_live_ token."
        )


def build_headers(supabase_key: str, user_jwt: str | None) -> dict[str, str]:
    assert_not_service_role_key(supabase_key, label="supabase_key")
    assert_not_service_role_key(user_jwt, label="user_jwt")
    headers = {"apikey": supabase_key, "Accept": "application/json", "Content-Type": "application/json"}
    if user_jwt:
        headers["Authorization"] = f"Bearer {user_jwt}"
    elif not supabase_key.startswith("sb_publishable_"):
        # Legacy anon JWT key: PostgREST needs it as the bearer too.
        headers["Authorization"] = f"Bearer {supabase_key}"
    return headers


def _uuid_or_none(value: str | uuid.UUID | None, field: str) -> str | None:
    if value is None or str(value).strip() == "":
        return None
    try:
        return str(uuid.UUID(str(value).strip()))
    except ValueError as exc:
        raise ValueError(f"{field} must be a valid UUID") from exc


def _wrap_error(fn: str, exc: Exception) -> EasyRagError:
    msg = str(exc).lower()
    if any(s in msg for s in ("42501", "forbidden", "permission denied", "authentication required",
                              "invalid knowledgebase token", "row-level security", "jwt")):
        return EasyRagAccessError(f"{fn}: access denied: {exc}")
    return EasyRagError(f"{fn} failed: {exc}")


# --------------------------------------------------------------------------- results


def _parse_results(data: Any) -> list[SearchResult]:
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
            section_id=str(row["section_id"]) if row.get("section_id") else None,
        )
        for row in data
        if isinstance(row, dict)
    ]


def _apply_expansion(results: list[SearchResult], rows: Any, mode: ExpandMode) -> list[SearchResult]:
    grouped: dict[tuple[str, str | None], list[str]] = {}
    for row in rows if isinstance(rows, list) else []:
        key = (str(row["document_id"]), None if mode == "document" else row.get("section_id"))
        grouped.setdefault(key, []).append(row.get("content", ""))
    merged = {key: "\n\n".join(parts) for key, parts in grouped.items()}
    return [
        replace(r, expanded_text=merged.get((r.document_id, None if mode == "document" else r.section_id), r.chunk_text))
        for r in results
    ]


# --------------------------------------------------------------------------- shared core


class _ClientCore:
    def __init__(
        self,
        supabase_url: str | None = None,
        supabase_key: str | None = None,
        embedding_provider: BaseEmbeddingProvider | None = None,
        config: EasyRagConfig | None = None,
        user_jwt: str | None = _UNSET,
        kb_token: str | None = _UNSET,
        tenant_id: str | None = _UNSET,
        scope_id: str | None = _UNSET,
        include_global: bool = _UNSET,
    ) -> None:
        self.config = config or EasyRagConfig.from_env()
        self.url = (supabase_url or self.config.supabase_url).rstrip("/")
        self.key = supabase_key or self.config.supabase_anon_key
        if not self.url or not self.key:
            raise EasyRagConfigurationError("SUPABASE_URL and SUPABASE_PUBLISHABLE_KEY are required")
        # Omitted -> the configured JWT; an explicit None means "no user JWT" (for_token).
        self.user_jwt = self.config.user_jwt if user_jwt is _UNSET else (user_jwt or None)
        # The configured token is a fallback principal only when no user JWT is given.
        if kb_token is _UNSET:
            kb_token = None if self.user_jwt else (self.config.knowledgebase_access_token or None)
        self.kb_token: str | None = kb_token.strip() if kb_token else None
        self.tenant_id = self.config.tenant_id if tenant_id is _UNSET else tenant_id
        self.scope_id = self.config.scope_id if scope_id is _UNSET else scope_id
        self.include_global = self.config.include_global if include_global is _UNSET else include_global
        self.provider = embedding_provider
        self.headers = build_headers(self.key, self.user_jwt)

    def _clone(self, **overrides: Any) -> Self:
        args: dict[str, Any] = {
            "supabase_url": self.url,
            "supabase_key": self.key,
            "embedding_provider": self.provider,
            "config": self.config,
            "user_jwt": self.user_jwt,
            "kb_token": self.kb_token,
            "tenant_id": self.tenant_id,
            "scope_id": self.scope_id,
            "include_global": self.include_global,
        }
        args.update(overrides)
        return type(self)(**args)

    def for_user(self, user_jwt: str, **scope: Any) -> Self:
        """Same client acting as a Supabase Auth user."""
        if not user_jwt or not user_jwt.strip():
            raise EasyRagConfigurationError("user_jwt must be non-empty")
        return self._clone(user_jwt=user_jwt.strip(), kb_token=None, **scope)

    def for_token(self, kb_token: str, **scope: Any) -> Self:
        """Same client acting as a kb_live_ token (no user JWT is sent)."""
        if not kb_token or not kb_token.strip():
            raise EasyRagConfigurationError("kb_token must be non-empty")
        return self._clone(user_jwt=None, kb_token=kb_token.strip(), **scope)

    # ---- request builders (pure) ----

    def _embed(self, query: str, *, required: bool) -> list[float] | None:
        if not self.provider:
            if required:
                raise EasyRagError("Embedding provider is required for vector search")
            return None
        try:
            return self.provider.embed_query(query)
        except Exception as exc:
            if required:
                raise
            logger.warning("Embedding failed (%s); hybrid search falls back to full-text.", exc)
            return None

    def _search_call(self, kind: SearchKind, query: str, opts: SearchOptions) -> tuple[str, dict[str, Any]]:
        cfg = self.config
        params: dict[str, Any] = {
            "p_match_count": opts.get("match_count", cfg.default_match_count),
            "p_facet_filter": normalize_facet_filter(opts.get("facet_filter")),
            "p_tenant_id": _uuid_or_none(opts.get("tenant_id", self.tenant_id), "tenant_id"),
            "p_scope_id": _uuid_or_none(opts.get("scope_id", self.scope_id), "scope_id"),
            "p_include_global": opts.get("include_global", self.include_global),
            "p_allowed_categories": list(opts["allowed_categories"]) if opts.get("allowed_categories") else None,
            "p_kb_token": opts["kb_token"] if "kb_token" in opts else self.kb_token,
        }
        if kind in ("hybrid", "vector"):
            params["p_query_embedding"] = self._embed(query, required=kind == "vector")
            params["p_min_vector_similarity"] = opts.get("min_vector_similarity", cfg.min_vector_similarity)
            params["p_ef_search"] = opts.get("ef_search")
            model = opts.get("model_name") or getattr(self.provider, "model_name", None)
            params["p_model_name"] = model.strip() if isinstance(model, str) and model.strip() else None
        if kind in ("hybrid", "fts"):
            params["p_query"] = query
            params["p_fts_config"] = opts.get("fts_config", cfg.fts_config)
        if kind == "hybrid":
            params["p_candidate_count"] = opts.get("candidate_count", cfg.candidate_count)
            params["p_rrf_k"] = opts.get("rrf_k", cfg.rrf_k)
            params["p_vector_weight"] = opts.get("vector_weight", cfg.vector_weight)
            params["p_text_weight"] = opts.get("text_weight", cfg.text_weight)
        return f"search_{kind}", params

    def _expand_call(self, results: list[SearchResult], opts: SearchOptions) -> tuple[str, dict[str, Any]] | None:
        if not results or opts.get("expand_context") not in ("section", "document"):
            return None
        doc_ids = sorted({r.document_id for r in results if r.document_id})
        kb_token = opts["kb_token"] if "kb_token" in opts else self.kb_token
        return "expand_context", {"p_document_ids": doc_ids, "p_kb_token": kb_token}

    def _facets_call(
        self,
        facet_type: str | None,
        facet_filter: FacetFilterInput | None,
        kb_token: str | None,
    ) -> tuple[str, dict[str, Any]]:
        params: dict[str, Any] = {
            "p_facet_type": facet_type,
            "p_facet_filter": normalize_facet_filter(facet_filter),
            "p_kb_token": self.kb_token if kb_token is _UNSET else kb_token,
        }

        if self.tenant_id or self.scope_id or not self.include_global:
            params.update(
                p_tenant_id=_uuid_or_none(self.tenant_id, "tenant_id"),
                p_scope_id=_uuid_or_none(self.scope_id, "scope_id"),
                p_include_global=self.include_global,
            )
        return "get_facets", params

    @staticmethod
    def _create_token_call(
        name: str,
        *,
        tenant_id: str | uuid.UUID | None = None,
        all_tenants: bool = False,
        scope_id: str | uuid.UUID | None = None,
        include_global: bool = True,
        allowed_categories: Sequence[str] | None = None,
        expires_at: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> tuple[str, dict[str, Any]]:
        if not name or not name.strip():
            raise ValueError("name must be non-empty")
        return "create_access_token", {
            "p_token_name": name.strip(),
            "p_tenant_id": _uuid_or_none(tenant_id, "tenant_id"),
            "p_all_tenants": all_tenants,
            "p_scope_id": _uuid_or_none(scope_id, "scope_id"),
            "p_include_global": include_global,
            "p_allowed_categories": list(allowed_categories) if allowed_categories is not None else None,
            "p_expires_at": expires_at,
            "p_metadata": dict(metadata or {}),
        }

    @staticmethod
    def _parse_created_token(data: Any) -> tuple[str, dict[str, Any]]:
        row = (data[0] if isinstance(data, list) and data else data) or {}
        if not isinstance(row, dict) or not row.get("raw_token"):
            raise EasyRagError("create_access_token did not return raw_token")
        return str(row["raw_token"]), {k: v for k, v in row.items() if k != "raw_token"}


# --------------------------------------------------------------------------- sync


class EasyRagClient(_ClientCore):
    """Synchronous client (also does ingestion via ``sync_directory``)."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.postgrest = SyncPostgrestClient(
            base_url=f"{self.url}/rest/v1", schema=self.config.schema_name, headers=self.headers
        )

    def rpc(self, fn: str, params: dict[str, Any]) -> Any:
        try:
            return self.postgrest.schema(self.config.schema_name).rpc(fn, params).execute().data
        except Exception as exc:
            raise _wrap_error(fn, exc) from exc

    def _search(self, kind: SearchKind, query: str, opts: SearchOptions) -> list[SearchResult]:
        results = _parse_results(self.rpc(*self._search_call(kind, query, opts)))
        expand = self._expand_call(results, opts)
        return _apply_expansion(results, self.rpc(*expand), opts["expand_context"]) if expand else results  # type: ignore[typeddict-item]

    def search_hybrid(self, query: str, **opts: Unpack[SearchOptions]) -> list[SearchResult]:
        return self._search("hybrid", query, opts)

    def search_vector(self, query: str, **opts: Unpack[SearchOptions]) -> list[SearchResult]:
        return self._search("vector", query, opts)

    def search_fts(self, query: str, **opts: Unpack[SearchOptions]) -> list[SearchResult]:
        return self._search("fts", query, opts)

    def get_facets(
        self,
        facet_type: str | None = None,
        facet_filter: FacetFilterInput | None = None,
        kb_token: str | None = _UNSET,
    ) -> list[dict[str, Any]]:
        return self.rpc(*self._facets_call(facet_type, facet_filter, kb_token)) or []

    def create_token(self, name: str, **kwargs: Any) -> tuple[str, dict[str, Any]]:
        return self._parse_created_token(self.rpc(*self._create_token_call(name, **kwargs)))

    def revoke_token(self, token_name_or_id: str) -> bool:
        return bool(self.rpc("revoke_access_token", {"p_target": str(token_name_or_id).strip()}))

    def list_tokens(self, tenant_id: str | uuid.UUID | None = None) -> list[dict[str, Any]]:
        return self.rpc("list_access_tokens", {"p_tenant_id": _uuid_or_none(tenant_id, "tenant_id")}) or []

    def list_vector_indexes(self, tenant_id: str | uuid.UUID | None = None) -> list[dict[str, Any]]:
        return self.rpc("list_vector_indexes", {"p_tenant_id": _uuid_or_none(tenant_id, "tenant_id")}) or []

    def sync_directory(self, source_dir: Path | str, **kwargs: Any) -> dict[str, Any]:
        from supabase_easy_rag.ingestion.syncer import DocumentSyncer

        if not self.provider:
            raise EasyRagConfigurationError("sync_directory requires an embedding_provider")
        kwargs.setdefault("tenant_id", self.tenant_id)
        kwargs.setdefault("scope_id", self.scope_id)
        syncer = DocumentSyncer(
            postgrest_client=self.postgrest,
            embedding_provider=self.provider,
            schema_name=self.config.schema_name,
            chunk_size=self.config.chunk_size,
            chunk_overlap=self.config.chunk_overlap,
            enable_chunking=self.config.enable_chunking,
        )
        return syncer.sync_directory(source_root=Path(source_dir), **kwargs)


# --------------------------------------------------------------------------- async

# Providers that are not thread-safe (e.g. MLX, whose streams are bound to one thread) get
# one dedicated worker thread each, so their calls stay serialized on a single thread.
_SERIAL_EMBED_EXECUTORS: weakref.WeakKeyDictionary[BaseEmbeddingProvider, ThreadPoolExecutor] = (
    weakref.WeakKeyDictionary()
)
_SERIAL_EMBED_LOCK = threading.Lock()


def _embed_executor(provider: BaseEmbeddingProvider | None) -> ThreadPoolExecutor | None:
    if provider is None or getattr(provider, "supports_multithreading", True):
        return None  # the event loop's default executor
    with _SERIAL_EMBED_LOCK:
        executor = _SERIAL_EMBED_EXECUTORS.get(provider)
        if executor is None:
            executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="easy-rag-embed")
            _SERIAL_EMBED_EXECUTORS[provider] = executor
        return executor



class AsyncEasyRagClient(_ClientCore):
    """Asynchronous client (search, facets, tokens)."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.postgrest = AsyncPostgrestClient(
            base_url=f"{self.url}/rest/v1", schema=self.config.schema_name, headers=self.headers
        )

    async def rpc(self, fn: str, params: dict[str, Any]) -> Any:
        try:
            return (await self.postgrest.schema(self.config.schema_name).rpc(fn, params).execute()).data
        except Exception as exc:
            raise _wrap_error(fn, exc) from exc

    async def _search(self, kind: SearchKind, query: str, opts: SearchOptions) -> list[SearchResult]:
        if kind == "fts":
            call = self._search_call(kind, query, opts)
        else:
            # Query embedding is synchronous (HTTP client or local model): keep it off the event loop.
            loop = asyncio.get_running_loop()
            call = await loop.run_in_executor(
                _embed_executor(self.provider), self._search_call, kind, query, opts
            )
        results = _parse_results(await self.rpc(*call))
        expand = self._expand_call(results, opts)
        return _apply_expansion(results, await self.rpc(*expand), opts["expand_context"]) if expand else results  # type: ignore[typeddict-item]

    async def search_hybrid(self, query: str, **opts: Unpack[SearchOptions]) -> list[SearchResult]:
        return await self._search("hybrid", query, opts)

    async def search_vector(self, query: str, **opts: Unpack[SearchOptions]) -> list[SearchResult]:
        return await self._search("vector", query, opts)

    async def search_fts(self, query: str, **opts: Unpack[SearchOptions]) -> list[SearchResult]:
        return await self._search("fts", query, opts)

    async def get_facets(
        self,
        facet_type: str | None = None,
        facet_filter: FacetFilterInput | None = None,
        kb_token: str | None = _UNSET,
    ) -> list[dict[str, Any]]:
        return await self.rpc(*self._facets_call(facet_type, facet_filter, kb_token)) or []

    async def create_token(self, name: str, **kwargs: Any) -> tuple[str, dict[str, Any]]:
        return self._parse_created_token(await self.rpc(*self._create_token_call(name, **kwargs)))

    async def revoke_token(self, token_name_or_id: str) -> bool:
        return bool(await self.rpc("revoke_access_token", {"p_target": str(token_name_or_id).strip()}))

    async def list_tokens(self, tenant_id: str | uuid.UUID | None = None) -> list[dict[str, Any]]:
        return await self.rpc("list_access_tokens", {"p_tenant_id": _uuid_or_none(tenant_id, "tenant_id")}) or []

    async def list_vector_indexes(self, tenant_id: str | uuid.UUID | None = None) -> list[dict[str, Any]]:
        return await self.rpc("list_vector_indexes", {"p_tenant_id": _uuid_or_none(tenant_id, "tenant_id")}) or []
