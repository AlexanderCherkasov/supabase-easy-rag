from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Callable, Sequence
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from postgrest._sync.client import (
    SyncPostgrestClient,  # type: ignore[reportPrivateImportUsage]
)

from supabase_easy_rag.config import EasyRagConfig
from supabase_easy_rag.core.exceptions import EasyRagIngestionError
from supabase_easy_rag.core.models import ParsedDocument
from supabase_easy_rag.ingestion.chunker import CHUNKER_VERSION, Chunk, chunk_document
from supabase_easy_rag.ingestion.parser import parse_markdown_document
from supabase_easy_rag.providers.base import BaseEmbeddingProvider

SELECT_BATCH_SIZE = 100
RETRY_ATTEMPTS = 5
RETRY_BASE_DELAY_SECONDS = 1.0


def _is_transient_error(exc: Exception) -> bool:
    message = str(exc).lower()
    return any(
        marker in message
        for marker in (
            "'code': 502",
            "'code': 503",
            "'code': 504",
            "bad gateway",
            "gateway timeout",
            "temporarily unavailable",
            "connection error",
            "timed out",
        )
    )


def _provider_model(provider: BaseEmbeddingProvider) -> str | None:
    model = getattr(provider, "model_name", None) or getattr(provider, "model", None)
    return str(model) if model else None


def ingestion_fingerprint(content_checksum: str, config: dict[str, Any]) -> str:
    """SHA-256 over the document text checksum and the ingestion configuration.

    Stored in documents.checksum, so changing the embedding model, chunk size,
    overlap, chunking mode or chunker version re-indexes unchanged documents.
    """
    payload = json.dumps({"content": content_checksum, "config": config}, sort_keys=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def run_with_retry(operation_name: str, operation: Callable[[], Any]) -> Any:
    last_error: Exception | None = None
    for attempt in range(1, RETRY_ATTEMPTS + 1):
        try:
            return operation()
        except Exception as exc:
            last_error = exc
            if not _is_transient_error(exc) or attempt == RETRY_ATTEMPTS:
                raise
            delay = RETRY_BASE_DELAY_SECONDS * attempt
            time.sleep(delay)
    if last_error is not None:
        raise last_error
    raise EasyRagIngestionError(f"Unexpected retry state for {operation_name}")


class DocumentSyncer:
    """Incremental Markdown Document Syncer into Supabase."""

    def __init__(
        self,
        postgrest_client: SyncPostgrestClient,
        embedding_provider: BaseEmbeddingProvider,
        schema_name: str = "knowledgebase",
        chunk_size: int | None = None,
        chunk_overlap: int | None = None,
        enable_chunking: bool | None = None,
    ):
        self.client = postgrest_client
        self.provider = embedding_provider
        self.schema_name = schema_name
        self.enable_chunking = enable_chunking if enable_chunking is not None else True
        self.chunk_size = chunk_size or 800
        self.chunk_overlap = 100 if chunk_overlap is None else chunk_overlap

    def _table(self, name: str):
        return self.client.schema(self.schema_name).table(name)

    def sync_directory(
        self,
        source_root: Path,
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
        """Sync markdown files. Owner handling per RAG with Permissions guide:

        - owner_id: explicit UUID to assign to all synced docs (overrides metadata)
        - visibility: 'private' (default, assign owner), 'public' (owner_id = NULL, subject to global read permissions)
        - enable_chunking: True to split into chunks, False to store whole doc as single chunk
        - max_workers: Number of parallel worker threads for batch ingestion
        - force: If True, re-processes and re-chunks all documents regardless of checksum
        - tenant_id: Optional UUID of tenant in supabase-multitenancy
        - scope_id: Optional UUID of project / scope in supabase-multitenancy
        """
        source_root = source_root.resolve()
        markdown_files = sorted(p for p in source_root.rglob("*.md") if p.is_file())
        if pattern:
            lowered = pattern.lower()
            markdown_files = [f for f in markdown_files if lowered in f.as_posix().lower()]
        if limit is not None and limit >= 0:
            markdown_files = markdown_files[:limit]

        if not markdown_files:
            return {"files_seen": 0, "files_changed": 0, "status": "completed"}

        # 1. Log ingestion run start
        run_payload: dict[str, Any] = {
            "status": "running",
            "source_root": str(source_root),
            "files_seen": len(markdown_files),
            "started_at": datetime.now(timezone.utc).isoformat(),
        }
        if tenant_id:
            run_payload["tenant_id"] = tenant_id
        if owner_id:
            run_payload["user_id"] = owner_id

        run_response = run_with_retry(
            "start_ingestion_run",
            lambda: self._table("ingestion_runs")
            .insert(run_payload)
            .execute(),
        )
        run_row = (run_response.data or [{}])[0]
        run_id = run_row.get("id")
        caller_id = run_row.get("user_id")  # owner_id, or auth.uid() filled in by the database

        files_changed = 0
        try:
            # 2. Parse all documents
            parsed_docs: list[ParsedDocument] = [
                parse_markdown_document(f, source_root) for f in markdown_files
            ]
            # Resolve the same private destination for both comparison and writing.
            # An omitted owner in the SQL API can target a global document for KB admins.
            if tenant_id is None and visibility == "private" and not owner_id and caller_id:
                parsed_docs = [doc if doc.owner_id else replace(doc, owner_id=caller_id) for doc in parsed_docs]
            doc_keys = [doc.document_key for doc in parsed_docs]

            # 3. Check existing document checksums scoped to tenant/scope. document_key is unique
            #    within a tenant, one user's personal documents or the global KB, so outside a
            #    tenant several visible rows may share a key.
            rows_by_key: dict[str, list[dict[str, Any]]] = {}
            for start in range(0, len(doc_keys), SELECT_BATCH_SIZE):
                chunk = doc_keys[start : start + SELECT_BATCH_SIZE]

                def _fetch_existing(keys_batch: list[str] = chunk):
                    query = (
                        self._table("documents")
                        .select("id,document_key,checksum,owner_id")
                        .in_("document_key", keys_batch)
                    )
                    if tenant_id is not None:
                        query = query.eq("tenant_id", tenant_id)
                    else:
                        query = query.is_("tenant_id", "null")
                    if scope_id is not None:
                        query = query.eq("scope_id", scope_id)
                    return query.execute()

                resp = run_with_retry("fetch_existing_docs", _fetch_existing)
                for row in resp.data or []:
                    if isinstance(row, dict):
                        rows_by_key.setdefault(row["document_key"], []).append(row)

            existing_map: dict[str, dict[str, Any]] = {}
            for doc in parsed_docs:
                rows = rows_by_key.get(doc.document_key, [])
                if tenant_id is None:
                    owner = owner_id or doc.owner_id
                    rows = [r for r in rows if r.get("owner_id") == owner]
                if rows:
                    existing_map[doc.document_key] = rows[0]

            # 4. Filter only changed or new documents (or all if force=True).
            #    The fingerprint covers the text and the ingestion configuration.
            fingerprint_config = self._fingerprint_config(enable_chunking, chunk_size, chunk_overlap)
            fingerprints = {
                doc.document_key: ingestion_fingerprint(doc.checksum, fingerprint_config)
                for doc in parsed_docs
            }
            if force:
                changed_docs = parsed_docs
            else:
                changed_docs = [
                    doc
                    for doc in parsed_docs
                    if doc.document_key not in existing_map
                    or existing_map[doc.document_key].get("checksum") != fingerprints[doc.document_key]
                ]

            files_changed = len(changed_docs)

            # 5. Process changed documents in parallel batches (or inline if provider is not thread-safe)
            batches = [changed_docs[i : i + batch_size] for i in range(0, len(changed_docs), batch_size)]
            effective_workers = (
                1 if not getattr(self.provider, "supports_multithreading", True) else max_workers
            )

            if effective_workers > 1 and len(batches) > 1:
                from concurrent.futures import ThreadPoolExecutor, as_completed

                def _worker_task(batch_docs: list[ParsedDocument]) -> None:
                    self._process_batch(
                        batch_docs,
                        fingerprints,
                        owner_id=owner_id,
                        visibility=visibility,
                        enable_chunking=enable_chunking,
                        chunk_size=chunk_size,
                        chunk_overlap=chunk_overlap,
                        tenant_id=tenant_id,
                        scope_id=scope_id,
                    )

                with ThreadPoolExecutor(max_workers=effective_workers) as executor:
                    futures = [executor.submit(_worker_task, b) for b in batches]
                    for f in as_completed(futures):
                        f.result()
            else:
                for batch in batches:
                    self._process_batch(
                        batch,
                        fingerprints,
                        owner_id=owner_id,
                        visibility=visibility,
                        enable_chunking=enable_chunking,
                        chunk_size=chunk_size,
                        chunk_overlap=chunk_overlap,
                        tenant_id=tenant_id,
                        scope_id=scope_id,
                    )

            # 6. Mark ingestion run completed
            if run_id:
                self._table("ingestion_runs").update(
                    {
                        "status": "completed",
                        "files_changed": files_changed,
                        "completed_at": datetime.now(timezone.utc).isoformat(),
                    }
                ).eq("id", run_id).execute()


            return {
                "files_seen": len(markdown_files),
                "files_changed": files_changed,
                "status": "completed",
            }
        except Exception as exc:
            if run_id:
                self._table("ingestion_runs").update(
                    {
                        "status": "failed",
                        "error_summary": str(exc),
                        "completed_at": datetime.now(timezone.utc).isoformat(),
                    }
                ).eq("id", run_id).execute()
            raise EasyRagIngestionError(f"Directory sync failed: {exc}") from exc

    def _fingerprint_config(
        self,
        enable_chunking: bool | None = None,
        chunk_size: int | None = None,
        chunk_overlap: int | None = None,
    ) -> dict[str, Any]:
        """Everything besides the text that decides what gets stored for a document."""
        use_chunking = enable_chunking if enable_chunking is not None else self.enable_chunking
        return {
            "chunker_version": CHUNKER_VERSION,
            "ingestion_version": "full-text-unicode-facets-v1",
            "enable_chunking": bool(use_chunking),
            "chunk_size": chunk_size or self.chunk_size,
            "chunk_overlap": self.chunk_overlap if chunk_overlap is None else chunk_overlap,
            "embedding_provider": type(self.provider).__name__,
            "embedding_model": _provider_model(self.provider),
        }

    def _process_batch(
        self,
        docs: Sequence[ParsedDocument],
        fingerprints: dict[str, str],
        owner_id: str | None = None,
        visibility: str = "private",
        enable_chunking: bool | None = None,
        chunk_size: int | None = None,
        chunk_overlap: int | None = None,
        tenant_id: str | None = None,
        scope_id: str | None = None,
    ) -> None:
        if not docs:
            return

        use_chunking = enable_chunking if enable_chunking is not None else self.enable_chunking
        c_size = chunk_size or self.chunk_size
        c_overlap = self.chunk_overlap if chunk_overlap is None else chunk_overlap

        doc_chunks: dict[str, list[Chunk]] = {}
        all_texts: list[str] = []
        for doc in docs:
            chunks = chunk_document(
                doc.content,
                doc.sections,
                chunk_size=c_size,
                chunk_overlap=c_overlap,
                enable_chunking=use_chunking,
            )
            if not chunks:
                # Heading-only documents still need a searchable representation.
                chunks = [Chunk(content=doc.content, chunk_index=0, char_count=len(doc.content),
                                token_count=doc.token_count or 0)]
            doc_chunks[doc.document_key] = chunks
            all_texts.extend(c.content for c in chunks)

        # Embed before any write: a provider failure leaves the database untouched.
        embeddings = self.provider.embed_texts(all_texts)
        if len(embeddings) != len(all_texts):
            raise EasyRagIngestionError(
                f"Embedding provider returned {len(embeddings)} vectors for {len(all_texts)} chunks"
            )
        provider_model = _provider_model(self.provider)
        embed_idx = 0

        for doc in docs:
            # Owner per RLS guide: explicit param > document metadata > public (NULL) or DB default auth.uid().
            # Key absent -> new rows get auth.uid(), existing rows keep their owner.
            doc_payload: dict[str, Any] = {
                "document_key": doc.document_key,
                "title": doc.title,
                "top_level_category": doc.top_level_category,
                "metadata": doc.metadata,
                "checksum": fingerprints[doc.document_key],
            }
            effective_owner = owner_id or doc.owner_id
            if effective_owner is not None:
                doc_payload["owner_id"] = effective_owner
            elif visibility == "public":
                doc_payload["owner_id"] = None
            if tenant_id is not None:
                doc_payload["tenant_id"] = tenant_id
            if scope_id is not None:
                doc_payload["scope_id"] = scope_id

            sections = [
                {
                    "id": sec.id,
                    "parent_section_id": sec.parent_section_id,
                    "heading": sec.heading,
                    "level": sec.level,
                    "sort_order": sec.sort_order,
                    "metadata": sec.metadata,
                }
                for sec in doc.sections
            ]

            chunk_meta: dict[str, Any] = {**doc.metadata, "document_key": doc.document_key}
            if doc.facet_path:
                chunk_meta["facet_path"] = doc.facet_path
            if provider_model:
                chunk_meta["model"] = provider_model
            chunks = []
            for ch in doc_chunks[doc.document_key]:
                chunks.append(
                    {
                        "section_id": ch.section_id,
                        "chunk_index": ch.chunk_index,
                        "content": ch.content,
                        "metadata": chunk_meta,
                        "token_count": ch.token_count,
                        "char_count": ch.char_count,
                        "embedding": [float(x) for x in embeddings[embed_idx]],
                    }
                )
                embed_idx += 1

            facets_by_key: dict[str, dict[str, Any]] = {}
            for f in doc.facets:
                facets_by_key[f.facet_key] = {
                    "facet_type": f.facet_type,
                    "facet_key": f.facet_key,
                    "label": f.label,
                    "parent_facet_key": f.parent_facet_key,
                    "sort_order": f.sort_order,
                    "metadata": f.metadata,
                }

            params = {
                "p_document": doc_payload,
                "p_sections": sections,
                "p_chunks": chunks,
                "p_facets": list(facets_by_key.values()),
            }
            # One transaction per document: the fingerprint is committed together with its
            # sections, chunks and facets, or not at all. Retrying the whole call is idempotent.
            run_with_retry(
                "sync_document",
                lambda p=params: self.client.schema(self.schema_name).rpc("sync_document", p).execute(),  # type: ignore[misc]
            )
