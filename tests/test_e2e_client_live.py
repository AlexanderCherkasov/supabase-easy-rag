"""Live End-to-End Client Test Suite for EasyRagClient and AsyncEasyRagClient (RLS-Only).

Requires explicit environment variables (zero hardcoded keys):
  - SUPABASE_URL
  - SUPABASE_PUBLISHABLE_KEY (or SUPABASE_ANON_KEY)
  - SUPABASE_USER_JWT (an authenticated Supabase Auth user JWT)
"""

from __future__ import annotations

import os
import shutil
import tempfile
import unittest
import uuid
from collections.abc import Sequence
from pathlib import Path

from supabase_easy_rag.config import EasyRagConfig
from supabase_easy_rag.core.client import AsyncEasyRagClient, EasyRagClient
from supabase_easy_rag.providers.base import BaseEmbeddingProvider


class MockDeterministicEmbeddingProvider(BaseEmbeddingProvider):
    """Deterministic embedding provider for repeatable E2E tests."""

    def __init__(self, dimension: int = 1536):
        self._dim = dimension

    def embed_texts(self, texts: Sequence[str]) -> list[list[float]]:
        embeddings: list[list[float]] = []
        for text in texts:
            val = float(abs(hash(text)) % 1000) / 1000.0
            vec = [val] * self._dim
            norm = (sum(x * x for x in vec)) ** 0.5 or 1.0
            embeddings.append([x / norm for x in vec])
        return embeddings


def _get_live_rls_config() -> tuple[str, str, str]:
    supabase_url = (os.environ.get("SUPABASE_URL") or "").strip()
    anon_key = (
        os.environ.get("SUPABASE_PUBLISHABLE_KEY")
        or os.environ.get("SUPABASE_ANON_KEY")
        or ""
    ).strip()
    user_jwt = (
        os.environ.get("SUPABASE_USER_JWT")
        or os.environ.get("SUPABASE_ACCESS_TOKEN")
        or ""
    ).strip()
    return supabase_url, anon_key, user_jwt


def _is_live_rls_ready() -> bool:
    url, anon_key, user_jwt = _get_live_rls_config()
    if not (url and anon_key and user_jwt):
        return False
    try:
        import httpx

        r = httpx.get(f"{url.rstrip('/')}/rest/v1/", timeout=1.0)
        return r.status_code in (200, 401, 404)
    except Exception:
        return False


@unittest.skipUnless(
    _is_live_rls_ready(),
    "Set SUPABASE_URL, SUPABASE_PUBLISHABLE_KEY (or SUPABASE_ANON_KEY), and SUPABASE_USER_JWT to run live RLS E2E tests",
)
class TestLiveClientE2E(unittest.IsolatedAsyncioTestCase):
    """Live RLS-only E2E test suite for EasyRagClient and AsyncEasyRagClient."""

    @classmethod
    def setUpClass(cls):
        cls.url, cls.anon_key, cls.user_jwt = _get_live_rls_config()
        cls.provider = MockDeterministicEmbeddingProvider(dimension=1536)
        cls.config = EasyRagConfig(
            supabase_url=cls.url,
            supabase_anon_key=cls.anon_key,
            user_jwt=cls.user_jwt,
            schema_name="knowledgebase",
            embedding_model="mock-deterministic",
            embedding_dim=1536,
            batch_size=10,
            default_match_count=5,
            enable_chunking=True,
            chunk_size=500,
            chunk_overlap=50,
        )

    def setUp(self):
        self.test_dir = tempfile.mkdtemp(prefix="easy_rag_e2e_")
        self.addCleanup(shutil.rmtree, self.test_dir, ignore_errors=True)
        self.client = EasyRagClient(
            supabase_url=self.url,
            supabase_key=self.anon_key,
            embedding_provider=self.provider,
            config=self.config,
            user_jwt=self.user_jwt,
        )

    def test_live_sync_directory_incremental_and_expansion(self):
        u_id = uuid.uuid4().hex[:6]
        doc1 = Path(self.test_dir) / f"database_guide_{u_id}.md"
        doc1.write_text(
            f"""---
title: PostgreSQL Distributed Guide {u_id}
category: databases
---

# PostgreSQL Distributed Guide {u_id}

Overview of distributed relational databases and consensus.

## Raft Consensus Architecture

Raft consensus ensures strong consistency across all cluster replicas.
When a leader node fails, the candidate election begins immediately.

## Failover Mechanisms

Failover is coordinated via heartbeats and split-brain prevention guards.
""",
            encoding="utf-8",
        )

        run_stats = self.client.sync_directory(source_dir=self.test_dir, batch_size=10)
        self.assertEqual(run_stats["files_seen"], 1)
        self.assertEqual(run_stats["files_changed"], 1)

        run_stats_2 = self.client.sync_directory(source_dir=self.test_dir, batch_size=10)
        self.assertEqual(run_stats_2["files_seen"], 1)
        self.assertEqual(run_stats_2["files_changed"], 0)

        results = self.client.search_hybrid(query="Raft consensus and leader election", match_count=5)
        self.assertGreater(len(results), 0)
        self.assertIn("Raft", results[0].chunk_text)

        sec_results = self.client.search_hybrid(query="Raft consensus", match_count=1, expand_context="section")
        self.assertEqual(len(sec_results), 1)
        self.assertIn("Raft consensus ensures strong consistency", sec_results[0].expanded_text or "")

        doc_results = self.client.search_hybrid(query="Raft consensus", match_count=1, expand_context="document")
        self.assertEqual(len(doc_results), 1)
        self.assertIn("Failover Mechanisms", doc_results[0].expanded_text or "")

    def test_live_facets_navigation(self):
        facets = self.client.get_facets()
        self.assertIsInstance(facets, list)

    async def test_async_live_search_hybrid_and_facets(self):
        async_client = AsyncEasyRagClient(
            supabase_url=self.url,
            supabase_key=self.anon_key,
            embedding_provider=self.provider,
            config=self.config,
            user_jwt=self.user_jwt,
        )
        results = await async_client.search_hybrid(query="PostgreSQL", match_count=3)
        self.assertIsInstance(results, list)

        facets = await async_client.get_facets()
        self.assertIsInstance(facets, list)


if __name__ == "__main__":
    unittest.main()
