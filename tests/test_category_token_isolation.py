import unittest
from unittest.mock import MagicMock

from supabase_easy_rag.config import EasyRagConfig
from supabase_easy_rag.core.client import EasyRagClient
from supabase_easy_rag.retrieval.engine import RetrievalEngine


class TestCategoryAndScopeIsolation(unittest.TestCase):
    """Verifies category & multitenancy scope forwarding in RLS-only retrieval."""

    def setUp(self):
        self.tenant_id = "tenant-111"
        self.scope_id = "scope-222"

    def test_retrieval_engine_passes_category_and_multitenancy_parameters(self):
        mock_postgrest = MagicMock()
        mock_rpc = MagicMock()
        mock_postgrest.schema.return_value.rpc.return_value = mock_rpc
        mock_rpc.execute.return_value.data = []

        mock_provider = MagicMock()
        mock_provider.embed_query.return_value = [0.1, 0.2]

        engine = RetrievalEngine(postgrest_client=mock_postgrest, embedding_provider=mock_provider)

        engine.search_hybrid(
            query="test query",
            tenant_id=self.tenant_id,
            scope_id=self.scope_id,
            include_global=True,
            allowed_categories=["general", "knowledge"],
        )

        mock_postgrest.schema.return_value.rpc.assert_called_with(
            "search_chunks_hybrid_rls",
            {
                "p_query": "test query",
                "p_query_embedding": [0.1, 0.2],
                "p_match_count": 5,
                "p_facet_keys": None,
                "p_candidate_count": None,
                "p_rrf_k": 60,
                "p_vector_weight": 1.0,
                "p_text_weight": 1.0,
                "p_fts_config": "english",
                "p_min_vector_similarity": None,
                "p_tenant_id": self.tenant_id,
                "p_scope_id": self.scope_id,
                "p_include_global": True,
                "p_allowed_categories": ["general", "knowledge"],
            },
        )

    def test_client_search_forwards_category_and_scope(self):
        mock_provider = MagicMock()
        mock_retrieval = MagicMock()

        mock_config = EasyRagConfig(
            supabase_url="https://example.supabase.co",
            supabase_anon_key="sb_publishable_123",
            schema_name="knowledgebase",
        )

        client = EasyRagClient(
            supabase_url="https://example.supabase.co",
            supabase_key="sb_publishable_123",
            embedding_provider=mock_provider,
            config=mock_config,
            tenant_id=self.tenant_id,
            scope_id=self.scope_id,
            include_global=False,
        )
        client.retrieval = mock_retrieval

        client.search_vector(
            query="find docs",
            allowed_categories=["guides"],
        )

        mock_retrieval.search_vector.assert_called_with(
            query="find docs",
            kb_token=None,
            match_count=5,
            facet_keys=None,
            min_vector_similarity=None,
            expand_context=None,
            tenant_id=self.tenant_id,
            scope_id=self.scope_id,
            include_global=False,
            allowed_categories=["guides"],
            model_name=None,
        )

    def test_token_mode_routes_to_by_token_rpcs_and_safe_context_expansion(self):
        mock_postgrest = MagicMock()
        mock_rpc = MagicMock()
        mock_postgrest.schema.return_value.rpc.return_value = mock_rpc
        mock_rpc.execute.side_effect = [
            MagicMock(
                data=[
                    {
                        "chunk_id": "c1",
                        "document_id": "doc-1",
                        "document_title": "Guide",
                        "section_title": "Intro",
                        "section_id": "sec-1",
                        "chunk_text": "Part 1",
                        "hybrid_score": 0.9,
                    }
                ]
            ),
            MagicMock(
                data=[
                    {"document_id": "doc-1", "section_id": "sec-1", "chunk_index": 0, "content": "Part 1"},
                    {"document_id": "doc-1", "section_id": "sec-1", "chunk_index": 1, "content": "Part 2"},
                ]
            ),
        ]
        mock_provider = MagicMock()
        mock_provider.embed_query.return_value = [0.1, 0.2]

        engine = RetrievalEngine(postgrest_client=mock_postgrest, embedding_provider=mock_provider)
        results = engine.search_hybrid(
            query="guide",
            kb_token="kb_live_token123",
            expand_context="section",
        )

        self.assertEqual(len(results), 1)
        self.assertEqual(results[0].expanded_text, "Part 1\n\nPart 2")
        mock_postgrest.schema.return_value.table.assert_not_called()
        calls = [c[0][0] for c in mock_postgrest.schema.return_value.rpc.call_args_list]
        self.assertEqual(calls, ["search_chunks_hybrid_by_token", "expand_chunk_context_by_token"])

    def test_client_for_token_and_for_user_isolation(self):
        base = EasyRagClient(
            supabase_url="https://example.supabase.co",
            supabase_key="sb_publishable_123",
        )
        tok_client = base.for_token("kb_live_external_abc")
        self.assertEqual(tok_client.kb_token, "kb_live_external_abc")
        self.assertIsNone(tok_client.user_jwt)

        user_client = tok_client.for_user("header.payload.sig")
        self.assertIsNone(user_client.kb_token)
        self.assertEqual(user_client.user_jwt, "header.payload.sig")


if __name__ == "__main__":
    unittest.main()
