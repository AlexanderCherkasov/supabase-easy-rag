import unittest
import uuid
from pathlib import Path
from unittest.mock import MagicMock

from supabase_easy_rag.config import EasyRagConfig, ProviderConfig
from supabase_easy_rag.core.client import EasyRagClient
from supabase_easy_rag.core.exceptions import EasyRagConfigurationError
from supabase_easy_rag.security.tokens import TokenManager, generate_secure_token, hash_token


class TestSecurity(unittest.TestCase):
    def test_tenant_upgrade_migration_is_explicit_and_ordered(self):
        migration = Path(__file__).parents[1] / "supabase" / "migrations" / "20260823000003_tenant_scoped_access_tokens.sql"
        sql = migration.read_text(encoding="utf-8")
        self.assertNotIn("pg_get_functiondef", sql)
        for function_name in (
            "match_chunks_by_embedding",
            "search_chunks_full_text",
            "search_chunks_hybrid",
            "get_navigation_facets",
        ):
            self.assertIn(f"CREATE OR REPLACE FUNCTION knowledgebase.{function_name}", sql)
        self.assertIn("SET search_path = pg_catalog, public, extensions, knowledgebase", sql)
        self.assertIn("ADD COLUMN IF NOT EXISTS tenant_id", sql)

    def test_token_generation_and_hashing(self):
        token = generate_secure_token(prefix="test_")
        self.assertTrue(token.startswith("test_"))
        self.assertGreater(len(token), 20)

        token_hash = hash_token(token)
        self.assertEqual(len(token_hash), 64)
        self.assertEqual(token_hash, hash_token(token))

    def test_revoke_token_by_uuid(self):
        mock_client = MagicMock()
        mock_table = MagicMock()
        mock_client.schema.return_value.table.return_value = mock_table
        mock_update = MagicMock()
        mock_table.update.return_value = mock_update
        mock_eq = MagicMock()
        mock_update.eq.return_value = mock_eq
        mock_eq.execute.return_value.data = [{"id": "123e4567-e89b-12d3-a456-426614174000"}]

        manager = TokenManager(postgrest_client=mock_client)
        test_uuid = str(uuid.uuid4())
        res = manager.revoke_token(test_uuid)

        self.assertTrue(res)
        mock_table.update.assert_called_once_with({"is_active": False})
        mock_update.eq.assert_called_once_with("id", test_uuid)

    def test_revoke_token_by_name_and_injection_safety(self):
        mock_client = MagicMock()
        mock_table = MagicMock()
        mock_client.schema.return_value.table.return_value = mock_table
        mock_update = MagicMock()
        mock_table.update.return_value = mock_update
        mock_eq = MagicMock()
        mock_update.eq.return_value = mock_eq
        mock_eq.execute.return_value.data = [{"id": "some-id"}]

        manager = TokenManager(postgrest_client=mock_client)
        # Even with injection syntax containing comma and operators
        injection_attempt = "prod_token,is_active.eq.true"
        res = manager.revoke_token(injection_attempt)

        self.assertTrue(res)
        mock_table.update.assert_called_once_with({"is_active": False})
        mock_update.eq.assert_called_once_with("token_name", injection_attempt)

    def test_create_token_global_and_tenant_scoped_payloads(self):
        mock_client = MagicMock()
        mock_table = MagicMock()
        mock_client.schema.return_value.table.return_value = mock_table
        mock_table.insert.return_value.execute.return_value.data = [{"tenant_id": None}]
        manager = TokenManager(postgrest_client=mock_client)

        manager.create_token("global")
        global_payload = mock_table.insert.call_args.args[0]
        self.assertIsNone(global_payload["tenant_id"])

        tenant_id = str(uuid.uuid4())
        manager.create_token("scoped", tenant_id=tenant_id)
        scoped_payload = mock_table.insert.call_args.args[0]
        self.assertEqual(scoped_payload["tenant_id"], tenant_id)

    def test_create_token_rejects_invalid_tenant_uuid(self):
        manager = TokenManager(postgrest_client=MagicMock())
        with self.assertRaises(ValueError):
            manager.create_token("scoped", tenant_id="not-a-uuid")
        with self.assertRaises(ValueError):
            manager.create_token("scoped", tenant_id="  ")

    def test_client_rls_requires_anon_key(self):
        dummy_provider = ProviderConfig(provider="openai_like", model="test", endpoint="http://localhost", api_key="sk-test")
        cfg = EasyRagConfig(
            supabase_url="http://localhost:54321",
            supabase_service_role_key="secret-service-role-key",
            supabase_anon_key="",  # empty anon key
            knowledgebase_access_token="",
            schema_name="knowledgebase",
            embedding=dummy_provider,
            chat_nano=dummy_provider,
            chat_mini=dummy_provider,
            azure_nano=dummy_provider,
            azure_mini=dummy_provider,
            azure_embedding=dummy_provider,
            embedding_model="test",
            embedding_dim=1536,
            batch_size=20,
            default_match_count=5,
            use_rls=False,
            enable_chunking=True,
            chunk_size=800,
            chunk_overlap=100,
            openai_api_key="sk-test",
            openai_endpoint=None,
            openai_api_version=None,
        )
        # Enabling RLS mode without anon_key must raise EasyRagConfigurationError
        with self.assertRaises(EasyRagConfigurationError):
            EasyRagClient(config=cfg, use_rls=True)

    def test_tenant_scoped_row_helpers_and_hybrid_perf_validity(self):
        root = Path(__file__).parents[1]
        schema_sql = (root / "sql" / "01_schema.sql").read_text(encoding="utf-8")
        functions_sql = (root / "sql" / "02_functions.sql").read_text(encoding="utf-8")
        perf_mig = (root / "supabase" / "migrations" / "20260824000006_optimize_hybrid_search_query_plan.sql").read_text(encoding="utf-8")
        rls_mig = (root / "supabase" / "migrations" / "20261126000006_fix_org_multitenancy_rls_and_fks.sql").read_text(encoding="utf-8")

        for sql in (schema_sql, rls_mig):
            for required in (
                "can_read_document_row",
                "can_write_document_row",
                "can_insert_document",
                "can_read_document",
                "can_write_document",
                "documents_select_scoped",
                "documents_insert_scoped",
                "documents_update_scoped",
                "documents_delete_scoped",
                "api.has_access",
                "documents.read",
                "documents.write",
                "CASE WHEN p_scope_id IS NULL THEN NULL ELSE ARRAY[p_scope_id] END",
                "api.can_read_global_scope(uuid)",
            ):
                self.assertIn(required, sql)
            self.assertNotIn("api.has_permission", sql)
            self.assertNotIn("EXCEPTION WHEN OTHERS THEN\n                NULL;", sql)
            self.assertNotIn("EXCEPTION WHEN OTHERS THEN\n            NULL;", sql)

        for sql in (schema_sql, perf_mig):
            self.assertIn("idx_kb_chunks_hnsw_all_1536", sql)
            self.assertIn("idx_kb_chunks_hnsw_all_1024", sql)
        for sql in (functions_sql, perf_mig):
            self.assertIn("top_candidates AS", sql)

    def test_hnsw_cast_dispatch_multilingual_fts_and_word_boundary_chunker(self):
        from supabase_easy_rag.ingestion.chunker import chunk_text

        root = Path(__file__).parents[1]
        schema_sql = (root / "sql" / "01_schema.sql").read_text(encoding="utf-8")
        functions_sql = (root / "sql" / "02_functions.sql").read_text(encoding="utf-8")
        dispatch_mig = (
            root / "supabase" / "migrations" / "20261126000007_hnsw_cast_dispatch_and_multilingual_fts.sql"
        ).read_text(encoding="utf-8")

        for sql in (schema_sql, dispatch_mig):
            self.assertIn("to_tsvector('russian'::regconfig", sql)
        for sql in (functions_sql, dispatch_mig):
            self.assertIn("knowledgebase.build_fts_queries", sql)
            self.assertIn("authorized_docs AS MATERIALIZED", sql)
            self.assertIn("(c.embedding::vector(%1$s)) <=> ($1::vector(%1$s))", sql)

        gin_mig = (
            root / "supabase" / "migrations" / "20261126000008_fast_gin_fts_and_definer_rls_search.sql"
        ).read_text(encoding="utf-8")
        self.assertIn("fastupdate = off", schema_sql)
        self.assertIn("fastupdate = off", gin_mig)
        for sql in (functions_sql, gin_mig):
            self.assertIn("rls_acl_groups AS MATERIALIZED", sql)
            self.assertIn("_search_chunks_rls_exec", sql)
            self.assertIn("current_user IN ('postgres', 'supabase_admin', 'service_role')", sql)
            self.assertIn("REVOKE ALL ON FUNCTION knowledgebase._search_chunks_hybrid_core", sql)
            self.assertNotIn("COALESCE(current_setting('request.jwt.claim.role', true), '') = 'service_role'", sql)

        # PUBLIC holds EXECUTE by default: anon must be locked out via PUBLIC, and index DDL is admin-only
        for sql in (functions_sql, gin_mig):
            self.assertIn("REVOKE EXECUTE ON ALL FUNCTIONS IN SCHEMA knowledgebase FROM PUBLIC, anon;", sql)
            self.assertIn("REVOKE EXECUTE ON FUNCTION knowledgebase.drop_vector_index(INT, UUID) FROM authenticated;", sql)
            self.assertNotIn("GRANT EXECUTE ON FUNCTION knowledgebase.get_navigation_facets_rls(TEXT) TO anon;", sql)
            self.assertIn("d.tenant_id = v_tenant_id", sql)
            self.assertIn("($13 IS NULL AND d.top_level_category IS DISTINCT FROM 'system')", sql)
        self.assertNotIn("drop_vector_index(INT, UUID) TO service_role, authenticated", functions_sql)
        # can_read/write_document_row must trust Postgres role/session_user, never forgeable JWT claim GUC
        self.assertNotIn("current_setting('request.jwt.claim.role', true)", schema_sql)
        self.assertIn("COALESCE(NULLIF(current_setting('role', true), 'none'), session_user)", schema_sql)
        self.assertIn("COALESCE(NULLIF(current_setting('role', true), 'none'), session_user)", gin_mig)

        # Verify chunker never starts a chunk mid-word when overlapping
        text = " ".join(f"word{i:03d}_payload" for i in range(60))
        chunks = chunk_text(text, chunk_size=120, chunk_overlap=35)
        self.assertGreater(len(chunks), 2)
        for ch in chunks[1:]:
            first_token = ch.content.split()[0]
            self.assertTrue(
                first_token.startswith("word"),
                f"Chunk started mid-word: {first_token!r} in {ch.content[:40]!r}",
            )


if __name__ == "__main__":
    unittest.main()
