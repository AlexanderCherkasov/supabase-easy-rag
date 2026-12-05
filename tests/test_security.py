import base64
import json
import os
import unittest
from pathlib import Path
from unittest.mock import patch

from supabase_easy_rag.config import EasyRagConfig
from supabase_easy_rag.core.client import AsyncEasyRagClient, EasyRagClient
from supabase_easy_rag.core.exceptions import EasyRagConfigurationError
from supabase_easy_rag.retrieval.postgrest_client import (
    assert_not_service_role_key,
    create_async_postgrest_client,
    create_postgrest_client,
    create_rls_client,
)


def _make_fake_jwt(payload: dict) -> str:
    header = base64.urlsafe_b64encode(json.dumps({"alg": "HS256", "typ": "JWT"}).encode()).decode().rstrip("=")
    body = base64.urlsafe_b64encode(json.dumps(payload).encode()).decode().rstrip("=")
    return f"{header}.{body}.fake-signature"


class TestSecurity(unittest.TestCase):
    def test_service_role_jwt_and_secret_keys_are_strictly_rejected(self):
        service_jwt = _make_fake_jwt({"role": "service_role", "iss": "supabase"})
        anon_jwt = _make_fake_jwt({"role": "anon", "iss": "supabase"})
        user_jwt = _make_fake_jwt({"role": "authenticated", "sub": "11111111-1111-1111-1111-111111111111"})

        # Direct validator checks
        for bad_key in (service_jwt, "sb_secret_abc123"):
            with self.assertRaises(EasyRagConfigurationError):
                assert_not_service_role_key(bad_key)

        # Valid publishable/anon and authenticated JWT pass
        assert_not_service_role_key(anon_jwt)
        assert_not_service_role_key("sb_publishable_abc123")
        assert_not_service_role_key(user_jwt, label="user_jwt")

        # PostgREST client constructors reject service_role in BOTH supabase_key and user_jwt
        with self.assertRaises(EasyRagConfigurationError):
            create_postgrest_client("https://example.supabase.co", service_jwt)
        with self.assertRaises(EasyRagConfigurationError):
            create_postgrest_client("https://example.supabase.co", "sb_secret_prod_key")
        with self.assertRaises(EasyRagConfigurationError):
            create_postgrest_client("https://example.supabase.co", anon_jwt, user_jwt=service_jwt)
        with self.assertRaises(EasyRagConfigurationError):
            create_rls_client("https://example.supabase.co", anon_jwt, service_jwt)
        with self.assertRaises(EasyRagConfigurationError):
            create_async_postgrest_client("https://example.supabase.co", service_jwt)

        # High-level clients reject service_role keys and secret keys
        with self.assertRaises(EasyRagConfigurationError):
            EasyRagClient(supabase_url="https://example.supabase.co", supabase_key=service_jwt)
        with self.assertRaises(EasyRagConfigurationError):
            EasyRagClient(supabase_url="https://example.supabase.co", supabase_key="sb_secret_key")
        with self.assertRaises(EasyRagConfigurationError):
            EasyRagClient(supabase_url="https://example.supabase.co", supabase_key=anon_jwt, user_jwt=service_jwt)
        with self.assertRaises(EasyRagConfigurationError):
            AsyncEasyRagClient(supabase_url="https://example.supabase.co", supabase_key=service_jwt)

        # for_user() also rejects service_role JWT
        base_client = EasyRagClient(supabase_url="https://example.supabase.co", supabase_key=anon_jwt)
        with self.assertRaises(EasyRagConfigurationError):
            base_client.for_user(user_jwt=service_jwt)

    def test_config_never_reads_service_role_env_and_requires_anon_key(self):
        service_jwt = _make_fake_jwt({"role": "service_role"})
        with patch.dict(
            os.environ,
            {
                "SUPABASE_URL": "http://localhost:54321",
                "SUPABASE_SERVICE_ROLE_KEY": service_jwt,
                "SUPABASE_SECRET_KEY": "sb_secret_should_be_ignored",
                "SUPABASE_PUBLISHABLE_KEY": "",
                "SUPABASE_ANON_KEY": "",
            },
            clear=False,
        ):
            cfg = EasyRagConfig.from_env()
            self.assertEqual(cfg.supabase_anon_key, "")
            self.assertFalse(hasattr(cfg, "supabase_service_role_key"))
            with self.assertRaises(EasyRagConfigurationError):
                EasyRagClient(config=cfg)

    def test_sql_and_migration_enforce_rls_only_and_zero_service_role(self):
        root = Path(__file__).parents[1]
        schema_sql = (root / "sql" / "01_schema.sql").read_text(encoding="utf-8")
        functions_sql = (root / "sql" / "02_functions.sql").read_text(encoding="utf-8")

        migration_files = sorted((root / "supabase" / "migrations").glob("*.sql"))
        self.assertEqual(
            [p.name for p in migration_files],
            [
                "20261205000001_knowledgebase_schema.sql",
                "20261205000002_knowledgebase_functions.sql",
            ],
            "Migrations must stay squashed to the 2 canonical core files with no legacy deltas",
        )
        self.assertEqual(migration_files[0].read_text(encoding="utf-8"), schema_sql)
        self.assertEqual(migration_files[1].read_text(encoding="utf-8"), functions_sql)

        for required in (
            "can_read_document_row",
            "can_write_document_row",
            "api.has_access",
            "documents.read",
            "documents.write",
            "CASE WHEN p_scope_id IS NULL THEN NULL ELSE ARRAY[p_scope_id] END",
            "api.can_read_global_scope(uuid)",
            "api.can_read_global_category(text)",
            "api.can_write_global_scope(uuid)",
            "is_kb_admin",
            "REVOKE ALL ON SCHEMA knowledgebase FROM service_role;",
            "IF v_role IN ('postgres', 'supabase_admin') THEN",
        ):
            self.assertIn(required, schema_sql)
        self.assertNotIn("GRANT USAGE ON SCHEMA knowledgebase TO service_role", schema_sql)
        self.assertNotIn("GRANT ALL ON ALL TABLES IN SCHEMA knowledgebase TO service_role", schema_sql)
        self.assertNotIn("TO authenticated, service_role", schema_sql)
        self.assertNotIn("('postgres', 'supabase_admin', 'service_role')", schema_sql)
        self.assertNotIn("current_setting('request.jwt.claim.role', true)", schema_sql)
        self.assertNotIn("api.has_permission", schema_sql)
        self.assertNotIn("EXCEPTION WHEN OTHERS THEN\n                NULL;", schema_sql)
        self.assertNotIn("EXCEPTION WHEN OTHERS THEN\n            NULL;", schema_sql)

        self.assertIn("rls_acl_groups AS MATERIALIZED", functions_sql)
        self.assertIn("_search_chunks_rls_exec", functions_sql)
        self.assertIn("IF current_user IN ('postgres', 'supabase_admin') THEN", functions_sql)
        self.assertIn("REVOKE EXECUTE ON ALL FUNCTIONS IN SCHEMA knowledgebase FROM PUBLIC, anon, authenticated;", functions_sql)
        self.assertIn("REVOKE EXECUTE ON ALL FUNCTIONS IN SCHEMA knowledgebase FROM service_role;", functions_sql)
        self.assertNotIn("TO service_role", functions_sql)
        self.assertNotIn("TO authenticated, service_role", functions_sql)
        self.assertNotIn("('postgres', 'supabase_admin', 'service_role')", functions_sql)
        self.assertNotIn("COALESCE(current_setting('request.jwt.claim.role', true), '') = 'service_role'", functions_sql)
        self.assertIn("($11 IS NULL AND d.top_level_category IS DISTINCT FROM 'system')", functions_sql)

        self.assertIn("idx_kb_chunks_hnsw_all_1536", schema_sql)
        self.assertIn("idx_kb_chunks_hnsw_all_1024", schema_sql)
        self.assertIn("fastupdate = off", schema_sql)
        self.assertIn("to_tsvector('russian'::regconfig", schema_sql)
        self.assertIn("top_candidates AS", functions_sql)
        self.assertIn("knowledgebase.build_fts_queries", functions_sql)
        self.assertIn("authorized_docs AS MATERIALIZED", functions_sql)
        self.assertIn("(c.embedding::vector(%1$s)) <=> ($1::vector(%1$s))", functions_sql)

    def test_token_manager_uses_kb_admin_rpcs_never_tables(self):
        import asyncio
        from unittest.mock import AsyncMock, MagicMock
        from supabase_easy_rag.security.tokens import AsyncTokenManager, TokenManager

        mock_pg = MagicMock()
        mock_rpc = MagicMock()
        mock_pg.schema.return_value.rpc.return_value = mock_rpc
        mock_rpc.execute.return_value.data = [
            {
                "id": "123e4567-e89b-12d3-a456-426614174000",
                "token_name": "partner-bot",
                "raw_token": "kb_live_0123456789abcdef0123456789abcdef0123456789abcdef",
                "tenant_id": "11111111-1111-4111-8111-111111111111",
                "scope_id": None,
                "include_global": False,
                "allowed_categories": ["guides"],
                "is_active": True,
            }
        ]

        mgr = TokenManager(postgrest_client=mock_pg)
        raw, rec = mgr.create_token(
            "partner-bot",
            tenant_id="11111111-1111-4111-8111-111111111111",
            include_global=False,
            allowed_categories=["guides"],
        )
        self.assertTrue(raw.startswith("kb_live_"))
        self.assertNotIn("raw_token", rec)
        mock_pg.schema.return_value.table.assert_not_called()
        fn_name, params = mock_pg.schema.return_value.rpc.call_args[0]
        self.assertEqual(fn_name, "create_access_token")
        self.assertEqual(params["p_tenant_id"], "11111111-1111-4111-8111-111111111111")
        self.assertEqual(params["p_include_global"], False)
        self.assertEqual(params["p_allowed_categories"], ["guides"])

        mock_rpc.execute.return_value.data = True
        self.assertTrue(mgr.revoke_token("partner-bot"))
        self.assertEqual(mock_pg.schema.return_value.rpc.call_args[0][0], "revoke_access_token")

        mock_rpc.execute.return_value.data = [{"id": "123e4567-e89b-12d3-a456-426614174000"}]
        self.assertEqual(len(mgr.list_tokens()), 1)
        self.assertEqual(mock_pg.schema.return_value.rpc.call_args[0][0], "list_access_tokens")

        with self.assertRaises(ValueError):
            mgr.create_token("bad", tenant_id="not-a-uuid")

        # AsyncTokenManager
        async def _check_async():
            amock = MagicMock()
            arpc = MagicMock()
            amock.schema.return_value.rpc.return_value = arpc
            arpc.execute = AsyncMock(return_value=MagicMock(data=[{"id": "1", "raw_token": "kb_live_abc"}]))
            amgr = AsyncTokenManager(postgrest_client=amock)
            token_val, row = await amgr.create_token("async-bot")
            self.assertEqual(token_val, "kb_live_abc")
            self.assertNotIn("raw_token", row)
            amock.schema.return_value.table.assert_not_called()

        asyncio.run(_check_async())

    def test_word_boundary_chunker(self):
        from supabase_easy_rag.ingestion.chunker import chunk_text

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
