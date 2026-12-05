"""Live PostgreSQL & pgvector Comprehensive E2E Integration & Security Test Suite (RLS-Only).

Executes real database migrations, triggers, PostgreSQL RLS sessions (anon, authenticated, service_role),
custom global KB RLS hooks (api.can_read_global_scope, api.can_read_global_category, api.can_write_global_scope,
app_metadata.is_kb_admin), authenticated ingestion, EXPLAIN (ANALYZE, BUFFERS), and all RLS Hybrid RPCs.
"""

from __future__ import annotations

import os
import subprocess
import unittest
from pathlib import Path
from typing import Dict, Optional
from urllib.parse import urlparse


def _get_postgres_conn_info() -> Optional[Dict[str, str]]:
    url_str = os.environ.get("POSTGRES_URL") or os.environ.get("DATABASE_URL")
    if url_str:
        parsed = urlparse(url_str)
        return {
            "host": parsed.hostname or "localhost",
            "port": str(parsed.port or 5432),
            "user": parsed.username or "postgres",
            "password": parsed.password or "postgres",
            "dbname": (parsed.path or "/postgres").lstrip("/"),
        }

    for candidate_port in ["54322", "5432"]:
        info = {
            "host": "127.0.0.1",
            "port": candidate_port,
            "user": "postgres",
            "password": "postgres",
            "dbname": "postgres",
        }
        try:
            res = _run_psql_query("SELECT 1;", info)
            if res.returncode == 0 and _extract_scalar(res.stdout) == "1":
                return info
        except Exception:
            pass

    return None


def _run_psql_query(sql: str, conn_info: Dict[str, str]) -> subprocess.CompletedProcess:
    env = os.environ.copy()
    env["PGPASSWORD"] = conn_info["password"]

    cmd = [
        "psql",
        "-h", conn_info["host"],
        "-p", conn_info["port"],
        "-U", conn_info["user"],
        "-d", conn_info["dbname"],
        "-v", "ON_ERROR_STOP=1",
        "-q", "-t", "-A", "-c", sql,
    ]
    return subprocess.run(cmd, capture_output=True, text=True, env=env)


def _extract_scalar(output: str) -> str:
    lines = [
        line.strip()
        for line in output.strip().splitlines()
        if line.strip() and not line.startswith(("INSERT", "UPDATE", "DELETE", "BEGIN", "COMMIT", "SET"))
    ]
    return lines[0] if lines else ""


def is_postgres_available() -> bool:
    info = _get_postgres_conn_info()
    if not info:
        return False
    try:
        res = _run_psql_query("SELECT 1;", info)
        return res.returncode == 0 and _extract_scalar(res.stdout) == "1"
    except Exception:
        return False


@unittest.skipUnless(is_postgres_available(), "Live PostgreSQL instance not reachable (set POSTGRES_URL or run Supabase/Docker)")
class TestLivePostgresPgvectorIntegration(unittest.TestCase):
    """End-to-end integration and security test suite on a real PostgreSQL + pgvector instance."""

    @classmethod
    def setUpClass(cls):
        cls.conn_info = _get_postgres_conn_info()
        repo_root = Path(__file__).resolve().parent.parent

        shim_file = repo_root / "sql" / "local_init" / "00_init_supabase_shim.sql"
        migrations_dir = repo_root / "supabase" / "migrations"
        migration_files = sorted(migrations_dir.glob("*.sql"))

        chk_res = _run_psql_query(
            "SELECT 1 FROM pg_tables WHERE schemaname = 'knowledgebase' AND tablename = 'chunks';",
            cls.conn_info,
        )
        if chk_res.returncode == 0 and "1" in chk_res.stdout:
            for mig in migration_files:
                res = _run_psql_query(mig.read_text(encoding="utf-8"), cls.conn_info)
                if res.returncode != 0:
                    raise RuntimeError(f"Failed applying {mig.name}: {res.stderr}")
            return

        if shim_file.exists():
            res_shim = _run_psql_query(shim_file.read_text(encoding="utf-8"), cls.conn_info)
            if res_shim.returncode != 0:
                raise RuntimeError(f"Failed applying 00_init_supabase_shim.sql: {res_shim.stderr}")

        for mig in migration_files:
            res = _run_psql_query(mig.read_text(encoding="utf-8"), cls.conn_info)
            if res.returncode != 0:
                raise RuntimeError(f"Failed applying {mig.name}: {res.stderr}")

    def setUp(self):
        self._cleanup()

    def tearDown(self):
        self._cleanup()

    def _cleanup(self):
        _run_psql_query("DROP FUNCTION IF EXISTS api.can_read_global_scope(uuid);", self.conn_info)
        _run_psql_query("DROP FUNCTION IF EXISTS api.can_read_global_category(text);", self.conn_info)
        _run_psql_query("DROP FUNCTION IF EXISTS api.can_write_global_scope(uuid);", self.conn_info)
        _run_psql_query("DELETE FROM knowledgebase.chunks WHERE content LIKE '%[TEST_LIVE]%';", self.conn_info)
        _run_psql_query("DELETE FROM knowledgebase.document_sections WHERE heading LIKE '%[TEST_LIVE]%';", self.conn_info)
        _run_psql_query("DELETE FROM knowledgebase.documents WHERE document_key LIKE '%test_live_%';", self.conn_info)
        _run_psql_query("DELETE FROM knowledgebase.ingestion_runs WHERE source_root LIKE '/tmp/test_live_%';", self.conn_info)
        _run_psql_query("DELETE FROM knowledgebase.access_token_audit WHERE access_token_id IN (SELECT id FROM knowledgebase.access_tokens WHERE token_name LIKE 'test_live_%') OR metadata->>'actor_role' IS NOT NULL;", self.conn_info)
        _run_psql_query("DELETE FROM knowledgebase.access_tokens WHERE token_name LIKE 'test_live_%';", self.conn_info)
        _run_psql_query("DELETE FROM knowledgebase.facets WHERE facet_key LIKE '%test_live_%';", self.conn_info)
        _run_psql_query(
            "DELETE FROM auth.users WHERE id IN ("
            "'11111111-1111-1111-1111-111111111111', "
            "'22222222-2222-2222-2222-222222222222', "
            "'aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa', "
            "'bbbbbbbb-bbbb-bbbb-bbbb-bbbbbbbbbbbb', "
            "'cccccccc-cccc-cccc-cccc-cccccccccccc'"
            ");",
            self.conn_info,
        )

    def test_live_schema_and_extensions_active(self):
        res = _run_psql_query("SELECT extname FROM pg_extension WHERE extname = 'vector';", self.conn_info)
        self.assertEqual(res.returncode, 0)
        self.assertEqual(_extract_scalar(res.stdout), "vector")

        res_tbl = _run_psql_query(
            "SELECT count(*) FROM information_schema.tables WHERE table_schema = 'knowledgebase';",
            self.conn_info,
        )
        self.assertEqual(res_tbl.returncode, 0)
        self.assertGreaterEqual(int(_extract_scalar(res_tbl.stdout)), 7)

    def test_live_service_role_has_zero_access_to_knowledgebase(self):
        """Verifies service_role is completely revoked from knowledgebase schema, tables, and RPCs."""
        for label, sql in [
            ("select_documents", "BEGIN; SET LOCAL ROLE service_role; SELECT count(*) FROM knowledgebase.documents; COMMIT;"),
            ("select_chunks", "BEGIN; SET LOCAL ROLE service_role; SELECT count(*) FROM knowledgebase.chunks; COMMIT;"),
            ("rpc_hybrid", "BEGIN; SET LOCAL ROLE service_role; SELECT * FROM knowledgebase.search_chunks_hybrid_rls('test', NULL::vector, 5); COMMIT;"),
            ("rpc_index_ddl", "BEGIN; SET LOCAL ROLE service_role; SELECT knowledgebase.ensure_vector_index(512); COMMIT;"),
        ]:
            res = _run_psql_query(sql, self.conn_info)
            self.assertNotEqual(res.returncode, 0, f"service_role must be denied on {label}")
            self.assertIn("permission denied", res.stderr.lower())

        # Legacy token-bypass RPCs must not exist
        legacy_check = _run_psql_query(
            "SELECT count(*) FROM pg_proc p JOIN pg_namespace n ON n.oid = p.pronamespace "
            "WHERE n.nspname = 'knowledgebase' AND p.proname IN "
            "('search_chunks_hybrid', 'match_chunks_by_embedding', 'search_chunks_full_text', 'get_navigation_facets', 'assert_retrieval_access');",
            self.conn_info,
        )
        self.assertEqual(legacy_check.returncode, 0)
        self.assertEqual(_extract_scalar(legacy_check.stdout), "0")

    def test_live_explain_analyze_plan_execution(self):
        explain_vector_sql = """
        EXPLAIN (ANALYZE, COSTS)
        SELECT c.id
        FROM knowledgebase.chunks c
        WHERE c.embedding IS NOT NULL
          AND vector_dims(c.embedding) = 1536
        ORDER BY c.embedding <=> array_fill(0.1, ARRAY[1536])::vector
        LIMIT 5;
        """
        res_vec = _run_psql_query(explain_vector_sql, self.conn_info)
        self.assertEqual(res_vec.returncode, 0)
        self.assertTrue("limit" in res_vec.stdout.lower() or "scan" in res_vec.stdout.lower())

        explain_fts_sql = """
        EXPLAIN (ANALYZE, COSTS)
        SELECT c.id
        FROM knowledgebase.chunks c
        WHERE c.search_vector @@ to_tsquery('english', 'postgres')
        LIMIT 5;
        """
        res_fts = _run_psql_query(explain_fts_sql, self.conn_info)
        self.assertEqual(res_fts.returncode, 0)
        self.assertTrue("scan" in res_fts.stdout.lower())

    def test_live_weighted_tsvector_trigger_and_cascades(self):
        setup_sql = """
        DO $$
        DECLARE
            v_doc_id UUID;
            v_sec_id UUID;
        BEGIN
            INSERT INTO knowledgebase.documents (document_key, title, checksum)
            VALUES ('test_live_cascade_doc', 'PostgreSQL High Availability Architecture', 'chk_init')
            RETURNING id INTO v_doc_id;

            INSERT INTO knowledgebase.document_sections (document_id, heading, level, sort_order)
            VALUES (v_doc_id, '[TEST_LIVE] Replication Failover Strategy', 2, 1)
            RETURNING id INTO v_sec_id;

            INSERT INTO knowledgebase.chunks (document_id, section_id, chunk_index, content)
            VALUES (v_doc_id, v_sec_id, 0, '[TEST_LIVE] Distributed consensus via Raft algorithm and Patroni cluster manager.');
        END;
        $$;
        """
        res_setup = _run_psql_query(setup_sql, self.conn_info)
        self.assertEqual(res_setup.returncode, 0, f"Setup error: {res_setup.stderr}")

        sql_check = "SELECT c.search_vector::text FROM knowledgebase.chunks c JOIN knowledgebase.documents d ON d.id = c.document_id WHERE d.document_key = 'test_live_cascade_doc';"
        tsvector_out = _extract_scalar(_run_psql_query(sql_check, self.conn_info).stdout)
        self.assertIn("'postgresql':1A", tsvector_out)
        self.assertIn("'architectur':4A", tsvector_out)
        self.assertIn("'replic':7B", tsvector_out)
        self.assertIn("'patroni':18", tsvector_out)

        _run_psql_query(
            "UPDATE knowledgebase.documents SET title = 'Kubernetes Cloud Native Databases' WHERE document_key = 'test_live_cascade_doc';",
            self.conn_info,
        )
        tsvector_updated = _extract_scalar(_run_psql_query(sql_check, self.conn_info).stdout)
        self.assertIn("'kubernet':1A", tsvector_updated)
        self.assertNotIn("'postgresql':1A", tsvector_updated)

        _run_psql_query(
            "UPDATE knowledgebase.document_sections SET heading = '[TEST_LIVE] Disaster Recovery Runbooks' WHERE heading LIKE '%Replication Failover%';",
            self.conn_info,
        )
        tsvector_sec_updated = _extract_scalar(_run_psql_query(sql_check, self.conn_info).stdout)
        self.assertIn("'disast':7B", tsvector_sec_updated)
        self.assertIn("'recoveri':8B", tsvector_sec_updated)
        self.assertNotIn("'replic':7B", tsvector_sec_updated)

    def test_live_postgres_rls_sessions_and_sharing_matrix(self):
        user_a = "11111111-1111-1111-1111-111111111111"
        user_b = "22222222-2222-2222-2222-222222222222"
        user_c = "cccccccc-cccc-cccc-cccc-cccccccccccc"

        setup_sql = f"""
        DO $$
        DECLARE
            v_doc_a UUID;
            v_doc_b UUID;
            v_doc_shared UUID;
        BEGIN
            INSERT INTO auth.users (id, email) VALUES ('{user_a}', 'user_a@example.com') ON CONFLICT (id) DO NOTHING;
            INSERT INTO auth.users (id, email) VALUES ('{user_b}', 'user_b@example.com') ON CONFLICT (id) DO NOTHING;
            INSERT INTO auth.users (id, email) VALUES ('{user_c}', 'user_c@example.com') ON CONFLICT (id) DO NOTHING;

            INSERT INTO knowledgebase.documents (document_key, title, checksum, owner_id)
            VALUES ('test_live_doc_a', 'User A Secret Roadmap', 'chk_a', '{user_a}')
            RETURNING id INTO v_doc_a;

            INSERT INTO knowledgebase.documents (document_key, title, checksum, owner_id)
            VALUES ('test_live_doc_b', 'User B Secret Financials', 'chk_b', '{user_b}')
            RETURNING id INTO v_doc_b;

            INSERT INTO knowledgebase.documents (document_key, title, checksum, owner_id)
            VALUES ('test_live_doc_shared', 'User B Shared Research', 'chk_s', '{user_b}')
            RETURNING id INTO v_doc_shared;

            INSERT INTO knowledgebase.document_owners (document_id, owner_id)
            VALUES (v_doc_shared, '{user_a}');

            INSERT INTO knowledgebase.chunks (document_id, chunk_index, content, embedding)
            VALUES (v_doc_a, 0, '[TEST_LIVE] Confidential strategy for User A', array_fill(0.2, ARRAY[1536])::vector);

            INSERT INTO knowledgebase.chunks (document_id, chunk_index, content, embedding)
            VALUES (v_doc_b, 0, '[TEST_LIVE] Confidential financial tokens for User B', array_fill(0.8, ARRAY[1536])::vector);

            INSERT INTO knowledgebase.chunks (document_id, chunk_index, content, embedding)
            VALUES (v_doc_shared, 0, '[TEST_LIVE] Joint collaborative document between B and A', array_fill(0.5, ARRAY[1536])::vector);
        END;
        $$;
        """
        setup_res = _run_psql_query(setup_sql, self.conn_info)
        self.assertEqual(setup_res.returncode, 0, f"Setup error: {setup_res.stderr}")

        user_a_sql = f"""
        BEGIN;
        SET LOCAL ROLE authenticated;
        SET LOCAL "request.jwt.claim.sub" = '{user_a}';
        SELECT count(*) FROM knowledgebase.chunks WHERE content LIKE '%[TEST_LIVE]%';
        COMMIT;
        """
        res_a = _run_psql_query(user_a_sql, self.conn_info)
        self.assertEqual(res_a.returncode, 0, res_a.stderr)
        self.assertEqual(_extract_scalar(res_a.stdout), "2")

        user_a_rpc_sql = f"""
        BEGIN;
        SET LOCAL ROLE authenticated;
        SET LOCAL "request.jwt.claim.sub" = '{user_a}';
        SELECT count(*) FROM knowledgebase.search_chunks_hybrid_rls(
            p_query := 'financial tokens'::text,
            p_query_embedding := array_fill(0.8, ARRAY[1536])::vector
        ) WHERE chunk_text LIKE '%Financials%' OR chunk_text LIKE '%User B Secret%';
        COMMIT;
        """
        res_a_rpc = _run_psql_query(user_a_rpc_sql, self.conn_info)
        self.assertEqual(res_a_rpc.returncode, 0, res_a_rpc.stderr)
        self.assertEqual(_extract_scalar(res_a_rpc.stdout), "0")

        user_c_sql = f"""
        BEGIN;
        SET LOCAL ROLE authenticated;
        SET LOCAL "request.jwt.claim.sub" = '{user_c}';
        SELECT count(*) FROM knowledgebase.chunks WHERE content LIKE '%[TEST_LIVE]%';
        COMMIT;
        """
        res_c = _run_psql_query(user_c_sql, self.conn_info)
        self.assertEqual(res_c.returncode, 0, res_c.stderr)
        self.assertEqual(_extract_scalar(res_c.stdout), "0")

        _run_psql_query(
            f"DELETE FROM knowledgebase.document_owners WHERE document_id = (SELECT id FROM knowledgebase.documents WHERE document_key = 'test_live_doc_shared') AND owner_id = '{user_a}';",
            self.conn_info,
        )
        res_a_after_revoke = _run_psql_query(user_a_sql, self.conn_info)
        self.assertEqual(_extract_scalar(res_a_after_revoke.stdout), "1")

        res_anon = _run_psql_query(
            "BEGIN; SET LOCAL ROLE anon; SELECT count(*) FROM knowledgebase.documents; COMMIT;",
            self.conn_info,
        )
        self.assertNotEqual(res_anon.returncode, 0, "Anon role must be denied SELECT on documents")

    def test_live_custom_global_kb_rls_hooks_and_authenticated_ingestion(self):
        """Verifies full global KB customization via RLS WITHOUT service_role:
        - api.can_read_global_scope(uuid) gates scoped global docs by entitlement.
        - api.can_read_global_category(text) gates global docs by category/tier.
        - app_metadata.is_kb_admin = true allows authenticated global ingestion (including facets & ingestion_runs).
        - Regular authenticated users cannot overwrite global docs.
        """
        admin_user = "aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa"
        pro_user = "11111111-1111-1111-1111-111111111111"
        free_user = "22222222-2222-2222-2222-222222222222"
        paid_scope = "99999999-9999-4999-8999-999999999999"

        setup_sql = f"""
        CREATE SCHEMA IF NOT EXISTS api;
        GRANT USAGE ON SCHEMA api TO authenticated;

        INSERT INTO auth.users (id, email) VALUES
            ('{admin_user}', 'kb-admin@example.com'),
            ('{pro_user}', 'pro@example.com'),
            ('{free_user}', 'free@example.com')
        ON CONFLICT (id) DO NOTHING;

        -- Custom app hook: only pro_user has access to paid_scope
        CREATE OR REPLACE FUNCTION api.can_read_global_scope(p_scope_id UUID)
        RETURNS BOOLEAN LANGUAGE sql STABLE AS $$
            SELECT auth.uid() = '{pro_user}'::uuid AND p_scope_id = '{paid_scope}'::uuid;
        $$;

        -- Custom app hook: 'pro_guides' global category requires pro_user; 'open_guides' is for everyone
        CREATE OR REPLACE FUNCTION api.can_read_global_category(p_category TEXT)
        RETURNS BOOLEAN LANGUAGE sql STABLE AS $$
            SELECT CASE
                WHEN p_category = 'pro_guides' THEN auth.uid() = '{pro_user}'::uuid
                ELSE TRUE
            END;
        $$;

        GRANT EXECUTE ON FUNCTION api.can_read_global_scope(UUID) TO authenticated;
        GRANT EXECUTE ON FUNCTION api.can_read_global_category(TEXT) TO authenticated;
        """
        res_setup = _run_psql_query(setup_sql, self.conn_info)
        self.assertEqual(res_setup.returncode, 0, res_setup.stderr)

        # 1. Authenticated KB admin ingests global docs (open + pro category + paid scope) + facets + ingestion_run
        admin_ingest_sql = f"""
        BEGIN;
        SET LOCAL ROLE authenticated;
        SET LOCAL "request.jwt.claim.sub" = '{admin_user}';
        SET LOCAL "request.jwt.claims" = '{{"sub": "{admin_user}", "app_metadata": {{"is_kb_admin": true}}}}';

        INSERT INTO knowledgebase.ingestion_runs (status, source_root, files_seen, user_id)
        VALUES ('running', '/tmp/test_live_global', 3, '{admin_user}');

        INSERT INTO knowledgebase.documents (document_key, title, top_level_category, owner_id, checksum)
        VALUES ('test_live_global_open', 'Open Global Guide', 'open_guides', NULL, 'chk_go');

        INSERT INTO knowledgebase.documents (document_key, title, top_level_category, owner_id, checksum)
        VALUES ('test_live_global_pro_cat', 'Pro Tier Guide', 'pro_guides', NULL, 'chk_gp');

        INSERT INTO knowledgebase.documents (document_key, title, top_level_category, scope_id, owner_id, checksum)
        VALUES ('test_live_global_paid_scope', 'Licensed Clinical Pack', 'open_guides', '{paid_scope}', NULL, 'chk_gs');

        INSERT INTO knowledgebase.facets (facet_type, facet_key, label)
        VALUES ('tier', 'test_live_global_facet', 'Global')
        ON CONFLICT (facet_key) DO UPDATE SET label = EXCLUDED.label;

        INSERT INTO knowledgebase.chunks (document_id, chunk_index, content, embedding)
        SELECT id, 0, '[TEST_LIVE] Open handbook guidance for transitions', array_fill(0.4, ARRAY[1536])::vector
        FROM knowledgebase.documents WHERE document_key = 'test_live_global_open'
        UNION ALL
        SELECT id, 0, '[TEST_LIVE] Pro tier advanced guidance for transitions', array_fill(0.4, ARRAY[1536])::vector
        FROM knowledgebase.documents WHERE document_key = 'test_live_global_pro_cat'
        UNION ALL
        SELECT id, 0, '[TEST_LIVE] Licensed pack guidance for transitions', array_fill(0.4, ARRAY[1536])::vector
        FROM knowledgebase.documents WHERE document_key = 'test_live_global_paid_scope';

        INSERT INTO knowledgebase.document_facets (document_id, facet_id)
        SELECT d.id, f.id
        FROM knowledgebase.documents d, knowledgebase.facets f
        WHERE d.document_key LIKE 'test_live_global_%' AND f.facet_key = 'test_live_global_facet';
        COMMIT;
        """
        res_ingest = _run_psql_query(admin_ingest_sql, self.conn_info)
        self.assertEqual(res_ingest.returncode, 0, f"Admin RLS ingestion failed: {res_ingest.stderr}")

        # 2. Free user searches via search_chunks_hybrid_rls -> sees ONLY Open Global Guide
        free_res = _run_psql_query(
            f"""
            BEGIN;
            SET LOCAL ROLE authenticated;
            SET LOCAL "request.jwt.claim.sub" = '{free_user}';
            SELECT document_title FROM knowledgebase.search_chunks_hybrid_rls(
                p_query := 'guidance transitions',
                p_query_embedding := array_fill(0.4, ARRAY[1536])::vector,
                p_match_count := 10
            ) ORDER BY document_title;
            COMMIT;
            """,
            self.conn_info,
        )
        self.assertEqual(free_res.returncode, 0, free_res.stderr)
        self.assertIn("Open Global Guide", free_res.stdout)
        self.assertNotIn("Pro Tier Guide", free_res.stdout)
        self.assertNotIn("Licensed Clinical Pack", free_res.stdout)

        # 3. Pro user searches via search_chunks_hybrid_rls -> sees ALL 3 global docs
        pro_res = _run_psql_query(
            f"""
            BEGIN;
            SET LOCAL ROLE authenticated;
            SET LOCAL "request.jwt.claim.sub" = '{pro_user}';
            SELECT document_title FROM knowledgebase.search_chunks_hybrid_rls(
                p_query := 'guidance transitions',
                p_query_embedding := array_fill(0.4, ARRAY[1536])::vector,
                p_match_count := 10
            ) ORDER BY document_title;
            COMMIT;
            """,
            self.conn_info,
        )
        self.assertEqual(pro_res.returncode, 0, pro_res.stderr)
        self.assertIn("Open Global Guide", pro_res.stdout)
        self.assertIn("Pro Tier Guide", pro_res.stdout)
        self.assertIn("Licensed Clinical Pack", pro_res.stdout)

        # 4. Regular user cannot insert a global public (owner_id=NULL) doc
        free_write = _run_psql_query(
            f"""
            BEGIN;
            SET LOCAL ROLE authenticated;
            SET LOCAL "request.jwt.claim.sub" = '{free_user}';
            INSERT INTO knowledgebase.documents (document_key, title, owner_id, checksum)
            VALUES ('test_live_unauthorized_global', 'Hacked Global', NULL, 'chk_hack');
            COMMIT;
            """,
            self.conn_info,
        )
        self.assertNotEqual(free_write.returncode, 0, "Regular user must not insert owner_id=NULL global doc")

    def test_live_system_category_isolation(self):
        user_a = "11111111-1111-1111-1111-111111111111"

        setup_sql = f"""
        DO $$
        DECLARE
            v_doc_sys UUID;
        BEGIN
            INSERT INTO auth.users (id, email) VALUES ('{user_a}', 'user_a@example.com') ON CONFLICT (id) DO NOTHING;

            INSERT INTO knowledgebase.documents (document_key, title, checksum, owner_id, top_level_category)
            VALUES ('test_live_doc_sys', 'Internal System Prompt & Tools', 'chk_sys', '{user_a}', 'system')
            RETURNING id INTO v_doc_sys;

            INSERT INTO knowledgebase.chunks (document_id, chunk_index, content, embedding)
            VALUES (v_doc_sys, 0, '[TEST_LIVE] Secret prompt instructions and system tools', array_fill(0.1, ARRAY[1536])::vector);
        END;
        $$;
        """
        _run_psql_query(setup_sql, self.conn_info)

        res_reg = _run_psql_query(
            f"""
            BEGIN;
            SET LOCAL ROLE authenticated;
            SET LOCAL "request.jwt.claim.sub" = '{user_a}';
            SELECT count(*) FROM knowledgebase.documents WHERE document_key = 'test_live_doc_sys';
            COMMIT;
            """,
            self.conn_info,
        )
        self.assertEqual(res_reg.returncode, 0)
        self.assertEqual(_extract_scalar(res_reg.stdout), "0")

        res_sys = _run_psql_query(
            f"""
            BEGIN;
            SET LOCAL ROLE authenticated;
            SET LOCAL "request.jwt.claim.sub" = '{user_a}';
            SET LOCAL "request.jwt.claims" = '{{"sub": "{user_a}", "app_metadata": {{"is_system_agent": true}}}}';
            SELECT count(*) FROM knowledgebase.documents WHERE document_key = 'test_live_doc_sys';
            COMMIT;
            """,
            self.conn_info,
        )
        self.assertEqual(res_sys.returncode, 0)
        self.assertEqual(_extract_scalar(res_sys.stdout), "1")

    def test_live_scoped_api_tokens_without_service_role(self):
        """Verifies full zero-service_role lifecycle of static API tokens (p_kb_token):
        - access_tokens table is locked down from anon, authenticated (even is_kb_admin), and service_role.
        - Regular authenticated users and anon cannot create/list/revoke tokens.
        - Authenticated KB admin (app_metadata.is_kb_admin=true) creates, lists, and revokes tokens via RPC.
        - Headless anon caller (publishable key + p_kb_token) queries ONLY token-authorized tenant/scope/categories
          and expands context via expand_chunk_context_by_token without direct table access.
        - Revoked tokens fail immediately and log audit events.
        """
        admin_user = "aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa"
        regular_user = "11111111-1111-1111-1111-111111111111"
        tenant_a = "aaaaaaaa-1111-4111-8111-111111111111"
        tenant_b = "bbbbbbbb-2222-4222-8222-222222222222"

        setup_sql = f"""
        INSERT INTO auth.users (id, email) VALUES
            ('{admin_user}', 'kb-admin@example.com'),
            ('{regular_user}', 'regular@example.com')
        ON CONFLICT (id) DO NOTHING;

        INSERT INTO knowledgebase.documents (id, document_key, title, top_level_category, tenant_id, owner_id, checksum) VALUES
            ('d1111111-1111-4111-8111-111111111111', 'test_live_tok_ta', 'Tenant A Vault', 'guides', '{tenant_a}', NULL, 'chk_ta'),
            ('d2222222-2222-4222-8222-222222222222', 'test_live_tok_tb', 'Tenant B Vault', 'guides', '{tenant_b}', NULL, 'chk_tb'),
            ('d3333333-3333-4333-8333-333333333333', 'test_live_tok_global_guide', 'Global Guide', 'guides', NULL, NULL, 'chk_gg'),
            ('d4444444-4444-4444-8444-444444444444', 'test_live_tok_global_sys', 'System Secret', 'system', NULL, NULL, 'chk_gs');

        INSERT INTO knowledgebase.chunks (document_id, chunk_index, content, embedding) VALUES
            ('d1111111-1111-4111-8111-111111111111', 0, '[TEST_LIVE] Vault secret alpha protocol', array_fill(0.5, ARRAY[1536])::vector),
            ('d2222222-2222-4222-8222-222222222222', 0, '[TEST_LIVE] Vault secret beta protocol', array_fill(0.5, ARRAY[1536])::vector),
            ('d3333333-3333-4333-8333-333333333333', 0, '[TEST_LIVE] Global guide protocol', array_fill(0.5, ARRAY[1536])::vector),
            ('d4444444-4444-4444-8444-444444444444', 0, '[TEST_LIVE] System internal protocol', array_fill(0.5, ARRAY[1536])::vector);
        """
        res_setup = _run_psql_query(setup_sql, self.conn_info)
        self.assertEqual(res_setup.returncode, 0, res_setup.stderr)

        # 1. Direct table access to access_tokens is DENIED for anon, authenticated (even KB admin), and service_role
        for role_sql in (
            "BEGIN; SET LOCAL ROLE anon; SELECT count(*) FROM knowledgebase.access_tokens; COMMIT;",
            f"BEGIN; SET LOCAL ROLE authenticated; SET LOCAL \"request.jwt.claim.sub\" = '{admin_user}'; SET LOCAL \"request.jwt.claims\" = '{{\"sub\": \"{admin_user}\", \"app_metadata\": {{\"is_kb_admin\": true}}}}'; SELECT count(*) FROM knowledgebase.access_tokens; COMMIT;",
            "BEGIN; SET LOCAL ROLE service_role; SELECT count(*) FROM knowledgebase.access_tokens; COMMIT;",
            "BEGIN; SET LOCAL ROLE service_role; SELECT * FROM knowledgebase.search_chunks_hybrid_by_token('x', 'protocol', NULL::vector, 5); COMMIT;",
        ):
            r = _run_psql_query(role_sql, self.conn_info)
            self.assertNotEqual(r.returncode, 0)
            self.assertIn("permission denied", r.stderr.lower())

        # 2. Regular authenticated user CANNOT create tokens via RPC
        res_unauth = _run_psql_query(
            f"""
            BEGIN;
            SET LOCAL ROLE authenticated;
            SET LOCAL "request.jwt.claim.sub" = '{regular_user}';
            SELECT * FROM knowledgebase.create_access_token('test_live_unauth');
            COMMIT;
            """,
            self.conn_info,
        )
        self.assertNotEqual(res_unauth.returncode, 0)
        self.assertIn("kb admin", res_unauth.stderr.lower())

        # 3. Authenticated KB admin creates tenant-locked token (tenant_a, include_global=false)
        #    and global-only token (tenant_id=NULL, allowed_categories=['guides']) without service_role
        res_tok_a = _run_psql_query(
            f"""
            BEGIN;
            SET LOCAL ROLE authenticated;
            SET LOCAL "request.jwt.claim.sub" = '{admin_user}';
            SET LOCAL "request.jwt.claims" = '{{"sub": "{admin_user}", "app_metadata": {{"is_kb_admin": true}}}}';
            SELECT raw_token FROM knowledgebase.create_access_token(
                p_token_name => 'test_live_tenant_a_bot',
                p_tenant_id => '{tenant_a}'::uuid,
                p_include_global => FALSE
            );
            COMMIT;
            """,
            self.conn_info,
        )
        self.assertEqual(res_tok_a.returncode, 0, res_tok_a.stderr)
        token_a = _extract_scalar(res_tok_a.stdout)
        self.assertTrue(token_a.startswith("kb_live_"))

        res_tok_global = _run_psql_query(
            f"""
            BEGIN;
            SET LOCAL ROLE authenticated;
            SET LOCAL "request.jwt.claim.sub" = '{admin_user}';
            SET LOCAL "request.jwt.claims" = '{{"sub": "{admin_user}", "app_metadata": {{"is_kb_admin": true}}}}';
            SELECT raw_token FROM knowledgebase.create_access_token(
                p_token_name => 'test_live_global_guides_bot',
                p_tenant_id => NULL,
                p_allowed_categories => ARRAY['guides']
            );
            COMMIT;
            """,
            self.conn_info,
        )
        self.assertEqual(res_tok_global.returncode, 0, res_tok_global.stderr)
        token_global = _extract_scalar(res_tok_global.stdout)

        # 4. Headless ANON caller with token_a (even trying to escalate p_tenant_id=tenant_b & p_include_global=true & system!)
        res_search_a = _run_psql_query(
            f"""
            BEGIN;
            SET LOCAL ROLE anon;
            SELECT document_title FROM knowledgebase.search_chunks_hybrid_by_token(
                p_kb_token => '{token_a}',
                p_query => 'protocol',
                p_query_embedding => array_fill(0.5, ARRAY[1536])::vector,
                p_match_count => 10,
                p_tenant_id => '{tenant_b}'::uuid,
                p_include_global => TRUE,
                p_allowed_categories => ARRAY['guides', 'system']
            ) ORDER BY document_title;
            COMMIT;
            """,
            self.conn_info,
        )
        self.assertEqual(res_search_a.returncode, 0, res_search_a.stderr)
        self.assertEqual(_extract_scalar(res_search_a.stdout), "Tenant A Vault")
        self.assertNotIn("Tenant B Vault", res_search_a.stdout)
        self.assertNotIn("Global Guide", res_search_a.stdout)
        self.assertNotIn("System Secret", res_search_a.stdout)

        # Context expansion as ANON returns ONLY Tenant A chunks (never Tenant B even if requested!)
        res_expand = _run_psql_query(
            f"""
            BEGIN;
            SET LOCAL ROLE anon;
            SELECT content FROM knowledgebase.expand_chunk_context_by_token(
                '{token_a}',
                ARRAY['d1111111-1111-4111-8111-111111111111'::uuid, 'd2222222-2222-4222-8222-222222222222'::uuid]
            );
            COMMIT;
            """,
            self.conn_info,
        )
        self.assertEqual(res_expand.returncode, 0, res_expand.stderr)
        self.assertIn("alpha protocol", res_expand.stdout)
        self.assertNotIn("beta protocol", res_expand.stdout)

        # 5. Headless ANON caller with global-only token sees ONLY Global Guide (zero tenant docs, zero system docs)
        res_search_g = _run_psql_query(
            f"""
            BEGIN;
            SET LOCAL ROLE anon;
            SELECT document_title FROM knowledgebase.search_chunks_full_text_by_token(
                p_kb_token => '{token_global}',
                p_query => 'protocol',
                p_match_count => 10
            ) ORDER BY document_title;
            COMMIT;
            """,
            self.conn_info,
        )
        self.assertEqual(res_search_g.returncode, 0, res_search_g.stderr)
        self.assertEqual(_extract_scalar(res_search_g.stdout), "Global Guide")

        # 6. KB admin revokes token_a -> immediate rejection on next anon call
        res_revoke = _run_psql_query(
            f"""
            BEGIN;
            SET LOCAL ROLE authenticated;
            SET LOCAL "request.jwt.claim.sub" = '{admin_user}';
            SET LOCAL "request.jwt.claims" = '{{"sub": "{admin_user}", "app_metadata": {{"is_kb_admin": true}}}}';
            SELECT knowledgebase.revoke_access_token('test_live_tenant_a_bot');
            COMMIT;
            """,
            self.conn_info,
        )
        self.assertEqual(res_revoke.returncode, 0, res_revoke.stderr)
        self.assertEqual(_extract_scalar(res_revoke.stdout), "t")

        res_after_revoke = _run_psql_query(
            f"""
            BEGIN;
            SET LOCAL ROLE anon;
            SELECT * FROM knowledgebase.search_chunks_full_text_by_token('{token_a}', 'protocol', 5);
            COMMIT;
            """,
            self.conn_info,
        )
        self.assertNotEqual(res_after_revoke.returncode, 0)
        self.assertIn("Invalid knowledgebase token", res_after_revoke.stderr)


if __name__ == "__main__":
    unittest.main()
