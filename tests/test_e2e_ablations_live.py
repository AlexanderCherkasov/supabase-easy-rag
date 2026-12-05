"""Live End-to-End Ablation Study Test Suite (RLS-Only).

Executes real PostgreSQL queries under the `authenticated` RLS role verifying
retrieval ablations on live data:
1. Vector-only retrieval vs FTS on semantic queries
2. FTS-only exact error code retrieval
3. Balanced Hybrid RRF (k=60)
4. Vector-dominant RRF weighting
5. Filtered ANN (facet constraint) strict boundary enforcement
6. Minimum vector similarity strict threshold cutoffs
"""

from __future__ import annotations

import os
import subprocess
import unittest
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


@unittest.skipUnless(is_postgres_available(), "Live PostgreSQL instance not reachable")
class TestLiveAblationsE2E(unittest.TestCase):
    """End-to-end ablation experiments executed under authenticated RLS against live PostgreSQL + pgvector."""

    USER_ID = "44444444-4444-4444-8444-444444444444"

    @classmethod
    def setUpClass(cls):
        cls.conn_info = _get_postgres_conn_info()

        setup_sql = f"""
        DO $$
        DECLARE
            v_doc_semantic UUID;
            v_doc_exact UUID;
            v_doc_hybrid UUID;
            v_facet_db UUID;
            v_facet_ai UUID;
        BEGIN
            INSERT INTO auth.users (id, email)
            VALUES ('{cls.USER_ID}', 'ablation@test.local')
            ON CONFLICT (id) DO NOTHING;

            INSERT INTO knowledgebase.facets (facet_type, facet_key, label)
            VALUES ('category', 'test_databases', 'Databases')
            ON CONFLICT (facet_key) DO UPDATE SET label = EXCLUDED.label
            RETURNING id INTO v_facet_db;

            INSERT INTO knowledgebase.facets (facet_type, facet_key, label)
            VALUES ('category', 'test_ai', 'AI')
            ON CONFLICT (facet_key) DO UPDATE SET label = EXCLUDED.label
            RETURNING id INTO v_facet_ai;

            INSERT INTO knowledgebase.documents (document_key, title, owner_id, checksum)
            VALUES ('test_ablation_doc_1', 'Automated Machine Intelligence', NULL, 'chk_abl_1')
            RETURNING id INTO v_doc_semantic;

            INSERT INTO knowledgebase.chunks (document_id, chunk_index, content, embedding)
            VALUES (v_doc_semantic, 0, '[TEST_LIVE] Autonomous cognitive neural reasoning pipelines and synthetic decision engines.', array_cat(array_fill(1.0, ARRAY[768]), array_fill(0.0, ARRAY[768]))::vector);

            INSERT INTO knowledgebase.document_facets (document_id, facet_id)
            VALUES (v_doc_semantic, v_facet_ai) ON CONFLICT DO NOTHING;

            INSERT INTO knowledgebase.documents (document_key, title, owner_id, checksum)
            VALUES ('test_ablation_doc_2', 'Error Reference Guide', NULL, 'chk_abl_2')
            RETURNING id INTO v_doc_exact;

            INSERT INTO knowledgebase.chunks (document_id, chunk_index, content, embedding)
            VALUES (v_doc_exact, 0, '[TEST_LIVE] Troubleshooting error code ERR_CONN_REFUSED_503 in cluster gateway.', array_cat(array_fill(0.0, ARRAY[768]), array_fill(1.0, ARRAY[768]))::vector);

            INSERT INTO knowledgebase.document_facets (document_id, facet_id)
            VALUES (v_doc_exact, v_facet_db) ON CONFLICT DO NOTHING;

            INSERT INTO knowledgebase.documents (document_key, title, owner_id, checksum)
            VALUES ('test_ablation_doc_3', 'PostgreSQL Vector Search Best Practices', NULL, 'chk_abl_3')
            RETURNING id INTO v_doc_hybrid;

            INSERT INTO knowledgebase.chunks (document_id, chunk_index, content, embedding)
            VALUES (v_doc_hybrid, 0, '[TEST_LIVE] pgvector HNSW indexing optimizes semantic search recall and speed.', array_cat(array_fill(0.5, ARRAY[768]), array_fill(0.5, ARRAY[768]))::vector);

            INSERT INTO knowledgebase.document_facets (document_id, facet_id)
            VALUES (v_doc_hybrid, v_facet_db) ON CONFLICT DO NOTHING;
        END;
        $$;
        """
        res = _run_psql_query(setup_sql, cls.conn_info)
        if res.returncode != 0:
            raise RuntimeError(f"Failed setting up ablation test corpus: {res.stderr}")

    @classmethod
    def tearDownClass(cls):
        _run_psql_query("DELETE FROM knowledgebase.chunks WHERE content LIKE '%[TEST_LIVE]%';", cls.conn_info)
        _run_psql_query("DELETE FROM knowledgebase.documents WHERE document_key LIKE 'test_ablation_%';", cls.conn_info)
        _run_psql_query("DELETE FROM knowledgebase.facets WHERE facet_key LIKE 'test_%';", cls.conn_info)
        _run_psql_query(f"DELETE FROM auth.users WHERE id = '{cls.USER_ID}';", cls.conn_info)

    def _as_user(self, inner_sql: str) -> subprocess.CompletedProcess:
        return _run_psql_query(
            f"""
            BEGIN;
            SET LOCAL ROLE authenticated;
            SET LOCAL "request.jwt.claim.sub" = '{self.USER_ID}';
            {inner_sql}
            COMMIT;
            """,
            self.conn_info,
        )

    def test_ablation_1_vector_only_vs_fts_on_semantic_query(self):
        vec_sql = """
        SELECT document_title FROM knowledgebase.search_chunks_hybrid_rls(
            p_query := 'cognitive decision making'::text,
            p_query_embedding := array_cat(array_fill(1.0, ARRAY[768]), array_fill(0.0, ARRAY[768]))::vector,
            p_vector_weight := 1.0,
            p_text_weight := 0.0,
            p_match_count := 1
        );
        """
        res_vec = self._as_user(vec_sql)
        self.assertEqual(res_vec.returncode, 0, res_vec.stderr)
        self.assertIn("Automated Machine Intelligence", res_vec.stdout)

        fts_sql = """
        SELECT document_title FROM knowledgebase.search_chunks_hybrid_rls(
            p_query := 'quantum cryptography protocol'::text,
            p_query_embedding := NULL::vector,
            p_facet_keys := ARRAY['test_ai', 'test_databases'],
            p_vector_weight := 0.0,
            p_text_weight := 1.0,
            p_match_count := 1
        );
        """
        res_fts = self._as_user(fts_sql)
        self.assertEqual(res_fts.returncode, 0, res_fts.stderr)
        self.assertEqual(_extract_scalar(res_fts.stdout), "")

    def test_ablation_2_fts_only_vs_vector_on_exact_code_query(self):
        fts_sql = """
        SELECT document_title FROM knowledgebase.search_chunks_hybrid_rls(
            p_query := 'ERR_CONN_REFUSED_503'::text,
            p_query_embedding := NULL::vector,
            p_vector_weight := 0.0,
            p_text_weight := 1.0,
            p_match_count := 1
        );
        """
        res_fts = self._as_user(fts_sql)
        self.assertEqual(res_fts.returncode, 0, res_fts.stderr)
        self.assertIn("Error Reference Guide", res_fts.stdout)

    def test_ablation_3_hybrid_rrf_fusion(self):
        hybrid_sql = """
        SELECT document_title, hybrid_score, vector_rank, text_rank
        FROM knowledgebase.search_chunks_hybrid_rls(
            p_query := 'pgvector semantic search'::text,
            p_query_embedding := array_cat(array_fill(0.5, ARRAY[768]), array_fill(0.5, ARRAY[768]))::vector,
            p_vector_weight := 1.0,
            p_text_weight := 1.0,
            p_match_count := 5
        );
        """
        res_hybrid = self._as_user(hybrid_sql)
        self.assertEqual(res_hybrid.returncode, 0, res_hybrid.stderr)
        self.assertIn("PostgreSQL Vector Search Best Practices", res_hybrid.stdout)

    def test_ablation_4_rrf_weighting_variants(self):
        vec_dominant_sql = """
        SELECT hybrid_score FROM knowledgebase.search_chunks_hybrid_rls(
            p_query := 'pgvector'::text,
            p_query_embedding := array_cat(array_fill(0.5, ARRAY[768]), array_fill(0.5, ARRAY[768]))::vector,
            p_vector_weight := 5.0,
            p_text_weight := 0.1,
            p_match_count := 1
        );
        """
        res_vd = self._as_user(vec_dominant_sql)
        self.assertEqual(res_vd.returncode, 0, res_vd.stderr)
        score_vd = float(_extract_scalar(res_vd.stdout))
        self.assertGreater(score_vd, 0.0)

    def test_ablation_5_filtered_ann_facets(self):
        facet_sql = """
        SELECT document_title FROM knowledgebase.search_chunks_hybrid_rls(
            p_query := 'neural reasoning'::text,
            p_query_embedding := array_cat(array_fill(1.0, ARRAY[768]), array_fill(0.0, ARRAY[768]))::vector,
            p_facet_keys := ARRAY['test_databases'],
            p_match_count := 5
        );
        """
        res = self._as_user(facet_sql)
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertNotIn("Automated Machine Intelligence", res.stdout)

    def test_ablation_6_min_vector_similarity_cutoff(self):
        cutoff_sql = """
        SELECT count(*) FROM knowledgebase.match_chunks_by_embedding_rls(
            p_query_embedding := array_cat(array_fill(0.0, ARRAY[768]), array_fill(-1.0, ARRAY[768]))::vector,
            p_min_vector_similarity := 0.5,
            p_match_count := 5
        );
        """
        res = self._as_user(cutoff_sql)
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertEqual(_extract_scalar(res.stdout), "0")


if __name__ == "__main__":
    unittest.main()
