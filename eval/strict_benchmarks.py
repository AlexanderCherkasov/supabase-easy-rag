"""Strict Full-Dataset Multilingual Retrieval Benchmarks for supabase-easy-rag.

Runs two complete, un-truncated standard IR benchmarks against a live PostgreSQL 16 + pgvector
instance loaded with the canonical `supabase/migrations/` schema:

1. MLAIRE-XQuAD (full 12 parallel languages: ar, de, el, en, es, hi, ro, ru, th, tr, vi, zh)
   - 2,880 parallel Wikipedia passages (240 groups x 12 languages)
   - 14,280 real parallel questions (1,190 x 12 languages)
   - Metrics: Hit@1/5/10, Recall@10/20, MRR@10, nDCG@20, Same-language Hit@5,
     Cross-language Recall@10/@20, Language Preference Rate (LPR@1/LPR@5),
     Latency p50/p95, Index size (HNSW + GIN).

2. TyDi QA Gold Passage (full validation split: all 9 languages)
   - 4,488 real Wikipedia documents
   - 5,077 real human-authored questions with gold answer spans
   - Metrics: Hit@1/5/10, Recall@10/20, MRR@10, nDCG@20, Answer containment@5,
     Latency p50/p95, Index size (HNSW + GIN).

Usage:
    python eval/strict_benchmarks.py --suite all
    python eval/strict_benchmarks.py --suite tydi
    python eval/strict_benchmarks.py --suite xquad
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import subprocess
import sys
import time
import unicodedata
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from eval.corpora.fetch_tydiqa import fetch_tydiqa_corpus
from eval.corpora.fetch_xquad import fetch_xquad_corpus
from supabase_easy_rag.ingestion.chunker import Chunk, chunk_text
from supabase_easy_rag.ingestion.parser import parse_markdown_document
from supabase_easy_rag.providers.mlx_provider import MlxQwenEmbeddingProvider
from supabase_easy_rag.sql_files import sql_paths

TYDI_CORPUS_DIR = REPO / "eval" / "corpora" / "tydiqa_full_corpus"
XQUAD_CORPUS_DIR = REPO / "eval" / "corpora" / "xquad_full_corpus"
CACHE_DIR = REPO / "eval" / "cache"
OUTPUT_DIR = REPO / "eval" / "output"

MLX_MODEL = "mlx-community/Qwen3-Embedding-0.6B-8bit"
QUERY_INSTRUCTION = "Given a web search query, retrieve relevant passages that answer the query"
TOKEN_VAL = "kb_live_strict_bench_token"

MODEL_PRESETS: dict[str, dict[str, Any]] = {
    "qwen3_06b": {
        "repo": "mlx-community/Qwen3-Embedding-0.6B-8bit",
        "backend": "mlx_qwen",
        "use_instruction": True,
        "batch_size": 64,
    },
    "bge_m3": {
        "repo": "mlx-community/bge-m3-mlx-8bit",
        "backend": "mlx_embeddings",
        "use_instruction": False,
        "batch_size": 64,
    },
    "qwen3_4b": {
        "repo": "mlx-community/Qwen3-Embedding-4B-4bit-DWQ",
        "backend": "mlx_qwen",
        "use_instruction": True,
        "batch_size": 32,
    },
    "qwen3_8b": {
        "repo": "mlx-community/Qwen3-Embedding-8B-4bit-DWQ",
        "backend": "mlx_qwen",
        "use_instruction": True,
        "batch_size": 16,
    },
}

TYDI_PG_FTS_MAP: dict[str, str] = {
    "english": "english",
    "russian": "russian",
    "arabic": "arabic",
    "finnish": "finnish",
    "indonesian": "indonesian",
    "swahili": "simple",
    "bengali": "simple",
    "telugu": "simple",
    "korean": "simple",
}


def norm_text(s: str) -> str:
    return unicodedata.normalize("NFKC", s).lower().strip()


def sql_escape(s: str) -> str:
    return "'" + s.replace("\x00", "").replace("'", "''") + "'"


def vec_literal(vec: np.ndarray) -> str:
    return "[" + ",".join(f"{float(x):.5f}" for x in vec) + "]"


def psql_exec(container: str, db: str, sql: str) -> str:
    cmd = [
        "docker", "exec", "-i",
        "-e", "PGOPTIONS=-c client_min_messages=warning",
        container, "psql", "-U", "postgres", "-d", db,
        "-v", "ON_ERROR_STOP=1", "-q", "-t", "-A",
    ]
    res = subprocess.run(cmd, input=sql, text=True, capture_output=True)
    if res.returncode != 0:
        raise RuntimeError(f"psql error on {db}:\n{res.stderr[:2000]}")
    return res.stdout


def start_postgres_container(container: str) -> None:
    subprocess.run(["docker", "rm", "-f", container], capture_output=True)
    subprocess.run(
        [
            "docker", "run", "-d", "--name", container,
            "-e", "POSTGRES_PASSWORD=postgres",
            "--shm-size=1g",
            "pgvector/pgvector:pg16",
            "-c", "shared_buffers=512MB",
            "-c", "work_mem=64MB",
            "-c", "maintenance_work_mem=256MB",
        ],
        check=True,
        capture_output=True,
    )
    for _ in range(40):
        r = subprocess.run(
            ["docker", "exec", container, "pg_isready", "-U", "postgres", "-d", "postgres"],
            capture_output=True,
        )
        if r.returncode == 0:
            return
        time.sleep(1)
    raise RuntimeError("Timed out waiting for PostgreSQL container")


def init_easy_rag_db(container: str, db: str) -> None:
    psql_exec(container, "postgres", f"DROP DATABASE IF EXISTS {db};")
    psql_exec(container, "postgres", f"CREATE DATABASE {db};")
    shim = (REPO / "sql" / "local_init" / "00_init_supabase_shim.sql").read_text(encoding="utf-8")
    psql_exec(container, db, shim)
    for path in sql_paths():
        psql_exec(container, db, path.read_text(encoding="utf-8"))
    psql_exec(
        container,
        db,
        f"INSERT INTO knowledgebase.access_tokens (token_name, token_hash, include_global, is_active) "
        f"VALUES ('strict-bench', knowledgebase.hash_access_token({sql_escape(TOKEN_VAL)}), TRUE, TRUE);",
    )


def get_index_sizes(container: str, db: str) -> dict[str, Any]:
    out = psql_exec(
        container,
        db,
        """
        SELECT json_build_object(
            'hnsw_bytes', COALESCE(SUM(pg_relation_size(c.oid)) FILTER (WHERE c.relname LIKE 'idx_kb_chunks_hnsw_%'), 0),
            'gin_bytes', COALESCE(SUM(pg_relation_size(c.oid)) FILTER (WHERE c.relname = 'idx_kb_chunks_fts'), 0),
            'all_indexes_bytes', COALESCE(SUM(pg_relation_size(c.oid)), 0),
            'chunks_table_bytes', pg_relation_size('knowledgebase.chunks'::regclass),
            'chunk_count', (SELECT count(*) FROM knowledgebase.chunks),
            'doc_count', (SELECT count(*) FROM knowledgebase.documents)
        )::text
        FROM pg_class c
        JOIN pg_namespace n ON n.oid = c.relnamespace
        WHERE n.nspname = 'knowledgebase' AND c.relkind = 'i';
        """,
    ).strip()
    data = json.loads(out)
    data["hnsw_mb"] = round(data["hnsw_bytes"] / (1024 * 1024), 2)
    data["gin_mb"] = round(data["gin_bytes"] / (1024 * 1024), 2)
    data["all_indexes_mb"] = round(data["all_indexes_bytes"] / (1024 * 1024), 2)
    data["chunks_table_mb"] = round(data["chunks_table_bytes"] / (1024 * 1024), 2)
    return data


def apply_mrl_dim(vecs: np.ndarray, target_dim: int | None) -> np.ndarray:
    """Optionally apply Matryoshka (MRL) truncation + L2 renormalization."""
    if target_dim is None or target_dim >= vecs.shape[1]:
        return vecs
    sliced = vecs[:, :target_dim].astype(np.float32)
    norms = np.linalg.norm(sliced, axis=1, keepdims=True)
    return (sliced / np.maximum(norms, 1e-12)).astype(np.float16)


def embed_texts_cached(
    cache_name: str,
    texts: list[str],
    provider_holder: list[Any],
    *,
    model_repo: str = MLX_MODEL,
    backend: str = "mlx_qwen",
    batch_size: int = 64,
    target_dim: int | None = None,
) -> np.ndarray:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_file = CACHE_DIR / f"{cache_name}.npz"
    if cache_file.exists():
        loaded = np.load(cache_file)
        vecs = loaded["vecs"]
        if vecs.shape[0] == len(texts):
            out = apply_mrl_dim(vecs, target_dim)
            print(f"[Cache] Loaded {cache_name}: raw={vecs.shape} -> using={out.shape} ({out.dtype})")
            return out

    import mlx.core as mx

    if provider_holder[0] is None:
        t0 = time.perf_counter()
        if backend == "mlx_qwen":
            provider_holder[0] = MlxQwenEmbeddingProvider(
                model_path_or_repo=model_repo,
                quantize_int8=False,
                use_bf16=True,
                batch_size=batch_size,
                max_length=512,
                lazy_load=False,
            )
        elif backend == "mlx_embeddings":
            from mlx_embeddings import load as mlx_emb_load

            provider_holder[0] = mlx_emb_load(model_repo)
        else:
            raise ValueError(f"Unsupported backend: {backend}")
        print(f"[MLX:{backend}] Loaded {model_repo} in {time.perf_counter() - t0:.1f}s")

    provider = provider_holder[0]
    t0 = time.perf_counter()
    out_chunks: list[np.ndarray] = []
    report_step = max(len(texts) // 10, 500)

    if backend == "mlx_qwen":
        step = 256 if batch_size <= 32 else 512
        for start in range(0, len(texts), step):
            sub = texts[start : start + step]
            vecs = provider.embed_texts(sub)
            out_chunks.append(np.asarray(vecs, dtype=np.float16))
            mx.clear_cache()
            done = start + len(sub)
            if done == len(texts) or done % report_step < step:
                elapsed = time.perf_counter() - t0
                print(f"  [MLX {cache_name}] {done:,}/{len(texts):,} ({done/max(elapsed, 1e-6):.1f}/s, {elapsed:.1f}s)")
    else:
        from mlx_embeddings import generate as mlx_emb_generate

        model, tokenizer = provider
        for start in range(0, len(texts), batch_size):
            sub = texts[start : start + batch_size]
            res = mlx_emb_generate(model, tokenizer, texts=sub, max_length=512, padding=True, truncation=True)
            emb = np.asarray(res.text_embeds if hasattr(res, "text_embeds") else res, dtype=np.float32)
            norms = np.linalg.norm(emb, axis=1, keepdims=True)
            emb = (emb / np.maximum(norms, 1e-12)).astype(np.float16)
            out_chunks.append(emb)
            if (start // batch_size) % 8 == 0:
                mx.clear_cache()
            done = start + len(sub)
            if done == len(texts) or done % report_step < batch_size:
                elapsed = time.perf_counter() - t0
                print(f"  [MLX {cache_name}] {done:,}/{len(texts):,} ({done/max(elapsed, 1e-6):.1f}/s, {elapsed:.1f}s)")

    arr = np.vstack(out_chunks)
    np.savez_compressed(cache_file, vecs=arr)
    print(f"[Cache] Saved {cache_file.name}: shape={arr.shape}")
    return apply_mrl_dim(arr, target_dim)


def seed_documents_and_chunks(
    container: str,
    db: str,
    docs: list[dict[str, Any]],
    chunk_vecs: np.ndarray,
    *,
    model_repo: str = MLX_MODEL,
) -> None:
    t0 = time.perf_counter()
    dim = int(chunk_vecs.shape[1])
    # Drop default HNSW indexes during bulk seed, then build exact halfvec(dim) index once.
    psql_exec(
        container,
        db,
        f"""
        DROP INDEX IF EXISTS knowledgebase.idx_kb_chunks_hnsw_g_1024;
        DROP INDEX IF EXISTS knowledgebase.idx_kb_chunks_hnsw_g_1536;
        DROP INDEX IF EXISTS knowledgebase.idx_kb_chunks_hnsw_g_{dim};
        """,
    )

    vec_i = 0
    batch_sql: list[str] = ["BEGIN;"]
    docs_in_batch = 0
    total_chunks = 0

    for d in docs:
        doc_meta = json.dumps({
            "language": d["language"],
            "fts_config": d["fts_config"],
            "document_key": d["document_key"],
            "passage_group_id": d.get("passage_group_id"),
        }, ensure_ascii=False)
        ch_vals = []
        for ci, ch in enumerate(d["chunks"]):
            ch_meta = json.dumps({
                "language": d["language"],
                "fts_config": d["fts_config"],
                "document_key": d["document_key"],
                "passage_group_id": d.get("passage_group_id"),
                "model": model_repo,
            }, ensure_ascii=False)
            ch_vals.append(
                f"((SELECT id FROM ins), {ci}, {sql_escape(ch)}, "
                f"{sql_escape(vec_literal(chunk_vecs[vec_i]))}::vector, {sql_escape(ch_meta)}::jsonb)"
            )
            vec_i += 1
            total_chunks += 1

        batch_sql.append(
            f"WITH ins AS ("
            f"INSERT INTO knowledgebase.documents (document_key, title, top_level_category, owner_id, tenant_id, checksum, metadata) "
            f"VALUES ({sql_escape(d['document_key'])}, {sql_escape(d['title'])}, {sql_escape(d['language'])}, NULL, NULL, "
            f"{sql_escape(d['checksum'])}, {sql_escape(doc_meta)}::jsonb) RETURNING id) "
            f"INSERT INTO knowledgebase.chunks (document_id, chunk_index, content, embedding, metadata) VALUES "
            + ",".join(ch_vals) + ";"
        )
        docs_in_batch += 1
        if docs_in_batch >= 200:
            batch_sql.append("COMMIT;")
            psql_exec(container, db, "\n".join(batch_sql))
            batch_sql = ["BEGIN;"]
            docs_in_batch = 0

    if docs_in_batch > 0:
        batch_sql.append("COMMIT;")
        psql_exec(container, db, "\n".join(batch_sql))

    # Build canonical halfvec(dim) HNSW index via ensure_vector_index() and ANALYZE
    psql_exec(
        container,
        db,
        f"""
        SELECT knowledgebase.ensure_vector_index({dim});
        ANALYZE knowledgebase.documents;
        ANALYZE knowledgebase.chunks;
        """,
    )
    print(f"[{db}] Seeded {len(docs):,} docs / {total_chunks:,} chunks + built halfvec({dim}) HNSW + GIN in {time.perf_counter() - t0:.1f}s")


def execute_sql_queries_batched(
    container: str,
    db: str,
    queries: list[dict[str, Any]],
    query_vecs: np.ndarray,
    mode: str,
    *,
    match_count: int,
    candidate_count: int = 60,
    ef_search: int = 80,
    include_texts: bool = False,
    batch_size: int = 1000,
) -> list[dict[str, Any]]:
    """Run all queries for one mode inside PostgreSQL under ROLE anon + kb_live_ token."""
    all_results: list[dict[str, Any]] = []
    t_start = time.perf_counter()
    dim = int(query_vecs.shape[1])

    text_agg = (
        "COALESCE(array_agg(left(t.chunk_text, 1500) ORDER BY t.ord) FILTER (WHERE t.ord <= 5), '{}')"
        if include_texts
        else "'{}'::text[]"
    )

    for start in range(0, len(queries), batch_size):
        sub_q = queries[start : start + batch_size]
        sql_parts = [
            f"CREATE TEMP TABLE q_in (qid INT PRIMARY KEY, fts_cfg TEXT, q_text TEXT, q_vec VECTOR({dim}));",
            "GRANT SELECT ON TABLE q_in TO anon;",
        ]
        vals = []
        for offset, qa in enumerate(sub_q):
            qid = start + offset
            vals.append(
                f"({qid}, {sql_escape(qa['fts_config'])}, {sql_escape(qa['question'])}, "
                f"{sql_escape(vec_literal(query_vecs[qid]))}::vector({dim}))"
            )
            if len(vals) >= 100:
                sql_parts.append("INSERT INTO q_in VALUES " + ",".join(vals) + ";")
                vals = []
        if vals:
            sql_parts.append("INSERT INTO q_in VALUES " + ",".join(vals) + ";")

        if mode == "vector":
            rpc_call = f"""
            FROM knowledgebase.search_vector(
                p_kb_token => {sql_escape(TOKEN_VAL)},
                p_query_embedding => r.q_vec::vector,
                p_match_count => {match_count},
                p_ef_search => {ef_search}
            )
            """
        elif mode == "fts":
            rpc_call = f"""
            FROM knowledgebase.search_fts(
                p_kb_token => {sql_escape(TOKEN_VAL)},
                p_query => r.q_text,
                p_match_count => {match_count},
                p_fts_config => r.fts_cfg
            )
            """
        else:
            rpc_call = f"""
            FROM knowledgebase.search_hybrid(
                p_kb_token => {sql_escape(TOKEN_VAL)},
                p_query => r.q_text,
                p_query_embedding => r.q_vec::vector,
                p_match_count => {match_count},
                p_candidate_count => {candidate_count},
                p_rrf_k => 60,
                p_fts_config => r.fts_cfg,
                p_ef_search => {ef_search}
            )
            """

        sql_parts.append(f"""
        CREATE OR REPLACE FUNCTION pg_temp.run_batch()
        RETURNS TABLE (qid INT, ms DOUBLE PRECISION, doc_keys TEXT[], groups TEXT[], langs TEXT[], top5_texts TEXT[])
        LANGUAGE plpgsql AS $$
        DECLARE
            r RECORD;
            v_t0 TIMESTAMPTZ;
            v_ms DOUBLE PRECISION;
            v_keys TEXT[];
            v_groups TEXT[];
            v_langs TEXT[];
            v_texts TEXT[];
        BEGIN
            SET LOCAL ROLE anon;
            FOR r IN SELECT * FROM q_in ORDER BY qid LOOP
                v_t0 := clock_timestamp();
                SELECT
                    COALESCE(array_agg(t.metadata ->> 'document_key' ORDER BY t.ord), '{{}}'),
                    COALESCE(array_agg(COALESCE(t.metadata ->> 'passage_group_id', '') ORDER BY t.ord), '{{}}'),
                    COALESCE(array_agg(COALESCE(t.metadata ->> 'language', '') ORDER BY t.ord), '{{}}'),
                    {text_agg}
                INTO v_keys, v_groups, v_langs, v_texts
                FROM (
                    SELECT metadata, chunk_text, row_number() OVER () AS ord
                    {rpc_call}
                ) t;
                v_ms := EXTRACT(EPOCH FROM (clock_timestamp() - v_t0)) * 1000.0;
                qid := r.qid; ms := v_ms; doc_keys := v_keys; groups := v_groups; langs := v_langs; top5_texts := v_texts;
                RETURN NEXT;
            END LOOP;
            RESET ROLE;
        END;
        $$;
        SELECT json_build_object(
            'qid', qid,
            'ms', round(ms::numeric, 3),
            'keys', doc_keys,
            'groups', groups,
            'langs', langs,
            'top5_texts', top5_texts
        )::text
        FROM pg_temp.run_batch()
        ORDER BY qid;
        """)

        out = psql_exec(container, db, "\n".join(sql_parts))
        for line in out.splitlines():
            line = line.strip()
            if line.startswith("{"):
                all_results.append(json.loads(line))

        done = min(start + batch_size, len(queries))
        elapsed = time.perf_counter() - t_start
        print(f"  [{db}/{mode}] {done:,}/{len(queries):,} queries ({elapsed:.1f}s)")

    return all_results


def _dcg_at_k(rels: list[int], k: int) -> float:
    return sum(rel / math.log2(idx + 2) for idx, rel in enumerate(rels[:k]) if rel > 0)


def _idcg_at_k(num_relevant: int, k: int) -> float:
    limit = min(num_relevant, k)
    return sum(1.0 / math.log2(idx + 2) for idx in range(limit))


def compute_tydi_metrics(
    queries: list[dict[str, Any]],
    rows: list[dict[str, Any]],
) -> dict[str, Any]:
    latencies: list[float] = []
    hit1 = hit5 = hit10 = rec10 = rec20 = mrr10 = ndcg20 = ans5 = 0.0
    by_lang: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))

    for row in rows:
        qa = queries[row["qid"]]
        lang = qa["language"]
        expected = qa["expected_document_key"]
        golds = [norm_text(g) for g in qa.get("gold_answers", []) if g.strip()]
        latencies.append(float(row["ms"]))

        # Deduplicate document keys preserving rank order
        uniq_docs: list[str] = []
        seen: set[str] = set()
        for dk in row["keys"] or []:
            if dk and dk not in seen:
                seen.add(dk)
                uniq_docs.append(dk)

        rels = [1 if dk == expected else 0 for dk in uniq_docs[:20]]
        rank = next((i + 1 for i, r in enumerate(rels) if r == 1), None)

        h1 = 1.0 if rank is not None and rank <= 1 else 0.0
        h5 = 1.0 if rank is not None and rank <= 5 else 0.0
        h10 = 1.0 if rank is not None and rank <= 10 else 0.0
        r20 = 1.0 if rank is not None and rank <= 20 else 0.0
        m10 = (1.0 / rank) if rank is not None and rank <= 10 else 0.0
        nd20 = _dcg_at_k(rels, 20) / _idcg_at_k(1, 20)

        top5_blob = norm_text(" ".join(row["top5_texts"] or []))
        ac5 = 1.0 if (golds and any(g in top5_blob for g in golds)) else 0.0

        hit1 += h1
        hit5 += h5
        hit10 += h10
        rec10 += h10
        rec20 += r20
        mrr10 += m10
        ndcg20 += nd20
        ans5 += ac5

        bl = by_lang[lang]
        bl["n"] += 1
        bl["hit1"] += h1
        bl["hit5"] += h5
        bl["hit10"] += h10
        bl["rec10"] += h10
        bl["rec20"] += r20
        bl["mrr10"] += m10
        bl["ndcg20"] += nd20
        bl["ans5"] += ac5

    n = max(len(rows), 1)
    sl = sorted(latencies)
    return {
        "n": len(rows),
        "hit1": hit1 / n,
        "hit5": hit5 / n,
        "hit10": hit10 / n,
        "recall10": rec10 / n,
        "recall20": rec20 / n,
        "mrr10": mrr10 / n,
        "ndcg20": ndcg20 / n,
        "answer_containment5": ans5 / n,
        "latency_mean_ms": statistics.mean(sl) if sl else 0.0,
        "latency_p50_ms": sl[int(0.50 * (len(sl) - 1))] if sl else 0.0,
        "latency_p95_ms": sl[int(0.95 * (len(sl) - 1))] if sl else 0.0,
        "by_lang": {
            lg: {k: (v / vals["n"] if k != "n" else int(v)) for k, v in vals.items()}
            for lg, vals in sorted(by_lang.items())
        },
    }


def compute_xquad_metrics(
    queries: list[dict[str, Any]],
    rows: list[dict[str, Any]],
    num_langs: int = 12,
) -> dict[str, Any]:
    latencies: list[float] = []
    hit1 = hit5 = hit10 = rec10 = rec20 = mrr10 = ndcg20 = 0.0
    same_hit5 = cross_rec10 = cross_rec20 = lpr1 = lpr5 = 0.0
    by_lang: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))

    cross_denom = max(num_langs - 1, 1)
    idcg20 = _idcg_at_k(num_langs, 20)

    for row in rows:
        qa = queries[row["qid"]]
        q_lang = qa["language"]
        q_group = qa["passage_group_id"]
        latencies.append(float(row["ms"]))

        # Deduplicate documents preserving rank order
        uniq_docs: list[tuple[str, str, str]] = []  # (doc_key, group_id, lang)
        seen: set[str] = set()
        for dk, grp, lg in zip(row["keys"] or [], row["groups"] or [], row["langs"] or []):
            if dk and dk not in seen:
                seen.add(dk)
                uniq_docs.append((dk, grp, lg))

        top20 = uniq_docs[:20]
        rels20 = [1 if grp == q_group else 0 for _, grp, _ in top20]
        first_rel_rank = next((i + 1 for i, r in enumerate(rels20) if r == 1), None)

        h1 = 1.0 if first_rel_rank is not None and first_rel_rank <= 1 else 0.0
        h5 = 1.0 if first_rel_rank is not None and first_rel_rank <= 5 else 0.0
        h10 = 1.0 if first_rel_rank is not None and first_rel_rank <= 10 else 0.0
        r10 = sum(rels20[:10]) / num_langs
        r20 = sum(rels20[:20]) / num_langs
        m10 = (1.0 / first_rel_rank) if first_rel_rank is not None and first_rel_rank <= 10 else 0.0
        nd20 = _dcg_at_k(rels20, 20) / idcg20

        sh5 = 1.0 if any(grp == q_group and lg == q_lang for _, grp, lg in top20[:5]) else 0.0
        cr10 = sum(1 for _, grp, lg in top20[:10] if grp == q_group and lg != q_lang) / cross_denom
        cr20 = sum(1 for _, grp, lg in top20[:20] if grp == q_group and lg != q_lang) / cross_denom

        lp1 = 1.0 if (top20 and top20[0][2] == q_lang) else 0.0
        lp5 = (sum(1 for _, _, lg in top20[:5] if lg == q_lang) / min(len(top20), 5)) if top20 else 0.0

        hit1 += h1
        hit5 += h5
        hit10 += h10
        rec10 += r10
        rec20 += r20
        mrr10 += m10
        ndcg20 += nd20
        same_hit5 += sh5
        cross_rec10 += cr10
        cross_rec20 += cr20
        lpr1 += lp1
        lpr5 += lp5

        bl = by_lang[q_lang]
        bl["n"] += 1
        bl["hit1"] += h1
        bl["hit5"] += h5
        bl["hit10"] += h10
        bl["rec10"] += r10
        bl["rec20"] += r20
        bl["mrr10"] += m10
        bl["ndcg20"] += nd20
        bl["same_hit5"] += sh5
        bl["cross_rec10"] += cr10
        bl["cross_rec20"] += cr20
        bl["lpr1"] += lp1
        bl["lpr5"] += lp5

    n = max(len(rows), 1)
    sl = sorted(latencies)
    return {
        "n": len(rows),
        "hit1": hit1 / n,
        "hit5": hit5 / n,
        "hit10": hit10 / n,
        "recall10": rec10 / n,
        "recall20": rec20 / n,
        "mrr10": mrr10 / n,
        "ndcg20": ndcg20 / n,
        "same_lang_hit5": same_hit5 / n,
        "cross_lang_recall10": cross_rec10 / n,
        "cross_lang_recall20": cross_rec20 / n,
        "lpr1": lpr1 / n,
        "lpr5": lpr5 / n,
        "latency_mean_ms": statistics.mean(sl) if sl else 0.0,
        "latency_p50_ms": sl[int(0.50 * (len(sl) - 1))] if sl else 0.0,
        "latency_p95_ms": sl[int(0.95 * (len(sl) - 1))] if sl else 0.0,
        "by_lang": {
            lg: {k: (v / vals["n"] if k != "n" else int(v)) for k, v in vals.items()}
            for lg, vals in sorted(by_lang.items())
        },
    }


def run_tydi_suite(
    container: str,
    provider_holder: list[Any],
    *,
    preset_name: str,
    model_repo: str,
    backend: str,
    use_instruction: bool,
    batch_size: int,
    target_dim: int | None = None,
) -> dict[str, Any]:
    print("\n" + "=" * 95)
    print(f"  1. FULL TYDI QA GOLD PASSAGE BENCHMARK [{preset_name}: {model_repo}]")
    print("=" * 95)

    docs_dir = TYDI_CORPUS_DIR / "documents"
    dataset_path = TYDI_CORPUS_DIR / "tydiqa_full_dataset.json"
    if not docs_dir.exists() or not dataset_path.exists():
        fetch_tydiqa_corpus(TYDI_CORPUS_DIR, split="validation")

    qa_items: list[dict[str, Any]] = json.loads(dataset_path.read_text(encoding="utf-8"))
    for qa in qa_items:
        qa["fts_config"] = TYDI_PG_FTS_MAP.get(qa["language"], "simple")

    doc_files = sorted(docs_dir.glob("*.md"))
    # Map doc_key -> language from QA items
    doc_lang_map: dict[str, str] = {}
    for qa in qa_items:
        doc_lang_map.setdefault(qa["expected_document_key"], qa["language"])

    docs_records: list[dict[str, Any]] = []
    chunk_texts_to_embed: list[str] = []
    for path in doc_files:
        dk = path.name
        parsed = parse_markdown_document(path, docs_dir)
        lang = doc_lang_map.get(dk, (parsed.metadata.get("language") or "english").lower())
        fts_cfg = TYDI_PG_FTS_MAP.get(lang, "simple")
        chunks = chunk_text(parsed.content, chunk_size=400, chunk_overlap=50, enable_chunking=True)
        if not chunks:
            chunks = [Chunk(content=parsed.content[:2000], chunk_index=0, char_count=len(parsed.content[:2000]), token_count=200)]
        ch_strings = [c.content[:2000] for c in chunks]
        docs_records.append({
            "document_key": dk,
            "title": parsed.title,
            "language": lang,
            "fts_config": fts_cfg,
            "checksum": parsed.checksum,
            "chunks": ch_strings,
        })
        for ch in ch_strings:
            chunk_texts_to_embed.append(f"{parsed.title}\n\n{ch}")

    print(f"[TyDi QA] Full corpus: {len(docs_records):,} docs, {len(chunk_texts_to_embed):,} chunks, {len(qa_items):,} queries")

    chunk_vecs = embed_texts_cached(
        f"tydi_full_chunks_{preset_name}",
        chunk_texts_to_embed,
        provider_holder,
        model_repo=model_repo,
        backend=backend,
        batch_size=batch_size,
        target_dim=target_dim,
    )
    query_prompts = (
        [f"Instruct: {QUERY_INSTRUCTION}\nQuery: {qa['question']}" for qa in qa_items]
        if use_instruction
        else [qa["question"] for qa in qa_items]
    )
    query_vecs = embed_texts_cached(
        f"tydi_full_queries_{preset_name}",
        query_prompts,
        provider_holder,
        model_repo=model_repo,
        backend=backend,
        batch_size=batch_size,
        target_dim=target_dim,
    )
    dim = int(chunk_vecs.shape[1])

    db = "bench_tydi_full"
    init_easy_rag_db(container, db)
    seed_documents_and_chunks(container, db, docs_records, chunk_vecs, model_repo=model_repo)
    index_sizes = get_index_sizes(container, db)
    print(f"[TyDi QA] Index sizes (dim={dim}): HNSW={index_sizes['hnsw_mb']} MB, GIN={index_sizes['gin_mb']} MB, All={index_sizes['all_indexes_mb']} MB")

    modes_out: dict[str, Any] = {}
    for mode in ("vector", "fts", "hybrid"):
        # Ask for 50 chunks so document-deduplicated top-20 is always complete even on multi-chunk docs
        rows = execute_sql_queries_batched(
            container, db, qa_items, query_vecs, mode,
            match_count=50, candidate_count=100, ef_search=120,
            include_texts=True, batch_size=1000,
        )
        modes_out[mode] = compute_tydi_metrics(qa_items, rows)

    return {
        "dataset": "TyDi QA Gold Passage (validation, full)",
        "docs": len(docs_records),
        "chunks": len(chunk_texts_to_embed),
        "queries": len(qa_items),
        "languages": 9,
        "dim": dim,
        "index_sizes": index_sizes,
        "modes": modes_out,
    }


def run_xquad_suite(
    container: str,
    provider_holder: list[Any],
    *,
    preset_name: str,
    model_repo: str,
    backend: str,
    use_instruction: bool,
    batch_size: int,
    target_dim: int | None = None,
) -> dict[str, Any]:
    print("\n" + "=" * 95)
    print(f"  2. FULL MLAIRE-XQuAD BENCHMARK [{preset_name}: {model_repo}]")
    print("=" * 95)

    passages_path, queries_path = fetch_xquad_corpus(XQUAD_CORPUS_DIR)
    passages: list[dict[str, Any]] = json.loads(passages_path.read_text(encoding="utf-8"))
    queries: list[dict[str, Any]] = json.loads(queries_path.read_text(encoding="utf-8"))

    docs_records: list[dict[str, Any]] = []
    chunk_texts_to_embed: list[str] = []
    for p in passages:
        chunks = chunk_text(p["context"], chunk_size=400, chunk_overlap=50, enable_chunking=True)
        if not chunks:
            chunks = [Chunk(content=p["context"][:2000], chunk_index=0, char_count=len(p["context"][:2000]), token_count=200)]
        ch_strings = [c.content[:2000] for c in chunks]
        docs_records.append({
            "document_key": p["document_key"],
            "passage_group_id": p["passage_group_id"],
            "title": p["title"],
            "language": p["language"],
            "fts_config": p["fts_config"],
            "checksum": p["checksum"],
            "chunks": ch_strings,
        })
        for ch in ch_strings:
            chunk_texts_to_embed.append(f"{p['title']}\n\n{ch}")

    print(f"[MLAIRE-XQuAD] Full corpus: {len(docs_records):,} docs, {len(chunk_texts_to_embed):,} chunks, {len(queries):,} queries")

    chunk_vecs = embed_texts_cached(
        f"xquad_full_chunks_{preset_name}",
        chunk_texts_to_embed,
        provider_holder,
        model_repo=model_repo,
        backend=backend,
        batch_size=batch_size,
        target_dim=target_dim,
    )
    query_prompts = (
        [f"Instruct: {QUERY_INSTRUCTION}\nQuery: {q['question']}" for q in queries]
        if use_instruction
        else [q["question"] for q in queries]
    )
    query_vecs = embed_texts_cached(
        f"xquad_full_queries_{preset_name}",
        query_prompts,
        provider_holder,
        model_repo=model_repo,
        backend=backend,
        batch_size=batch_size,
        target_dim=target_dim,
    )
    dim = int(chunk_vecs.shape[1])

    db = "bench_xquad_full"
    init_easy_rag_db(container, db)
    seed_documents_and_chunks(container, db, docs_records, chunk_vecs, model_repo=model_repo)
    index_sizes = get_index_sizes(container, db)
    print(f"[MLAIRE-XQuAD] Index sizes (dim={dim}): HNSW={index_sizes['hnsw_mb']} MB, GIN={index_sizes['gin_mb']} MB, All={index_sizes['all_indexes_mb']} MB")

    modes_out: dict[str, Any] = {}
    for mode in ("vector", "fts", "hybrid"):
        # XQuAD averages ~2.8 chunks per passage, so retrieve 60 chunks to guarantee >=20 unique docs for Recall@20 / nDCG@20
        rows = execute_sql_queries_batched(
            container, db, queries, query_vecs, mode,
            match_count=60, candidate_count=100, ef_search=120,
            include_texts=False, batch_size=1500,
        )
        modes_out[mode] = compute_xquad_metrics(queries, rows, num_langs=12)

    return {
        "dataset": "MLAIRE-XQuAD (full 12 parallel languages)",
        "docs": len(docs_records),
        "chunks": len(chunk_texts_to_embed),
        "queries": len(queries),
        "languages": 12,
        "dim": dim,
        "index_sizes": index_sizes,
        "modes": modes_out,
    }


def format_markdown_report(results: dict[str, Any]) -> str:
    dim = results.get("embedding_dim") or results.get("xquad", {}).get("dim") or results.get("tydi", {}).get("dim") or 1024
    lines: list[str] = [
        f"# Supabase Easy RAG v{results.get('version', '0.9.1')} — Strict Multilingual Retrieval Benchmarks",
        "",
        f"- **Generated:** `{results['timestamp']}`",
        f"- **Embeddings:** `{results['embedding_model']}` ({dim}-dim, Apple Silicon MLX)",
        f"- **Database:** PostgreSQL 16 + pgvector (`halfvec({dim})` partial HNSW + weighted GIN FTS, `v{results.get('version', '0.9.1')}`)",
        "- **Access Mode:** `ROLE anon` + scoped `kb_live_` token (zero `service_role`)",
        "",
    ]

    if "xquad" in results:
        xq = results["xquad"]
        sz = xq["index_sizes"]
        lines += [
            f"## 1. MLAIRE-XQuAD (Full: {xq['docs']:,} passages / {xq['chunks']:,} chunks / {xq['queries']:,} queries across 12 parallel languages)",
            "",
            f"- **Index Size:** HNSW = **{sz['hnsw_mb']:.2f} MB**, GIN = **{sz['gin_mb']:.2f} MB**, Total indexes = **{sz['all_indexes_mb']:.2f} MB** (chunks table = {sz['chunks_table_mb']:.2f} MB)",
            "- **Relevance:** Each query has 12 relevant parallel translations (1 same-language + 11 cross-language). `Recall@10` max is `10/12 = 83.33%`; `Recall@20` max is `100%`.",
            "",
            "| Mode | Hit@1 | Hit@5 | Hit@10 | Recall@10 | Recall@20 | MRR@10 | nDCG@20 | Same-lang Hit@5 | Cross-lang Rec@10 | Cross-lang Rec@20 | LPR@1 | LPR@5 | p50 ms | p95 ms |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
        for mode in ("vector", "fts", "hybrid"):
            m = xq["modes"][mode]
            lines.append(
                f"| **{mode}** | {m['hit1']*100:.2f}% | {m['hit5']*100:.2f}% | {m['hit10']*100:.2f}% | "
                f"{m['recall10']*100:.2f}% | {m['recall20']*100:.2f}% | {m['mrr10']:.4f} | {m['ndcg20']:.4f} | "
                f"{m['same_lang_hit5']*100:.2f}% | {m['cross_lang_recall10']*100:.2f}% | {m['cross_lang_recall20']*100:.2f}% | "
                f"{m['lpr1']*100:.2f}% | {m['lpr5']*100:.2f}% | {m['latency_p50_ms']:.2f} | {m['latency_p95_ms']:.2f} |"
            )

        lines += [
            "",
            "### MLAIRE-XQuAD Per-Language Breakdown (Hybrid RRF)",
            "",
            "| Lang | N | Hit@1 | Hit@5 | Recall@10 | Recall@20 | MRR@10 | nDCG@20 | Same-lang Hit@5 | Cross-lang Rec@20 | LPR@1 |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
        for lg, v in xq["modes"]["hybrid"]["by_lang"].items():
            lines.append(
                f"| `{lg}` | {v['n']} | {v['hit1']*100:.2f}% | {v['hit5']*100:.2f}% | "
                f"{v['rec10']*100:.2f}% | {v['rec20']*100:.2f}% | {v['mrr10']:.4f} | {v['ndcg20']:.4f} | "
                f"{v['same_hit5']*100:.2f}% | {v['cross_rec20']*100:.2f}% | {v['lpr1']*100:.2f}% |"
            )
        lines.append("")

    if "tydi" in results:
        td = results["tydi"]
        sz = td["index_sizes"]
        lines += [
            f"## 2. TyDi QA Gold Passage (Full: {td['docs']:,} docs / {td['chunks']:,} chunks / {td['queries']:,} queries across 9 languages)",
            "",
            f"- **Index Size:** HNSW = **{sz['hnsw_mb']:.2f} MB**, GIN = **{sz['gin_mb']:.2f} MB**, Total indexes = **{sz['all_indexes_mb']:.2f} MB** (chunks table = {sz['chunks_table_mb']:.2f} MB)",
            "",
            "| Mode | Hit@1 | Hit@5 | Hit@10 | Recall@10 | Recall@20 | MRR@10 | nDCG@20 | Answer containment@5 | p50 ms | p95 ms |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
        for mode in ("vector", "fts", "hybrid"):
            m = td["modes"][mode]
            lines.append(
                f"| **{mode}** | {m['hit1']*100:.2f}% | {m['hit5']*100:.2f}% | {m['hit10']*100:.2f}% | "
                f"{m['recall10']*100:.2f}% | {m['recall20']*100:.2f}% | {m['mrr10']:.4f} | {m['ndcg20']:.4f} | "
                f"{m['answer_containment5']*100:.2f}% | {m['latency_p50_ms']:.2f} | {m['latency_p95_ms']:.2f} |"
            )

        lines += [
            "",
            "### TyDi QA Per-Language Breakdown (Hybrid RRF)",
            "",
            "| Language | N | Hit@1 | Hit@5 | Hit@10 | Recall@20 | MRR@10 | nDCG@20 | Answer containment@5 |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
        for lg, v in td["modes"]["hybrid"]["by_lang"].items():
            lines.append(
                f"| `{lg}` | {v['n']} | {v['hit1']*100:.2f}% | {v['hit5']*100:.2f}% | {v['hit10']*100:.2f}% | "
                f"{v['rec20']*100:.2f}% | {v['mrr10']:.4f} | {v['ndcg20']:.4f} | {v['ans5']*100:.2f}% |"
            )
        lines.append("")

    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Strict Full-Dataset MLAIRE-XQuAD & TyDi QA Benchmarks")
    parser.add_argument("--suite", choices=("all", "tydi", "xquad"), default="all")
    parser.add_argument("--preset", choices=tuple(MODEL_PRESETS.keys()), default="qwen3_06b")
    parser.add_argument("--dim", type=int, default=None, help="Optional MRL target dimension (slices & L2-normalizes)")
    parser.add_argument("--output-tag", default=None, help="Optional filename suffix for reports")
    parser.add_argument("--container", default="easy_rag_strict_bench_pg")
    args = parser.parse_args()

    preset = MODEL_PRESETS[args.preset]
    model_repo = preset["repo"]
    backend = preset["backend"]
    use_instruction = preset["use_instruction"]
    batch_size = preset["batch_size"]

    tag = args.output_tag
    if tag is None and (args.preset != "qwen3_06b" or args.dim is not None):
        tag = f"{args.preset}_{args.dim}d" if args.dim else args.preset

    provider_holder: list[Any] = [None]
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    if tag:
        json_path = OUTPUT_DIR / f"strict_benchmark_report_{tag}.json"
        md_path = OUTPUT_DIR / f"STRICT_BENCHMARK_REPORT_{tag}.md"
    else:
        json_path = OUTPUT_DIR / "strict_benchmark_report.json"
        md_path = OUTPUT_DIR / "STRICT_BENCHMARK_REPORT.md"

    existing: dict[str, Any] = {}
    if args.suite != "all" and json_path.exists():
        try:
            existing = json.loads(json_path.read_text(encoding="utf-8"))
        except Exception:
            existing = {}

    results: dict[str, Any] = {
        **existing,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()),
        "preset": args.preset,
        "embedding_model": model_repo,
        "embedding_dim": args.dim,
        "version": "0.9.1",
    }

    start_postgres_container(args.container)
    try:
        if args.suite in ("all", "tydi"):
            results["tydi"] = run_tydi_suite(
                args.container,
                provider_holder,
                preset_name=args.preset,
                model_repo=model_repo,
                backend=backend,
                use_instruction=use_instruction,
                batch_size=batch_size,
                target_dim=args.dim,
            )
            results["embedding_dim"] = results["tydi"]["dim"]
        if args.suite in ("all", "xquad"):
            results["xquad"] = run_xquad_suite(
                args.container,
                provider_holder,
                preset_name=args.preset,
                model_repo=model_repo,
                backend=backend,
                use_instruction=use_instruction,
                batch_size=batch_size,
                target_dim=args.dim,
            )
            results["embedding_dim"] = results["xquad"]["dim"]
    finally:
        subprocess.run(["docker", "rm", "-f", args.container], capture_output=True)

    json_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    md_report = format_markdown_report(results)
    md_path.write_text(md_report, encoding="utf-8")

    print("\n" + md_report)
    print(f"\nSaved reports to {md_path} and {json_path}")


if __name__ == "__main__":
    main()
