# Supabase Easy RAG — Retrieval Benchmarks

Benchmarks run the real search RPCs (`search_vector`, `search_fts`, `search_hybrid`) on full public
datasets in a throwaway PostgreSQL 16 + pgvector container, as `ROLE anon` with a scoped `kb_live_`
token. Embeddings are computed locally with Apple Silicon MLX.

---

## Strict Full-Dataset Benchmarks

```bash
python eval/strict_benchmarks.py --suite all                        # default preset: qwen3_06b
python eval/strict_benchmarks.py --suite all --preset bge_m3 --output-tag bge_m3
python eval/strict_benchmarks.py --suite tydi                       # one suite only
```

Presets: `qwen3_06b`, `bge_m3`, `qwen3_4b`, `qwen3_8b`.

| Suite | Corpus | Metrics |
| :--- | :--- | :--- |
| **TyDi QA Gold Passage** (validation, full) | 4,488 docs · 9,610 chunks · 5,077 questions · 9 languages | Hit@1/5/10, Recall@10/20, MRR@10, nDCG@20, answer containment@5, p50/p95 ms, index size |
| **MLAIRE-XQuAD** (full, 12 parallel languages) | 2,880 passages · 8,053 chunks · 14,280 queries | the above plus same-language Hit@5, cross-language Recall@10/20, language preference (LPR@1/5) |

Scope: documents are chunked with `chunk_text` (400 chars, overlap 50) and inserted directly, so the
results describe search quality and latency for a given embedding model. They do not exercise
`sync_directory`; ingestion correctness is covered by `tests/` (including the live
`tests/test_sync_document_live.py`).

### Committed results (v0.9.1)

| Model | Report |
| :--- | :--- |
| `mlx-community/bge-m3-mlx-8bit` (1024d) | [STRICT_BENCHMARK_REPORT_bge_m3.md](output/STRICT_BENCHMARK_REPORT_bge_m3.md) · [JSON](output/strict_benchmark_report_bge_m3.json) |
| `mlx-community/Qwen3-Embedding-4B-4bit-DWQ` (2560d) | [STRICT_BENCHMARK_REPORT_qwen3_4b.md](output/STRICT_BENCHMARK_REPORT_qwen3_4b.md) · [JSON](output/strict_benchmark_report_qwen3_4b.json) |
| `mlx-community/Qwen3-Embedding-0.6B-8bit` (1024d) | [STRICT_BENCHMARK_REPORT.md](output/STRICT_BENCHMARK_REPORT.md) · [JSON](output/strict_benchmark_report.json) |

---

## Other Runners

```bash
# TyDi QA through the Python SDK against a connected Supabase project
uv run python eval/benchmark.py --workers 8
uv run python eval/benchmark.py --corpus-dir ./my_docs --dataset ./my_dataset.json --workers 8

# Qwen3-Embedding-0.6B (MLX) on TyDi QA against a local Supabase database
uv run python eval/qwen_mlx_local_eval.py
```

---

## Directory Structure

```
eval/
├── README.md
├── strict_benchmarks.py      # Full TyDi QA + MLAIRE-XQuAD benchmark (live PG16 container)
├── benchmark.py              # TyDi QA via the SDK against a Supabase project
├── qwen_mlx_local_eval.py    # Qwen3-0.6B MLX TyDi QA run on local Supabase
├── corpora/
│   ├── fetch_tydiqa.py       # TyDi QA Gold Passage fetcher
│   └── fetch_xquad.py        # 12-language XQuAD parallel corpus fetcher
└── output/                   # Committed strict benchmark reports (MD + JSON per model)
```
