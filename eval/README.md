# Supabase Easy RAG — Evaluation & Benchmark Suite

This directory contains the standardized evaluation and benchmarking framework for `supabase-easy-rag`.

---

## Strict Full-Dataset Multilingual Benchmarks (Recommended)

Run the full, untruncated **MLAIRE-XQuAD** (12 parallel languages, 2,880 passages / 8,053 chunks / 14,280 queries) and **TyDi QA Gold Passage** (9 languages, 4,488 docs / 9,610 chunks / 5,077 queries) benchmark suite against live PostgreSQL 16 + pgvector (`halfvec(1024)` partial HNSW + weighted GIN, executed as `ROLE anon` + scoped `kb_live_` token):

```bash
python eval/strict_benchmarks.py --suite all
# Or run an individual suite:
python eval/strict_benchmarks.py --suite xquad
python eval/strict_benchmarks.py --suite tydi
```

What the two suites measure together:
- **MLAIRE-XQuAD** separates multilingual embedding & language-preference behavior (`Hit@1/5/10`, `Recall@10/20`, `MRR@10`, `nDCG@20`, `Same-language Hit@5`, `Cross-language Recall@10/20`, `Language Preference Rate (LPR@1/5)`, `p50/p95 ms`, `Index size`).
- **TyDi QA Gold Passage** evaluates natural-question retrieval, chunking boundaries, and ranking across a diverse corpus (`Hit@1/5/10`, `Recall@10/20`, `MRR@10`, `nDCG@20`, `Answer containment@5`, `p50/p95 ms`, `Index size`).

Latest full-dataset report: [output/STRICT_BENCHMARK_REPORT.md](output/STRICT_BENCHMARK_REPORT.md) (`output/strict_benchmark_report.json`).

---

## Legacy / Cloud Evaluation CLIs

```bash
# Run against a connected remote Supabase project
uv run python eval/benchmark.py --workers 8

# Custom corpus and dataset
uv run python eval/benchmark.py --corpus-dir ./my_docs --dataset ./my_dataset.json --workers 8
```

---

## Directory Structure

```
eval/
├── README.md                          # This documentation
├── strict_benchmarks.py               # Full-dataset MLAIRE-XQuAD + TyDi QA live PG16 benchmark
├── ablation_study.py                  # Offline RRF / weighting ablation study
├── benchmark.py                       # Connected Supabase TyDi QA benchmark CLI
├── local_postgres_eval.py             # Live local PostgreSQL + pgvector eval
├── cloud_supabase_eval.py             # Live Supabase Cloud eval
├── qwen_mlx_local_eval.py             # Apple Silicon MLX local embedding eval
├── corpora/
│   ├── fetch_tydiqa.py                # Google Research TyDi QA Gold Passage fetcher
│   └── fetch_xquad.py                 # Full 12-language DeepMind XQuAD parallel corpus fetcher
└── output/
    ├── STRICT_BENCHMARK_REPORT.md     # Full MLAIRE-XQuAD + TyDi QA Markdown report
    ├── strict_benchmark_report.json   # Full MLAIRE-XQuAD + TyDi QA metrics JSON
    ├── BENCHMARK_REPORT.md            # Legacy TyDi QA report
    └── benchmark_report.json          # Legacy TyDi QA JSON
```
