# Supabase Easy RAG

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://python.org)
[![PostgreSQL 16+](https://img.shields.io/badge/PostgreSQL-16%2B%20%2F%2017-336791.svg)](https://supabase.com)
[![pgvector HNSW](https://img.shields.io/badge/pgvector-HNSW-green.svg)](https://github.com/pgvector/pgvector)
[![CI Postgres Live](https://img.shields.io/badge/CI-Postgres%2016%20%2B%20pgvector-success.svg)](.github/workflows/ci.yml)
[![Cloud Supabase Validated](https://img.shields.io/badge/Cloud%20Supabase-Live%20Verified-brightgreen.svg)](CLOUD_EVAL_REPORT.md)

A production-ready, ultra-fast Hybrid RAG engine built natively on PostgreSQL & Supabase. Combines dense vector search (HNSW) and sparse BM25 full-text search with Reciprocal Rank Fusion (RRF), parent-context expansion, and database-native multi-tenant RLS isolation.

---

## 🚀 Quick Start

### 1. Installation

```bash
pip install supabase-easy-rag
```

### 2. Apply Database Migrations

#### Option A: Via Supabase CLI (Recommended)
```bash
supabase db push
```

#### Option B: Export migrations into another Supabase project
```bash
easy-rag init-sql --output ./supabase/migrations
supabase db push
```

### 3. Configure Environment Variables (`.env`)

```env
SUPABASE_URL="https://your-project.supabase.co"
SUPABASE_PUBLISHABLE_KEY="sb_publishable_..."  # or SUPABASE_ANON_KEY (service_role is strictly rejected)

# Embedding Provider (OpenAI or Azure OpenAI)
OPENAI_API_KEY="sk-..."
```

### 4. 30-Second Python Example

```python
from supabase_easy_rag import EasyRagClient

# Signed-in user: access follows their roles (see Access Model)
client = EasyRagClient(user_jwt="eyJhbGci...")

# 1. Sync markdown knowledge base in parallel (SHA-256 incremental)
client.sync_directory("./docs", max_workers=8)

# 2. Search with Hybrid RRF & Parent-Context Expansion
results = client.search_hybrid(
    "PostgreSQL connection pooling guidelines",
    match_count=5,
    candidate_count=50,
    rrf_k=60,
    expand_context="section",  # "section" or "document"
)

for item in results:
    print(f"[{item.final_score:.4f}] {item.document_title} > {item.section_title}")
    print(item.effective_text[:200] + "...\n")
```

---

## 📊 Evaluation & Latency Benchmarks

Strict full-dataset empirical evaluation on live **PostgreSQL 16 + pgvector** (`halfvec(1024)` partial HNSW + weighted GIN FTS, `ROLE anon` + scoped `kb_live_` token, embeddings: `Qwen3-Embedding-0.6B-8bit` 1024d). Full per-language breakdowns live in [eval/output/STRICT_BENCHMARK_REPORT.md](eval/output/STRICT_BENCHMARK_REPORT.md).

### 1. TyDi QA Gold Passage (Full: 4,488 docs / 9,610 chunks / 5,077 queries, 9 languages)

- **Index Size:** HNSW = **25.05 MB**, GIN = **4.99 MB**, Total indexes = **32.01 MB**

| Mode | Hit@1 | Hit@5 | Hit@10 | Recall@10 | Recall@20 | MRR@10 | nDCG@20 | Answer containment@5 | p50 / p95 ms |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **vector** | 88.26% | 97.79% | 98.46% | 98.46% | 98.96% | 0.9268 | 0.9427 | 95.71% | 1.46 / 2.93 |
| **fts** | 67.93% | 83.75% | 86.70% | 86.70% | 88.89% | 0.7492 | 0.7838 | 79.65% | 0.73 / 2.23 |
| **hybrid** | **88.69%** | **98.01%** | **98.52%** | **98.52%** | **99.00%** | **0.9298** | **0.9451** | **95.96%** | **1.89 / 2.96** |

### 2. MLAIRE-XQuAD (Full: 2,880 parallel passages / 8,053 chunks / 14,280 queries, 12 languages)

- **Index Size:** HNSW = **21.00 MB**, GIN = **4.41 MB**, Total indexes = **27.05 MB**

| Mode | Hit@1 | Hit@5 | Hit@10 | Recall@10 | Recall@20 | MRR@10 | nDCG@20 | Same-lang Hit@5 | Cross-lang Rec@20 | LPR@1 | p50 / p95 ms |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **vector** | 80.78% | 92.36% | 94.50% | 48.90% | 66.12% | 0.8575 | 0.6656 | 81.25% | 63.74% | 63.75% | 1.08 / 1.65 |
| **fts** | 53.77% | 74.12% | 78.33% | 11.59% | 14.87% | 0.6239 | 0.1987 | 72.21% | 8.88% | 78.33% | 0.74 / 1.65 |
| **hybrid** | **82.01%** | **92.76%** | **94.75%** | **48.88%** | **66.16%** | **0.8664** | **0.6667** | **83.53%** | **63.73%** | **72.34%** | **1.32 / 2.00** |

---

### 3. Additional Operational Benchmarks

| Component | Metric | Value | Details |
| :--- | :--- | :---: | :--- |
| **Context Expansion** (`expand_context`) | p50 / p95 | **0.25 ms** / 0.28 ms | 5 documents / 25 chunks |
| **Ingestion & Verification** | Throughput | **651.5 docs/sec** | 4,488 documents verified via SHA-256 in **6.89s** (16 workers) |


---

### 3. Multilingual Breakdown Across 11 Languages

| Language | Queries | Doc Hit @ 1 | Doc Hit @ 5 | Doc MRR | Answer Recall @ 5 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Russian** | 828 | **91.5%** | **93.8%** | **0.926** | **93.2%** |
| **Finnish** | 920 | **90.0%** | **93.0%** | **0.913** | **92.9%** |
| **Arabic** | 964 | **89.2%** | **92.8%** | **0.908** | **92.0%** |
| **Telugu** | 668 | **89.1%** | **92.8%** | **0.906** | **93.1%** |
| **Indonesian** | 499 | **89.4%** | **91.8%** | **0.903** | **91.6%** |
| **Swahili** | 475 | **87.4%** | **92.6%** | **0.895** | **91.6%** |
| **English** | 278 | **87.1%** | **89.9%** | **0.883** | **91.0%** |
| **Japanese** | 139 | **82.0%** | **89.2%** | **0.854** | **88.5%** |
| **Bengali** | 111 | **76.6%** | **91.9%** | **0.834** | **90.1%** |
| **Korean** | 194 | **75.8%** | **85.0%** | **0.795** | **83.0%** |

---

## ⚙️ Engineering & Security Highlights

- ☁️ **Live Cloud Supabase Tested**: Validated against live Supabase Cloud (PostgreSQL 17.6 in `eu-north-1`). See [CLOUD_EVAL_REPORT.md](CLOUD_EVAL_REPORT.md).
- 🐘 **PostgreSQL 16 + pgvector CI**: GitHub Actions integration tests against live `pgvector/pgvector:pg16` containers with real HNSW index scans, GIN full-text index scans, and database triggers.
- 🔒 **Strict RLS Tenant Isolation**: Zero cross-tenant data leakage across vector, FTS, and hybrid retrieval with PostgreSQL `auth.uid()`.
- 🎯 **Filtered ANN Recall Preservation**: Candidate oversampling (`candidate_count`) and iterative scan (`hnsw.iterative_scan = 'relaxed_order'`) prevent candidate starvation under metadata/tenant filters.
- 📖 **Parent-Context Expansion**: Searches granular 400-token chunks for precision, returns full parent sections for LLM context.
- 🌍 **Multilingual FTS & Fallbacks**: Native dictionary stemming and fallback support across 11 languages (English, Russian, Arabic, Finnish, and more).

---

## 💻 Python SDK Usage

### 1. Search as a user or as an agent

```python
from supabase_easy_rag import EasyRagClient

# A signed-in Supabase Auth user: reads what their roles allow.
client = EasyRagClient(user_jwt="eyJhbGci...")

# A headless agent: reads what its kb_live_ token allows. No user JWT is sent.
agent = client.for_token("kb_live_...")

results = client.search_hybrid(
    "PostgreSQL connection pooling guidelines",
    match_count=5,
    tenant_id="…",              # optional filter: narrows, never widens access
    expand_context="section",   # "section" | "document" | None
)
for item in results:
    print(f"[{item.final_score:.4f}] {item.document_title} > {item.section_title}")
    print(item.effective_text[:200])
```

`search_hybrid`, `search_vector` and `search_fts` take the same keyword options (`SearchOptions`):
`kb_token`, `match_count`, `facet_keys`, `candidate_count`, `rrf_k`, `vector_weight`, `text_weight`,
`fts_config`, `min_vector_similarity`, `ef_search`, `tenant_id`, `scope_id`, `include_global`,
`allowed_categories`, `model_name`, `expand_context`. Other methods: `get_facets`, `create_token`,
`revoke_token`, `list_tokens`, `list_vector_indexes`, `sync_directory`.

### 2. Parallel directory ingestion

```python
stats = client.sync_directory("./knowledgebase_docs", batch_size=30, max_workers=8)
```

### 3. Async client

`AsyncEasyRagClient` has the same search, facet, token and index methods (no ingestion):

```python
from supabase_easy_rag import AsyncEasyRagClient

results = await AsyncEasyRagClient(user_jwt=jwt).search_hybrid("election timeouts", match_count=3)
```

### 4. Vector dimensions and indexes

`chunks.embedding` is an unconstrained `VECTOR`; partial HNSW indexes exist per `(tenant, dimension)`.
Creating or dropping them is DBA-only SQL:

```sql
SELECT knowledgebase.ensure_vector_index(1024);              -- global
SELECT knowledgebase.ensure_vector_index(1024, '<tenant>');  -- per tenant
SELECT knowledgebase.drop_vector_index(768);
```

`client.list_vector_indexes()` lists them.

### 5. Apple Silicon MLX local embeddings

```python
from supabase_easy_rag.providers.mlx_provider import MlxQwenEmbeddingProvider

client = EasyRagClient(embedding_provider=MlxQwenEmbeddingProvider("Qwen/Qwen3-Embedding-0.6B", quantize_int8=True))
```

---

## 🧪 Tests

```bash
docker compose -f docker-compose.test.yml up -d
POSTGRES_URL="postgresql://postgres:postgres@localhost:5432/postgres" pytest tests/
```

`tests/test_access_model_live.py` runs the full permission matrix (users by role, tokens, writes,
grants) against a real Postgres with a supabase-multitenancy stub.

---

## 🛠️ CLI Commands

```bash
easy-rag init-sql --output ./supabase/migrations
easy-rag sync ./docs --user-jwt "<USER_JWT>"
easy-rag query "erasure coding" --user-jwt "<USER_JWT>" --mode hybrid --count 5
easy-rag query "erasure coding" --kb-token "kb_live_..." --mode hybrid --count 5
easy-rag create-token "Partner agent" --user-jwt "<KB_ADMIN_JWT>" --tenant-id <UUID> --allowed-category guides
easy-rag list-tokens --user-jwt "<KB_ADMIN_JWT>"
easy-rag revoke-token "Partner agent" --user-jwt "<KB_ADMIN_JWT>"
easy-rag list-indexes --user-jwt "<USER_JWT>"
```

---

## 🔐 Access Model

One rule decides every read: `knowledgebase.can_read_document_row(tenant_id, scope_id, owner_id, category)`.
Table RLS policies and all search RPCs use it; nothing else grants access. No `service_role` is
used or accepted (`sb_secret_*` and `service_role` JWTs are rejected by the SDK; the schema grants
`service_role` nothing).

**Principal.** Each call runs as exactly one principal:

| Principal | How | Notes |
|---|---|---|
| `kb_live_` token | `p_kb_token` / `kb_token` | Wins if present; a user JWT sent with it is ignored. Read-only. |
| Supabase Auth user | `Authorization: Bearer <user JWT>` | Used when no token is passed. |
| DBA | direct `postgres` / `supabase_admin` connection | Maintenance only. |

Anonymous calls without a token fail with `Authentication required`.

**User rules** (roles come from supabase-multitenancy):

| Document | Readable when |
|---|---|
| any | `app_metadata.is_kb_admin = true` |
| category `system` | `knowledgebase.system.read` in the document's tenant |
| owned by the caller | always |
| tenant document | `knowledgebase.read` in that tenant (and scope) |
| global, no owner | `knowledgebase.global.read` in any tenant — or, if defined, the app hook `api.can_read_global_kb(scope_id uuid, category text)` decides instead |
| someone else's personal (global with owner) | never |

Without supabase-multitenancy users read only their own documents.

**Token rules** (fixed when the token is created by a KB admin with `create_access_token`):
`tenant_id` or `all_tenants`, optional `scope_id`, `include_global`, optional `allowed_categories`
(without it, `system` is excluded). Tokens never read personal documents and never write.

**Writes:** KB admin anywhere; `knowledgebase.ingest` for tenant documents; `knowledgebase.system.write`
for `system`; otherwise only the caller's own personal documents. Facet taxonomy: KB admin or
`knowledgebase.ingest` in some tenant.

**Public RPCs** (`anon` + `authenticated`; each takes optional `p_kb_token`):
`search_hybrid`, `search_vector`, `search_fts`, `get_facets`, `expand_context`.
Search filters (`p_tenant_id`, `p_scope_id`, `p_include_global`, `p_allowed_categories`, `p_facet_keys`)
only narrow; `system` is excluded unless listed in `p_allowed_categories`.

**KB-admin RPCs:** `create_access_token`, `list_access_tokens`, `revoke_access_token`.

---

## ⚙️ Architecture & Implementation Details

- **Single Canonical Migration Source (`supabase/migrations/`)**: Deployed directly with `supabase db push` (or exported via `easy-rag init-sql --output ./supabase/migrations`). Both migration files (`20261205000001_knowledgebase_schema.sql` and `20261205000002_knowledgebase_functions.sql`) are idempotent and contain zero legacy compatibility shims.
- **Unified Principal & Index-First ACL Filtering**: Every read decision is defined in `knowledgebase.can_read_document_row()`. Search RPCs apply caller narrowing and principal ACL predicates via a correlated `EXISTS (... OFFSET 0)` against `documents_pkey` so PostgreSQL scans the partial `halfvec` HNSW and GIN indexes first and validates only top-K candidate chunks (preventing `Hash Semi Join` + `Seq Scan` planner regressions on large corpora). `get_facets()` and `expand_context()` use `knowledgebase.readable_document_ids()`. Token GUC state (`knowledgebase.token_hash`) is cleared before every RPC returns or errors.
- **Zero `service_role` Surface**: All `service_role` privileges are revoked from the `knowledgebase` schema, tables, sequences, and functions; the Python SDK (`supabase_easy_rag/client.py`) rejects `sb_secret_*` and `service_role` JWTs at construction time.
- **Facet Isolation**: `get_facets()` joins against `readable_document_ids()` with `HAVING COUNT(*) > 0` so tenants and scoped tokens never see zero-count facet names from other tenants.
- **Dynamic Vector Dimensions (`halfvec` HNSW)**: `knowledgebase.chunks.embedding` is stored as unconstrained `VECTOR`, while partial HNSW indexes (`idx_kb_chunks_hnsw_g_<dim>` for global KB and `idx_kb_chunks_hnsw_t_<tenant>_<dim>` per tenant) use `halfvec` (`halfvec_cosine_ops`), halving index RAM with negligible recall impact. Search dispatches explicitly on `c.tenant_id` so Postgres hits the matching partial HNSW indexes directly (no duplicate global `all_*` index).
- **Zero Per-SELECT Write Contention**: Token validation reads `access_tokens`, throttles `last_used_at` updates to at most once every 5 minutes, and records audit rows only for token lifecycle events (`created`, `revoked`).
- **Two-Stage Hybrid Fusion + In-Pool Lexical Rescoring**: Retrieves top-K candidates via indexed scans (`halfvec` HNSW for vector distance + strict-`AND` `GIN` for exact lexical matches) and applies zero-I/O in-pool relaxed-`OR` lexical rescoring (`ts_rank_cd` scaled by match strength) over the already-materialized HNSW candidates — avoiding corpus-wide `OR` GIN CPU spikes while giving natural-language queries a lexical boost before Reciprocal Rank Fusion:
  $$RRF\_Score = \frac{w_v}{k + rank_v} + \frac{w_t}{k + rank_t}$$
  This avoids arbitrary score normalization issues between cosine similarities and BM25/FTS weights.
- **Iterative Graph Traversal**: Employs `hnsw.iterative_scan = 'relaxed_order'` (safely guarded for pgvector < 0.8) and dynamic `p_ef_search` to prevent candidate starvation under metadata or tenant filters.
- **Weighted Lexical Search**: Uses PostgreSQL native `setweight()` indexing where document titles receive Weight `A` ($1.0$), section headings receive Weight `B` ($0.4$), and chunk text receives Weight `D` ($0.1$), with automatic bilingual Cyrillic (`russian`) stemming.

---

## 📄 License

Distributed under the MIT License. See [LICENSE](LICENSE) for details.
