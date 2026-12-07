# Supabase Easy RAG

[![PyPI](https://img.shields.io/pypi/v/supabase-easy-rag.svg)](https://pypi.org/project/supabase-easy-rag/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://python.org)
[![PostgreSQL 16+](https://img.shields.io/badge/PostgreSQL-16%2B%20%2F%2017-336791.svg)](https://supabase.com)
[![pgvector HNSW](https://img.shields.io/badge/pgvector-halfvec%20HNSW-green.svg)](https://github.com/pgvector/pgvector)
[![CI Postgres Live](https://img.shields.io/badge/CI-Postgres%2016%20%2B%20pgvector-success.svg)](.github/workflows/ci.yml)

A production-ready Hybrid RAG engine built natively on PostgreSQL & Supabase. Combines `halfvec` HNSW vector search, weighted full-text search, Reciprocal Rank Fusion (RRF), parent-context expansion, and database-native multi-tenant RLS isolation — with zero `service_role` keys.

---

## Key Capabilities

- **Hybrid Retrieval (Vector + FTS + RRF):** Merges dense semantic search (`pgvector` `halfvec` HNSW) with weighted full-text search and in-pool lexical rescoring so natural-language and exact-term queries both rank accurately.
- **Embedding-Agnostic & Multi-Dimension:** Use any embedding provider or dimension (`1024d`, `1536d`, `2560d`, …) in one schema with dynamic per-tenant partial `halfvec` HNSW indexes (~50% lower RAM than `vector`).
- **Parent-Context Expansion:** Retrieve granular chunks for search precision, then hydrate full parent sections or documents in a single sub-millisecond RPC (`expand_context`).
- **Database-Native Security (Zero `service_role`):** One unified access rule governs both table RLS and search RPCs for Supabase Auth users and scoped read-only `kb_live_` agent tokens. `sb_secret_*` and `service_role` keys are strictly rejected.
- **Faceted Navigation & Adaptive CNF Filtering:** Hierarchical facet trees (`get_facets`) with tenant-isolated dynamic counts, CNF boolean filtering (`AND`, `OR`, `NOT`, soft `prefer` boost) via `FacetFilter`, and automatic exact pre-filtering on selective facets (`<= 3,000` chunks → 100% recall without HNSW post-filter starvation).
- **Native Supabase Migrations:** Deployed directly with `supabase db push` (or exported via `easy-rag init-sql`).

---

## Benchmarks & Latency

Evaluated end-to-end against live **PostgreSQL 16 + pgvector** (`ROLE anon` + scoped `kb_live_` token, zero `service_role`) on two complete, untruncated multilingual IR datasets:

- **Google Research TyDi QA (Gold Passage, full validation split)** — 4,488 Wikipedia articles · 9,610 chunks · **5,077 questions** across 9 languages (`ar, bn, en, fi, id, ko, ru, sw, te`)
- **DeepMind XQuAD / MLAIRE-XQuAD (full 12-language parallel corpus)** — 2,880 parallel passages · 8,053 chunks · **14,280 queries** across 12 languages (`ar, de, el, en, es, hi, ro, ru, th, tr, vi, zh`)

### Retrieval Quality (Hybrid RRF, Full Datasets)

| Benchmark | Embedding Model | Dim | Hit@1 | Hit@5 | Recall@20 | MRR@10 | nDCG@20 | Key Task Metric |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **TyDi QA Gold Passage** (5,077 Q, 9 langs) | **BGE-M3** | 1024 | **92.69%** | 98.42% | 99.15% | **0.9537** | **0.9632** | **97.26%** Answer@5 |
| **TyDi QA Gold Passage** (5,077 Q, 9 langs) | **Qwen3-Embedding-4B** | 2560 | 91.35% | **98.96%** | **99.45%** | 0.9493 | 0.9609 | **97.30%** Answer@5 |
| **MLAIRE-XQuAD** (14,280 Q, 12 parallel langs) | **BGE-M3** | 1024 | **90.53%** | **95.18%** | **86.45%** | **0.9258** | **0.8577** | **85.69%** Cross-lang Rec@20 |
| **MLAIRE-XQuAD** (14,280 Q, 12 parallel langs) | **Qwen3-Embedding-4B** | 2560 | 87.66% | 94.91% | 76.72% | 0.9081 | 0.7715 | **86.18%** Same-lang Hit@5 |

*Hybrid RRF outperforms standalone Vector and FTS on both full benchmarks (including +10.6 pp Language Preference Rate on MLAIRE-XQuAD with zero loss in cross-language recall).*

### Server-Side Latency & Index Footprint

Measured inside PostgreSQL 16 + pgvector across 19,357 queries per mode (`ef_search = 120`, `candidate_count = 100`, RLS/token ACL enforced):

| Operation | Scope | p50 | p95 | Notes |
| :--- | :--- | :---: | :---: | :--- |
| **Hybrid Search** (`search_hybrid`) | `halfvec(1024)` · 8k–9.6k chunks | **1.31–1.92 ms** | **1.94–4.49 ms** | HNSW + GIN + in-pool lexical rescoring |
| **Hybrid Search** (`search_hybrid`) | `halfvec(2560)` · 8k–9.6k chunks | **1.27–1.90 ms** | **1.75–2.48 ms** | Sub-2 ms p50 even at 2560d |
| **Vector Search** (`search_vector`) | `halfvec(1024)` · 8k–9.6k chunks | **0.87–1.48 ms** | **1.41–2.30 ms** | Partial HNSW cosine scan |
| **Full-Text Search** (`search_fts`) | Weighted GIN · 8k–9.6k chunks | **0.59–0.78 ms** | **1.24–2.86 ms** | Title + Heading + Content weights |
| **Context Expansion** (`expand_context`) | 5 documents / 25 chunks | **0.25 ms** | **0.28 ms** | Parent section / full document hydration |
| **HNSW Index Size** | `halfvec(1024)` · 9,610 chunks | — | — | **25.0 MB** (~2.6 KB/chunk) |
| **Incremental Sync** (`sync_directory`) | 4,488 documents (SHA-256) | — | — | **651.5 docs/sec** |

---

## Quick Start

### 1. Install

```bash
pip install supabase-easy-rag
```

### 2. Apply Migrations

```bash
# Directly from this repo
supabase db push

# Or export into an existing Supabase project
easy-rag init-sql --output ./supabase/migrations
supabase db push
```

### 3. Configure `.env`

```env
SUPABASE_URL="https://your-project.supabase.co"
SUPABASE_PUBLISHABLE_KEY="sb_publishable_..."  # or SUPABASE_ANON_KEY (service_role is rejected)
OPENAI_API_KEY="sk-..."                        # or any custom EmbeddingProvider
```

### 4. Search & Ingest in Python

```python
from supabase_easy_rag import EasyRagClient

# Signed-in user (access follows their roles)
client = EasyRagClient(user_jwt="eyJhbGci...")

# 1. Incremental parallel sync (SHA-256 change detection)
client.sync_directory("./docs", max_workers=8)

# 2. Hybrid RRF search with parent-section expansion
results = client.search_hybrid(
    "PostgreSQL connection pooling guidelines",
    match_count=5,
    expand_context="section",  # "section" | "document" | None
)

for item in results:
    print(f"[{item.final_score:.4f}] {item.document_title} > {item.section_title}")
    print(item.effective_text[:200])
```

---

## Python SDK & CLI

### Headless Agents, Async Client & Facet Filters

```python
from supabase_easy_rag import AsyncEasyRagClient, EasyRagClient, FacetFilter as F

# Scoped read-only agent token (no user JWT required)
agent = EasyRagClient(kb_token="kb_live_...")

# CNF facet filters: operators (&, |, ~), by_axis(), dict, or list shorthand
flt = (F("age:3_5") & (F("lang:ru") | F("lang:en")) & ~F("status:draft")).prefer("lang:ru")
# Equivalent: F.by_axis(age="3_5", lang=["ru", "en"], exclude=["status:draft"], prefer=["lang:ru"])
results = agent.search_hybrid("bedtime routine", match_count=5, facet_filter=flt)

# Async search, facets, and token management
async_client = AsyncEasyRagClient(user_jwt="eyJhbGci...")
results = await async_client.search_hybrid("election timeouts", match_count=5)
facets = await async_client.get_facets(facet_type="topic", facet_filter=flt)
```

`search_hybrid`, `search_vector`, and `search_fts` share the same `SearchOptions`: `kb_token`, `match_count`, `facet_filter`, `candidate_count`, `rrf_k`, `vector_weight`, `text_weight`, `fts_config`, `min_vector_similarity`, `ef_search`, `tenant_id`, `scope_id`, `include_global`, `allowed_categories`, `model_name`, `expand_context`.

### Dynamic Vector Dimensions & Partial Indexes

Create or drop per-dimension / per-tenant `halfvec` HNSW indexes as DBA:

```sql
SELECT knowledgebase.ensure_vector_index(1024);              -- global KB
SELECT knowledgebase.ensure_vector_index(1024, '<tenant>');  -- per tenant
SELECT knowledgebase.drop_vector_index(768);
```

### CLI

```bash
easy-rag init-sql --output ./supabase/migrations
easy-rag sync ./docs --user-jwt "<USER_JWT>"
easy-rag query "erasure coding" --user-jwt "<USER_JWT>" --mode hybrid --count 5
easy-rag query "erasure coding" --kb-token "kb_live_..." --mode hybrid --count 5 --facet-all age:3_5 --facet-any lang:ru,lang:en --facet-none status:draft --facet-prefer lang:ru
easy-rag create-token "Partner agent" --user-jwt "<KB_ADMIN_JWT>" --tenant-id <UUID> --allowed-category guides
easy-rag list-tokens --user-jwt "<KB_ADMIN_JWT>"
easy-rag revoke-token "Partner agent" --user-jwt "<KB_ADMIN_JWT>"
easy-rag list-indexes --user-jwt "<USER_JWT>"
```

---

## Access Model

One database function — `knowledgebase.can_read_document_row(tenant_id, scope_id, owner_id, category)` — decides every read across table RLS and all 5 public RPCs (`search_hybrid`, `search_vector`, `search_fts`, `get_facets`, `expand_context`). Search filters only narrow access; `system` documents are excluded unless explicitly requested.

| Principal | How | Capabilities |
| :--- | :--- | :--- |
| **`kb_live_` token** | `p_kb_token` / `kb_token` | Scoped to tenant / `all_tenants`, optional scope, global KB flag, and allowed categories. Read-only; never reads personal docs. |
| **Supabase Auth user** | `Authorization: Bearer <JWT>` | Own personal docs; tenant & global KB docs via `supabase-multitenancy` RBAC (or app hook `api.can_read_global_kb`); KB admins (`app_metadata.is_kb_admin = true`) read/write everything. |
| **DBA** | Direct `postgres` / `supabase_admin` | Maintenance & index management. |

Anonymous requests without a valid `kb_live_` token fail with `Authentication required`. `service_role` has zero privileges on `knowledgebase`.

---

## Tests

```bash
docker compose -f docker-compose.test.yml up -d
POSTGRES_URL="postgresql://postgres:postgres@localhost:5432/postgres" pytest tests/
```

---

## License

Distributed under the MIT License. See [LICENSE](LICENSE) for details.
