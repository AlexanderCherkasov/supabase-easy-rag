# Quick Start Guide: `supabase-easy-rag`

This guide gets you up and running with **Supabase Easy RAG** in under 5 minutes, including **Fine-Grained Access Control (RLS)** per Supabase's [RAG with Permissions](https://supabase.com/docs/guides/ai/rag-with-permissions).

---

## ⚡ Performance & Quality Summary

- **Hybrid Search Speed**: `< 2.5 ms` on PostgreSQL / Supabase with single round-trip CTE execution.
- **Vector ANN Search**: High-recall HNSW index scan (`vector_cosine_ops`) with iterative scan (`hnsw.iterative_scan = 'relaxed_order'`).
- **Full-Text Search (FTS)**: Multi-language GIN index search with weighted tsvector triggers (Title: A, Heading: B, Content: D).
- **Multi-Tenant Isolation**: 100% Zero Leakage verified under true PostgreSQL `authenticated` and `anon` database roles.
- **Async & Sync Engines**: Supports both sync and non-blocking `AsyncEasyRagClient` for high-concurrency async runtimes.

---

## Step 1: Database Setup in Supabase

### Option A: Via Supabase CLI (Recommended)

```bash
# Push migrations directly to your linked Supabase project:
supabase db push
```

### Option B: Export into your own Supabase project

```bash
easy-rag init-sql --output ./supabase/migrations
supabase db push
```

---

## Step 2: Environment Configuration

Create a `.env` file in your project directory:

```env
SUPABASE_URL=https://<your-project-id>.supabase.co
SUPABASE_PUBLISHABLE_KEY=sb_publishable_...  # or SUPABASE_ANON_KEY (service_role keys are rejected)
SUPABASE_USER_JWT=eyJhbGci...                # Supabase Auth user JWT (for CLI commands)
OPENAI_API_KEY=sk-...
```

---

## Step 3: Ingest Markdown Knowledge Base

Structure your markdown documents in a folder (e.g. `./content`):

```
content/
├── setup/
│   └── installation.md
└── guides/
    └── vector-search.md
```

Run the sync CLI command:

```bash
# Option A: Private docs for a specific user (RLS)
easy-rag sync ./content --owner-id a0eebc99-1234-...

# Option B: Global KB docs (owner_id=NULL; requires app_metadata.is_kb_admin=true)
easy-rag sync ./content --public

# Option C: Default (uses DB default auth.uid() or metadata Owner ID)
easy-rag sync ./content --workers 8
```

In markdown you can also set owner via metadata block:
```markdown
## Metadata
- **Owner ID**: a0eebc99-...
```

`supabase-easy-rag` parses H2–H6 section headings into a section tree, chunks each section separately, and writes every changed document (sections, chunks, embeddings, facets) in one transaction. A document is re-indexed when its text or the ingestion settings (embedding model, chunk size/overlap, chunking mode) change; pass `force=True` to re-index everything.

---

## Step 4: Querying from Python

### End-user RLS mode (Supabase Auth user)

```python
from supabase_easy_rag import EasyRagClient

# Pass the end-user JWT (from supabase.auth.getSession())
client = EasyRagClient(user_jwt="eyJhbGci...")

# Hybrid Search — evaluated via can_read_document_row() for auth.uid()
results = client.search_hybrid(
    "installation steps",
    match_count=3,
    expand_context="section",
)

for res in results:
    print(f"Doc: {res.document_title} > {res.section_title} | Score: {res.final_score}")
    print(res.effective_text[:200] + "...")
```

### Headless agent mode (scoped `kb_live_` token, zero `service_role`)

```python
from supabase_easy_rag import EasyRagClient

# Only SUPABASE_PUBLISHABLE_KEY + a scoped read-only kb_live_ token
agent = EasyRagClient(kb_token="kb_live_...")

results = agent.search_hybrid(
    "installation steps",
    match_count=3,
    expand_context="section",
)
```

---

## 🧪 Local Testing & Verification

Run tests against a local PostgreSQL container:

```bash
./scripts/run_local_postgres_tests.sh
```
