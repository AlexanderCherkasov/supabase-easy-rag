# Migration Guide — Supabase Cloud

If your Supabase database (`https://your-project.supabase.co`) does not yet have the `knowledgebase` schema (`PGRST106 Invalid schema: knowledgebase`), apply the two core migrations in `supabase/migrations/` via `supabase db push`.

## Setup Steps (2 minutes)

1. Push the core migrations from `supabase/migrations/` via Supabase CLI:
   ```bash
   supabase db push
   ```
   (To install into another Supabase project, export the canonical migration files first with `easy-rag init-sql --output ./supabase/migrations`, then run `supabase db push`.)
2. Verify the core tables:
   ```sql
   select schema_name from information_schema.schemata where schema_name = 'knowledgebase';
   select table_name from information_schema.tables where table_schema = 'knowledgebase';
   ```
   Expected tables: `documents`, `document_sections`, `chunks`, `facets`, `document_facets`, `ingestion_runs`, `access_tokens`, `access_token_audit`.
3. Expose the `knowledgebase` schema in PostgREST (Dashboard -> Settings -> API -> Exposed schemas -> add `knowledgebase`), or run:
   ```sql
   alter role authenticator set pgrst.db_schemas = 'public, storage, graphql_public, knowledgebase';
   select pg_reload_conf();
   ```
4. Verify connectivity under authenticated RLS:
   ```bash
   uv run python -c "from supabase_easy_rag import EasyRagClient; print(EasyRagClient(supabase_url='https://your-project.supabase.co', supabase_key='sb_publishable_YOUR_KEY', user_jwt='YOUR_USER_JWT').get_facets())"
   ```
   Should return `[]` without `PGRST106` errors.

## Upgrading to 0.9.4

Re-apply `supabase/migrations/20261205000002_knowledgebase_functions.sql` (idempotent): it adds the
`knowledgebase.sync_document` RPC that `sync_directory` now uses to write each document atomically.
The client of 0.9.4 requires it.

The first `sync_directory` after the upgrade re-indexes every document once, because
`documents.checksum` now stores an ingestion fingerprint (text + embedding model + chunk settings +
chunker version) instead of the bare text hash. That pass also repairs chunks written by earlier
versions, which attached all chunks of a document to its first section.

Behaviour changes:
- Chunks no longer span sections; text before the first H2 and the metadata block get no section.
- `EasyRagClient(user_jwt=None)` / `for_token()` now send no user JWT even when `SUPABASE_USER_JWT`
  is set; omit `user_jwt` to use the configured one.
- `AsyncEasyRagClient` computes query embeddings in a worker thread (one dedicated thread for
  providers with `supports_multithreading = False`, such as MLX).

## 0.9.0 Architecture & Contract

Apply the two core migrations in `supabase/migrations/` via `supabase db push` (both files are idempotent).

### Database RPC Surface

| Surface | Signature | Caller Role |
|---|---|---|
| Hybrid search | `search_hybrid(..., p_kb_token)` | `anon` (with token), `authenticated` |
| Vector search | `search_vector(..., p_kb_token)` | `anon` (with token), `authenticated` |
| Full-text search | `search_fts(..., p_kb_token)` | `anon` (with token), `authenticated` |
| Navigation facets | `get_facets(p_facet_type, p_kb_token)` | `anon` (with token), `authenticated` |
| Context expansion | `expand_context(p_document_ids, p_kb_token)` | `anon` (with token), `authenticated` |
| Scoped token admin | `create_access_token`, `list_access_tokens`, `revoke_access_token` | `authenticated` (`is_kb_admin`) |
| Vector index list | `list_vector_indexes(p_tenant_id)` | `authenticated` |
| Document ingestion | `sync_document(p_document, p_sections, p_chunks, p_facets)` (SECURITY INVOKER, one transaction) | `authenticated` (table RLS applies) |
| Vector index DDL | `ensure_vector_index`, `drop_vector_index` | DBA only (`postgres` / `supabase_admin`) |

### Access Rules (Zero `service_role`)

- **Global KB:** deny-by-default; requires `knowledgebase.global.read` (any tenant via `supabase-multitenancy`) or the single custom hook `api.can_read_global_kb(scope_id uuid, category text)`.
- **Tenant documents:** requires `knowledgebase.read` (reads) or `knowledgebase.ingest` (writes) in that tenant/scope.
- **Personal documents:** single `owner_id` (readable/writable only by its owner; never readable by `kb_live_` tokens).
- **Headless agents / integrations:** issue read-only scoped `kb_live_` tokens via `create_access_token(..., p_tenant_id, p_scope_id, p_include_global, p_allowed_categories, p_all_tenants)`.
- **KB admins:** users with server-controlled `app_metadata.is_kb_admin = true` (or direct DBA connections).

### Python SDK (`0.9.0`, Python 3.11+)

- Single client module: `from supabase_easy_rag import EasyRagClient, AsyncEasyRagClient, EasyRagConfig, SearchOptions`.
- Principal helpers: `client.for_user(user_jwt)` and `client.for_token(kb_token)`.
- Token & index methods directly on the client: `client.create_token(...)`, `client.list_tokens(...)`, `client.revoke_token(...)`, `client.list_vector_indexes(...)`.
- Search methods take the query positionally and optional filters as keyword arguments (`SearchOptions`).
