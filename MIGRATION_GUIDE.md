# Migration Guide — Supabase Cloud

If your Supabase database (`https://your-project.supabase.co`) does not yet have the `knowledgebase` schema (`PGRST106 Invalid schema: knowledgebase`), apply the migrations in `supabase/migrations/` via `supabase db push`.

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

## Upgrading from 0.9.5 to 0.9.6

Apply `20261212000003_scoped_facets.sql` in one transaction before installing the new SDK.
Fresh installs need all three migrations in timestamp order. Pause ingestion during the upgrade.
The migration takes write locks while it splits facet links. It leaves documents, sections,
chunks and embeddings unchanged.

- Facet identity includes tenant and scope, or personal owner / global space and scope.
  A user with several projects may see the same key more than once. Use the facet id for
  tree navigation. Scoped clients now pass the same tenant, scope and global flag to
  `get_facets` as to search. The original three-argument RPC remains available.
- Facets used by one space retain their ids and labels. For a previously shared facet there
  is no reliable way to recover each project's original label. Each space gets a separate
  row labeled with the key. Original shared and unlinked rows remain under `legacy`
  for admins. Re-sync the source documents to restore labels and Unicode keys.
- Use `sync_document` for ingestion. For manual linking, use `ensure_facets(p_facets, p_document_id)`.
  Pass `parent_facet_key` for hierarchy. The old one-argument form targets the caller's personal
  space or the global space for admins. Direct links across spaces are rejected. Moving a
  document to a different space detaches obsolete links.
- Write-only users can sync documents. The RPC checks write permission on the old and new
  row. Reading documents, chunks, sections and links still requires read access. Without
  read access, incremental sync cannot compare checksums and will reprocess the input.
- The next SDK sync reindexes documents once to rebuild facets and complete embeddings.
  Embedding providers receive the entire chunk. If a provider rejects a long input, reduce
  the chunk size. An explicit overlap of zero is honored.
- A private SDK sync creates a personal copy even if a global document matches. Use
  `visibility="public"` to update global content with an admin account.

## Upgrading to 0.9.5: facet isolation between tenants

Re-apply both files in `supabase/migrations/` (idempotent). Databases that only ran an earlier copy
keep the old `facets` policies until you do.

- `facets` rows are readable only through a linked document the caller can read (or by KB admins).
  Holding `knowledgebase.ingest` in one tenant no longer exposes other tenants' facets.
- Direct `INSERT` / `UPDATE` on `facets` is for KB admins. Ingestion code calls
  `ensure_facets(p_facets)`, which returns `facet_key, facet_id` to link in `document_facets`;
  `sync_document` already does this.
- Re-ingesting no longer changes the label or metadata of a facet that another tenant's documents use.

## Upgrading to 0.9.4

Re-apply both files in `supabase/migrations/`, in order (idempotent; PostgreSQL 15+). They add the
`knowledgebase.sync_document` RPC that `sync_directory` now uses to write each document atomically,
and make `document_key` unique per tenant. The client of 0.9.4 requires both.

Apply the SQL and upgrade the client together: older clients upsert with
`on_conflict=document_key`, which fails once the database-wide constraint is gone.

### `document_key` is unique per tenant

- Two tenants can now store the same `document_key`. Before, the second write failed with an RLS
  error, or took the first tenant's document over if the caller could ingest in both.
- Without `tenant_id`, the key is unique among one user's personal documents, and separately in the
  global knowledge base. It is not separate per `scope_id`.
- Keys with a tenant prefix keep working. If you drop the prefix, the next sync creates new
  documents; delete the prefixed ones yourself.
- `sync_document` never moves a document between spaces. To change a document's tenant, or turn a
  personal document into a public one, sync it there and delete the old one.
- Your own SQL: replace `ON CONFLICT (document_key)` with a `sync_document` call.
- When a user is deleted, their personal documents lose their owner, as before, and their keys
  become `orphaned/<document id>/<old key>`.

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

Apply the migrations in `supabase/migrations/` via `supabase db push` (all files are idempotent).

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
| Document ingestion | `sync_document(p_document, p_sections, p_chunks, p_facets)` (SECURITY DEFINER, one transaction) | `authenticated` (document write checks) |
| Facet upsert | `ensure_facets(p_facets, p_document_id)` (SECURITY DEFINER, checks document write access) | `authenticated` |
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
