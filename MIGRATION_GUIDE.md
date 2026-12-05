# Migration Guide — Supabase Cloud

If your Supabase database (`https://your-project.supabase.co`) is brand new, the `knowledgebase` schema does not exist yet (resulting in `PGRST106 Invalid schema: knowledgebase`). Apply the two core SQL migration files once via Supabase CLI (`supabase db push`) or the Supabase SQL Editor.

## Setup Steps (2 minutes)

1. Open `https://supabase.com/dashboard/project/YOUR_PROJECT_REF/sql/new` (or run `supabase db push` with `supabase/migrations/`).
2. Run `sql/01_schema.sql` (or `supabase/migrations/20261205000001_knowledgebase_schema.sql`).
3. Run `sql/02_functions.sql` (or `supabase/migrations/20261205000002_knowledgebase_functions.sql`).
4. Verify the 7 core tables:
   ```sql
   select schema_name from information_schema.schemata where schema_name = 'knowledgebase';
   select table_name from information_schema.tables where table_schema = 'knowledgebase';
   ```
   Expected tables: `documents`, `document_owners`, `document_sections`, `chunks`, `facets`, `document_facets`, `ingestion_runs`.
5. Expose the `knowledgebase` schema in PostgREST (Dashboard -> Settings -> API -> Exposed schemas -> add `knowledgebase`), or run:
   ```sql
   alter role authenticator set pgrst.db_schemas = 'public, storage, graphql_public, knowledgebase';
   select pg_reload_conf();
   ```
6. Test connection under authenticated RLS:
   ```bash
   uv run python -c "from supabase_easy_rag.retrieval.postgrest_client import create_rls_client; c=create_rls_client('https://your-project.supabase.co','sb_publishable_YOUR_KEY', 'YOUR_USER_JWT', schema_name='knowledgebase'); print(c.schema('knowledgebase').table('documents').select('id').limit(1).execute().data)"
   ```
   Should return `[]` without `PGRST106` errors.

## Context
`supabase-easy-rag` is strictly **RLS-only** with zero `service_role` privileges on `knowledgebase`. Customize global KB access via Postgres RLS policies or the optional hooks `api.can_read_global_scope(uuid)`, `api.can_read_global_category(text)`, `api.can_write_global_scope(uuid)`, and `app_metadata.is_kb_admin = true`.
