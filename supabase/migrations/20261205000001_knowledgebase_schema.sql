-- ============================================================================
-- Supabase Easy RAG: schema, triggers, indexes and the access model.
--
-- One access model. Every read decision goes through
-- knowledgebase.can_read_document_row(); RLS policies and the search RPCs use
-- the same function. The caller ("principal") is one of:
--   * a kb_live_ token, activated for the current transaction by the search RPCs;
--   * a Supabase Auth user (JWT, auth.uid());
--   * a direct DBA connection (postgres / supabase_admin).
-- Zero service_role: nothing is granted to it.
-- ============================================================================

CREATE EXTENSION IF NOT EXISTS vector;
CREATE EXTENSION IF NOT EXISTS pgcrypto;

CREATE SCHEMA IF NOT EXISTS knowledgebase;

CREATE OR REPLACE FUNCTION knowledgebase.update_updated_at_column()
RETURNS TRIGGER AS $$
BEGIN
    NEW.updated_at = NOW();
    RETURN NEW;
END;
$$ LANGUAGE plpgsql;

-- 1. Documents.
--    tenant_id NULL          -> global knowledge base
--    tenant_id NULL + owner  -> personal document, readable only by its owner
--    tenant_id set           -> tenant document, gated by supabase-multitenancy RBAC
--    document_key is unique within one space, not across the database: a tenant, one
--    user's personal documents, or the global KB (index documents_key_per_space).
CREATE TABLE IF NOT EXISTS knowledgebase.documents (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    document_key TEXT NOT NULL,
    title TEXT NOT NULL,
    top_level_category TEXT,
    owner_id UUID REFERENCES auth.users(id) ON DELETE SET NULL DEFAULT auth.uid(),
    tenant_id UUID,
    scope_id UUID,
    metadata JSONB NOT NULL DEFAULT '{}'::jsonb,
    checksum TEXT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- 2. Document Sections Table (Hierarchical sections: H2 - H6)
CREATE TABLE IF NOT EXISTS knowledgebase.document_sections (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    document_id UUID NOT NULL REFERENCES knowledgebase.documents(id) ON DELETE CASCADE,
    parent_section_id UUID REFERENCES knowledgebase.document_sections(id) ON DELETE CASCADE,
    heading TEXT NOT NULL,
    level INT NOT NULL,
    sort_order INT NOT NULL,
    metadata JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE (document_id, sort_order)
);

-- 3. Document Chunks Table (Vector Embeddings + Full-Text Search Vector)
CREATE TABLE IF NOT EXISTS knowledgebase.chunks (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    document_id UUID NOT NULL REFERENCES knowledgebase.documents(id) ON DELETE CASCADE,
    tenant_id UUID, -- Matches documents.tenant_id (organization/tenant UUID from supabase-multitenancy or user UUID)
    section_id UUID REFERENCES knowledgebase.document_sections(id) ON DELETE SET NULL,
    chunk_index INT NOT NULL DEFAULT 0,
    content TEXT NOT NULL,
    metadata JSONB NOT NULL DEFAULT '{}'::jsonb,
    token_count INT,
    char_count INT,
    embedding VECTOR, -- Unconstrained VECTOR. Partial HNSW indexes managed per tenant & dimension.
    search_vector tsvector,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE (document_id, chunk_index)
);

-- 4. Facets Table (Hierarchical categories & attributes for navigation)
CREATE TABLE IF NOT EXISTS knowledgebase.facets (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    facet_type TEXT NOT NULL,
    facet_key TEXT NOT NULL UNIQUE,
    label TEXT NOT NULL,
    parent_facet_id UUID REFERENCES knowledgebase.facets(id) ON DELETE SET NULL,
    sort_order INT NOT NULL DEFAULT 0,
    metadata JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- 5. Document-Facet Junction Table
CREATE TABLE IF NOT EXISTS knowledgebase.document_facets (
    document_id UUID NOT NULL REFERENCES knowledgebase.documents(id) ON DELETE CASCADE,
    facet_id UUID NOT NULL REFERENCES knowledgebase.facets(id) ON DELETE CASCADE,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (document_id, facet_id)
);

-- 6. Ingestion Runs Logging Table
CREATE TABLE IF NOT EXISTS knowledgebase.ingestion_runs (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    status TEXT NOT NULL,
    source_root TEXT NOT NULL,
    files_seen INT NOT NULL DEFAULT 0,
    files_changed INT NOT NULL DEFAULT 0,
    tenant_id UUID,
    user_id UUID DEFAULT auth.uid(),
    error_summary TEXT,
    started_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    completed_at TIMESTAMPTZ,
    metadata JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- 7. kb_live_ access tokens: a pre-issued, read-only grant set for headless agents.
--    No direct table access for anyone; managed via KB-admin RPCs, stored as SHA-256.
CREATE TABLE IF NOT EXISTS knowledgebase.access_tokens (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    token_name TEXT NOT NULL,
    token_hash TEXT NOT NULL UNIQUE,
    tenant_id UUID,
    all_tenants BOOLEAN NOT NULL DEFAULT FALSE,
    scope_id UUID,
    include_global BOOLEAN NOT NULL DEFAULT TRUE,
    allowed_categories TEXT[],
    is_active BOOLEAN NOT NULL DEFAULT TRUE,
    expires_at TIMESTAMPTZ,
    last_used_at TIMESTAMPTZ,
    created_by UUID REFERENCES auth.users(id) ON DELETE SET NULL,
    metadata JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    CONSTRAINT access_tokens_tenant_xor_all CHECK (NOT (all_tenants AND tenant_id IS NOT NULL))
);

-- 8. Access Token Audit Logs Table (locked down; written only by SECURITY DEFINER RPCs)
CREATE TABLE IF NOT EXISTS knowledgebase.access_token_audit (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    access_token_id UUID REFERENCES knowledgebase.access_tokens(id) ON DELETE SET NULL,
    event_type TEXT NOT NULL,
    user_id UUID,
    metadata JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- Function: Compute Weighted tsvector (A: Title, B: Section Heading, D: Content)
-- Supports dynamic language / fts_config from metadata with safe fallback to 'simple'
CREATE OR REPLACE FUNCTION knowledgebase.chunks_search_vector_trigger()
RETURNS TRIGGER AS $$
DECLARE
    v_doc_title TEXT := '';
    v_sec_heading TEXT := '';
    v_fts_config TEXT := 'english';
    v_regconfig regconfig := 'english'::regconfig;
BEGIN
    SELECT COALESCE(title, '') INTO v_doc_title
    FROM knowledgebase.documents
    WHERE id = NEW.document_id;

    IF NEW.section_id IS NOT NULL THEN
        SELECT COALESCE(heading, '') INTO v_sec_heading
        FROM knowledgebase.document_sections
        WHERE id = NEW.section_id;
    END IF;

    -- Extract language / fts_config from metadata
    IF NEW.metadata ? 'fts_config' THEN
        v_fts_config := NEW.metadata ->> 'fts_config';
    ELSIF NEW.metadata ? 'language' THEN
        v_fts_config := NEW.metadata ->> 'language';
    END IF;

    -- Safe cast to regconfig; fallback to 'simple' for unsupported languages
    BEGIN
        v_regconfig := v_fts_config::regconfig;
    EXCEPTION WHEN OTHERS THEN
        v_regconfig := 'simple'::regconfig;
    END;

    NEW.search_vector :=
        setweight(to_tsvector(v_regconfig, COALESCE(v_doc_title, '')), 'A') ||
        setweight(to_tsvector(v_regconfig, COALESCE(v_sec_heading, '')), 'B') ||
        setweight(to_tsvector(v_regconfig, COALESCE(NEW.content, '')), 'D');

    -- Bilingual Cyrillic support: automatically index Russian stems alongside primary config
    IF v_regconfig <> 'russian'::regconfig
       AND (COALESCE(v_doc_title, '') || ' ' || COALESCE(v_sec_heading, '') || ' ' || COALESCE(NEW.content, '')) ~ '[А-Яа-яЁё]' THEN
        NEW.search_vector := NEW.search_vector ||
            setweight(to_tsvector('russian'::regconfig, COALESCE(v_doc_title, '')), 'A') ||
            setweight(to_tsvector('russian'::regconfig, COALESCE(v_sec_heading, '')), 'B') ||
            setweight(to_tsvector('russian'::regconfig, COALESCE(NEW.content, '')), 'D');
    END IF;

    RETURN NEW;
END;
$$ LANGUAGE plpgsql;

-- Cascade search vector update on Document Title change
CREATE OR REPLACE FUNCTION knowledgebase.documents_title_update_trigger()
RETURNS TRIGGER AS $$
BEGIN
    IF OLD.title IS DISTINCT FROM NEW.title THEN
        UPDATE knowledgebase.chunks
        SET updated_at = NOW()
        WHERE document_id = NEW.id;
    END IF;
    RETURN NEW;
END;
$$ LANGUAGE plpgsql;

-- Cascade search vector update on Section Heading change
CREATE OR REPLACE FUNCTION knowledgebase.sections_heading_update_trigger()
RETURNS TRIGGER AS $$
BEGIN
    IF OLD.heading IS DISTINCT FROM NEW.heading THEN
        UPDATE knowledgebase.chunks
        SET updated_at = NOW()
        WHERE section_id = NEW.id;
    END IF;
    RETURN NEW;
END;
$$ LANGUAGE plpgsql;

-- Auto-sync tenant_id from document on chunk insert/update
CREATE OR REPLACE FUNCTION knowledgebase.chunks_populate_tenant_trigger()
RETURNS TRIGGER AS $$
BEGIN
    IF NEW.tenant_id IS NULL THEN
        SELECT tenant_id INTO NEW.tenant_id
        FROM knowledgebase.documents
        WHERE id = NEW.document_id;
    END IF;
    RETURN NEW;
END;
$$ LANGUAGE plpgsql;

-- Deleting a user sets owner_id to NULL, which moves their personal documents into the global
-- space. Make the key unique there, so that a key already in use cannot block the user deletion.
CREATE OR REPLACE FUNCTION knowledgebase.documents_orphaned_key_trigger()
RETURNS TRIGGER
LANGUAGE plpgsql
SECURITY DEFINER
SET search_path = pg_catalog, public, extensions, knowledgebase
AS $$
BEGIN
    IF NOT EXISTS (SELECT 1 FROM auth.users u WHERE u.id = OLD.owner_id) THEN
        NEW.document_key := 'orphaned/' || OLD.id || '/' || OLD.document_key;
    END IF;
    RETURN NEW;
END;
$$;

DROP TRIGGER IF EXISTS trigger_kb_documents_orphaned_key ON knowledgebase.documents;
CREATE TRIGGER trigger_kb_documents_orphaned_key
BEFORE UPDATE OF owner_id ON knowledgebase.documents
FOR EACH ROW
WHEN (OLD.tenant_id IS NULL AND OLD.owner_id IS NOT NULL AND NEW.owner_id IS NULL)
EXECUTE FUNCTION knowledgebase.documents_orphaned_key_trigger();

-- Indexes
-- Before 0.9.4 document_key was unique across the whole database. The new index is weaker, so it
-- always builds on existing data. NULLS NOT DISTINCT needs PostgreSQL 15+.
CREATE UNIQUE INDEX IF NOT EXISTS documents_key_per_space ON knowledgebase.documents
    (document_key, tenant_id, (CASE WHEN tenant_id IS NULL THEN owner_id END)) NULLS NOT DISTINCT;
ALTER TABLE knowledgebase.documents DROP CONSTRAINT IF EXISTS documents_document_key_key;
CREATE INDEX IF NOT EXISTS idx_kb_documents_owner ON knowledgebase.documents(owner_id);
CREATE INDEX IF NOT EXISTS idx_kb_documents_tenant_scope ON knowledgebase.documents(tenant_id, scope_id);
CREATE INDEX IF NOT EXISTS idx_kb_ingestion_tenant_user ON knowledgebase.ingestion_runs(tenant_id, user_id);
CREATE INDEX IF NOT EXISTS idx_kb_sections_doc_id ON knowledgebase.document_sections(document_id);
CREATE INDEX IF NOT EXISTS idx_kb_chunks_doc_id ON knowledgebase.chunks(document_id);
CREATE INDEX IF NOT EXISTS idx_kb_chunks_tenant ON knowledgebase.chunks(tenant_id);
CREATE INDEX IF NOT EXISTS idx_kb_chunks_section_id ON knowledgebase.chunks(section_id);
CREATE INDEX IF NOT EXISTS idx_kb_chunks_hnsw_g_1536 ON knowledgebase.chunks USING hnsw (((embedding)::halfvec(1536)) halfvec_cosine_ops) WITH (m = 16, ef_construction = 64) WHERE tenant_id IS NULL AND vector_dims(embedding) = 1536;
CREATE INDEX IF NOT EXISTS idx_kb_chunks_hnsw_g_1024 ON knowledgebase.chunks USING hnsw (((embedding)::halfvec(1024)) halfvec_cosine_ops) WITH (m = 16, ef_construction = 64) WHERE tenant_id IS NULL AND vector_dims(embedding) = 1024;
CREATE INDEX IF NOT EXISTS idx_kb_chunks_fts ON knowledgebase.chunks USING gin(search_vector) WITH (fastupdate = off);
CREATE INDEX IF NOT EXISTS idx_kb_facets_parent ON knowledgebase.facets(parent_facet_id);
CREATE INDEX IF NOT EXISTS idx_kb_facets_type ON knowledgebase.facets(facet_type);
CREATE INDEX IF NOT EXISTS idx_kb_doc_facets_facet ON knowledgebase.document_facets(facet_id);
CREATE INDEX IF NOT EXISTS idx_kb_tokens_active ON knowledgebase.access_tokens(is_active, expires_at);
CREATE INDEX IF NOT EXISTS idx_kb_token_audit ON knowledgebase.access_token_audit(access_token_id, created_at DESC);

-- Triggers for updated_at
DROP TRIGGER IF EXISTS update_kb_documents_updated_at ON knowledgebase.documents;
CREATE TRIGGER update_kb_documents_updated_at BEFORE UPDATE ON knowledgebase.documents FOR EACH ROW EXECUTE FUNCTION knowledgebase.update_updated_at_column();

DROP TRIGGER IF EXISTS update_kb_sections_updated_at ON knowledgebase.document_sections;
CREATE TRIGGER update_kb_sections_updated_at BEFORE UPDATE ON knowledgebase.document_sections FOR EACH ROW EXECUTE FUNCTION knowledgebase.update_updated_at_column();

DROP TRIGGER IF EXISTS update_kb_chunks_updated_at ON knowledgebase.chunks;
CREATE TRIGGER update_kb_chunks_updated_at BEFORE UPDATE ON knowledgebase.chunks FOR EACH ROW EXECUTE FUNCTION knowledgebase.update_updated_at_column();

DROP TRIGGER IF EXISTS update_kb_facets_updated_at ON knowledgebase.facets;
CREATE TRIGGER update_kb_facets_updated_at BEFORE UPDATE ON knowledgebase.facets FOR EACH ROW EXECUTE FUNCTION knowledgebase.update_updated_at_column();

DROP TRIGGER IF EXISTS update_kb_ingestion_updated_at ON knowledgebase.ingestion_runs;
CREATE TRIGGER update_kb_ingestion_updated_at BEFORE UPDATE ON knowledgebase.ingestion_runs FOR EACH ROW EXECUTE FUNCTION knowledgebase.update_updated_at_column();

DROP TRIGGER IF EXISTS update_kb_tokens_updated_at ON knowledgebase.access_tokens;
CREATE TRIGGER update_kb_tokens_updated_at BEFORE UPDATE ON knowledgebase.access_tokens FOR EACH ROW EXECUTE FUNCTION knowledgebase.update_updated_at_column();

-- Triggers for Weighted FTS Search Vector & Tenant Sync
DROP TRIGGER IF EXISTS trigger_kb_chunks_populate_tenant ON knowledgebase.chunks;
CREATE TRIGGER trigger_kb_chunks_populate_tenant
BEFORE INSERT OR UPDATE OF document_id ON knowledgebase.chunks
FOR EACH ROW EXECUTE FUNCTION knowledgebase.chunks_populate_tenant_trigger();

DROP TRIGGER IF EXISTS trigger_kb_chunks_search_vector ON knowledgebase.chunks;
CREATE TRIGGER trigger_kb_chunks_search_vector
BEFORE INSERT OR UPDATE
ON knowledgebase.chunks
FOR EACH ROW EXECUTE FUNCTION knowledgebase.chunks_search_vector_trigger();

DROP TRIGGER IF EXISTS trigger_kb_documents_title_update ON knowledgebase.documents;
CREATE TRIGGER trigger_kb_documents_title_update
AFTER UPDATE OF title ON knowledgebase.documents
FOR EACH ROW EXECUTE FUNCTION knowledgebase.documents_title_update_trigger();

DROP TRIGGER IF EXISTS trigger_kb_sections_heading_update ON knowledgebase.document_sections;
CREATE TRIGGER trigger_kb_sections_heading_update
AFTER UPDATE OF heading ON knowledgebase.document_sections
FOR EACH ROW EXECUTE FUNCTION knowledgebase.sections_heading_update_trigger();

-- ============================================================================
-- Row Level Security and grants
-- ============================================================================
ALTER TABLE knowledgebase.documents ENABLE ROW LEVEL SECURITY;
ALTER TABLE knowledgebase.document_sections ENABLE ROW LEVEL SECURITY;
ALTER TABLE knowledgebase.chunks ENABLE ROW LEVEL SECURITY;
ALTER TABLE knowledgebase.facets ENABLE ROW LEVEL SECURITY;
ALTER TABLE knowledgebase.document_facets ENABLE ROW LEVEL SECURITY;
ALTER TABLE knowledgebase.ingestion_runs ENABLE ROW LEVEL SECURITY;
ALTER TABLE knowledgebase.access_tokens ENABLE ROW LEVEL SECURITY;
ALTER TABLE knowledgebase.access_token_audit ENABLE ROW LEVEL SECURITY;

REVOKE ALL ON SCHEMA knowledgebase FROM PUBLIC, anon;
REVOKE ALL ON ALL TABLES IN SCHEMA knowledgebase FROM PUBLIC, anon, authenticated;
REVOKE ALL ON ALL SEQUENCES IN SCHEMA knowledgebase FROM PUBLIC, anon, authenticated;

DO $$
BEGIN
    IF EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'service_role') THEN
        REVOKE ALL ON ALL TABLES IN SCHEMA knowledgebase FROM service_role;
        REVOKE ALL ON ALL SEQUENCES IN SCHEMA knowledgebase FROM service_role;
        REVOKE ALL ON SCHEMA knowledgebase FROM service_role;
    END IF;
END $$;

-- anon only needs USAGE to call the search RPCs with a kb_live_ token; it has no table access.
GRANT USAGE ON SCHEMA knowledgebase TO authenticated, anon;

GRANT SELECT, INSERT, UPDATE, DELETE ON knowledgebase.documents TO authenticated;
GRANT SELECT, INSERT, UPDATE, DELETE ON knowledgebase.document_sections TO authenticated;
GRANT SELECT, INSERT, UPDATE, DELETE ON knowledgebase.chunks TO authenticated;
GRANT SELECT, INSERT, UPDATE ON knowledgebase.facets TO authenticated;
GRANT SELECT, INSERT, UPDATE, DELETE ON knowledgebase.document_facets TO authenticated;
GRANT SELECT, INSERT, UPDATE, DELETE ON knowledgebase.ingestion_runs TO authenticated;

-- ============================================================================
-- Access model
-- ============================================================================

-- Direct database administrator (not service_role, not a JWT claim).
CREATE OR REPLACE FUNCTION knowledgebase.is_dba()
RETURNS BOOLEAN
LANGUAGE sql
STABLE
SET search_path = pg_catalog
AS $$
    SELECT COALESCE(NULLIF(current_setting('role', true), 'none'), session_user::text)
           IN ('postgres', 'supabase_admin');
$$;

-- KB administrator: DBA or a user whose server-controlled app_metadata.is_kb_admin = true.
CREATE OR REPLACE FUNCTION knowledgebase.is_kb_admin()
RETURNS BOOLEAN
LANGUAGE sql
STABLE
SET search_path = pg_catalog, public, extensions, knowledgebase
AS $$
    SELECT knowledgebase.is_dba()
        OR (auth.uid() IS NOT NULL
            AND COALESCE((auth.jwt() -> 'app_metadata' ->> 'is_kb_admin')::boolean, FALSE));
$$;

-- The kb_live_ token activated for this transaction (see knowledgebase._authorize), or no row.
CREATE OR REPLACE FUNCTION knowledgebase.active_token()
RETURNS SETOF knowledgebase.access_tokens
LANGUAGE sql
STABLE
SECURITY DEFINER
SET search_path = pg_catalog, public, extensions, knowledgebase
AS $$
    SELECT t.*
    FROM knowledgebase.access_tokens t
    WHERE t.token_hash = NULLIF(current_setting('knowledgebase.token_hash', true), '')
      AND t.is_active
      AND (t.expires_at IS NULL OR t.expires_at > NOW());
$$;

-- supabase-multitenancy permission check; FALSE when the library is not installed or errors.
CREATE OR REPLACE FUNCTION knowledgebase.has_permission(
    p_tenant_id UUID,
    p_permission TEXT,
    p_scope_id UUID
)
RETURNS BOOLEAN
LANGUAGE plpgsql
STABLE
SECURITY DEFINER
SET search_path = pg_catalog, public, extensions, knowledgebase
AS $$
DECLARE
    v_allowed BOOLEAN;
BEGIN
    IF p_tenant_id IS NULL OR to_regprocedure('api.has_access(uuid, text, uuid[], text)') IS NULL THEN
        RETURN FALSE;
    END IF;
    BEGIN
        EXECUTE 'SELECT api.has_access($1, $2, $3, ''own'')'
        INTO v_allowed
        USING p_tenant_id, p_permission,
              CASE WHEN p_scope_id IS NULL THEN NULL ELSE ARRAY[p_scope_id] END;
    EXCEPTION WHEN OTHERS THEN
        v_allowed := FALSE;
    END;
    RETURN COALESCE(v_allowed, FALSE);
END;
$$;

-- Same permission held in at least one tenant (used for tenant-less resources: global KB, facets).
CREATE OR REPLACE FUNCTION knowledgebase.has_permission_anywhere(p_permission TEXT)
RETURNS BOOLEAN
LANGUAGE plpgsql
STABLE
SECURITY DEFINER
SET search_path = pg_catalog, public, extensions, knowledgebase
AS $$
DECLARE
    v_allowed BOOLEAN;
BEGIN
    IF to_regprocedure('api.authorized_tenant_ids(text, text)') IS NULL THEN
        RETURN FALSE;
    END IF;
    BEGIN
        -- "Anywhere" = tenant-wide in some tenant, or at some scope.
        EXECUTE 'SELECT COALESCE(cardinality(api.authorized_tenant_ids($1, ''own'')), 0) > 0'
        INTO v_allowed
        USING p_permission;
        IF NOT COALESCE(v_allowed, FALSE)
           AND to_regprocedure('api.authorized_scope_ids(text, text, uuid)') IS NOT NULL THEN
            EXECUTE 'SELECT COALESCE(cardinality(api.authorized_scope_ids($1, ''own'', NULL)), 0) > 0'
            INTO v_allowed
            USING p_permission;
        END IF;
    EXCEPTION WHEN OTHERS THEN
        v_allowed := FALSE;
    END;
    RETURN COALESCE(v_allowed, FALSE);
END;
$$;

-- THE read rule. Used by every RLS policy and by every search RPC.
--
-- Token principal (kb_live_):
--   category within allowed_categories (no list -> anything but 'system');
--   scope = token scope (if set);
--   global docs if include_global (personal docs never); tenant docs of its tenant (or all_tenants).
-- User principal (JWT):
--   KB admin -> everything;
--   'system' category -> knowledgebase.system.read in the document's tenant;
--   own document -> yes;
--   global doc -> knowledgebase.global.read in any tenant, or the optional
--                 application hook api.can_read_global_kb(scope_id uuid, category text);
--   tenant doc -> knowledgebase.read in that tenant/scope.
-- DBA -> everything. Anyone else -> nothing.
CREATE OR REPLACE FUNCTION knowledgebase.can_read_document_row(
    p_tenant_id UUID,
    p_scope_id UUID,
    p_owner_id UUID,
    p_category TEXT
)
RETURNS BOOLEAN
LANGUAGE plpgsql
STABLE
SECURITY DEFINER
SET search_path = pg_catalog, public, extensions, knowledgebase
AS $$
DECLARE
    v_tok knowledgebase.access_tokens%ROWTYPE;
    v_uid UUID;
    v_allowed BOOLEAN;
BEGIN
    IF NULLIF(current_setting('knowledgebase.token_hash', true), '') IS NOT NULL THEN
        SELECT * INTO v_tok FROM knowledgebase.active_token();
        IF NOT FOUND THEN
            RETURN FALSE;
        END IF;
        IF v_tok.allowed_categories IS NOT NULL THEN
            IF p_category IS NULL OR NOT (p_category = ANY(v_tok.allowed_categories)) THEN
                RETURN FALSE;
            END IF;
        ELSIF p_category = 'system' THEN
            RETURN FALSE;
        END IF;
        IF v_tok.scope_id IS NOT NULL AND p_scope_id IS DISTINCT FROM v_tok.scope_id THEN
            RETURN FALSE;
        END IF;
        IF p_tenant_id IS NULL THEN
            RETURN v_tok.include_global AND p_owner_id IS NULL;
        END IF;
        RETURN v_tok.all_tenants OR p_tenant_id = v_tok.tenant_id;
    END IF;

    IF knowledgebase.is_kb_admin() THEN
        RETURN TRUE;
    END IF;

    v_uid := auth.uid();
    IF v_uid IS NULL THEN
        RETURN FALSE;
    END IF;

    IF p_category = 'system' THEN
        RETURN knowledgebase.has_permission(p_tenant_id, 'knowledgebase.system.read', p_scope_id);
    END IF;

    IF p_tenant_id IS NOT NULL THEN
        RETURN knowledgebase.has_permission(p_tenant_id, 'knowledgebase.read', p_scope_id);
    END IF;

    IF p_owner_id = v_uid THEN
        RETURN TRUE;
    END IF;

    IF p_owner_id IS NOT NULL THEN
        RETURN FALSE;
    END IF;

    IF to_regprocedure('api.can_read_global_kb(uuid, text)') IS NOT NULL THEN
        BEGIN
            EXECUTE 'SELECT api.can_read_global_kb($1, $2)' INTO v_allowed USING p_scope_id, p_category;
        EXCEPTION WHEN OTHERS THEN
            v_allowed := FALSE;
        END;
        RETURN COALESCE(v_allowed, FALSE);
    END IF;

    RETURN knowledgebase.has_permission_anywhere('knowledgebase.global.read');
END;
$$;

-- THE write rule (tokens are read-only).
--   KB admin -> everything;
--   'system' category -> knowledgebase.system.write in the document's tenant;
--   tenant doc -> knowledgebase.ingest in that tenant/scope;
--   global doc -> only the owner's personal documents (owner_id = auth.uid()).
CREATE OR REPLACE FUNCTION knowledgebase.can_write_document_row(
    p_tenant_id UUID,
    p_scope_id UUID,
    p_owner_id UUID,
    p_category TEXT
)
RETURNS BOOLEAN
LANGUAGE plpgsql
STABLE
SECURITY DEFINER
SET search_path = pg_catalog, public, extensions, knowledgebase
AS $$
DECLARE
    v_uid UUID;
BEGIN
    IF NULLIF(current_setting('knowledgebase.token_hash', true), '') IS NOT NULL THEN
        RETURN FALSE;
    END IF;
    IF knowledgebase.is_kb_admin() THEN
        RETURN TRUE;
    END IF;
    v_uid := auth.uid();
    IF v_uid IS NULL THEN
        RETURN FALSE;
    END IF;
    IF p_category = 'system' THEN
        RETURN knowledgebase.has_permission(p_tenant_id, 'knowledgebase.system.write', p_scope_id);
    END IF;
    IF p_tenant_id IS NOT NULL THEN
        RETURN knowledgebase.has_permission(p_tenant_id, 'knowledgebase.ingest', p_scope_id);
    END IF;
    RETURN p_owner_id = v_uid;
END;
$$;

CREATE OR REPLACE FUNCTION knowledgebase.can_read_document(p_doc_id UUID)
RETURNS BOOLEAN
LANGUAGE sql
STABLE
SECURITY DEFINER
SET search_path = pg_catalog, public, extensions, knowledgebase
AS $$
    SELECT COALESCE((
        SELECT knowledgebase.can_read_document_row(d.tenant_id, d.scope_id, d.owner_id, d.top_level_category)
        FROM knowledgebase.documents d WHERE d.id = p_doc_id
    ), FALSE);
$$;

CREATE OR REPLACE FUNCTION knowledgebase.can_write_document(p_doc_id UUID)
RETURNS BOOLEAN
LANGUAGE sql
STABLE
SECURITY DEFINER
SET search_path = pg_catalog, public, extensions, knowledgebase
AS $$
    SELECT COALESCE((
        SELECT knowledgebase.can_write_document_row(d.tenant_id, d.scope_id, d.owner_id, d.top_level_category)
        FROM knowledgebase.documents d WHERE d.id = p_doc_id
    ), FALSE);
$$;

-- The facet taxonomy is shared: KB admins and anyone allowed to ingest somewhere may extend it,
-- through knowledgebase.ensure_facets only. This grants no read access to the facets table.
-- Without supabase-multitenancy every authenticated user may (they can only ingest personal docs).
CREATE OR REPLACE FUNCTION knowledgebase.can_manage_facets()
RETURNS BOOLEAN
LANGUAGE sql
STABLE
SECURITY DEFINER
SET search_path = pg_catalog, public, extensions, knowledgebase
AS $$
    SELECT knowledgebase.is_kb_admin()
        OR (auth.uid() IS NOT NULL AND (
            to_regprocedure('api.authorized_tenant_ids(text, text)') IS NULL
            OR knowledgebase.has_permission_anywhere('knowledgebase.ingest')
        ));
$$;

-- Validate and normalize a CNF JSONB facet filter:
--   NULL                                 -> no filter
--   ["k1", "k2"]                         -> shorthand for {"any": ["k1", "k2"]}
--   {"all": [...], "any": [...], "any_of": [[...], ...], "none": [...], "prefer": [...], "prefer_boost": 0.0025}
-- Raises on unknown keys or invalid shapes so typos never silently disable filtering.
CREATE OR REPLACE FUNCTION knowledgebase._normalize_facet_filter(p_facet_filter JSONB)
RETURNS TABLE (
    all_keys TEXT[],
    any_groups JSONB,
    none_keys TEXT[],
    prefer_keys TEXT[],
    prefer_boost DOUBLE PRECISION
)
LANGUAGE plpgsql
IMMUTABLE
SET search_path = pg_catalog, public, extensions, knowledgebase
AS $$
DECLARE
    v_obj JSONB;
    v_bad_key TEXT;
    v_all TEXT[];
    v_any TEXT[];
    v_groups JSONB := '[]'::jsonb;
    v_grp JSONB;
    v_grp_arr TEXT[];
    v_none TEXT[];
    v_prefer TEXT[];
    v_boost DOUBLE PRECISION := 0.0025;
BEGIN
    IF p_facet_filter IS NULL OR p_facet_filter = 'null'::jsonb THEN
        all_keys := NULL;
        any_groups := '[]'::jsonb;
        none_keys := NULL;
        prefer_keys := NULL;
        prefer_boost := 0.0;
        RETURN NEXT;
        RETURN;
    END IF;

    IF jsonb_typeof(p_facet_filter) = 'array' THEN
        v_obj := jsonb_build_object('any', p_facet_filter);
    ELSIF jsonb_typeof(p_facet_filter) = 'object' THEN
        v_obj := p_facet_filter;
    ELSE
        RAISE EXCEPTION 'p_facet_filter must be a JSON object or array of facet keys';
    END IF;

    SELECT k INTO v_bad_key
    FROM jsonb_object_keys(v_obj) AS k
    WHERE k NOT IN ('all', 'any', 'any_of', 'none', 'prefer', 'prefer_boost')
    LIMIT 1;
    IF v_bad_key IS NOT NULL THEN
        RAISE EXCEPTION 'Unknown key in p_facet_filter: %', v_bad_key;
    END IF;

    IF v_obj ? 'all' AND jsonb_typeof(v_obj -> 'all') <> 'null' THEN
        IF jsonb_typeof(v_obj -> 'all') <> 'array' THEN
            RAISE EXCEPTION 'p_facet_filter.all must be an array of strings';
        END IF;
        SELECT ARRAY(
            SELECT DISTINCT btrim(elem)
            FROM jsonb_array_elements_text(v_obj -> 'all') AS elem
            WHERE btrim(elem) <> ''
        ) INTO v_all;
        IF COALESCE(cardinality(v_all), 0) = 0 THEN
            v_all := NULL;
        END IF;
    END IF;

    IF v_obj ? 'any' AND jsonb_typeof(v_obj -> 'any') <> 'null' THEN
        IF jsonb_typeof(v_obj -> 'any') <> 'array' THEN
            RAISE EXCEPTION 'p_facet_filter.any must be an array of strings';
        END IF;
        SELECT ARRAY(
            SELECT DISTINCT btrim(elem)
            FROM jsonb_array_elements_text(v_obj -> 'any') AS elem
            WHERE btrim(elem) <> ''
        ) INTO v_any;
        IF COALESCE(cardinality(v_any), 0) > 0 THEN
            v_groups := v_groups || jsonb_build_array(to_jsonb(v_any));
        END IF;
    END IF;

    IF v_obj ? 'any_of' AND jsonb_typeof(v_obj -> 'any_of') <> 'null' THEN
        IF jsonb_typeof(v_obj -> 'any_of') <> 'array' THEN
            RAISE EXCEPTION 'p_facet_filter.any_of must be an array of string arrays';
        END IF;
        FOR v_grp IN SELECT elem FROM jsonb_array_elements(v_obj -> 'any_of') AS elem LOOP
            IF jsonb_typeof(v_grp) <> 'array' THEN
                RAISE EXCEPTION 'Each element of p_facet_filter.any_of must be an array of strings';
            END IF;
            SELECT ARRAY(
                SELECT DISTINCT btrim(elem)
                FROM jsonb_array_elements_text(v_grp) AS elem
                WHERE btrim(elem) <> ''
            ) INTO v_grp_arr;
            IF COALESCE(cardinality(v_grp_arr), 0) > 0 THEN
                v_groups := v_groups || jsonb_build_array(to_jsonb(v_grp_arr));
            END IF;
        END LOOP;
    END IF;

    IF v_obj ? 'none' AND jsonb_typeof(v_obj -> 'none') <> 'null' THEN
        IF jsonb_typeof(v_obj -> 'none') <> 'array' THEN
            RAISE EXCEPTION 'p_facet_filter.none must be an array of strings';
        END IF;
        SELECT ARRAY(
            SELECT DISTINCT btrim(elem)
            FROM jsonb_array_elements_text(v_obj -> 'none') AS elem
            WHERE btrim(elem) <> ''
        ) INTO v_none;
        IF COALESCE(cardinality(v_none), 0) = 0 THEN
            v_none := NULL;
        END IF;
    END IF;

    IF v_obj ? 'prefer' AND jsonb_typeof(v_obj -> 'prefer') <> 'null' THEN
        IF jsonb_typeof(v_obj -> 'prefer') <> 'array' THEN
            RAISE EXCEPTION 'p_facet_filter.prefer must be an array of strings';
        END IF;
        SELECT ARRAY(
            SELECT DISTINCT btrim(elem)
            FROM jsonb_array_elements_text(v_obj -> 'prefer') AS elem
            WHERE btrim(elem) <> ''
        ) INTO v_prefer;
        IF COALESCE(cardinality(v_prefer), 0) = 0 THEN
            v_prefer := NULL;
        END IF;
    END IF;

    IF v_obj ? 'prefer_boost' AND jsonb_typeof(v_obj -> 'prefer_boost') <> 'null' THEN
        IF jsonb_typeof(v_obj -> 'prefer_boost') <> 'number' THEN
            RAISE EXCEPTION 'p_facet_filter.prefer_boost must be a number';
        END IF;
        v_boost := LEAST(GREATEST((v_obj ->> 'prefer_boost')::DOUBLE PRECISION, 0.0), 0.5);
    END IF;

    all_keys := v_all;
    any_groups := v_groups;
    none_keys := v_none;
    prefer_keys := v_prefer;
    prefer_boost := CASE WHEN v_prefer IS NOT NULL THEN v_boost ELSE 0.0 END;
    RETURN NEXT;
END;
$$;

-- Evaluate hard CNF facet predicates (all, any/any_of, none) for one document.
CREATE OR REPLACE FUNCTION knowledgebase.matches_facet_filter(
    p_document_id UUID,
    p_facet_filter JSONB
)
RETURNS BOOLEAN
LANGUAGE plpgsql
STABLE
SECURITY DEFINER
SET search_path = pg_catalog, public, extensions, knowledgebase
AS $$
DECLARE
    v_norm RECORD;
    v_grp JSONB;
    v_grp_arr TEXT[];
BEGIN
    IF p_facet_filter IS NULL OR p_facet_filter = 'null'::jsonb THEN
        RETURN TRUE;
    END IF;

    SELECT * INTO v_norm FROM knowledgebase._normalize_facet_filter(p_facet_filter);

    IF v_norm.all_keys IS NOT NULL THEN
        IF (
            SELECT COUNT(DISTINCT f.facet_key)
            FROM knowledgebase.document_facets df
            JOIN knowledgebase.facets f ON f.id = df.facet_id
            WHERE df.document_id = p_document_id
              AND f.facet_key = ANY(v_norm.all_keys)
        ) < cardinality(v_norm.all_keys) THEN
            RETURN FALSE;
        END IF;
    END IF;

    FOR v_grp IN SELECT elem FROM jsonb_array_elements(v_norm.any_groups) AS elem LOOP
        SELECT ARRAY(SELECT jsonb_array_elements_text(v_grp)) INTO v_grp_arr;
        IF NOT EXISTS (
            SELECT 1
            FROM knowledgebase.document_facets df
            JOIN knowledgebase.facets f ON f.id = df.facet_id
            WHERE df.document_id = p_document_id
              AND f.facet_key = ANY(v_grp_arr)
        ) THEN
            RETURN FALSE;
        END IF;
    END LOOP;

    IF v_norm.none_keys IS NOT NULL THEN
        IF EXISTS (
            SELECT 1
            FROM knowledgebase.document_facets df
            JOIN knowledgebase.facets f ON f.id = df.facet_id
            WHERE df.document_id = p_document_id
              AND f.facet_key = ANY(v_norm.none_keys)
        ) THEN
            RETURN FALSE;
        END IF;
    END IF;

    RETURN TRUE;
END;
$$;

-- Readable document ids for the current principal, with caller narrowing filters pushed down
-- before ACL evaluation so token queries and scoped user queries never scan unrelated tenants/scopes.
DROP FUNCTION IF EXISTS knowledgebase.readable_document_ids(UUID, UUID, BOOLEAN, TEXT[], TEXT[], BOOLEAN, UUID[]);

CREATE OR REPLACE FUNCTION knowledgebase.readable_document_ids(
    p_tenant_id UUID DEFAULT NULL,
    p_scope_id UUID DEFAULT NULL,
    p_include_global BOOLEAN DEFAULT TRUE,
    p_allowed_categories TEXT[] DEFAULT NULL,
    p_facet_filter JSONB DEFAULT NULL,
    p_exclude_system BOOLEAN DEFAULT FALSE,
    p_document_ids UUID[] DEFAULT NULL
)
RETURNS SETOF UUID
LANGUAGE plpgsql
STABLE
SECURITY DEFINER
SET search_path = pg_catalog, public, extensions, knowledgebase
AS $$
DECLARE
    v_tok knowledgebase.access_tokens%ROWTYPE;
    v_uid UUID;
    v_include_global BOOLEAN := COALESCE(p_include_global, TRUE);
BEGIN
    IF p_facet_filter IS NOT NULL THEN
        PERFORM 1 FROM knowledgebase._normalize_facet_filter(p_facet_filter);
    END IF;

    -- 1. Token principal: single lookup in active_token(), zero per-group PL/pgSQL calls.
    IF NULLIF(current_setting('knowledgebase.token_hash', true), '') IS NOT NULL THEN
        SELECT * INTO v_tok FROM knowledgebase.active_token();
        IF NOT FOUND THEN
            RETURN;
        END IF;

        RETURN QUERY
        SELECT d.id
        FROM knowledgebase.documents d
        WHERE (p_document_ids IS NULL OR d.id = ANY(p_document_ids))
          AND (
              (v_include_global AND d.tenant_id IS NULL
               AND (d.scope_id IS NULL OR p_scope_id IS NULL OR d.scope_id = p_scope_id))
              OR (d.tenant_id IS NOT NULL
                  AND (p_tenant_id IS NULL OR d.tenant_id = p_tenant_id)
                  AND (p_scope_id IS NULL OR d.scope_id = p_scope_id))
          )
          AND (
              (p_allowed_categories IS NOT NULL AND d.top_level_category = ANY(p_allowed_categories))
              OR (p_allowed_categories IS NULL AND (NOT p_exclude_system OR d.top_level_category IS DISTINCT FROM 'system'))
          )
          AND (
              p_facet_filter IS NULL
              OR knowledgebase.matches_facet_filter(d.id, p_facet_filter)
          )
          AND (
              (v_tok.allowed_categories IS NOT NULL
               AND d.top_level_category IS NOT NULL
               AND d.top_level_category = ANY(v_tok.allowed_categories))
              OR (v_tok.allowed_categories IS NULL
                  AND d.top_level_category IS DISTINCT FROM 'system')
          )
          AND (v_tok.scope_id IS NULL OR d.scope_id = v_tok.scope_id)
          AND (
              (d.tenant_id IS NULL AND v_tok.include_global AND d.owner_id IS NULL)
              OR (d.tenant_id IS NOT NULL AND (v_tok.all_tenants OR d.tenant_id = v_tok.tenant_id))
          );
        RETURN;
    END IF;

    -- 2. KB admin / DBA: direct SQL with caller filters only.
    IF knowledgebase.is_kb_admin() THEN
        RETURN QUERY
        SELECT d.id
        FROM knowledgebase.documents d
        WHERE (p_document_ids IS NULL OR d.id = ANY(p_document_ids))
          AND (
              (v_include_global AND d.tenant_id IS NULL
               AND (d.scope_id IS NULL OR p_scope_id IS NULL OR d.scope_id = p_scope_id))
              OR (d.tenant_id IS NOT NULL
                  AND (p_tenant_id IS NULL OR d.tenant_id = p_tenant_id)
                  AND (p_scope_id IS NULL OR d.scope_id = p_scope_id))
          )
          AND (
              (p_allowed_categories IS NOT NULL AND d.top_level_category = ANY(p_allowed_categories))
              OR (p_allowed_categories IS NULL AND (NOT p_exclude_system OR d.top_level_category IS DISTINCT FROM 'system'))
          )
          AND (
              p_facet_filter IS NULL
              OR knowledgebase.matches_facet_filter(d.id, p_facet_filter)
          );
        RETURN;
    END IF;

    -- 3. End-user principal: pre-filter documents and drop other users' personal docs first,
    --    then evaluate can_read_document_row() once per distinct remaining ACL group.
    v_uid := auth.uid();
    IF v_uid IS NULL THEN
        RETURN;
    END IF;

    RETURN QUERY
    WITH filtered AS MATERIALIZED (
        SELECT d.id, d.tenant_id, d.scope_id, d.owner_id, d.top_level_category
        FROM knowledgebase.documents d
        WHERE (p_document_ids IS NULL OR d.id = ANY(p_document_ids))
          AND NOT (d.tenant_id IS NULL AND d.owner_id IS NOT NULL AND d.owner_id <> v_uid)
          AND (
              (v_include_global AND d.tenant_id IS NULL
               AND (d.scope_id IS NULL OR p_scope_id IS NULL OR d.scope_id = p_scope_id))
              OR (d.tenant_id IS NOT NULL
                  AND (p_tenant_id IS NULL OR d.tenant_id = p_tenant_id)
                  AND (p_scope_id IS NULL OR d.scope_id = p_scope_id))
          )
          AND (
              (p_allowed_categories IS NOT NULL AND d.top_level_category = ANY(p_allowed_categories))
              OR (p_allowed_categories IS NULL AND (NOT p_exclude_system OR d.top_level_category IS DISTINCT FROM 'system'))
          )
          AND (
              p_facet_filter IS NULL
              OR knowledgebase.matches_facet_filter(d.id, p_facet_filter)
          )
    ),
    acl AS MATERIALIZED (
        SELECT g.tenant_id, g.scope_id, g.owner_id, g.top_level_category
        FROM (
            SELECT DISTINCT f.tenant_id, f.scope_id, f.owner_id, f.top_level_category
            FROM filtered f
        ) g
        WHERE knowledgebase.can_read_document_row(g.tenant_id, g.scope_id, g.owner_id, g.top_level_category)
    )
    SELECT f.id
    FROM filtered f
    JOIN acl
      ON acl.tenant_id IS NOT DISTINCT FROM f.tenant_id
     AND acl.scope_id IS NOT DISTINCT FROM f.scope_id
     AND acl.owner_id IS NOT DISTINCT FROM f.owner_id
     AND acl.top_level_category IS NOT DISTINCT FROM f.top_level_category;
END;
$$;

-- ============================================================================
-- Policies (idempotent; all derived from the two rules above)
-- ============================================================================
DROP POLICY IF EXISTS documents_select ON knowledgebase.documents;
CREATE POLICY documents_select ON knowledgebase.documents FOR SELECT TO authenticated
USING (knowledgebase.can_read_document_row(tenant_id, scope_id, owner_id, top_level_category));
DROP POLICY IF EXISTS documents_insert ON knowledgebase.documents;
CREATE POLICY documents_insert ON knowledgebase.documents FOR INSERT TO authenticated
WITH CHECK (knowledgebase.can_write_document_row(tenant_id, scope_id, owner_id, top_level_category));
DROP POLICY IF EXISTS documents_update ON knowledgebase.documents;
CREATE POLICY documents_update ON knowledgebase.documents FOR UPDATE TO authenticated
USING (knowledgebase.can_write_document_row(tenant_id, scope_id, owner_id, top_level_category))
WITH CHECK (knowledgebase.can_write_document_row(tenant_id, scope_id, owner_id, top_level_category));
DROP POLICY IF EXISTS documents_delete ON knowledgebase.documents;
CREATE POLICY documents_delete ON knowledgebase.documents FOR DELETE TO authenticated
USING (knowledgebase.can_write_document_row(tenant_id, scope_id, owner_id, top_level_category));

DROP POLICY IF EXISTS document_sections_select ON knowledgebase.document_sections;
CREATE POLICY document_sections_select ON knowledgebase.document_sections FOR SELECT TO authenticated
USING (knowledgebase.can_read_document(document_id));
DROP POLICY IF EXISTS document_sections_write ON knowledgebase.document_sections;
CREATE POLICY document_sections_write ON knowledgebase.document_sections FOR ALL TO authenticated
USING (knowledgebase.can_write_document(document_id))
WITH CHECK (knowledgebase.can_write_document(document_id));

DROP POLICY IF EXISTS chunks_select ON knowledgebase.chunks;
CREATE POLICY chunks_select ON knowledgebase.chunks FOR SELECT TO authenticated
USING (knowledgebase.can_read_document(document_id));
DROP POLICY IF EXISTS chunks_write ON knowledgebase.chunks;
CREATE POLICY chunks_write ON knowledgebase.chunks FOR ALL TO authenticated
USING (knowledgebase.can_write_document(document_id))
WITH CHECK (knowledgebase.can_write_document(document_id));

DROP POLICY IF EXISTS document_facets_select ON knowledgebase.document_facets;
CREATE POLICY document_facets_select ON knowledgebase.document_facets FOR SELECT TO authenticated
USING (knowledgebase.can_read_document(document_id));
DROP POLICY IF EXISTS document_facets_write ON knowledgebase.document_facets;
CREATE POLICY document_facets_write ON knowledgebase.document_facets FOR ALL TO authenticated
USING (knowledgebase.can_write_document(document_id))
WITH CHECK (knowledgebase.can_write_document(document_id));

DROP POLICY IF EXISTS facets_select ON knowledgebase.facets;
CREATE POLICY facets_select ON knowledgebase.facets FOR SELECT TO authenticated
USING (
    knowledgebase.is_kb_admin()
    OR EXISTS (
        SELECT 1
        FROM knowledgebase.document_facets df
        WHERE df.facet_id = id
          AND knowledgebase.can_read_document(df.document_id)
    )
);
-- Facet rows are shared between tenants, so direct writes are for KB admins; ingestion goes through
-- knowledgebase.ensure_facets.
DROP POLICY IF EXISTS facets_insert ON knowledgebase.facets;
CREATE POLICY facets_insert ON knowledgebase.facets FOR INSERT TO authenticated
WITH CHECK (knowledgebase.is_kb_admin());
DROP POLICY IF EXISTS facets_update ON knowledgebase.facets;
CREATE POLICY facets_update ON knowledgebase.facets FOR UPDATE TO authenticated
USING (knowledgebase.is_kb_admin())
WITH CHECK (knowledgebase.is_kb_admin());

DROP POLICY IF EXISTS ingestion_runs_own ON knowledgebase.ingestion_runs;
CREATE POLICY ingestion_runs_own ON knowledgebase.ingestion_runs FOR ALL TO authenticated
USING (user_id = auth.uid())
WITH CHECK (user_id = auth.uid());
