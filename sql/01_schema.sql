-- ============================================================================
-- Supabase Easy RAG: Database Schema (RLS-Only, Zero service_role)
-- Enables pgvector extension, isolated schema, tables, indexes & RLS security
-- Implements Fine-Grained Access Control via Postgres RLS + Supabase Auth JWT
-- ============================================================================

CREATE EXTENSION IF NOT EXISTS vector;
CREATE EXTENSION IF NOT EXISTS pgcrypto;

CREATE SCHEMA IF NOT EXISTS knowledgebase;

-- Utility function to auto-update updated_at timestamp
CREATE OR REPLACE FUNCTION knowledgebase.update_updated_at_column()
RETURNS TRIGGER AS $$
BEGIN
    NEW.updated_at = NOW();
    RETURN NEW;
END;
$$ LANGUAGE plpgsql;

-- 1. Documents Table
-- owner_id enables RLS per Supabase "RAG with Permissions" guide:
--   documents.owner_id references auth.users(id) default auth.uid()
CREATE TABLE IF NOT EXISTS knowledgebase.documents (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    document_key TEXT NOT NULL UNIQUE,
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

-- 1b. Document Owners Join Table (many-to-many, alternative scenario from guide)
-- Use this when a document is owned by multiple users.
CREATE TABLE IF NOT EXISTS knowledgebase.document_owners (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    document_id UUID NOT NULL REFERENCES knowledgebase.documents(id) ON DELETE CASCADE,
    owner_id UUID NOT NULL REFERENCES auth.users(id) ON DELETE CASCADE,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE (document_id, owner_id)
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

-- 7. Scoped Static API Tokens Table (for headless agents / external integrations; ZERO service_role)
-- Direct table access is completely revoked from anon, authenticated, and service_role.
-- Managed exclusively via is_kb_admin() RPCs; verified via SHA-256 in *_by_token RPCs.
CREATE TABLE IF NOT EXISTS knowledgebase.access_tokens (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    token_name TEXT NOT NULL,
    token_hash TEXT NOT NULL UNIQUE,
    tenant_id UUID,
    scope_id UUID,
    include_global BOOLEAN NOT NULL DEFAULT TRUE,
    allowed_categories TEXT[],
    is_active BOOLEAN NOT NULL DEFAULT TRUE,
    expires_at TIMESTAMPTZ,
    last_used_at TIMESTAMPTZ,
    created_by UUID REFERENCES auth.users(id) ON DELETE SET NULL,
    metadata JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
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

-- Indexes
CREATE INDEX IF NOT EXISTS idx_kb_documents_owner ON knowledgebase.documents(owner_id);
CREATE INDEX IF NOT EXISTS idx_kb_documents_tenant_scope ON knowledgebase.documents(tenant_id, scope_id);
CREATE INDEX IF NOT EXISTS idx_kb_ingestion_tenant_user ON knowledgebase.ingestion_runs(tenant_id, user_id);
CREATE INDEX IF NOT EXISTS idx_kb_doc_owners_doc ON knowledgebase.document_owners(document_id);
CREATE INDEX IF NOT EXISTS idx_kb_doc_owners_owner ON knowledgebase.document_owners(owner_id);
CREATE INDEX IF NOT EXISTS idx_kb_sections_doc_id ON knowledgebase.document_sections(document_id);
CREATE INDEX IF NOT EXISTS idx_kb_chunks_doc_id ON knowledgebase.chunks(document_id);
CREATE INDEX IF NOT EXISTS idx_kb_chunks_tenant ON knowledgebase.chunks(tenant_id);
CREATE INDEX IF NOT EXISTS idx_kb_chunks_section_id ON knowledgebase.chunks(section_id);
CREATE INDEX IF NOT EXISTS idx_kb_chunks_hnsw_g_1536 ON knowledgebase.chunks USING hnsw (((embedding)::vector(1536)) vector_cosine_ops) WITH (m = 16, ef_construction = 64) WHERE tenant_id IS NULL AND vector_dims(embedding) = 1536;
CREATE INDEX IF NOT EXISTS idx_kb_chunks_hnsw_g_1024 ON knowledgebase.chunks USING hnsw (((embedding)::vector(1024)) vector_cosine_ops) WITH (m = 16, ef_construction = 64) WHERE tenant_id IS NULL AND vector_dims(embedding) = 1024;
CREATE INDEX IF NOT EXISTS idx_kb_chunks_hnsw_all_1536 ON knowledgebase.chunks USING hnsw (((embedding)::vector(1536)) vector_cosine_ops) WITH (m = 16, ef_construction = 64) WHERE vector_dims(embedding) = 1536;
CREATE INDEX IF NOT EXISTS idx_kb_chunks_hnsw_all_1024 ON knowledgebase.chunks USING hnsw (((embedding)::vector(1024)) vector_cosine_ops) WITH (m = 16, ef_construction = 64) WHERE vector_dims(embedding) = 1024;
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
-- Row Level Security (RLS) - Fine-Grained Access Control for RAG
-- Strict RLS-Only: Zero service_role grants; all API access runs as authenticated.
-- ============================================================================

ALTER TABLE knowledgebase.documents ENABLE ROW LEVEL SECURITY;
ALTER TABLE knowledgebase.document_owners ENABLE ROW LEVEL SECURITY;
ALTER TABLE knowledgebase.document_sections ENABLE ROW LEVEL SECURITY;
ALTER TABLE knowledgebase.chunks ENABLE ROW LEVEL SECURITY;
ALTER TABLE knowledgebase.facets ENABLE ROW LEVEL SECURITY;
ALTER TABLE knowledgebase.document_facets ENABLE ROW LEVEL SECURITY;
ALTER TABLE knowledgebase.ingestion_runs ENABLE ROW LEVEL SECURITY;
ALTER TABLE knowledgebase.access_tokens ENABLE ROW LEVEL SECURITY;
ALTER TABLE knowledgebase.access_token_audit ENABLE ROW LEVEL SECURITY;

-- Grants: zero service_role; anon gets ONLY schema USAGE to invoke *_by_token RPCs (zero table access).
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

GRANT USAGE ON SCHEMA knowledgebase TO authenticated, anon;

-- Helper: check whether the caller is a KB admin (DBA, app_metadata.is_kb_admin, or optional app hook)
CREATE OR REPLACE FUNCTION knowledgebase.is_kb_admin()
RETURNS BOOLEAN
LANGUAGE plpgsql
STABLE
SECURITY DEFINER
SET search_path = pg_catalog, public, extensions, knowledgebase
AS $$
DECLARE
    v_role TEXT;
    v_allowed BOOLEAN;
BEGIN
    v_role := COALESCE(NULLIF(current_setting('role', true), 'none'), session_user);
    IF v_role IN ('postgres', 'supabase_admin') THEN
        RETURN TRUE;
    END IF;

    IF auth.uid() IS NULL THEN
        RETURN FALSE;
    END IF;

    IF (auth.jwt() -> 'app_metadata' ->> 'is_kb_admin')::boolean IS TRUE THEN
        RETURN TRUE;
    END IF;

    IF to_regprocedure('api.can_manage_kb_tokens()') IS NOT NULL THEN
        BEGIN
            EXECUTE 'SELECT api.can_manage_kb_tokens()' INTO v_allowed;
            RETURN COALESCE(v_allowed, FALSE);
        EXCEPTION WHEN OTHERS THEN
            RETURN FALSE;
        END;
    END IF;

    RETURN FALSE;
END;
$$;

GRANT SELECT, INSERT, UPDATE, DELETE ON knowledgebase.documents TO authenticated;
GRANT SELECT, INSERT, UPDATE, DELETE ON knowledgebase.document_owners TO authenticated;
GRANT SELECT, INSERT, UPDATE, DELETE ON knowledgebase.document_sections TO authenticated;
GRANT SELECT, INSERT, UPDATE, DELETE ON knowledgebase.chunks TO authenticated;
GRANT SELECT, INSERT, UPDATE ON knowledgebase.facets TO authenticated;
GRANT SELECT, INSERT, UPDATE, DELETE ON knowledgebase.document_facets TO authenticated;
GRANT SELECT, INSERT, UPDATE, DELETE ON knowledgebase.ingestion_runs TO authenticated;

-- Helper Functions for Fine-Grained Access & Multitenancy Integration
CREATE OR REPLACE FUNCTION knowledgebase.can_read_document_row(
    p_tenant_id UUID,
    p_scope_id UUID,
    p_owner_id UUID,
    p_top_level_category TEXT,
    p_doc_id UUID DEFAULT NULL
)
RETURNS BOOLEAN
LANGUAGE plpgsql
STABLE
SECURITY DEFINER
SET search_path = pg_catalog, public, extensions, knowledgebase
AS $$
DECLARE
    v_role TEXT;
    v_user_id UUID;
    v_scope_ids UUID[];
    v_has_access BOOLEAN;
BEGIN
    -- Only direct DB superuser/DBA roles bypass RLS (never service_role or JWT claims).
    v_role := COALESCE(NULLIF(current_setting('role', true), 'none'), session_user);
    IF v_role IN ('postgres', 'supabase_admin') THEN
        RETURN TRUE;
    END IF;

    v_user_id := auth.uid();
    IF v_user_id IS NULL THEN
        RETURN FALSE;
    END IF;

    v_scope_ids := CASE WHEN p_scope_id IS NULL THEN NULL ELSE ARRAY[p_scope_id] END;

    -- System Category Isolation:
    -- Restricted to explicit app_metadata claim (is_system_agent / is_kb_admin) or RBAC permission.
    IF p_top_level_category = 'system' THEN
        IF (auth.jwt() -> 'app_metadata' ->> 'is_system_agent')::boolean IS TRUE
           OR (auth.jwt() -> 'app_metadata' ->> 'is_kb_admin')::boolean IS TRUE THEN
            RETURN TRUE;
        END IF;
        IF to_regprocedure('api.has_access(uuid, text, uuid[], text)') IS NOT NULL AND p_tenant_id IS NOT NULL THEN
            BEGIN
                EXECUTE 'SELECT api.has_access($1, $2, $3, ''own'')'
                INTO v_has_access
                USING p_tenant_id, 'knowledgebase.system.read', v_scope_ids;
                RETURN COALESCE(v_has_access, FALSE);
            EXCEPTION WHEN OTHERS THEN
                RETURN FALSE;
            END;
        END IF;
        RETURN FALSE;
    END IF;

    -- Global Scope (tenant_id IS NULL):
    IF p_tenant_id IS NULL THEN
        -- Platform KB admins can always read global documents they manage (e.g. during RLS sync/upsert).
        IF (auth.jwt() -> 'app_metadata' ->> 'is_kb_admin')::boolean IS TRUE THEN
            RETURN TRUE;
        END IF;

        -- Scoped global/platform documents (e.g. licensed catalog templates) delegate
        -- entitlement checks to an optional application-owned api.can_read_global_scope(uuid).
        IF p_scope_id IS NOT NULL AND to_regprocedure('api.can_read_global_scope(uuid)') IS NOT NULL THEN
            BEGIN
                EXECUTE 'SELECT api.can_read_global_scope($1)'
                INTO v_has_access
                USING p_scope_id;
                RETURN COALESCE(v_has_access, FALSE);
            EXCEPTION WHEN OTHERS THEN
                RETURN FALSE;
            END;
        END IF;

        -- Category-level global entitlement hook (e.g. tier/plan gating for global KB categories).
        IF p_top_level_category IS NOT NULL AND to_regprocedure('api.can_read_global_category(text)') IS NOT NULL THEN
            BEGIN
                EXECUTE 'SELECT api.can_read_global_category($1)'
                INTO v_has_access
                USING p_top_level_category;
                RETURN COALESCE(v_has_access, FALSE);
            EXCEPTION WHEN OTHERS THEN
                RETURN FALSE;
            END;
        END IF;

        RETURN (
            p_owner_id IS NULL
            OR p_owner_id = v_user_id
            OR (p_doc_id IS NOT NULL AND EXISTS (
                SELECT 1 FROM knowledgebase.document_owners do2
                WHERE do2.document_id = p_doc_id AND do2.owner_id = v_user_id
            ))
        );
    END IF;

    -- Tenant Scope with supabase-multitenancy (strictly fail-closed on error):
    IF to_regprocedure('api.has_access(uuid, text, uuid[], text)') IS NOT NULL THEN
        BEGIN
            EXECUTE 'SELECT api.has_access($1, ''knowledgebase.read'', $2, ''own'') OR api.has_access($1, ''documents.read'', $2, ''own'')'
            INTO v_has_access
            USING p_tenant_id, v_scope_ids;
            RETURN COALESCE(v_has_access, FALSE);
        EXCEPTION WHEN OTHERS THEN
            RETURN FALSE;
        END;
    ELSIF to_regprocedure('api.access_level(uuid, text, uuid[])') IS NOT NULL THEN
        BEGIN
            EXECUTE 'SELECT api.access_level($1, ''knowledgebase.read'', $2) IN (''own'', ''all'') OR api.access_level($1, ''documents.read'', $2) IN (''own'', ''all'')'
            INTO v_has_access
            USING p_tenant_id, v_scope_ids;
            RETURN COALESCE(v_has_access, FALSE);
        EXCEPTION WHEN OTHERS THEN
            RETURN FALSE;
        END;
    END IF;

    -- Fallback when supabase-multitenancy is not installed
    RETURN (
        p_owner_id IS NULL
        OR p_owner_id = v_user_id
        OR (p_doc_id IS NOT NULL AND EXISTS (
            SELECT 1 FROM knowledgebase.document_owners do2
            WHERE do2.document_id = p_doc_id AND do2.owner_id = v_user_id
        ))
    );
END;
$$;

CREATE OR REPLACE FUNCTION knowledgebase.can_write_document_row(
    p_tenant_id UUID,
    p_scope_id UUID,
    p_owner_id UUID,
    p_top_level_category TEXT,
    p_doc_id UUID DEFAULT NULL
)
RETURNS BOOLEAN
LANGUAGE plpgsql
STABLE
SECURITY DEFINER
SET search_path = pg_catalog, public, extensions, knowledgebase
AS $$
DECLARE
    v_role TEXT;
    v_user_id UUID;
    v_scope_ids UUID[];
    v_has_access BOOLEAN;
BEGIN
    -- Only direct DB superuser/DBA roles bypass RLS (never service_role or JWT claims).
    v_role := COALESCE(NULLIF(current_setting('role', true), 'none'), session_user);
    IF v_role IN ('postgres', 'supabase_admin') THEN
        RETURN TRUE;
    END IF;

    v_user_id := auth.uid();
    IF v_user_id IS NULL THEN
        RETURN FALSE;
    END IF;

    v_scope_ids := CASE WHEN p_scope_id IS NULL THEN NULL ELSE ARRAY[p_scope_id] END;

    -- System category documents: only KB admins (app_metadata.is_kb_admin) or explicit RBAC permission
    IF p_top_level_category = 'system' THEN
        IF (auth.jwt() -> 'app_metadata' ->> 'is_kb_admin')::boolean IS TRUE THEN
            RETURN TRUE;
        END IF;
        IF to_regprocedure('api.has_access(uuid, text, uuid[], text)') IS NOT NULL AND p_tenant_id IS NOT NULL THEN
            BEGIN
                EXECUTE 'SELECT api.has_access($1, $2, $3, ''own'')'
                INTO v_has_access
                USING p_tenant_id, 'knowledgebase.system.write', v_scope_ids;
                RETURN COALESCE(v_has_access, FALSE);
            EXCEPTION WHEN OTHERS THEN
                RETURN FALSE;
            END;
        END IF;
        RETURN FALSE;
    END IF;

    -- Tenant Scope with supabase-multitenancy (strictly fail-closed on error):
    IF p_tenant_id IS NOT NULL THEN
        IF to_regprocedure('api.has_access(uuid, text, uuid[], text)') IS NOT NULL THEN
            BEGIN
                EXECUTE 'SELECT api.has_access($1, ''knowledgebase.ingest'', $2, ''own'') OR api.has_access($1, ''documents.write'', $2, ''own'')'
                INTO v_has_access
                USING p_tenant_id, v_scope_ids;
                RETURN COALESCE(v_has_access, FALSE);
            EXCEPTION WHEN OTHERS THEN
                RETURN FALSE;
            END;
        ELSIF to_regprocedure('api.access_level(uuid, text, uuid[])') IS NOT NULL THEN
            BEGIN
                EXECUTE 'SELECT api.access_level($1, ''knowledgebase.ingest'', $2) IN (''own'', ''all'') OR api.access_level($1, ''documents.write'', $2) IN (''own'', ''all'')'
                INTO v_has_access
                USING p_tenant_id, v_scope_ids;
                RETURN COALESCE(v_has_access, FALSE);
            EXCEPTION WHEN OTHERS THEN
                RETURN FALSE;
            END;
        END IF;

        -- Fallback when supabase-multitenancy is not installed
        RETURN (
            p_owner_id = v_user_id
            OR (p_doc_id IS NOT NULL AND EXISTS (
                SELECT 1 FROM knowledgebase.document_owners do2
                WHERE do2.document_id = p_doc_id AND do2.owner_id = v_user_id
            ))
        );
    END IF;

    -- Global Scope (tenant_id IS NULL):
    -- 1. Platform KB admin (Supabase Auth app_metadata.is_kb_admin = true) can manage global KB under RLS.
    IF (auth.jwt() -> 'app_metadata' ->> 'is_kb_admin')::boolean IS TRUE THEN
        RETURN TRUE;
    END IF;

    -- 2. Optional application-owned entitlement hook for global KB writes.
    IF to_regprocedure('api.can_write_global_scope(uuid)') IS NOT NULL THEN
        BEGIN
            EXECUTE 'SELECT api.can_write_global_scope($1)'
            INTO v_has_access
            USING p_scope_id;
            RETURN COALESCE(v_has_access, FALSE);
        EXCEPTION WHEN OTHERS THEN
            RETURN FALSE;
        END;
    END IF;

    -- 3. In multitenant environments, global documents are read-only for regular users.
    IF to_regprocedure('api.access_level(uuid, text, uuid[])') IS NOT NULL
       OR to_regprocedure('api.has_access(uuid, text, uuid[], text)') IS NOT NULL THEN
        RETURN FALSE;
    END IF;

    RETURN (
        p_owner_id = v_user_id
        OR (p_doc_id IS NOT NULL AND EXISTS (
            SELECT 1 FROM knowledgebase.document_owners do2
            WHERE do2.document_id = p_doc_id AND do2.owner_id = v_user_id
        ))
    );
END;
$$;

CREATE OR REPLACE FUNCTION knowledgebase.can_insert_document(
    p_tenant_id UUID,
    p_scope_id UUID,
    p_owner_id UUID,
    p_top_level_category TEXT
)
RETURNS BOOLEAN
LANGUAGE sql
STABLE
SECURITY DEFINER
SET search_path = pg_catalog, public, extensions, knowledgebase
AS $$
    SELECT knowledgebase.can_write_document_row(p_tenant_id, p_scope_id, p_owner_id, p_top_level_category, NULL);
$$;

CREATE OR REPLACE FUNCTION knowledgebase.can_read_document(p_doc_id UUID)
RETURNS BOOLEAN
LANGUAGE sql
STABLE
SECURITY DEFINER
SET search_path = pg_catalog, public, extensions, knowledgebase
AS $$
    SELECT COALESCE((
        SELECT knowledgebase.can_read_document_row(d.tenant_id, d.scope_id, d.owner_id, d.top_level_category, d.id)
        FROM knowledgebase.documents d
        WHERE d.id = p_doc_id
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
        SELECT knowledgebase.can_write_document_row(d.tenant_id, d.scope_id, d.owner_id, d.top_level_category, d.id)
        FROM knowledgebase.documents d
        WHERE d.id = p_doc_id
    ), FALSE);
$$;

GRANT EXECUTE ON FUNCTION knowledgebase.can_read_document_row(UUID, UUID, UUID, TEXT, UUID) TO authenticated;
GRANT EXECUTE ON FUNCTION knowledgebase.can_write_document_row(UUID, UUID, UUID, TEXT, UUID) TO authenticated;
GRANT EXECUTE ON FUNCTION knowledgebase.can_insert_document(UUID, UUID, UUID, TEXT) TO authenticated;
GRANT EXECUTE ON FUNCTION knowledgebase.can_read_document(UUID) TO authenticated;
GRANT EXECUTE ON FUNCTION knowledgebase.can_write_document(UUID) TO authenticated;

-- Policy: documents
DROP POLICY IF EXISTS "Users can query their own documents" ON knowledgebase.documents;
DROP POLICY IF EXISTS "documents_select_scoped" ON knowledgebase.documents;
CREATE POLICY "documents_select_scoped"
ON knowledgebase.documents FOR SELECT TO authenticated USING (
    knowledgebase.can_read_document_row(tenant_id, scope_id, owner_id, top_level_category, id)
);

DROP POLICY IF EXISTS "Users can insert their own documents" ON knowledgebase.documents;
DROP POLICY IF EXISTS "documents_insert_scoped" ON knowledgebase.documents;
CREATE POLICY "documents_insert_scoped"
ON knowledgebase.documents FOR INSERT TO authenticated WITH CHECK (
    knowledgebase.can_insert_document(tenant_id, scope_id, owner_id, top_level_category)
);

DROP POLICY IF EXISTS "Users can update their own documents" ON knowledgebase.documents;
DROP POLICY IF EXISTS "documents_update_scoped" ON knowledgebase.documents;
CREATE POLICY "documents_update_scoped"
ON knowledgebase.documents FOR UPDATE TO authenticated
USING (knowledgebase.can_write_document_row(tenant_id, scope_id, owner_id, top_level_category, id))
WITH CHECK (knowledgebase.can_write_document_row(tenant_id, scope_id, owner_id, top_level_category, id));

DROP POLICY IF EXISTS "Users can delete their own documents" ON knowledgebase.documents;
DROP POLICY IF EXISTS "documents_delete_scoped" ON knowledgebase.documents;
CREATE POLICY "documents_delete_scoped"
ON knowledgebase.documents FOR DELETE TO authenticated
USING (knowledgebase.can_write_document_row(tenant_id, scope_id, owner_id, top_level_category, id));

-- Policy: document_owners
DROP POLICY IF EXISTS "Users can query document_owners" ON knowledgebase.document_owners;
CREATE POLICY "Users can query document_owners"
ON knowledgebase.document_owners FOR SELECT TO authenticated USING (
    owner_id = auth.uid() OR knowledgebase.can_read_document(document_id)
);

DROP POLICY IF EXISTS "document_owners_insert_scoped" ON knowledgebase.document_owners;
CREATE POLICY "document_owners_insert_scoped"
ON knowledgebase.document_owners FOR INSERT TO authenticated
WITH CHECK (knowledgebase.can_write_document(document_id));

DROP POLICY IF EXISTS "document_owners_delete_scoped" ON knowledgebase.document_owners;
CREATE POLICY "document_owners_delete_scoped"
ON knowledgebase.document_owners FOR DELETE TO authenticated
USING (knowledgebase.can_write_document(document_id));

-- Policy: document_sections
DROP POLICY IF EXISTS "Users can query their own document sections" ON knowledgebase.document_sections;
DROP POLICY IF EXISTS "document_sections_select_scoped" ON knowledgebase.document_sections;
CREATE POLICY "document_sections_select_scoped"
ON knowledgebase.document_sections FOR SELECT TO authenticated
USING (knowledgebase.can_read_document(document_id));

DROP POLICY IF EXISTS "document_sections_insert_scoped" ON knowledgebase.document_sections;
CREATE POLICY "document_sections_insert_scoped"
ON knowledgebase.document_sections FOR INSERT TO authenticated
WITH CHECK (knowledgebase.can_write_document(document_id));

DROP POLICY IF EXISTS "document_sections_update_scoped" ON knowledgebase.document_sections;
CREATE POLICY "document_sections_update_scoped"
ON knowledgebase.document_sections FOR UPDATE TO authenticated
USING (knowledgebase.can_write_document(document_id))
WITH CHECK (knowledgebase.can_write_document(document_id));

DROP POLICY IF EXISTS "document_sections_delete_scoped" ON knowledgebase.document_sections;
CREATE POLICY "document_sections_delete_scoped"
ON knowledgebase.document_sections FOR DELETE TO authenticated
USING (knowledgebase.can_write_document(document_id));

-- Policy: chunks
DROP POLICY IF EXISTS "Users can query their own chunks" ON knowledgebase.chunks;
DROP POLICY IF EXISTS "chunks_select_scoped" ON knowledgebase.chunks;
CREATE POLICY "chunks_select_scoped"
ON knowledgebase.chunks FOR SELECT TO authenticated
USING (knowledgebase.can_read_document(document_id));

DROP POLICY IF EXISTS "chunks_insert_scoped" ON knowledgebase.chunks;
CREATE POLICY "chunks_insert_scoped"
ON knowledgebase.chunks FOR INSERT TO authenticated
WITH CHECK (knowledgebase.can_write_document(document_id));

DROP POLICY IF EXISTS "chunks_update_scoped" ON knowledgebase.chunks;
CREATE POLICY "chunks_update_scoped"
ON knowledgebase.chunks FOR UPDATE TO authenticated
USING (knowledgebase.can_write_document(document_id))
WITH CHECK (knowledgebase.can_write_document(document_id));

DROP POLICY IF EXISTS "chunks_delete_scoped" ON knowledgebase.chunks;
CREATE POLICY "chunks_delete_scoped"
ON knowledgebase.chunks FOR DELETE TO authenticated
USING (knowledgebase.can_write_document(document_id));

-- Facets: authenticated read + upsert during RLS ingestion
DROP POLICY IF EXISTS "Anyone can read facets" ON knowledgebase.facets;
DROP POLICY IF EXISTS "facets_select_authenticated" ON knowledgebase.facets;
CREATE POLICY "facets_select_authenticated"
ON knowledgebase.facets FOR SELECT TO authenticated USING (true);

DROP POLICY IF EXISTS "facets_insert_authenticated" ON knowledgebase.facets;
CREATE POLICY "facets_insert_authenticated"
ON knowledgebase.facets FOR INSERT TO authenticated
WITH CHECK (auth.uid() IS NOT NULL);

DROP POLICY IF EXISTS "facets_update_authenticated" ON knowledgebase.facets;
CREATE POLICY "facets_update_authenticated"
ON knowledgebase.facets FOR UPDATE TO authenticated
USING (auth.uid() IS NOT NULL)
WITH CHECK (auth.uid() IS NOT NULL);

-- Document Facets: restricted via document access
DROP POLICY IF EXISTS "Users can query their own document facets" ON knowledgebase.document_facets;
DROP POLICY IF EXISTS "document_facets_select_scoped" ON knowledgebase.document_facets;
CREATE POLICY "document_facets_select_scoped"
ON knowledgebase.document_facets FOR SELECT TO authenticated
USING (knowledgebase.can_read_document(document_id));

DROP POLICY IF EXISTS "document_facets_insert_scoped" ON knowledgebase.document_facets;
CREATE POLICY "document_facets_insert_scoped"
ON knowledgebase.document_facets FOR INSERT TO authenticated
WITH CHECK (knowledgebase.can_write_document(document_id));

DROP POLICY IF EXISTS "document_facets_update_scoped" ON knowledgebase.document_facets;
CREATE POLICY "document_facets_update_scoped"
ON knowledgebase.document_facets FOR UPDATE TO authenticated
USING (knowledgebase.can_write_document(document_id))
WITH CHECK (knowledgebase.can_write_document(document_id));

DROP POLICY IF EXISTS "document_facets_delete_scoped" ON knowledgebase.document_facets;
CREATE POLICY "document_facets_delete_scoped"
ON knowledgebase.document_facets FOR DELETE TO authenticated
USING (knowledgebase.can_write_document(document_id));

-- Ingestion Runs: authenticated users strictly manage their own runs
DROP POLICY IF EXISTS "ingestion_runs_scoped" ON knowledgebase.ingestion_runs;
CREATE POLICY "ingestion_runs_scoped"
ON knowledgebase.ingestion_runs FOR ALL TO authenticated
USING (user_id = auth.uid())
WITH CHECK (user_id = auth.uid());
