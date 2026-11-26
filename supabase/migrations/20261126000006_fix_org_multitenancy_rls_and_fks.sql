-- ============================================================================
-- Migration: Fix Org-Level Multitenancy FKs, Row-Helper Fail-Closed RLS & Scoped Global Hook
-- 1. Drop erroneous auth.users(id) foreign keys on chunks.tenant_id and
--    access_tokens.tenant_id so organization UUIDs from supabase-multitenancy
--    can be stored cleanly alongside documents.tenant_id.
-- 2. Introduce knowledgebase.can_read_document_row() & can_write_document_row()
--    to evaluate document RLS directly from row fields without extra self-SELECTs.
-- 3. Support shared project/scope corpus access for tenant documents across both
--    permission key schemes ('knowledgebase.read'/'documents.read' and
--    'knowledgebase.ingest'/'documents.write'), passing NULL instead of ARRAY[NULL]
--    when p_scope_id IS NULL.
-- 4. Use exact to_regprocedure(...) checks and fail strictly closed (RETURN FALSE)
--    on exceptions whenever supabase-multitenancy is installed.
-- 5. Support optional api.can_read_global_scope(uuid) for entitlement-gated
--    platform/catalog global scopes (tenant_id IS NULL AND scope_id IS NOT NULL).
-- ============================================================================

SET search_path = pg_catalog, public, extensions, knowledgebase;

DO $$
DECLARE
    v_con RECORD;
BEGIN
    FOR v_con IN
        SELECT conname, conrelid::regclass AS tbl
        FROM pg_constraint
        WHERE contype = 'f'
          AND conrelid IN ('knowledgebase.chunks'::regclass, 'knowledgebase.access_tokens'::regclass)
          AND confrelid = 'auth.users'::regclass
          AND pg_get_constraintdef(oid) LIKE '%(tenant_id)%'
    LOOP
        EXECUTE format('ALTER TABLE %s DROP CONSTRAINT IF EXISTS %I', v_con.tbl, v_con.conname);
    END LOOP;
END $$;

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
    v_role := COALESCE(current_setting('request.jwt.claim.role', true), 'anon');
    IF v_role = 'service_role' THEN
        RETURN TRUE;
    END IF;

    v_user_id := auth.uid();
    IF v_user_id IS NULL THEN
        RETURN FALSE;
    END IF;

    v_scope_ids := CASE WHEN p_scope_id IS NULL THEN NULL ELSE ARRAY[p_scope_id] END;

    -- System Category Isolation:
    IF p_top_level_category = 'system' THEN
        IF (auth.jwt() -> 'app_metadata' ->> 'is_system_agent')::boolean IS TRUE THEN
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
    v_role := COALESCE(current_setting('request.jwt.claim.role', true), 'anon');
    IF v_role = 'service_role' THEN
        RETURN TRUE;
    END IF;

    v_user_id := auth.uid();
    IF v_user_id IS NULL THEN
        RETURN FALSE;
    END IF;

    IF p_top_level_category = 'system' THEN
        RETURN FALSE;
    END IF;

    v_scope_ids := CASE WHEN p_scope_id IS NULL THEN NULL ELSE ARRAY[p_scope_id] END;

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

        RETURN (
            p_owner_id = v_user_id
            OR (p_doc_id IS NOT NULL AND EXISTS (
                SELECT 1 FROM knowledgebase.document_owners do2
                WHERE do2.document_id = p_doc_id AND do2.owner_id = v_user_id
            ))
        );
    END IF;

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

GRANT EXECUTE ON FUNCTION knowledgebase.can_read_document_row(UUID, UUID, UUID, TEXT, UUID) TO authenticated, service_role;
GRANT EXECUTE ON FUNCTION knowledgebase.can_write_document_row(UUID, UUID, UUID, TEXT, UUID) TO authenticated, service_role;
GRANT EXECUTE ON FUNCTION knowledgebase.can_insert_document(UUID, UUID, UUID, TEXT) TO authenticated, service_role;
GRANT EXECUTE ON FUNCTION knowledgebase.can_read_document(UUID) TO authenticated, service_role;
GRANT EXECUTE ON FUNCTION knowledgebase.can_write_document(UUID) TO authenticated, service_role;

DROP POLICY IF EXISTS "documents_select_scoped" ON knowledgebase.documents;
CREATE POLICY "documents_select_scoped"
ON knowledgebase.documents FOR SELECT TO authenticated USING (
    knowledgebase.can_read_document_row(tenant_id, scope_id, owner_id, top_level_category, id)
);

DROP POLICY IF EXISTS "documents_insert_scoped" ON knowledgebase.documents;
CREATE POLICY "documents_insert_scoped"
ON knowledgebase.documents FOR INSERT TO authenticated WITH CHECK (
    knowledgebase.can_insert_document(tenant_id, scope_id, owner_id, top_level_category)
);

DROP POLICY IF EXISTS "documents_update_scoped" ON knowledgebase.documents;
CREATE POLICY "documents_update_scoped"
ON knowledgebase.documents FOR UPDATE TO authenticated
USING (knowledgebase.can_write_document_row(tenant_id, scope_id, owner_id, top_level_category, id))
WITH CHECK (knowledgebase.can_write_document_row(tenant_id, scope_id, owner_id, top_level_category, id));

DROP POLICY IF EXISTS "documents_delete_scoped" ON knowledgebase.documents;
CREATE POLICY "documents_delete_scoped"
ON knowledgebase.documents FOR DELETE TO authenticated
USING (knowledgebase.can_write_document_row(tenant_id, scope_id, owner_id, top_level_category, id));
