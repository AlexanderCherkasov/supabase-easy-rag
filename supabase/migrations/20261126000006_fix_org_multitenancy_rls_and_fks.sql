-- ============================================================================
-- Migration: Fix Org-Level Multitenancy FKs, Fail-Closed RLS & Scoped Global Hook
-- 1. Drop erroneous auth.users(id) foreign keys on chunks.tenant_id and
--    access_tokens.tenant_id so organization UUIDs from supabase-multitenancy
--    can be stored cleanly alongside documents.tenant_id.
-- 2. Use api.has_access(uuid, text, uuid[], text) for system-category RBAC checks.
-- 3. Use exact to_regprocedure('api.access_level(uuid, text, uuid[])') and fail
--    closed (RETURN FALSE) on exceptions when supabase-multitenancy is installed.
-- 4. Support optional api.can_read_global_scope(uuid) for entitlement-gated
--    platform/catalog global scopes (tenant_id IS NULL AND scope_id IS NOT NULL).
-- ============================================================================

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

CREATE OR REPLACE FUNCTION knowledgebase.can_read_document(p_doc_id UUID)
RETURNS BOOLEAN
LANGUAGE plpgsql
STABLE
SECURITY DEFINER
SET search_path = pg_catalog, public, extensions, knowledgebase
AS $$
DECLARE
    v_doc RECORD;
    v_role TEXT;
    v_user_id UUID;
    v_has_access BOOLEAN;
BEGIN
    v_role := COALESCE(current_setting('request.jwt.claim.role', true), 'anon');
    IF v_role = 'service_role' THEN
        RETURN TRUE;
    END IF;

    v_user_id := auth.uid();

    SELECT id, tenant_id, scope_id, owner_id, top_level_category
    INTO v_doc
    FROM knowledgebase.documents
    WHERE id = p_doc_id;

    IF NOT FOUND THEN
        RETURN FALSE;
    END IF;

    -- System Category Isolation:
    IF v_doc.top_level_category = 'system' THEN
        IF (auth.jwt() -> 'app_metadata' ->> 'is_system_agent')::boolean IS TRUE THEN
            RETURN TRUE;
        END IF;
        IF to_regprocedure('api.has_access(uuid, text, uuid[], text)') IS NOT NULL AND v_doc.tenant_id IS NOT NULL THEN
            BEGIN
                EXECUTE 'SELECT api.has_access($1, $2, ARRAY[$3], ''own'')'
                INTO v_has_access
                USING v_doc.tenant_id, 'knowledgebase.system.read', v_doc.scope_id;
                IF v_has_access IS TRUE THEN
                    RETURN TRUE;
                END IF;
            EXCEPTION WHEN OTHERS THEN
                RETURN FALSE;
            END;
        END IF;
        RETURN FALSE;
    END IF;

    -- Global Scope (tenant_id IS NULL):
    IF v_doc.tenant_id IS NULL THEN
        IF v_doc.scope_id IS NOT NULL AND to_regprocedure('api.can_read_global_scope(uuid)') IS NOT NULL THEN
            BEGIN
                EXECUTE 'SELECT api.can_read_global_scope($1)'
                INTO v_has_access
                USING v_doc.scope_id;
                RETURN COALESCE(v_has_access, FALSE);
            EXCEPTION WHEN OTHERS THEN
                RETURN FALSE;
            END;
        END IF;

        RETURN (
            v_doc.owner_id IS NULL
            OR v_doc.owner_id = v_user_id
            OR EXISTS (
                SELECT 1 FROM knowledgebase.document_owners do2
                WHERE do2.document_id = v_doc.id AND do2.owner_id = v_user_id
            )
        );
    END IF;

    -- Tenant Scope with supabase-multitenancy (fail-closed on error):
    IF to_regprocedure('api.access_level(uuid, text, uuid[])') IS NOT NULL THEN
        BEGIN
            EXECUTE 'SELECT api.access_level($1, $2, ARRAY[$3])'
            INTO v_role
            USING v_doc.tenant_id, 'knowledgebase.read', v_doc.scope_id;

            IF v_role = 'all' THEN
                RETURN TRUE;
            ELSIF v_role = 'own' THEN
                RETURN (
                    v_doc.owner_id = v_user_id
                    OR v_doc.owner_id IS NULL
                    OR EXISTS (
                        SELECT 1 FROM knowledgebase.document_owners do2
                        WHERE do2.document_id = v_doc.id AND do2.owner_id = v_user_id
                    )
                );
            ELSE
                RETURN FALSE;
            END IF;
        EXCEPTION WHEN OTHERS THEN
            RETURN FALSE;
        END;
    END IF;

    -- Fallback when supabase-multitenancy is not installed
    RETURN (
        v_doc.owner_id IS NULL
        OR v_doc.owner_id = v_user_id
        OR EXISTS (
            SELECT 1 FROM knowledgebase.document_owners do2
            WHERE do2.document_id = v_doc.id AND do2.owner_id = v_user_id
        )
    );
END;
$$;

CREATE OR REPLACE FUNCTION knowledgebase.can_write_document(p_doc_id UUID)
RETURNS BOOLEAN
LANGUAGE plpgsql
STABLE
SECURITY DEFINER
SET search_path = pg_catalog, public, extensions, knowledgebase
AS $$
DECLARE
    v_doc RECORD;
    v_role TEXT;
    v_user_id UUID;
    v_level TEXT;
BEGIN
    v_role := COALESCE(current_setting('request.jwt.claim.role', true), 'anon');
    IF v_role = 'service_role' THEN
        RETURN TRUE;
    END IF;

    v_user_id := auth.uid();
    IF v_user_id IS NULL THEN
        RETURN FALSE;
    END IF;

    SELECT id, tenant_id, scope_id, owner_id, top_level_category
    INTO v_doc
    FROM knowledgebase.documents
    WHERE id = p_doc_id;

    IF NOT FOUND THEN
        RETURN FALSE;
    END IF;

    IF v_doc.top_level_category = 'system' OR v_doc.tenant_id IS NULL THEN
        RETURN FALSE;
    END IF;

    IF to_regprocedure('api.access_level(uuid, text, uuid[])') IS NOT NULL THEN
        BEGIN
            EXECUTE 'SELECT api.access_level($1, $2, ARRAY[$3])'
            INTO v_level
            USING v_doc.tenant_id, 'knowledgebase.ingest', v_doc.scope_id;

            IF v_level = 'all' THEN
                RETURN TRUE;
            ELSIF v_level = 'own' THEN
                RETURN (v_doc.owner_id = v_user_id);
            ELSE
                RETURN FALSE;
            END IF;
        EXCEPTION WHEN OTHERS THEN
            RETURN FALSE;
        END;
    END IF;

    RETURN (
        v_doc.owner_id = v_user_id
        OR EXISTS (
            SELECT 1 FROM knowledgebase.document_owners do2
            WHERE do2.document_id = v_doc.id AND do2.owner_id = v_user_id
        )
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
LANGUAGE plpgsql
STABLE
SECURITY DEFINER
SET search_path = pg_catalog, public, extensions, knowledgebase
AS $$
DECLARE
    v_role TEXT;
    v_user_id UUID;
    v_level TEXT;
BEGIN
    v_role := COALESCE(current_setting('request.jwt.claim.role', true), 'anon');
    IF v_role = 'service_role' THEN
        RETURN TRUE;
    END IF;

    IF p_top_level_category = 'system' THEN
        RETURN FALSE;
    END IF;

    v_user_id := auth.uid();
    IF v_user_id IS NULL THEN
        RETURN FALSE;
    END IF;

    IF p_tenant_id IS NOT NULL THEN
        IF to_regprocedure('api.access_level(uuid, text, uuid[])') IS NOT NULL THEN
            BEGIN
                EXECUTE 'SELECT api.access_level($1, $2, ARRAY[$3])'
                INTO v_level
                USING p_tenant_id, 'knowledgebase.ingest', p_scope_id;

                IF v_level = 'all' THEN
                    RETURN TRUE;
                ELSIF v_level = 'own' THEN
                    RETURN (p_owner_id = v_user_id OR p_owner_id IS NULL);
                ELSE
                    RETURN FALSE;
                END IF;
            EXCEPTION WHEN OTHERS THEN
                RETURN FALSE;
            END;
        END IF;
        RETURN (p_owner_id = v_user_id OR p_owner_id IS NULL);
    ELSE
        RETURN (p_owner_id = v_user_id);
    END IF;
END;
$$;
