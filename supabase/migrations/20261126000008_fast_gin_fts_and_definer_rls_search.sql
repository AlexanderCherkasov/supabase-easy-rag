-- ============================================================================
-- Migration: 20261126000008_fast_gin_fts_and_definer_rls_search.sql
-- 1. GIN fastupdate=off on idx_kb_chunks_fts + flush pending list.
-- 2. build_fts_queries(): relaxed OR limited to top-5 discriminative lexemes.
-- 3. _search_chunks_hybrid_core() (service_role only) + _search_chunks_rls_exec()
--    (SECURITY DEFINER, locked to auth.uid() IS NOT NULL and p_is_rls=TRUE),
--    gated by SECURITY INVOKER search_chunks_hybrid_rls() (unforgeable current_user).
-- 4. Security hardening:
--    - can_read/write_document_row trust Postgres role/session_user, not forgeable
--      request.jwt.claim.role GUC.
--    - p_allowed_categories strictly narrows categories in RLS/Admin/Token modes.
--    - get_navigation_facets filters by tenant_id (with legacy owner_id fallback).
--    - Revoke default PUBLIC/anon EXECUTE on all knowledgebase functions (0 anon RPCs);
--      index DDL RPCs restricted to service_role.
-- ============================================================================

SET search_path = pg_catalog, public, extensions, knowledgebase;

DO $$
BEGIN
    IF to_regclass('knowledgebase.idx_kb_chunks_fts') IS NOT NULL THEN
        ALTER INDEX knowledgebase.idx_kb_chunks_fts SET (fastupdate = off);
        PERFORM gin_clean_pending_list('knowledgebase.idx_kb_chunks_fts'::regclass);
    END IF;
END;
$$;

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
    v_role := COALESCE(NULLIF(current_setting('role', true), 'none'), session_user);
    IF v_role IN ('postgres', 'supabase_admin', 'service_role') THEN
        RETURN TRUE;
    END IF;

    v_user_id := auth.uid();
    IF v_user_id IS NULL THEN
        RETURN FALSE;
    END IF;

    v_scope_ids := CASE WHEN p_scope_id IS NULL THEN NULL ELSE ARRAY[p_scope_id] END;

    -- System Category Isolation:
    -- System documents are restricted to service_role, explicit system claim, or RBAC permission.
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
        -- Scoped global/platform documents (e.g. licensed catalog templates) may delegate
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
    -- Project/Scope document access: all readers and editors assigned to a scope share the corpus.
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
    v_role := COALESCE(NULLIF(current_setting('role', true), 'none'), session_user);
    IF v_role IN ('postgres', 'supabase_admin', 'service_role') THEN
        RETURN TRUE;
    END IF;

    v_user_id := auth.uid();
    IF v_user_id IS NULL THEN
        RETURN FALSE;
    END IF;

    -- Regular users cannot modify system category documents
    IF p_top_level_category = 'system' THEN
        RETURN FALSE;
    END IF;

    v_scope_ids := CASE WHEN p_scope_id IS NULL THEN NULL ELSE ARRAY[p_scope_id] END;

    -- Tenant Scope with supabase-multitenancy (strictly fail-closed on error):
    -- Project/Scope document access: editors in the same scope share corpus write access.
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
    -- In multitenant environments, global documents are read-only for regular users.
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

-- Helper: Build strict (AND) + relaxed (OR / BM25-like, filtered of 1-2 char noise) bilingual FTS tsqueries
CREATE OR REPLACE FUNCTION knowledgebase.build_fts_queries(
    p_query TEXT,
    p_fts_config TEXT DEFAULT 'english'
)
RETURNS TABLE (
    strict_query tsquery,
    relaxed_query tsquery
)
LANGUAGE plpgsql
IMMUTABLE
SET search_path = pg_catalog, public, extensions, knowledgebase
AS $$
DECLARE
    v_regconfig regconfig;
    v_strict tsquery;
    v_plain tsquery;
    v_relaxed tsquery;
    v_ru_strict tsquery;
    v_ru_plain tsquery;
    v_ru_relaxed tsquery;
    v_or_text TEXT;
    v_filtered_tokens TEXT[];
BEGIN
    IF p_query IS NULL OR btrim(p_query) = '' THEN
        strict_query := NULL;
        relaxed_query := NULL;
        RETURN NEXT;
        RETURN;
    END IF;

    BEGIN
        v_regconfig := COALESCE(NULLIF(btrim(p_fts_config), ''), 'english')::regconfig;
    EXCEPTION WHEN OTHERS THEN
        v_regconfig := 'simple'::regconfig;
    END;

    v_strict := websearch_to_tsquery(v_regconfig, p_query);
    IF v_strict IS NULL OR length(v_strict::text) = 0 THEN
        v_strict := plainto_tsquery(v_regconfig, p_query);
    END IF;
    IF v_strict IS NULL OR length(v_strict::text) = 0 THEN
        v_strict := plainto_tsquery('simple'::regconfig, p_query);
    END IF;

    v_plain := plainto_tsquery(v_regconfig, p_query);
    IF v_plain IS NULL OR length(v_plain::text) = 0 THEN
        v_plain := plainto_tsquery('simple'::regconfig, p_query);
    END IF;

    -- Keep top-5 longest (most discriminative) non-numeric lexemes for relaxed OR fallback
    -- so GIN Bitmap Index Scan stays selective and common short words cannot hijack RRF.
    SELECT ARRAY_AGG(tok)
    INTO v_filtered_tokens
    FROM (
        SELECT DISTINCT tok, length(btrim(tok, '''')) AS tok_len
        FROM unnest(string_to_array(COALESCE(v_plain::text, ''), ' & ')) AS tok
        WHERE length(btrim(tok, '''')) >= 4
          AND btrim(tok, '''') !~ '^[0-9]+$'
        ORDER BY tok_len DESC, tok ASC
        LIMIT 5
    ) t;

    IF v_filtered_tokens IS NULL OR array_length(v_filtered_tokens, 1) IS NULL THEN
        SELECT ARRAY_AGG(tok)
        INTO v_filtered_tokens
        FROM (
            SELECT DISTINCT tok, length(btrim(tok, '''')) AS tok_len
            FROM unnest(string_to_array(COALESCE(v_plain::text, ''), ' & ')) AS tok
            WHERE length(btrim(tok, '''')) >= 3
              AND btrim(tok, '''') !~ '^[0-9]+$'
            ORDER BY tok_len DESC, tok ASC
            LIMIT 5
        ) t;
    END IF;

    IF v_filtered_tokens IS NOT NULL AND array_length(v_filtered_tokens, 1) > 0 THEN
        v_or_text := array_to_string(v_filtered_tokens, ' | ');
        v_relaxed := v_or_text::tsquery;
    ELSE
        v_or_text := NULLIF(replace(COALESCE(v_plain::text, ''), ' & ', ' | '), '');
        v_relaxed := CASE WHEN v_or_text IS NOT NULL THEN v_or_text::tsquery ELSE v_strict END;
    END IF;

    -- Bilingual Cyrillic auto-support when default config is non-Russian
    IF v_regconfig <> 'russian'::regconfig AND p_query ~ '[А-Яа-яЁё]' THEN
        v_ru_strict := websearch_to_tsquery('russian'::regconfig, p_query);
        v_ru_plain := plainto_tsquery('russian'::regconfig, p_query);

        SELECT ARRAY_AGG(tok)
        INTO v_filtered_tokens
        FROM (
            SELECT DISTINCT tok, length(btrim(tok, '''')) AS tok_len
            FROM unnest(string_to_array(COALESCE(v_ru_plain::text, ''), ' & ')) AS tok
            WHERE length(btrim(tok, '''')) >= 4
              AND btrim(tok, '''') !~ '^[0-9]+$'
            ORDER BY tok_len DESC, tok ASC
            LIMIT 5
        ) t;

        IF v_filtered_tokens IS NOT NULL AND array_length(v_filtered_tokens, 1) > 0 THEN
            v_ru_relaxed := array_to_string(v_filtered_tokens, ' | ')::tsquery;
        END IF;

        IF v_ru_strict IS NOT NULL AND length(v_ru_strict::text) > 0 THEN
            v_strict := CASE WHEN v_strict IS NOT NULL AND length(v_strict::text) > 0 THEN v_strict || v_ru_strict ELSE v_ru_strict END;
        END IF;
        IF v_ru_relaxed IS NOT NULL AND length(v_ru_relaxed::text) > 0 THEN
            v_relaxed := CASE WHEN v_relaxed IS NOT NULL AND length(v_relaxed::text) > 0 THEN v_relaxed || v_ru_relaxed ELSE v_ru_relaxed END;
        END IF;
    END IF;

    strict_query := v_strict;
    relaxed_query := COALESCE(v_relaxed, v_strict);
    RETURN NEXT;
END;
$$;

GRANT EXECUTE ON FUNCTION knowledgebase.build_fts_queries(TEXT, TEXT) TO authenticated, service_role, anon;

-- ============================================================================
-- 3. Hybrid Search Core + Public RPCs (HNSW Cast + Fast GIN FTS + Cached ACL)
-- ============================================================================
CREATE OR REPLACE FUNCTION knowledgebase._search_chunks_hybrid_core(
    p_query TEXT,
    p_query_embedding VECTOR,
    p_match_count INT,
    p_facet_keys TEXT[],
    p_candidate_count INT,
    p_rrf_k INT,
    p_vector_weight DOUBLE PRECISION,
    p_text_weight DOUBLE PRECISION,
    p_fts_config TEXT,
    p_min_vector_similarity DOUBLE PRECISION,
    p_ef_search INT,
    p_tenant_id UUID,
    p_scope_id UUID,
    p_include_global BOOLEAN,
    p_allowed_categories TEXT[],
    p_model_name TEXT,
    p_token_id UUID,
    p_token_tenant_id UUID,
    p_token_categories TEXT[],
    p_is_rls BOOLEAN
)
RETURNS TABLE (
    chunk_id UUID,
    document_id UUID,
    document_title TEXT,
    section_title TEXT,
    chunk_text TEXT,
    facet_path TEXT,
    metadata JSONB,
    vector_score DOUBLE PRECISION,
    text_score REAL,
    hybrid_score DOUBLE PRECISION,
    vector_rank INT,
    text_rank INT
)
LANGUAGE plpgsql
SECURITY DEFINER
SET search_path = pg_catalog, public, extensions, knowledgebase
AS $$
DECLARE
    v_tsquery_strict tsquery;
    v_tsquery_or tsquery;
    v_candidate_count INT;
    v_rrf_k INT;
    v_vector_weight DOUBLE PRECISION;
    v_text_weight DOUBLE PRECISION;
    v_query_dim INT;
    v_limit INT;
    v_vec_cte TEXT;
    v_fts_ctes TEXT;
    v_sql TEXT;
BEGIN

    IF p_query_embedding IS NULL AND (p_query IS NULL OR btrim(p_query) = '') THEN
        RAISE EXCEPTION 'Query text or query embedding is required';
    END IF;

    IF p_query_embedding IS NOT NULL THEN
        v_query_dim := vector_dims(p_query_embedding);
    END IF;

    v_limit := GREATEST(COALESCE(p_match_count, 5), 1);
    v_candidate_count := LEAST(COALESCE(p_candidate_count, GREATEST(v_limit * 10, 50)), 500);
    v_rrf_k := GREATEST(COALESCE(p_rrf_k, 60), 1);
    v_vector_weight := GREATEST(COALESCE(p_vector_weight, 1.0), 0.0);
    v_text_weight := GREATEST(COALESCE(p_text_weight, 1.0), 0.0);

    BEGIN
        PERFORM set_config('hnsw.iterative_scan', 'relaxed_order', true);
        PERFORM set_config('hnsw.ef_search', GREATEST(COALESCE(p_ef_search, v_candidate_count * 2), 40)::text, true);
    EXCEPTION WHEN OTHERS THEN
        NULL;
    END;

    IF p_query IS NOT NULL AND btrim(p_query) <> '' THEN
        SELECT q.strict_query, q.relaxed_query
        INTO v_tsquery_strict, v_tsquery_or
        FROM knowledgebase.build_fts_queries(p_query, p_fts_config) q;
    END IF;

    IF v_query_dim IS NOT NULL THEN
        v_vec_cte := format($v$
            SELECT
                c.id AS chunk_id,
                (1 - ((c.embedding::vector(%1$s)) <=> ($1::vector(%1$s))))::DOUBLE PRECISION AS vector_similarity,
                ROW_NUMBER() OVER (ORDER BY (c.embedding::vector(%1$s)) <=> ($1::vector(%1$s))) AS vector_rank
            FROM knowledgebase.chunks c
            WHERE c.embedding IS NOT NULL
              AND vector_dims(c.embedding) = %1$s
              AND c.document_id IN (SELECT id FROM authorized_docs)
              AND ($2 IS NULL OR (c.metadata ->> 'model') = $2)
              AND ($3 IS NULL OR (1 - ((c.embedding::vector(%1$s)) <=> ($1::vector(%1$s)))) >= $3)
            ORDER BY (c.embedding::vector(%1$s)) <=> ($1::vector(%1$s))
            LIMIT $4
        $v$, v_query_dim);
    ELSE
        v_vec_cte := 'SELECT NULL::UUID AS chunk_id, NULL::DOUBLE PRECISION AS vector_similarity, NULL::BIGINT AS vector_rank WHERE FALSE';
    END IF;

    IF v_tsquery_strict IS NOT NULL OR v_tsquery_or IS NOT NULL THEN
        v_fts_ctes := $f$
        fts_strict AS MATERIALIZED (
            SELECT
                c.id AS chunk_id,
                (2.0 * ts_rank_cd(c.search_vector, $5, 32))::REAL AS fts_score,
                TRUE AS is_strict
            FROM knowledgebase.chunks c
            WHERE $5 IS NOT NULL
              AND c.search_vector @@ $5
              AND c.document_id IN (SELECT id FROM authorized_docs)
            ORDER BY ts_rank_cd(c.search_vector, $5, 32) DESC, c.id ASC
            LIMIT $4
        ),
        fts_scored AS (
            SELECT chunk_id, fts_score, is_strict FROM fts_strict
            UNION ALL
            SELECT
                c.id AS chunk_id,
                ts_rank_cd(c.search_vector, $6, 32)::REAL AS fts_score,
                FALSE AS is_strict
            FROM knowledgebase.chunks c
            WHERE NOT EXISTS (SELECT 1 FROM fts_strict)
              AND $6 IS NOT NULL
              AND c.search_vector @@ $6
              AND c.document_id IN (SELECT id FROM authorized_docs)
        ),
        fts_candidates AS (
            SELECT
                fs.chunk_id,
                fs.fts_score,
                fs.is_strict,
                ROW_NUMBER() OVER (ORDER BY fs.fts_score DESC, fs.chunk_id ASC) AS text_rank
            FROM fts_scored fs
            ORDER BY fs.fts_score DESC, fs.chunk_id ASC
            LIMIT $4
        )
        $f$;
    ELSE
        v_fts_ctes := $f$
        fts_candidates AS (
            SELECT NULL::UUID AS chunk_id, NULL::REAL AS fts_score, FALSE AS is_strict, NULL::BIGINT AS text_rank WHERE FALSE
        )
        $f$;
    END IF;

    v_sql := format($q$
        WITH rls_acl_groups AS MATERIALIZED (
            SELECT
                g.tenant_id,
                g.scope_id,
                g.owner_id,
                g.top_level_category,
                knowledgebase.can_read_document_row(
                    g.tenant_id, g.scope_id, g.owner_id, g.top_level_category, NULL::uuid
                ) AS group_allowed
            FROM (
                SELECT DISTINCT d.tenant_id, d.scope_id, d.owner_id, d.top_level_category
                FROM knowledgebase.documents d
                WHERE $12
                  AND (
                      ($17 AND d.tenant_id IS NULL)
                      OR (d.tenant_id IS NOT NULL
                          AND ($15 IS NULL OR d.tenant_id = $15)
                          AND ($16 IS NULL OR d.scope_id = $16))
                  )
            ) g
        ),
        authorized_docs AS MATERIALIZED (
            SELECT d.id, d.title
            FROM knowledgebase.documents d
            LEFT JOIN rls_acl_groups ag
              ON $12
             AND ag.tenant_id IS NOT DISTINCT FROM d.tenant_id
             AND ag.scope_id IS NOT DISTINCT FROM d.scope_id
             AND ag.owner_id IS NOT DISTINCT FROM d.owner_id
             AND ag.top_level_category IS NOT DISTINCT FROM d.top_level_category
            WHERE (
                ($10 IS NOT NULL
                    AND ($11 IS NULL OR d.top_level_category = ANY($11))
                    AND ($13 IS NULL OR d.top_level_category = ANY($13)))
                OR ($10 IS NULL AND (
                    ($13 IS NOT NULL AND d.top_level_category = ANY($13))
                    OR ($13 IS NULL AND d.top_level_category IS DISTINCT FROM 'system')
                ))
            )
            AND (
                ($10 IS NULL AND NOT $12 AND (
                    ($17 AND d.tenant_id IS NULL)
                    OR (d.tenant_id IS NOT NULL
                        AND ($15 IS NULL OR d.tenant_id = $15)
                        AND ($16 IS NULL OR d.scope_id = $16))
                ))
                OR ($10 IS NOT NULL AND (
                    ($14 IS NULL AND ($15 IS NULL OR d.tenant_id = $15))
                    OR ($14 IS NOT NULL AND d.tenant_id = $14)
                ))
                OR ($12 AND (
                    (
                        ($17 AND d.tenant_id IS NULL)
                        OR (d.tenant_id IS NOT NULL
                            AND ($15 IS NULL OR d.tenant_id = $15)
                            AND ($16 IS NULL OR d.scope_id = $16))
                    )
                    AND (
                        COALESCE(ag.group_allowed, FALSE)
                        OR (
                            EXISTS (
                                SELECT 1
                                FROM knowledgebase.document_owners do2
                                WHERE do2.document_id = d.id AND do2.owner_id = auth.uid()
                            )
                            AND knowledgebase.can_read_document_row(
                                d.tenant_id, d.scope_id, d.owner_id, d.top_level_category, d.id
                            )
                        )
                    )
                ))
            )
            AND (
                $18 IS NULL
                OR EXISTS (
                    SELECT 1
                    FROM knowledgebase.document_facets df
                    JOIN knowledgebase.facets f ON f.id = df.facet_id
                    WHERE df.document_id = d.id AND f.facet_key = ANY($18)
                )
            )
        ),
        vector_candidates AS (
            %s
        ),
        %s,
        fused AS (
            SELECT
                COALESCE(vc.chunk_id, fc.chunk_id) AS chunk_id,
                vc.vector_similarity,
                fc.fts_score AS text_score,
                vc.vector_rank::INT AS vector_rank,
                fc.text_rank::INT AS text_rank,
                (
                    (CASE WHEN vc.vector_rank IS NOT NULL THEN ($7 / ($9 + vc.vector_rank)) ELSE 0.0 END)
                    +
                    (CASE
                        WHEN fc.text_rank IS NOT NULL AND fc.is_strict THEN ($8 / ($9 + fc.text_rank))
                        WHEN fc.text_rank IS NOT NULL THEN (($8 * 0.15) / ($9 + fc.text_rank))
                        ELSE 0.0
                    END)
                )::DOUBLE PRECISION AS rrf_score
            FROM vector_candidates vc
            FULL OUTER JOIN fts_candidates fc ON vc.chunk_id = fc.chunk_id
        ),
        top_candidates AS (
            SELECT *
            FROM fused
            ORDER BY rrf_score DESC
            LIMIT $19
        )
        SELECT
            c.id AS chunk_id,
            ad.id AS document_id,
            ad.title AS document_title,
            ds.heading AS section_title,
            c.content AS chunk_text,
            c.metadata ->> 'facet_path' AS facet_path,
            c.metadata AS metadata,
            tc.vector_similarity AS vector_score,
            tc.text_score AS text_score,
            tc.rrf_score AS hybrid_score,
            tc.vector_rank,
            tc.text_rank
        FROM top_candidates tc
        JOIN knowledgebase.chunks c ON c.id = tc.chunk_id
        JOIN authorized_docs ad ON ad.id = c.document_id
        LEFT JOIN knowledgebase.document_sections ds ON ds.id = c.section_id
        ORDER BY tc.rrf_score DESC, ad.title ASC
    $q$, v_vec_cte, v_fts_ctes);

    RETURN QUERY EXECUTE v_sql
    USING p_query_embedding, p_model_name, p_min_vector_similarity, v_candidate_count,
          v_tsquery_strict, v_tsquery_or, v_vector_weight, v_text_weight, v_rrf_k,
          p_token_id, p_token_categories, p_is_rls, p_allowed_categories,
          p_token_tenant_id, p_tenant_id, p_scope_id, p_include_global, p_facet_keys, v_limit;
END;
$$;

-- Hardened RLS-enforced executor: always checks auth.uid() and locks p_is_rls = TRUE
CREATE OR REPLACE FUNCTION knowledgebase._search_chunks_rls_exec(
    p_query TEXT,
    p_query_embedding VECTOR,
    p_match_count INT,
    p_facet_keys TEXT[],
    p_candidate_count INT,
    p_rrf_k INT,
    p_vector_weight DOUBLE PRECISION,
    p_text_weight DOUBLE PRECISION,
    p_fts_config TEXT,
    p_min_vector_similarity DOUBLE PRECISION,
    p_ef_search INT,
    p_tenant_id UUID,
    p_scope_id UUID,
    p_include_global BOOLEAN,
    p_allowed_categories TEXT[],
    p_model_name TEXT
)
RETURNS TABLE (
    chunk_id UUID,
    document_id UUID,
    document_title TEXT,
    section_title TEXT,
    chunk_text TEXT,
    facet_path TEXT,
    metadata JSONB,
    vector_score DOUBLE PRECISION,
    text_score REAL,
    hybrid_score DOUBLE PRECISION,
    vector_rank INT,
    text_rank INT
)
LANGUAGE plpgsql
SECURITY DEFINER
SET search_path = pg_catalog, public, extensions, knowledgebase
AS $$
BEGIN
    IF auth.uid() IS NULL THEN
        RETURN;
    END IF;

    RETURN QUERY
    SELECT *
    FROM knowledgebase._search_chunks_hybrid_core(
        p_query => p_query,
        p_query_embedding => p_query_embedding,
        p_match_count => p_match_count,
        p_facet_keys => p_facet_keys,
        p_candidate_count => p_candidate_count,
        p_rrf_k => p_rrf_k,
        p_vector_weight => p_vector_weight,
        p_text_weight => p_text_weight,
        p_fts_config => p_fts_config,
        p_min_vector_similarity => p_min_vector_similarity,
        p_ef_search => p_ef_search,
        p_tenant_id => p_tenant_id,
        p_scope_id => p_scope_id,
        p_include_global => p_include_global,
        p_allowed_categories => p_allowed_categories,
        p_model_name => p_model_name,
        p_token_id => NULL,
        p_token_tenant_id => NULL,
        p_token_categories => NULL,
        p_is_rls => TRUE
    );
END;
$$;

CREATE OR REPLACE FUNCTION knowledgebase.search_chunks_hybrid(
    p_kb_token TEXT,
    p_query TEXT,
    p_query_embedding VECTOR,
    p_match_count INT DEFAULT 5,
    p_facet_keys TEXT[] DEFAULT NULL,
    p_candidate_count INT DEFAULT NULL,
    p_rrf_k INT DEFAULT 60,
    p_vector_weight DOUBLE PRECISION DEFAULT 1.0,
    p_text_weight DOUBLE PRECISION DEFAULT 1.0,
    p_fts_config TEXT DEFAULT 'english',
    p_min_vector_similarity DOUBLE PRECISION DEFAULT NULL,
    p_ef_search INT DEFAULT NULL,
    p_tenant_id UUID DEFAULT NULL,
    p_scope_id UUID DEFAULT NULL,
    p_include_global BOOLEAN DEFAULT TRUE,
    p_allowed_categories TEXT[] DEFAULT NULL,
    p_model_name TEXT DEFAULT NULL
)
RETURNS TABLE (
    chunk_id UUID,
    document_id UUID,
    document_title TEXT,
    section_title TEXT,
    chunk_text TEXT,
    facet_path TEXT,
    metadata JSONB,
    vector_score DOUBLE PRECISION,
    text_score REAL,
    hybrid_score DOUBLE PRECISION,
    vector_rank INT,
    text_rank INT
)
LANGUAGE plpgsql
SECURITY DEFINER
SET search_path = pg_catalog, public, extensions, knowledgebase
AS $$
DECLARE
    v_token_id UUID;
    v_tenant_id UUID;
    v_token_meta JSONB;
    v_token_categories TEXT[];
    v_is_rls BOOLEAN;
BEGIN
    v_token_id := knowledgebase.assert_retrieval_access(p_kb_token);
    v_is_rls := (v_token_id IS NULL AND knowledgebase.is_rls_authenticated());

    IF v_token_id IS NOT NULL THEN
        SELECT t.tenant_id, t.metadata INTO v_tenant_id, v_token_meta
        FROM knowledgebase.access_tokens t WHERE t.id = v_token_id;

        IF v_token_meta ? 'allowed_categories' THEN
            SELECT ARRAY(SELECT jsonb_array_elements_text(v_token_meta -> 'allowed_categories'))
            INTO v_token_categories;
        END IF;
    END IF;

    RETURN QUERY
    SELECT *
    FROM knowledgebase._search_chunks_hybrid_core(
        p_query => p_query,
        p_query_embedding => p_query_embedding,
        p_match_count => p_match_count,
        p_facet_keys => p_facet_keys,
        p_candidate_count => p_candidate_count,
        p_rrf_k => p_rrf_k,
        p_vector_weight => p_vector_weight,
        p_text_weight => p_text_weight,
        p_fts_config => p_fts_config,
        p_min_vector_similarity => p_min_vector_similarity,
        p_ef_search => p_ef_search,
        p_tenant_id => p_tenant_id,
        p_scope_id => p_scope_id,
        p_include_global => p_include_global,
        p_allowed_categories => p_allowed_categories,
        p_model_name => p_model_name,
        p_token_id => v_token_id,
        p_token_tenant_id => v_tenant_id,
        p_token_categories => v_token_categories,
        p_is_rls => v_is_rls
    );
END;
$$;

-- 3.4 Hybrid Search RLS-only RPC (SECURITY INVOKER gate -> SECURITY DEFINER executor)
-- Evaluating current_user in SECURITY INVOKER prevents role spoofing and stops
-- anon / unauthenticated callers fail-closed, while _search_chunks_rls_exec runs
-- SECURITY DEFINER with cached rls_acl_groups to unblock GIN Bitmap Index Scans.
CREATE OR REPLACE FUNCTION knowledgebase.search_chunks_hybrid_rls(
    p_query TEXT,
    p_query_embedding VECTOR,
    p_match_count INT DEFAULT 5,
    p_facet_keys TEXT[] DEFAULT NULL,
    p_candidate_count INT DEFAULT NULL,
    p_rrf_k INT DEFAULT 60,
    p_vector_weight DOUBLE PRECISION DEFAULT 1.0,
    p_text_weight DOUBLE PRECISION DEFAULT 1.0,
    p_fts_config TEXT DEFAULT 'english',
    p_min_vector_similarity DOUBLE PRECISION DEFAULT NULL,
    p_ef_search INT DEFAULT NULL,
    p_tenant_id UUID DEFAULT NULL,
    p_scope_id UUID DEFAULT NULL,
    p_include_global BOOLEAN DEFAULT TRUE,
    p_allowed_categories TEXT[] DEFAULT NULL,
    p_model_name TEXT DEFAULT NULL
)
RETURNS TABLE (
    chunk_id UUID,
    document_id UUID,
    document_title TEXT,
    section_title TEXT,
    chunk_text TEXT,
    facet_path TEXT,
    metadata JSONB,
    vector_score DOUBLE PRECISION,
    text_score REAL,
    hybrid_score DOUBLE PRECISION,
    vector_rank INT,
    text_rank INT
)
LANGUAGE plpgsql
SECURITY INVOKER
SET search_path = pg_catalog, public, extensions, knowledgebase
AS $$
BEGIN
    IF p_query_embedding IS NULL AND (p_query IS NULL OR btrim(p_query) = '') THEN
        RAISE EXCEPTION 'Query text or query embedding is required';
    END IF;

    IF auth.uid() IS NOT NULL THEN
        RETURN QUERY
        SELECT *
        FROM knowledgebase._search_chunks_rls_exec(
            p_query, p_query_embedding, p_match_count, p_facet_keys, p_candidate_count,
            p_rrf_k, p_vector_weight, p_text_weight, p_fts_config, p_min_vector_similarity,
            p_ef_search, p_tenant_id, p_scope_id, p_include_global, p_allowed_categories, p_model_name
        );
        RETURN;
    END IF;

    -- Only true privileged Postgres roles (unforgeable current_user in SECURITY INVOKER)
    -- can bypass RLS when auth.uid() IS NULL; anon and tokenless authenticated get 0 rows.
    IF current_user IN ('postgres', 'supabase_admin', 'service_role') THEN
        RETURN QUERY
        SELECT *
        FROM knowledgebase._search_chunks_hybrid_core(
            p_query => p_query,
            p_query_embedding => p_query_embedding,
            p_match_count => p_match_count,
            p_facet_keys => p_facet_keys,
            p_candidate_count => p_candidate_count,
            p_rrf_k => p_rrf_k,
            p_vector_weight => p_vector_weight,
            p_text_weight => p_text_weight,
            p_fts_config => p_fts_config,
            p_min_vector_similarity => p_min_vector_similarity,
            p_ef_search => p_ef_search,
            p_tenant_id => p_tenant_id,
            p_scope_id => p_scope_id,
            p_include_global => p_include_global,
            p_allowed_categories => p_allowed_categories,
            p_model_name => p_model_name,
            p_token_id => NULL,
            p_token_tenant_id => NULL,
            p_token_categories => NULL,
            p_is_rls => FALSE
        );
        RETURN;
    END IF;

    RETURN;
END;
$$;

-- ============================================================================
-- 4. Navigation Facets RPC — token OR RLS
-- ============================================================================
CREATE OR REPLACE FUNCTION knowledgebase.get_navigation_facets(
    p_kb_token TEXT,
    p_facet_type TEXT DEFAULT NULL
)
RETURNS TABLE (
    facet_id UUID,
    facet_type TEXT,
    facet_key TEXT,
    label TEXT,
    parent_facet_id UUID,
    sort_order INT,
    document_count BIGINT
)
LANGUAGE plpgsql
SECURITY DEFINER
SET search_path = pg_catalog, public, extensions, knowledgebase
AS $$
DECLARE
    v_token_id UUID;
    v_tenant_id UUID;
BEGIN
    v_token_id := knowledgebase.assert_retrieval_access(p_kb_token);
    IF v_token_id IS NOT NULL THEN
        SELECT tenant_id INTO v_tenant_id FROM knowledgebase.access_tokens WHERE id = v_token_id;
    END IF;
    RETURN QUERY
    SELECT
        f.id,
        f.facet_type,
        f.facet_key,
        f.label,
        f.parent_facet_id,
        f.sort_order,
        COUNT(d.id) AS document_count
    FROM knowledgebase.facets f
    LEFT JOIN knowledgebase.document_facets df ON df.facet_id = f.id
    LEFT JOIN knowledgebase.documents d
      ON d.id = df.document_id
     AND (v_tenant_id IS NULL OR d.tenant_id = v_tenant_id OR (d.tenant_id IS NULL AND d.owner_id = v_tenant_id))
    WHERE (p_facet_type IS NULL OR f.facet_type = p_facet_type)
    GROUP BY f.id, f.facet_type, f.facet_key, f.label, f.parent_facet_id, f.sort_order
    ORDER BY f.facet_type ASC, f.sort_order ASC, f.label ASC;
END;
$$;

CREATE OR REPLACE FUNCTION knowledgebase.get_navigation_facets_rls(
    p_facet_type TEXT DEFAULT NULL
)
RETURNS TABLE (
    facet_id UUID,
    facet_type TEXT,
    facet_key TEXT,
    label TEXT,
    parent_facet_id UUID,
    sort_order INT,
    document_count BIGINT
)
LANGUAGE plpgsql
SECURITY INVOKER
SET search_path = pg_catalog, public, extensions, knowledgebase
AS $$
BEGIN
    RETURN QUERY
    SELECT f.id, f.facet_type, f.facet_key, f.label, f.parent_facet_id, f.sort_order, COUNT(df.document_id)
    FROM knowledgebase.facets f LEFT JOIN knowledgebase.document_facets df ON df.facet_id = f.id
    WHERE p_facet_type IS NULL OR f.facet_type = p_facet_type
    GROUP BY f.id, f.facet_type, f.facet_key, f.label, f.parent_facet_id, f.sort_order
    ORDER BY f.facet_type ASC, f.sort_order ASC, f.label ASC;
END;
$$;

-- Grants
REVOKE ALL ON FUNCTION knowledgebase.hash_access_token(TEXT) FROM PUBLIC;
REVOKE ALL ON FUNCTION knowledgebase.assert_retrieval_access(TEXT) FROM PUBLIC;
REVOKE ALL ON FUNCTION knowledgebase.is_rls_authenticated() FROM PUBLIC;
GRANT EXECUTE ON FUNCTION knowledgebase.hash_access_token(TEXT) TO service_role;
GRANT EXECUTE ON FUNCTION knowledgebase.assert_retrieval_access(TEXT) TO authenticated, service_role;
GRANT EXECUTE ON FUNCTION knowledgebase.is_rls_authenticated() TO authenticated, service_role;

-- PostgreSQL grants EXECUTE to PUBLIC by default; revoking only from anon is a no-op
-- because anon inherits PUBLIC. Revoke from PUBLIC first, then grant explicitly.
REVOKE EXECUTE ON ALL FUNCTIONS IN SCHEMA knowledgebase FROM PUBLIC, anon;
ALTER DEFAULT PRIVILEGES IN SCHEMA knowledgebase REVOKE EXECUTE ON FUNCTIONS FROM PUBLIC;
GRANT EXECUTE ON ALL FUNCTIONS IN SCHEMA knowledgebase TO authenticated, service_role;
REVOKE EXECUTE ON FUNCTION knowledgebase.ensure_vector_index(INT, UUID, INT, INT) FROM authenticated;
REVOKE EXECUTE ON FUNCTION knowledgebase.drop_vector_index(INT, UUID) FROM authenticated;
REVOKE ALL ON FUNCTION knowledgebase._search_chunks_hybrid_core(
    TEXT, VECTOR, INT, TEXT[], INT, INT, DOUBLE PRECISION, DOUBLE PRECISION, TEXT, DOUBLE PRECISION, INT, UUID, UUID, BOOLEAN, TEXT[], TEXT, UUID, UUID, TEXT[], BOOLEAN
) FROM PUBLIC, anon, authenticated;
GRANT EXECUTE ON FUNCTION knowledgebase._search_chunks_hybrid_core(
    TEXT, VECTOR, INT, TEXT[], INT, INT, DOUBLE PRECISION, DOUBLE PRECISION, TEXT, DOUBLE PRECISION, INT, UUID, UUID, BOOLEAN, TEXT[], TEXT, UUID, UUID, TEXT[], BOOLEAN
) TO service_role;
REVOKE ALL ON FUNCTION knowledgebase._search_chunks_rls_exec(
    TEXT, VECTOR, INT, TEXT[], INT, INT, DOUBLE PRECISION, DOUBLE PRECISION, TEXT, DOUBLE PRECISION, INT, UUID, UUID, BOOLEAN, TEXT[], TEXT
) FROM PUBLIC, anon;
GRANT EXECUTE ON FUNCTION knowledgebase._search_chunks_rls_exec(
    TEXT, VECTOR, INT, TEXT[], INT, INT, DOUBLE PRECISION, DOUBLE PRECISION, TEXT, DOUBLE PRECISION, INT, UUID, UUID, BOOLEAN, TEXT[], TEXT
) TO authenticated, service_role;
