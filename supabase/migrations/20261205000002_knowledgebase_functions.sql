-- ============================================================================
-- Supabase Easy RAG: PostgreSQL RPC Functions (Zero service_role)
-- Supports TWO zero-service_role auth modes:
--   1) End-user RLS via Supabase Auth JWT (auth.uid()) -> *_rls RPCs
--   2) Scoped Static API Tokens (publishable/anon key + p_kb_token) -> *_by_token RPCs
-- Token management is restricted to KB admins (is_kb_admin() via authenticated JWT).
-- Index DDL (ensure_vector_index / drop_vector_index) is DBA-only (postgres / supabase_admin).
-- ============================================================================

-- Helper: check if request is RLS-authenticated (auth.uid() exists)
CREATE OR REPLACE FUNCTION knowledgebase.is_rls_authenticated()
RETURNS BOOLEAN
LANGUAGE sql
STABLE
AS $$
    SELECT auth.uid() IS NOT NULL;
$$;

-- Internal Helper: Hash Access Token (SHA-256 hex)
CREATE OR REPLACE FUNCTION knowledgebase.hash_access_token(p_token TEXT)
RETURNS TEXT
LANGUAGE sql
IMMUTABLE
SET search_path = pg_catalog, public, extensions, knowledgebase
AS $$
    SELECT encode(sha256(p_token::bytea), 'hex');
$$;

-- Internal Helper: Validate static API token, log audit event, return token scope bounds
CREATE OR REPLACE FUNCTION knowledgebase._validate_kb_token(p_kb_token TEXT)
RETURNS TABLE (
    token_id UUID,
    tenant_id UUID,
    scope_id UUID,
    include_global BOOLEAN,
    allowed_categories TEXT[],
    allow_all_tenants BOOLEAN
)
LANGUAGE plpgsql
SECURITY DEFINER
SET search_path = pg_catalog, public, extensions, knowledgebase
AS $$
DECLARE
    v_tok RECORD;
    v_role TEXT;
BEGIN
    v_role := COALESCE(NULLIF(current_setting('role', true), 'none'), session_user);

    IF p_kb_token IS NULL OR btrim(p_kb_token) = '' THEN
        INSERT INTO knowledgebase.access_token_audit (access_token_id, event_type, user_id, metadata)
        VALUES (NULL, 'failed_validation', auth.uid(), jsonb_build_object('reason', 'missing_token', 'actor_role', v_role));
        RAISE EXCEPTION 'Knowledgebase token is required';
    END IF;

    SELECT
        t.id,
        t.tenant_id,
        t.scope_id,
        t.include_global,
        t.allowed_categories,
        COALESCE((t.metadata ->> 'allow_all_tenants')::boolean, FALSE) AS allow_all_tenants
    INTO v_tok
    FROM knowledgebase.access_tokens t
    WHERE t.token_hash = knowledgebase.hash_access_token(p_kb_token)
      AND t.is_active = TRUE
      AND (t.expires_at IS NULL OR t.expires_at > NOW())
    LIMIT 1;

    IF v_tok.id IS NULL THEN
        INSERT INTO knowledgebase.access_token_audit (access_token_id, event_type, user_id, metadata)
        VALUES (NULL, 'failed_validation', auth.uid(), jsonb_build_object('reason', 'invalid_token', 'actor_role', v_role));
        RAISE EXCEPTION 'Invalid knowledgebase token';
    END IF;

    UPDATE knowledgebase.access_tokens
    SET last_used_at = NOW(), updated_at = NOW()
    WHERE id = v_tok.id;

    INSERT INTO knowledgebase.access_token_audit (access_token_id, event_type, user_id, metadata)
    VALUES (v_tok.id, 'used', auth.uid(), jsonb_build_object('actor_role', v_role));

    token_id := v_tok.id;
    tenant_id := v_tok.tenant_id;
    scope_id := v_tok.scope_id;
    include_global := v_tok.include_global;
    allowed_categories := v_tok.allowed_categories;
    allow_all_tenants := v_tok.allow_all_tenants;
    RETURN NEXT;
END;
$$;


-- ============================================================================
-- KB-Admin Token Management RPCs (Zero service_role; requires is_kb_admin())
-- ============================================================================
CREATE OR REPLACE FUNCTION knowledgebase.create_access_token(
    p_token_name TEXT,
    p_tenant_id UUID DEFAULT NULL,
    p_scope_id UUID DEFAULT NULL,
    p_include_global BOOLEAN DEFAULT TRUE,
    p_allowed_categories TEXT[] DEFAULT NULL,
    p_expires_at TIMESTAMPTZ DEFAULT NULL,
    p_metadata JSONB DEFAULT '{}'::jsonb
)
RETURNS TABLE (
    id UUID,
    token_name TEXT,
    raw_token TEXT,
    tenant_id UUID,
    scope_id UUID,
    include_global BOOLEAN,
    allowed_categories TEXT[],
    is_active BOOLEAN,
    expires_at TIMESTAMPTZ,
    metadata JSONB,
    created_at TIMESTAMPTZ
)
LANGUAGE plpgsql
SECURITY DEFINER
SET search_path = pg_catalog, public, extensions, knowledgebase
AS $$
DECLARE
    v_raw_token TEXT;
    v_row knowledgebase.access_tokens%ROWTYPE;
BEGIN
    IF NOT knowledgebase.is_kb_admin() THEN
        RAISE EXCEPTION 'Forbidden: KB admin privileges required to create access tokens';
    END IF;

    IF p_token_name IS NULL OR btrim(p_token_name) = '' THEN
        RAISE EXCEPTION 'token_name is required';
    END IF;

    v_raw_token := 'kb_live_' || encode(gen_random_bytes(24), 'hex');

    INSERT INTO knowledgebase.access_tokens (
        token_name,
        token_hash,
        tenant_id,
        scope_id,
        include_global,
        allowed_categories,
        is_active,
        expires_at,
        created_by,
        metadata
    )
    VALUES (
        btrim(p_token_name),
        knowledgebase.hash_access_token(v_raw_token),
        p_tenant_id,
        p_scope_id,
        COALESCE(p_include_global, TRUE),
        p_allowed_categories,
        TRUE,
        p_expires_at,
        auth.uid(),
        COALESCE(p_metadata, '{}'::jsonb)
    )
    RETURNING * INTO v_row;

    INSERT INTO knowledgebase.access_token_audit (access_token_id, event_type, user_id, metadata)
    VALUES (
        v_row.id,
        'created',
        auth.uid(),
        jsonb_build_object('token_name', v_row.token_name, 'tenant_id', v_row.tenant_id, 'scope_id', v_row.scope_id)
    );

    id := v_row.id;
    token_name := v_row.token_name;
    raw_token := v_raw_token;
    tenant_id := v_row.tenant_id;
    scope_id := v_row.scope_id;
    include_global := v_row.include_global;
    allowed_categories := v_row.allowed_categories;
    is_active := v_row.is_active;
    expires_at := v_row.expires_at;
    metadata := v_row.metadata;
    created_at := v_row.created_at;
    RETURN NEXT;
END;
$$;

CREATE OR REPLACE FUNCTION knowledgebase.revoke_access_token(
    p_target TEXT
)
RETURNS BOOLEAN
LANGUAGE plpgsql
SECURITY DEFINER
SET search_path = pg_catalog, public, extensions, knowledgebase
AS $$
DECLARE
    v_target TEXT;
    v_uuid UUID;
    v_revoked_id UUID;
BEGIN
    IF NOT knowledgebase.is_kb_admin() THEN
        RAISE EXCEPTION 'Forbidden: KB admin privileges required to revoke access tokens';
    END IF;

    v_target := btrim(COALESCE(p_target, ''));
    IF v_target = '' THEN
        RETURN FALSE;
    END IF;

    BEGIN
        v_uuid := v_target::uuid;
    EXCEPTION WHEN OTHERS THEN
        v_uuid := NULL;
    END;

    IF v_uuid IS NOT NULL THEN
        UPDATE knowledgebase.access_tokens
        SET is_active = FALSE, updated_at = NOW()
        WHERE id = v_uuid AND is_active = TRUE
        RETURNING id INTO v_revoked_id;
    ELSE
        UPDATE knowledgebase.access_tokens
        SET is_active = FALSE, updated_at = NOW()
        WHERE token_name = v_target AND is_active = TRUE
        RETURNING id INTO v_revoked_id;
    END IF;

    IF v_revoked_id IS NOT NULL THEN
        INSERT INTO knowledgebase.access_token_audit (access_token_id, event_type, user_id, metadata)
        VALUES (v_revoked_id, 'revoked', auth.uid(), jsonb_build_object('target', v_target));
        RETURN TRUE;
    END IF;

    RETURN FALSE;
END;
$$;

CREATE OR REPLACE FUNCTION knowledgebase.list_access_tokens(
    p_tenant_id UUID DEFAULT NULL
)
RETURNS TABLE (
    id UUID,
    token_name TEXT,
    tenant_id UUID,
    scope_id UUID,
    include_global BOOLEAN,
    allowed_categories TEXT[],
    is_active BOOLEAN,
    expires_at TIMESTAMPTZ,
    last_used_at TIMESTAMPTZ,
    created_by UUID,
    metadata JSONB,
    created_at TIMESTAMPTZ
)
LANGUAGE plpgsql
SECURITY DEFINER
SET search_path = pg_catalog, public, extensions, knowledgebase
AS $$
BEGIN
    IF NOT knowledgebase.is_kb_admin() THEN
        RAISE EXCEPTION 'Forbidden: KB admin privileges required to list access tokens';
    END IF;

    RETURN QUERY
    SELECT
        t.id,
        t.token_name,
        t.tenant_id,
        t.scope_id,
        t.include_global,
        t.allowed_categories,
        t.is_active,
        t.expires_at,
        t.last_used_at,
        t.created_by,
        t.metadata,
        t.created_at
    FROM knowledgebase.access_tokens t
    WHERE p_tenant_id IS NULL OR t.tenant_id = p_tenant_id
    ORDER BY t.created_at DESC;
END;
$$;


-- ============================================================================
-- Dynamic Vector Index Management Functions (DBA-only DDL + authenticated list)
-- ============================================================================
CREATE OR REPLACE FUNCTION knowledgebase.ensure_vector_index(
    p_dimension INT,
    p_tenant_id UUID DEFAULT NULL,
    p_m INT DEFAULT 16,
    p_ef_construction INT DEFAULT 64
)
RETURNS TEXT
LANGUAGE plpgsql
SECURITY DEFINER
SET search_path = pg_catalog, public, extensions, knowledgebase
AS $$
DECLARE
    v_idx_name TEXT;
    v_sql TEXT;
BEGIN
    IF p_dimension IS NULL OR p_dimension <= 0 THEN
        RAISE EXCEPTION 'Dimension must be a positive integer';
    END IF;

    IF p_tenant_id IS NULL THEN
        v_idx_name := 'idx_kb_chunks_hnsw_g_' || p_dimension;
        v_sql := format(
            'CREATE INDEX %I ON knowledgebase.chunks USING hnsw (((embedding)::vector(%s)) vector_cosine_ops) WITH (m = %s, ef_construction = %s) WHERE tenant_id IS NULL AND vector_dims(embedding) = %s',
            v_idx_name,
            p_dimension,
            p_m,
            p_ef_construction,
            p_dimension
        );
    ELSE
        v_idx_name := 'idx_kb_chunks_hnsw_t_' || replace(p_tenant_id::text, '-', '_') || '_' || p_dimension;
        v_sql := format(
            'CREATE INDEX %I ON knowledgebase.chunks USING hnsw (((embedding)::vector(%s)) vector_cosine_ops) WITH (m = %s, ef_construction = %s) WHERE tenant_id = %L AND vector_dims(embedding) = %s',
            v_idx_name,
            p_dimension,
            p_m,
            p_ef_construction,
            p_tenant_id,
            p_dimension
        );
    END IF;

    IF EXISTS (
        SELECT 1 FROM pg_class c
        JOIN pg_namespace n ON n.oid = c.relnamespace
        WHERE n.nspname = 'knowledgebase' AND c.relname = v_idx_name
    ) THEN
        RETURN 'Index ' || v_idx_name || ' already exists';
    END IF;

    EXECUTE v_sql;
    RETURN 'Created index ' || v_idx_name;
END;
$$;

CREATE OR REPLACE FUNCTION knowledgebase.drop_vector_index(
    p_dimension INT,
    p_tenant_id UUID DEFAULT NULL
)
RETURNS TEXT
LANGUAGE plpgsql
SECURITY DEFINER
SET search_path = pg_catalog, public, extensions, knowledgebase
AS $$
DECLARE
    v_idx_name TEXT;
    v_sql TEXT;
BEGIN
    IF p_dimension IS NULL OR p_dimension <= 0 THEN
        RAISE EXCEPTION 'Dimension must be a positive integer';
    END IF;

    IF p_tenant_id IS NULL THEN
        v_idx_name := 'idx_kb_chunks_hnsw_g_' || p_dimension;
    ELSE
        v_idx_name := 'idx_kb_chunks_hnsw_t_' || replace(p_tenant_id::text, '-', '_') || '_' || p_dimension;
    END IF;

    IF NOT EXISTS (
        SELECT 1 FROM pg_class c
        JOIN pg_namespace n ON n.oid = c.relnamespace
        WHERE n.nspname = 'knowledgebase' AND c.relname = v_idx_name
    ) THEN
        RETURN 'Index ' || v_idx_name || ' does not exist';
    END IF;

    v_sql := format('DROP INDEX IF EXISTS knowledgebase.%I', v_idx_name);
    EXECUTE v_sql;
    RETURN 'Dropped index ' || v_idx_name;
END;
$$;

CREATE OR REPLACE FUNCTION knowledgebase.list_vector_indexes(
    p_tenant_id UUID DEFAULT NULL
)
RETURNS TABLE (
    index_name TEXT,
    tenant_id UUID,
    dimension INT,
    is_global BOOLEAN,
    index_def TEXT
)
LANGUAGE plpgsql
SECURITY DEFINER
SET search_path = pg_catalog, public, extensions, knowledgebase
AS $$
BEGIN
    RETURN QUERY
    WITH raw_indexes AS (
        SELECT
            c.relname::TEXT AS idx_name,
            CASE
                WHEN c.relname LIKE 'idx_kb_chunks_hnsw_t_%' THEN
                    replace(substring(c.relname from 'idx_kb_chunks_hnsw_t_([0-9a-fA-F_]+)_[0-9]+'), '_', '-')::UUID
                ELSE NULL
            END AS t_id,
            NULLIF(substring(c.relname from 'idx_kb_chunks_hnsw_.*_([0-9]+)$'), '')::INT AS dim,
            (c.relname LIKE 'idx_kb_chunks_hnsw_g_%' OR c.relname NOT LIKE 'idx_kb_chunks_hnsw_t_%') AS is_glob,
            pg_get_indexdef(c.oid)::TEXT AS def
        FROM pg_class c
        JOIN pg_namespace n ON n.oid = c.relnamespace
        WHERE n.nspname = 'knowledgebase'
          AND c.relname LIKE 'idx_kb_chunks_hnsw_%'
    )
    SELECT
        raw_indexes.idx_name AS index_name,
        raw_indexes.t_id AS tenant_id,
        raw_indexes.dim AS dimension,
        raw_indexes.is_glob AS is_global,
        raw_indexes.def AS index_def
    FROM raw_indexes
    WHERE (p_tenant_id IS NULL OR raw_indexes.t_id = p_tenant_id)
    ORDER BY raw_indexes.idx_name;
END;
$$;


-- ============================================================================
-- Helper: Build strict (AND) + relaxed (OR) bilingual FTS tsqueries
-- ============================================================================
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


-- ============================================================================
-- Hybrid Search Core + Public RLS & Scoped-Token RPCs
-- (HNSW Cast + Fast GIN FTS + Cached ACL Groups + Strict Token Bounds)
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
    p_is_rls BOOLEAN,
    p_token_id UUID DEFAULT NULL,
    p_token_tenant_id UUID DEFAULT NULL,
    p_token_scope_id UUID DEFAULT NULL,
    p_token_include_global BOOLEAN DEFAULT TRUE,
    p_token_categories TEXT[] DEFAULT NULL,
    p_token_allow_all_tenants BOOLEAN DEFAULT FALSE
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
                WHERE $10
                  AND (
                      ($14 AND d.tenant_id IS NULL)
                      OR (d.tenant_id IS NOT NULL
                          AND ($12 IS NULL OR d.tenant_id = $12)
                          AND ($13 IS NULL OR d.scope_id = $13))
                  )
            ) g
        ),
        authorized_docs AS MATERIALIZED (
            SELECT d.id, d.title
            FROM knowledgebase.documents d
            LEFT JOIN rls_acl_groups ag
              ON $10
             AND ag.tenant_id IS NOT DISTINCT FROM d.tenant_id
             AND ag.scope_id IS NOT DISTINCT FROM d.scope_id
             AND ag.owner_id IS NOT DISTINCT FROM d.owner_id
             AND ag.top_level_category IS NOT DISTINCT FROM d.top_level_category
            WHERE (
                -- Category enforcement:
                -- Token mode: token's allowed_categories is a hard ceiling; without it, 'system' is always excluded.
                -- RLS / DBA mode: default excludes 'system' unless explicitly requested (and authorized by RLS).
                ($17 IS NOT NULL AND (
                    ($21 IS NOT NULL AND d.top_level_category = ANY($21) AND ($11 IS NULL OR d.top_level_category = ANY($11)))
                    OR ($21 IS NULL AND d.top_level_category IS DISTINCT FROM 'system' AND ($11 IS NULL OR d.top_level_category = ANY($11)))
                ))
                OR ($17 IS NULL AND (
                    ($11 IS NOT NULL AND d.top_level_category = ANY($11))
                    OR ($11 IS NULL AND d.top_level_category IS DISTINCT FROM 'system')
                ))
            )
            AND (
                -- Mode 1: Scoped static API token (locked to token's tenant_id / scope_id / include_global)
                ($17 IS NOT NULL AND (
                    -- Tenant-locked token: only that tenant (+ global if BOTH token and caller allow global)
                    ($18 IS NOT NULL AND (
                        (d.tenant_id = $18 AND (
                            ($19 IS NOT NULL AND d.scope_id = $19)
                            OR ($19 IS NULL AND ($13 IS NULL OR d.scope_id = $13))
                        ))
                        OR ($20 AND COALESCE($14, TRUE) AND d.tenant_id IS NULL AND (
                            ($19 IS NOT NULL AND d.scope_id = $19)
                            OR ($19 IS NULL AND ($13 IS NULL OR d.scope_id = $13))
                        ))
                    ))
                    -- Global-only token (default when token.tenant_id IS NULL): strictly global docs unless allow_all_tenants
                    OR ($18 IS NULL AND NOT $22 AND d.tenant_id IS NULL AND (
                        ($19 IS NOT NULL AND d.scope_id = $19)
                        OR ($19 IS NULL AND ($13 IS NULL OR d.scope_id = $13))
                    ))
                    -- Explicit multi-tenant token (metadata.allow_all_tenants = true)
                    OR ($18 IS NULL AND $22 AND (
                        (COALESCE($14, TRUE) AND d.tenant_id IS NULL)
                        OR (d.tenant_id IS NOT NULL AND ($12 IS NULL OR d.tenant_id = $12))
                    ) AND (
                        ($19 IS NOT NULL AND d.scope_id = $19)
                        OR ($19 IS NULL AND ($13 IS NULL OR d.scope_id = $13))
                    ))
                ))
                -- Mode 2: End-user RLS (auth.uid())
                OR ($17 IS NULL AND $10 AND (
                    ($14 AND d.tenant_id IS NULL)
                    OR (d.tenant_id IS NOT NULL
                        AND ($12 IS NULL OR d.tenant_id = $12)
                        AND ($13 IS NULL OR d.scope_id = $13))
                ) AND (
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
                ))
                -- Mode 3: Direct DBA (postgres / supabase_admin only)
                OR ($17 IS NULL AND NOT $10 AND (
                    ($14 AND d.tenant_id IS NULL)
                    OR (d.tenant_id IS NOT NULL
                        AND ($12 IS NULL OR d.tenant_id = $12)
                        AND ($13 IS NULL OR d.scope_id = $13))
                ))
            )
            AND (
                $15 IS NULL
                OR EXISTS (
                    SELECT 1
                    FROM knowledgebase.document_facets df
                    JOIN knowledgebase.facets f ON f.id = df.facet_id
                    WHERE df.document_id = d.id AND f.facet_key = ANY($15)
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
            LIMIT $16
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
          p_is_rls, p_allowed_categories, p_tenant_id, p_scope_id, p_include_global,
          p_facet_keys, v_limit,
          p_token_id, p_token_tenant_id, p_token_scope_id, p_token_include_global,
          p_token_categories, p_token_allow_all_tenants;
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
        p_is_rls => TRUE
    );
END;
$$;

-- ============================================================================
-- Public Mode 1: End-User RLS Search RPCs (authenticated only; zero service_role)
-- ============================================================================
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

    IF current_user IN ('postgres', 'supabase_admin') THEN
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
            p_is_rls => FALSE
        );
        RETURN;
    END IF;

    RETURN;
END;
$$;

CREATE OR REPLACE FUNCTION knowledgebase.match_chunks_by_embedding_rls(
    p_query_embedding VECTOR,
    p_match_count INT DEFAULT 5,
    p_facet_keys TEXT[] DEFAULT NULL,
    p_min_vector_similarity DOUBLE PRECISION DEFAULT NULL,
    p_ef_search INT DEFAULT NULL,
    p_tenant_id UUID DEFAULT NULL,
    p_scope_id UUID DEFAULT NULL,
    p_include_global BOOLEAN DEFAULT TRUE,
    p_allowed_categories TEXT[] DEFAULT NULL,
    p_model_name TEXT DEFAULT NULL
)
RETURNS TABLE (
    chunk_id UUID, document_id UUID, document_title TEXT, section_title TEXT,
    chunk_text TEXT, facet_path TEXT, metadata JSONB, vector_score DOUBLE PRECISION,
    text_score REAL, hybrid_score DOUBLE PRECISION, vector_rank INT, text_rank INT
)
LANGUAGE plpgsql
SECURITY INVOKER
SET search_path = pg_catalog, public, extensions, knowledgebase
AS $$
BEGIN
    IF p_query_embedding IS NULL THEN
        RAISE EXCEPTION 'Query embedding is required';
    END IF;
    RETURN QUERY
    SELECT
        r.chunk_id, r.document_id, r.document_title, r.section_title,
        r.chunk_text, r.facet_path, r.metadata, r.vector_score,
        NULL::REAL AS text_score, r.vector_score AS hybrid_score,
        r.vector_rank, NULL::INT AS text_rank
    FROM knowledgebase.search_chunks_hybrid_rls(
        p_query => NULL,
        p_query_embedding => p_query_embedding,
        p_match_count => p_match_count,
        p_facet_keys => p_facet_keys,
        p_candidate_count => GREATEST(COALESCE(p_match_count, 5), 1),
        p_vector_weight => 1.0,
        p_text_weight => 0.0,
        p_min_vector_similarity => p_min_vector_similarity,
        p_ef_search => p_ef_search,
        p_tenant_id => p_tenant_id,
        p_scope_id => p_scope_id,
        p_include_global => p_include_global,
        p_allowed_categories => p_allowed_categories,
        p_model_name => p_model_name
    ) r
    ORDER BY r.vector_score DESC, r.document_title ASC;
END;
$$;

CREATE OR REPLACE FUNCTION knowledgebase.search_chunks_full_text_rls(
    p_query TEXT,
    p_match_count INT DEFAULT 5,
    p_facet_keys TEXT[] DEFAULT NULL,
    p_fts_config TEXT DEFAULT 'english',
    p_tenant_id UUID DEFAULT NULL,
    p_scope_id UUID DEFAULT NULL,
    p_include_global BOOLEAN DEFAULT TRUE,
    p_allowed_categories TEXT[] DEFAULT NULL
)
RETURNS TABLE (
    chunk_id UUID, document_id UUID, document_title TEXT, section_title TEXT,
    chunk_text TEXT, facet_path TEXT, metadata JSONB, vector_score DOUBLE PRECISION,
    text_score REAL, hybrid_score DOUBLE PRECISION, vector_rank INT, text_rank INT
)
LANGUAGE plpgsql
SECURITY INVOKER
SET search_path = pg_catalog, public, extensions, knowledgebase
AS $$
BEGIN
    IF p_query IS NULL OR btrim(p_query) = '' THEN
        RAISE EXCEPTION 'Full-text query is required';
    END IF;
    RETURN QUERY
    SELECT
        r.chunk_id, r.document_id, r.document_title, r.section_title,
        r.chunk_text, r.facet_path, r.metadata, NULL::DOUBLE PRECISION AS vector_score,
        r.text_score, r.text_score::DOUBLE PRECISION AS hybrid_score,
        NULL::INT AS vector_rank, r.text_rank
    FROM knowledgebase.search_chunks_hybrid_rls(
        p_query => p_query,
        p_query_embedding => NULL::vector,
        p_match_count => p_match_count,
        p_facet_keys => p_facet_keys,
        p_candidate_count => GREATEST(COALESCE(p_match_count, 5), 1),
        p_vector_weight => 0.0,
        p_text_weight => 1.0,
        p_fts_config => p_fts_config,
        p_tenant_id => p_tenant_id,
        p_scope_id => p_scope_id,
        p_include_global => p_include_global,
        p_allowed_categories => p_allowed_categories
    ) r
    ORDER BY r.text_score DESC, r.document_title ASC;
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
    FROM knowledgebase.facets f
    LEFT JOIN knowledgebase.document_facets df ON df.facet_id = f.id
    WHERE p_facet_type IS NULL OR f.facet_type = p_facet_type
    GROUP BY f.id, f.facet_type, f.facet_key, f.label, f.parent_facet_id, f.sort_order
    ORDER BY f.facet_type ASC, f.sort_order ASC, f.label ASC;
END;
$$;


-- ============================================================================
-- Public Mode 2: Scoped Static API Token RPCs (publishable/anon key + p_kb_token)
-- Zero service_role; access_tokens table remains completely inaccessible directly.
-- ============================================================================
CREATE OR REPLACE FUNCTION knowledgebase.search_chunks_hybrid_by_token(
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
    v_tok RECORD;
BEGIN
    SELECT * INTO v_tok FROM knowledgebase._validate_kb_token(p_kb_token);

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
        p_is_rls => FALSE,
        p_token_id => v_tok.token_id,
        p_token_tenant_id => v_tok.tenant_id,
        p_token_scope_id => v_tok.scope_id,
        p_token_include_global => v_tok.include_global,
        p_token_categories => v_tok.allowed_categories,
        p_token_allow_all_tenants => v_tok.allow_all_tenants
    );
END;
$$;

CREATE OR REPLACE FUNCTION knowledgebase.match_chunks_by_embedding_by_token(
    p_kb_token TEXT,
    p_query_embedding VECTOR,
    p_match_count INT DEFAULT 5,
    p_facet_keys TEXT[] DEFAULT NULL,
    p_min_vector_similarity DOUBLE PRECISION DEFAULT NULL,
    p_ef_search INT DEFAULT NULL,
    p_tenant_id UUID DEFAULT NULL,
    p_scope_id UUID DEFAULT NULL,
    p_include_global BOOLEAN DEFAULT TRUE,
    p_allowed_categories TEXT[] DEFAULT NULL,
    p_model_name TEXT DEFAULT NULL
)
RETURNS TABLE (
    chunk_id UUID, document_id UUID, document_title TEXT, section_title TEXT,
    chunk_text TEXT, facet_path TEXT, metadata JSONB, vector_score DOUBLE PRECISION,
    text_score REAL, hybrid_score DOUBLE PRECISION, vector_rank INT, text_rank INT
)
LANGUAGE plpgsql
SECURITY DEFINER
SET search_path = pg_catalog, public, extensions, knowledgebase
AS $$
BEGIN
    IF p_query_embedding IS NULL THEN
        RAISE EXCEPTION 'Query embedding is required';
    END IF;
    RETURN QUERY
    SELECT
        r.chunk_id, r.document_id, r.document_title, r.section_title,
        r.chunk_text, r.facet_path, r.metadata, r.vector_score,
        NULL::REAL AS text_score, r.vector_score AS hybrid_score,
        r.vector_rank, NULL::INT AS text_rank
    FROM knowledgebase.search_chunks_hybrid_by_token(
        p_kb_token => p_kb_token,
        p_query => NULL,
        p_query_embedding => p_query_embedding,
        p_match_count => p_match_count,
        p_facet_keys => p_facet_keys,
        p_candidate_count => GREATEST(COALESCE(p_match_count, 5), 1),
        p_vector_weight => 1.0,
        p_text_weight => 0.0,
        p_min_vector_similarity => p_min_vector_similarity,
        p_ef_search => p_ef_search,
        p_tenant_id => p_tenant_id,
        p_scope_id => p_scope_id,
        p_include_global => p_include_global,
        p_allowed_categories => p_allowed_categories,
        p_model_name => p_model_name
    ) r
    ORDER BY r.vector_score DESC, r.document_title ASC;
END;
$$;

CREATE OR REPLACE FUNCTION knowledgebase.search_chunks_full_text_by_token(
    p_kb_token TEXT,
    p_query TEXT,
    p_match_count INT DEFAULT 5,
    p_facet_keys TEXT[] DEFAULT NULL,
    p_fts_config TEXT DEFAULT 'english',
    p_tenant_id UUID DEFAULT NULL,
    p_scope_id UUID DEFAULT NULL,
    p_include_global BOOLEAN DEFAULT TRUE,
    p_allowed_categories TEXT[] DEFAULT NULL
)
RETURNS TABLE (
    chunk_id UUID, document_id UUID, document_title TEXT, section_title TEXT,
    chunk_text TEXT, facet_path TEXT, metadata JSONB, vector_score DOUBLE PRECISION,
    text_score REAL, hybrid_score DOUBLE PRECISION, vector_rank INT, text_rank INT
)
LANGUAGE plpgsql
SECURITY DEFINER
SET search_path = pg_catalog, public, extensions, knowledgebase
AS $$
BEGIN
    IF p_query IS NULL OR btrim(p_query) = '' THEN
        RAISE EXCEPTION 'Full-text query is required';
    END IF;
    RETURN QUERY
    SELECT
        r.chunk_id, r.document_id, r.document_title, r.section_title,
        r.chunk_text, r.facet_path, r.metadata, NULL::DOUBLE PRECISION AS vector_score,
        r.text_score, r.text_score::DOUBLE PRECISION AS hybrid_score,
        NULL::INT AS vector_rank, r.text_rank
    FROM knowledgebase.search_chunks_hybrid_by_token(
        p_kb_token => p_kb_token,
        p_query => p_query,
        p_query_embedding => NULL::vector,
        p_match_count => p_match_count,
        p_facet_keys => p_facet_keys,
        p_candidate_count => GREATEST(COALESCE(p_match_count, 5), 1),
        p_vector_weight => 0.0,
        p_text_weight => 1.0,
        p_fts_config => p_fts_config,
        p_tenant_id => p_tenant_id,
        p_scope_id => p_scope_id,
        p_include_global => p_include_global,
        p_allowed_categories => p_allowed_categories
    ) r
    ORDER BY r.text_score DESC, r.document_title ASC;
END;
$$;

CREATE OR REPLACE FUNCTION knowledgebase.get_navigation_facets_by_token(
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
    v_tok RECORD;
BEGIN
    SELECT * INTO v_tok FROM knowledgebase._validate_kb_token(p_kb_token);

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
     AND (
         (v_tok.allowed_categories IS NOT NULL AND d.top_level_category = ANY(v_tok.allowed_categories))
         OR (v_tok.allowed_categories IS NULL AND d.top_level_category IS DISTINCT FROM 'system')
     )
     AND (
         (v_tok.tenant_id IS NOT NULL AND (
             (d.tenant_id = v_tok.tenant_id AND (v_tok.scope_id IS NULL OR d.scope_id = v_tok.scope_id))
             OR (v_tok.include_global AND d.tenant_id IS NULL AND (v_tok.scope_id IS NULL OR d.scope_id = v_tok.scope_id))
         ))
         OR (v_tok.tenant_id IS NULL AND NOT v_tok.allow_all_tenants AND d.tenant_id IS NULL AND (v_tok.scope_id IS NULL OR d.scope_id = v_tok.scope_id))
         OR (v_tok.tenant_id IS NULL AND v_tok.allow_all_tenants AND (v_tok.scope_id IS NULL OR d.scope_id = v_tok.scope_id))
     )
    WHERE p_facet_type IS NULL OR f.facet_type = p_facet_type
    GROUP BY f.id, f.facet_type, f.facet_key, f.label, f.parent_facet_id, f.sort_order
    ORDER BY f.facet_type ASC, f.sort_order ASC, f.label ASC;
END;
$$;

-- Safe context expansion for token callers without granting direct SELECT on chunks
CREATE OR REPLACE FUNCTION knowledgebase.expand_chunk_context_by_token(
    p_kb_token TEXT,
    p_document_ids UUID[]
)
RETURNS TABLE (
    document_id UUID,
    section_id UUID,
    chunk_index INT,
    content TEXT
)
LANGUAGE plpgsql
SECURITY DEFINER
SET search_path = pg_catalog, public, extensions, knowledgebase
AS $$
DECLARE
    v_tok RECORD;
BEGIN
    SELECT * INTO v_tok FROM knowledgebase._validate_kb_token(p_kb_token);

    IF p_document_ids IS NULL OR array_length(p_document_ids, 1) IS NULL THEN
        RETURN;
    END IF;

    RETURN QUERY
    SELECT c.document_id, c.section_id, c.chunk_index, c.content
    FROM knowledgebase.chunks c
    JOIN knowledgebase.documents d ON d.id = c.document_id
    WHERE c.document_id = ANY(p_document_ids)
      AND (
          (v_tok.allowed_categories IS NOT NULL AND d.top_level_category = ANY(v_tok.allowed_categories))
          OR (v_tok.allowed_categories IS NULL AND d.top_level_category IS DISTINCT FROM 'system')
      )
      AND (
          (v_tok.tenant_id IS NOT NULL AND (
              (d.tenant_id = v_tok.tenant_id AND (v_tok.scope_id IS NULL OR d.scope_id = v_tok.scope_id))
              OR (v_tok.include_global AND d.tenant_id IS NULL AND (v_tok.scope_id IS NULL OR d.scope_id = v_tok.scope_id))
          ))
          OR (v_tok.tenant_id IS NULL AND NOT v_tok.allow_all_tenants AND d.tenant_id IS NULL AND (v_tok.scope_id IS NULL OR d.scope_id = v_tok.scope_id))
          OR (v_tok.tenant_id IS NULL AND v_tok.allow_all_tenants AND (v_tok.scope_id IS NULL OR d.scope_id = v_tok.scope_id))
      )
    ORDER BY c.document_id, c.chunk_index ASC;
END;
$$;


-- ============================================================================
-- Function Grants: Zero service_role; narrow least-privilege surface
-- ============================================================================
REVOKE EXECUTE ON ALL FUNCTIONS IN SCHEMA knowledgebase FROM PUBLIC, anon, authenticated;
ALTER DEFAULT PRIVILEGES IN SCHEMA knowledgebase REVOKE EXECUTE ON FUNCTIONS FROM PUBLIC;

DO $$
BEGIN
    IF EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'service_role') THEN
        REVOKE EXECUTE ON ALL FUNCTIONS IN SCHEMA knowledgebase FROM service_role;
    END IF;
END $$;

-- Mode 1 (End-user RLS + KB-admin token management): authenticated only
GRANT EXECUTE ON FUNCTION knowledgebase.is_rls_authenticated() TO authenticated;
GRANT EXECUTE ON FUNCTION knowledgebase.is_kb_admin() TO authenticated;
GRANT EXECUTE ON FUNCTION knowledgebase.list_vector_indexes(UUID) TO authenticated;
GRANT EXECUTE ON FUNCTION knowledgebase.build_fts_queries(TEXT, TEXT) TO authenticated;
GRANT EXECUTE ON FUNCTION knowledgebase.can_read_document_row(UUID, UUID, UUID, TEXT, UUID) TO authenticated;
GRANT EXECUTE ON FUNCTION knowledgebase.can_write_document_row(UUID, UUID, UUID, TEXT, UUID) TO authenticated;
GRANT EXECUTE ON FUNCTION knowledgebase.can_insert_document(UUID, UUID, UUID, TEXT) TO authenticated;
GRANT EXECUTE ON FUNCTION knowledgebase.can_read_document(UUID) TO authenticated;
GRANT EXECUTE ON FUNCTION knowledgebase.can_write_document(UUID) TO authenticated;
GRANT EXECUTE ON FUNCTION knowledgebase.create_access_token(TEXT, UUID, UUID, BOOLEAN, TEXT[], TIMESTAMPTZ, JSONB) TO authenticated;
GRANT EXECUTE ON FUNCTION knowledgebase.revoke_access_token(TEXT) TO authenticated;
GRANT EXECUTE ON FUNCTION knowledgebase.list_access_tokens(UUID) TO authenticated;
GRANT EXECUTE ON FUNCTION knowledgebase._search_chunks_rls_exec(
    TEXT, VECTOR, INT, TEXT[], INT, INT, DOUBLE PRECISION, DOUBLE PRECISION, TEXT, DOUBLE PRECISION, INT, UUID, UUID, BOOLEAN, TEXT[], TEXT
) TO authenticated;
GRANT EXECUTE ON FUNCTION knowledgebase.search_chunks_hybrid_rls(
    TEXT, VECTOR, INT, TEXT[], INT, INT, DOUBLE PRECISION, DOUBLE PRECISION, TEXT, DOUBLE PRECISION, INT, UUID, UUID, BOOLEAN, TEXT[], TEXT
) TO authenticated;
GRANT EXECUTE ON FUNCTION knowledgebase.match_chunks_by_embedding_rls(
    VECTOR, INT, TEXT[], DOUBLE PRECISION, INT, UUID, UUID, BOOLEAN, TEXT[], TEXT
) TO authenticated;
GRANT EXECUTE ON FUNCTION knowledgebase.search_chunks_full_text_rls(
    TEXT, INT, TEXT[], TEXT, UUID, UUID, BOOLEAN, TEXT[]
) TO authenticated;
GRANT EXECUTE ON FUNCTION knowledgebase.get_navigation_facets_rls(TEXT) TO authenticated;

-- Mode 2 (Scoped static API tokens): callable by anon (publishable key only) or authenticated, strictly gated by p_kb_token
GRANT EXECUTE ON FUNCTION knowledgebase.search_chunks_hybrid_by_token(
    TEXT, TEXT, VECTOR, INT, TEXT[], INT, INT, DOUBLE PRECISION, DOUBLE PRECISION, TEXT, DOUBLE PRECISION, INT, UUID, UUID, BOOLEAN, TEXT[], TEXT
) TO anon, authenticated;
GRANT EXECUTE ON FUNCTION knowledgebase.match_chunks_by_embedding_by_token(
    TEXT, VECTOR, INT, TEXT[], DOUBLE PRECISION, INT, UUID, UUID, BOOLEAN, TEXT[], TEXT
) TO anon, authenticated;
GRANT EXECUTE ON FUNCTION knowledgebase.search_chunks_full_text_by_token(
    TEXT, TEXT, INT, TEXT[], TEXT, UUID, UUID, BOOLEAN, TEXT[]
) TO anon, authenticated;
GRANT EXECUTE ON FUNCTION knowledgebase.get_navigation_facets_by_token(TEXT, TEXT) TO anon, authenticated;
GRANT EXECUTE ON FUNCTION knowledgebase.expand_chunk_context_by_token(TEXT, UUID[]) TO anon, authenticated;

-- Internal helpers & index DDL remain DBA-only (postgres / supabase_admin).
REVOKE ALL ON FUNCTION knowledgebase.hash_access_token(TEXT) FROM PUBLIC, anon, authenticated;
REVOKE ALL ON FUNCTION knowledgebase._validate_kb_token(TEXT) FROM PUBLIC, anon, authenticated;
REVOKE ALL ON FUNCTION knowledgebase._search_chunks_hybrid_core(
    TEXT, VECTOR, INT, TEXT[], INT, INT, DOUBLE PRECISION, DOUBLE PRECISION, TEXT, DOUBLE PRECISION, INT, UUID, UUID, BOOLEAN, TEXT[], TEXT, BOOLEAN, UUID, UUID, UUID, BOOLEAN, TEXT[], BOOLEAN
) FROM PUBLIC, anon, authenticated;
REVOKE ALL ON FUNCTION knowledgebase.ensure_vector_index(INT, UUID, INT, INT) FROM PUBLIC, anon, authenticated;
REVOKE ALL ON FUNCTION knowledgebase.drop_vector_index(INT, UUID) FROM PUBLIC, anon, authenticated;
