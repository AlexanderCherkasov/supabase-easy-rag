-- ============================================================================
-- Supabase Easy RAG: RPC functions.
--
-- Public search API (5 functions, one signature each, callable by anon and authenticated):
--   search_hybrid, search_vector, search_fts, get_facets, expand_context
-- Every function takes an optional p_kb_token:
--   * token given    -> the token is the principal (user JWT, if any, is ignored);
--   * no token       -> the Supabase Auth user (JWT) is the principal;
--   * neither        -> error (a DBA connection is allowed for maintenance).
-- What the principal may read is decided only by knowledgebase.can_read_document_row().
-- ============================================================================

CREATE OR REPLACE FUNCTION knowledgebase.hash_access_token(p_token TEXT)
RETURNS TEXT
LANGUAGE sql
IMMUTABLE
SET search_path = pg_catalog, public, extensions, knowledgebase
AS $$
    SELECT encode(sha256(p_token::bytea), 'hex');
$$;

-- Establish the principal for the rest of the transaction.
-- Throttles last_used_at writes (at most once every 5 minutes) and avoids per-SELECT audit writes.
CREATE OR REPLACE FUNCTION knowledgebase._authorize(p_kb_token TEXT)
RETURNS VOID
LANGUAGE plpgsql
SECURITY DEFINER
SET search_path = pg_catalog, public, extensions, knowledgebase
AS $$
DECLARE
    v_hash TEXT;
    v_token_id UUID;
    v_last_used TIMESTAMPTZ;
BEGIN
    IF p_kb_token IS NULL THEN
        PERFORM set_config('knowledgebase.token_hash', '', true);
        IF auth.uid() IS NULL AND NOT knowledgebase.is_dba() THEN
            RAISE EXCEPTION 'Authentication required: sign in or pass p_kb_token'
                USING ERRCODE = '42501';
        END IF;
        RETURN;
    END IF;

    v_hash := knowledgebase.hash_access_token(btrim(p_kb_token));
    SELECT id, last_used_at
    INTO v_token_id, v_last_used
    FROM knowledgebase.access_tokens
    WHERE token_hash = v_hash
      AND is_active
      AND (expires_at IS NULL OR expires_at > NOW());

    IF v_token_id IS NULL THEN
        RAISE EXCEPTION 'Invalid knowledgebase token' USING ERRCODE = '42501';
    END IF;

    IF v_last_used IS NULL OR v_last_used < NOW() - INTERVAL '5 minutes' THEN
        UPDATE knowledgebase.access_tokens
        SET last_used_at = NOW()
        WHERE id = v_token_id;
    END IF;

    PERFORM set_config('knowledgebase.token_hash', v_hash, true);
END;
$$;

-- ============================================================================
-- Token management (KB admins only)
-- ============================================================================
CREATE OR REPLACE FUNCTION knowledgebase.create_access_token(
    p_token_name TEXT,
    p_tenant_id UUID DEFAULT NULL,
    p_scope_id UUID DEFAULT NULL,
    p_include_global BOOLEAN DEFAULT TRUE,
    p_allowed_categories TEXT[] DEFAULT NULL,
    p_expires_at TIMESTAMPTZ DEFAULT NULL,
    p_all_tenants BOOLEAN DEFAULT FALSE,
    p_metadata JSONB DEFAULT '{}'::jsonb
)
RETURNS TABLE (
    id UUID,
    token_name TEXT,
    raw_token TEXT,
    tenant_id UUID,
    all_tenants BOOLEAN,
    scope_id UUID,
    include_global BOOLEAN,
    allowed_categories TEXT[],
    expires_at TIMESTAMPTZ,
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
        RAISE EXCEPTION 'Forbidden: KB admin privileges required' USING ERRCODE = '42501';
    END IF;
    IF p_token_name IS NULL OR btrim(p_token_name) = '' THEN
        RAISE EXCEPTION 'token_name is required';
    END IF;

    v_raw_token := 'kb_live_' || encode(gen_random_bytes(24), 'hex');

    INSERT INTO knowledgebase.access_tokens (
        token_name, token_hash, tenant_id, all_tenants, scope_id, include_global,
        allowed_categories, expires_at, created_by, metadata
    )
    VALUES (
        btrim(p_token_name), knowledgebase.hash_access_token(v_raw_token), p_tenant_id,
        COALESCE(p_all_tenants, FALSE), p_scope_id, COALESCE(p_include_global, TRUE),
        p_allowed_categories, p_expires_at, auth.uid(), COALESCE(p_metadata, '{}'::jsonb)
    )
    RETURNING * INTO v_row;

    INSERT INTO knowledgebase.access_token_audit (access_token_id, event_type, user_id, metadata)
    VALUES (v_row.id, 'created', auth.uid(),
            jsonb_build_object('token_name', v_row.token_name, 'tenant_id', v_row.tenant_id, 'scope_id', v_row.scope_id));

    id := v_row.id;
    token_name := v_row.token_name;
    raw_token := v_raw_token;
    tenant_id := v_row.tenant_id;
    all_tenants := v_row.all_tenants;
    scope_id := v_row.scope_id;
    include_global := v_row.include_global;
    allowed_categories := v_row.allowed_categories;
    expires_at := v_row.expires_at;
    created_at := v_row.created_at;
    RETURN NEXT;
END;
$$;

-- p_target: token id or token name.
CREATE OR REPLACE FUNCTION knowledgebase.revoke_access_token(p_target TEXT)
RETURNS BOOLEAN
LANGUAGE plpgsql
SECURITY DEFINER
SET search_path = pg_catalog, public, extensions, knowledgebase
AS $$
DECLARE
    v_target TEXT := btrim(COALESCE(p_target, ''));
    v_revoked UUID[];
BEGIN
    IF NOT knowledgebase.is_kb_admin() THEN
        RAISE EXCEPTION 'Forbidden: KB admin privileges required' USING ERRCODE = '42501';
    END IF;

    WITH revoked AS (
        UPDATE knowledgebase.access_tokens t
        SET is_active = FALSE
        WHERE t.is_active
          AND (t.token_name = v_target
               OR (v_target ~* '^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$'
                   AND t.id = v_target::uuid))
        RETURNING t.id
    )
    SELECT array_agg(id) INTO v_revoked FROM revoked;

    INSERT INTO knowledgebase.access_token_audit (access_token_id, event_type, user_id, metadata)
    SELECT r, 'revoked', auth.uid(), jsonb_build_object('target', v_target)
    FROM unnest(COALESCE(v_revoked, '{}'::uuid[])) r;

    RETURN v_revoked IS NOT NULL;
END;
$$;

CREATE OR REPLACE FUNCTION knowledgebase.list_access_tokens(p_tenant_id UUID DEFAULT NULL)
RETURNS TABLE (
    id UUID,
    token_name TEXT,
    tenant_id UUID,
    all_tenants BOOLEAN,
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
        RAISE EXCEPTION 'Forbidden: KB admin privileges required' USING ERRCODE = '42501';
    END IF;
    RETURN QUERY
    SELECT t.id, t.token_name, t.tenant_id, t.all_tenants, t.scope_id, t.include_global,
           t.allowed_categories, t.is_active, t.expires_at, t.last_used_at, t.created_by,
           t.metadata, t.created_at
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
            'CREATE INDEX %I ON knowledgebase.chunks USING hnsw (((embedding)::halfvec(%s)) halfvec_cosine_ops) WITH (m = %s, ef_construction = %s) WHERE tenant_id IS NULL AND vector_dims(embedding) = %s',
            v_idx_name,
            p_dimension,
            p_m,
            p_ef_construction,
            p_dimension
        );
    ELSE
        v_idx_name := 'idx_kb_chunks_hnsw_t_' || replace(p_tenant_id::text, '-', '_') || '_' || p_dimension;
        v_sql := format(
            'CREATE INDEX %I ON knowledgebase.chunks USING hnsw (((embedding)::halfvec(%s)) halfvec_cosine_ops) WITH (m = %s, ef_construction = %s) WHERE tenant_id = %L AND vector_dims(embedding) = %s',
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
          AND btrim(tok, '''') !~ '^[0-9]{1,2}$'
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
              AND btrim(tok, '''') !~ '^[0-9]{1,2}$'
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
              AND btrim(tok, '''') !~ '^[0-9]{1,2}$'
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
-- Search
-- ============================================================================
DO $$
BEGIN
    IF to_regtype('knowledgebase.search_result') IS NULL THEN
        CREATE TYPE knowledgebase.search_result AS (
            chunk_id UUID,
            document_id UUID,
            section_id UUID,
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
        );
    END IF;
END $$;

DROP FUNCTION IF EXISTS knowledgebase.search_hybrid(
    TEXT, VECTOR, INT, TEXT[], INT, INT, DOUBLE PRECISION, DOUBLE PRECISION, TEXT,
    DOUBLE PRECISION, INT, UUID, UUID, BOOLEAN, TEXT[], TEXT, TEXT
);

-- Hybrid search: HNSW vector candidates + strict/relaxed FTS candidates fused with RRF.
-- Candidate documents = readable documents narrowed by the caller's filters & CNF JSONB facet filter.
-- p_tenant_id / p_scope_id / p_include_global / p_allowed_categories / p_facet_filter only NARROW what the
-- principal may read; they never widen it. 'system' is excluded unless explicitly requested.
CREATE OR REPLACE FUNCTION knowledgebase.search_hybrid(
    p_query TEXT DEFAULT NULL,
    p_query_embedding VECTOR DEFAULT NULL,
    p_match_count INT DEFAULT 5,
    p_facet_filter JSONB DEFAULT NULL,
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
    p_model_name TEXT DEFAULT NULL,
    p_kb_token TEXT DEFAULT NULL
)
RETURNS SETOF knowledgebase.search_result
LANGUAGE plpgsql
SECURITY DEFINER
SET search_path = pg_catalog, public, extensions, knowledgebase
AS $$
DECLARE
    v_tsquery_strict tsquery;
    v_tsquery_or tsquery;
    v_limit INT := GREATEST(COALESCE(p_match_count, 5), 1);
    v_candidate_count INT;
    v_query_dim INT;
    v_vec_cte TEXT;
    v_fts_ctes TEXT;
    v_doc_filter TEXT;
    v_fts_doc_filter TEXT;
    v_acl_filter TEXT := '';
    v_facet_sql TEXT := '';
    v_prefer_sql TEXT := '0.0';
    v_ff RECORD;
    v_grp JSONB;
    v_grp_arr TEXT[];
    v_tok knowledgebase.access_tokens%ROWTYPE;
    v_uid UUID;
    v_eff_tenant_id UUID := p_tenant_id;
    v_eff_include_global BOOLEAN := COALESCE(p_include_global, TRUE);
    v_eff_all_tenants BOOLEAN := (p_tenant_id IS NULL);
    v_prefilter_threshold INT := 3000;
    v_use_prefilter BOOLEAN := FALSE;
    v_prefilter_doc_ids UUID[] := '{}'::uuid[];
    v_prefilter_chunk_count INT := 0;
    v_seed_facet_ids UUID[];
    v_found_all INT := 0;
    v_best_group_count INT := 2147483647;
    v_cur_group_ids UUID[];
    v_cur_group_count INT;
BEGIN
    IF p_query_embedding IS NULL AND (p_query IS NULL OR btrim(p_query) = '') THEN
        RAISE EXCEPTION 'Query text or query embedding is required';
    END IF;

    PERFORM knowledgebase._authorize(p_kb_token);

    -- Parse and validate CNF JSONB facet filter once per RPC call (zero per-row JSONB parsing).
    SELECT * INTO v_ff FROM knowledgebase._normalize_facet_filter(p_facet_filter);

    IF v_ff.all_keys IS NOT NULL THEN
        v_facet_sql := v_facet_sql || format(
            ' AND (SELECT COUNT(DISTINCT f.facet_key) FROM knowledgebase.document_facets df'
            || ' JOIN knowledgebase.facets f ON f.id = df.facet_id'
            || ' WHERE df.document_id = d.id AND f.facet_key = ANY(%L::text[])) = %s',
            v_ff.all_keys,
            cardinality(v_ff.all_keys)
        );
    END IF;

    FOR v_grp IN SELECT elem FROM jsonb_array_elements(v_ff.any_groups) AS elem LOOP
        SELECT ARRAY(SELECT jsonb_array_elements_text(v_grp)) INTO v_grp_arr;
        v_facet_sql := v_facet_sql || format(
            ' AND EXISTS (SELECT 1 FROM knowledgebase.document_facets df'
            || ' JOIN knowledgebase.facets f ON f.id = df.facet_id'
            || ' WHERE df.document_id = d.id AND f.facet_key = ANY(%L::text[]))',
            v_grp_arr
        );
    END LOOP;

    IF v_ff.none_keys IS NOT NULL THEN
        v_facet_sql := v_facet_sql || format(
            ' AND NOT EXISTS (SELECT 1 FROM knowledgebase.document_facets df'
            || ' JOIN knowledgebase.facets f ON f.id = df.facet_id'
            || ' WHERE df.document_id = d.id AND f.facet_key = ANY(%L::text[]))',
            v_ff.none_keys
        );
    END IF;

    IF v_ff.prefer_keys IS NOT NULL AND v_ff.prefer_boost > 0.0 THEN
        v_prefer_sql := format(
            '(SELECT (%s::DOUBLE PRECISION * COUNT(DISTINCT f.facet_key)::DOUBLE PRECISION / %s::DOUBLE PRECISION)'
            || ' FROM knowledgebase.chunks pc'
            || ' JOIN knowledgebase.document_facets df ON df.document_id = pc.document_id'
            || ' JOIN knowledgebase.facets f ON f.id = df.facet_id'
            || ' WHERE pc.id = COALESCE(vc.chunk_id, fc.chunk_id) AND f.facet_key = ANY(%L::text[]))',
            v_ff.prefer_boost,
            cardinality(v_ff.prefer_keys),
            v_ff.prefer_keys
        );
    END IF;

    IF p_kb_token IS NOT NULL THEN
        SELECT * INTO v_tok FROM knowledgebase.active_token();
        IF NOT FOUND THEN
            PERFORM set_config('knowledgebase.token_hash', '', true);
            RETURN;
        END IF;

        v_eff_include_global := v_eff_include_global AND v_tok.include_global;
        IF v_tok.tenant_id IS NOT NULL THEN
            v_eff_tenant_id := v_tok.tenant_id;
            v_eff_all_tenants := FALSE;
        ELSIF NOT v_tok.all_tenants THEN
            v_eff_tenant_id := NULL;
            v_eff_all_tenants := FALSE;
        END IF;

        IF v_tok.allowed_categories IS NOT NULL THEN
            v_acl_filter := v_acl_filter || format(
                ' AND d.top_level_category IS NOT NULL AND d.top_level_category = ANY(%L::text[])',
                v_tok.allowed_categories
            );
        ELSE
            v_acl_filter := v_acl_filter || ' AND d.top_level_category IS DISTINCT FROM ''system''';
        END IF;
        IF v_tok.scope_id IS NOT NULL THEN
            v_acl_filter := v_acl_filter || format(' AND d.scope_id = %L::uuid', v_tok.scope_id);
        END IF;
        v_acl_filter := v_acl_filter || format(
            ' AND ((d.tenant_id IS NULL AND %L::boolean AND d.owner_id IS NULL) OR (d.tenant_id IS NOT NULL AND (%L::boolean OR d.tenant_id = %L::uuid)))',
            v_tok.include_global,
            v_tok.all_tenants,
            v_tok.tenant_id
        );
    ELSIF NOT knowledgebase.is_kb_admin() THEN
        v_uid := auth.uid();
        IF v_uid IS NULL THEN
            PERFORM set_config('knowledgebase.token_hash', '', true);
            RETURN;
        END IF;
        v_acl_filter := format(
            ' AND NOT (d.tenant_id IS NULL AND d.owner_id IS NOT NULL AND d.owner_id <> %1$L::uuid)'
            || ' AND ((d.top_level_category IS DISTINCT FROM ''system'' AND d.tenant_id IS NULL AND d.owner_id = %1$L::uuid)'
            || ' OR knowledgebase.can_read_document_row(d.tenant_id, d.scope_id, d.owner_id, d.top_level_category))',
            v_uid
        );
    END IF;

    -- On global-only KBs (no tenant chunks), let p_tenant_id IS NULL callers hit the global partial HNSW index.
    IF v_eff_all_tenants
       AND NOT EXISTS (SELECT 1 FROM knowledgebase.chunks WHERE tenant_id IS NOT NULL LIMIT 1) THEN
        v_eff_all_tenants := FALSE;
    END IF;

    -- Correlated EXISTS with OFFSET 0 prevents Postgres from unnesting the ACL filter into a Hash Semi Join
    -- that would defeat the partial HNSW index scan and fall back to a Seq Scan + Sort on chunks.
    -- Instead, Postgres scans the HNSW / GIN index first and validates only candidate chunks via documents_pkey.
    v_doc_filter := format($df$
        EXISTS (
            SELECT 1
            FROM knowledgebase.documents d
            WHERE d.id = c.document_id
              AND (
                  ($14 AND d.tenant_id IS NULL
                   AND (d.scope_id IS NULL OR $13 IS NULL OR d.scope_id = $13))
                  OR (d.tenant_id IS NOT NULL
                      AND ($12 IS NULL OR d.tenant_id = $12)
                      AND ($13 IS NULL OR d.scope_id = $13))
              )
              AND (
                  ($11 IS NOT NULL AND d.top_level_category = ANY($11))
                  OR ($11 IS NULL AND d.top_level_category IS DISTINCT FROM 'system')
              )%s%s
            OFFSET 0
        )
    $df$, v_facet_sql, v_acl_filter);

    v_candidate_count := LEAST(COALESCE(p_candidate_count, GREATEST(v_limit * 10, 50)), 500);
    IF p_query_embedding IS NOT NULL THEN
        v_query_dim := vector_dims(p_query_embedding);
    END IF;

    BEGIN
        PERFORM set_config('hnsw.iterative_scan', 'relaxed_order', true);
        PERFORM set_config('hnsw.ef_search', GREATEST(COALESCE(p_ef_search, v_candidate_count * 2), 40)::text, true);
    EXCEPTION WHEN OTHERS THEN
        NULL;
    END;

    IF p_query IS NOT NULL AND btrim(p_query) <> '' THEN
        SELECT q.strict_query, q.relaxed_query INTO v_tsquery_strict, v_tsquery_or
        FROM knowledgebase.build_fts_queries(p_query, p_fts_config) q;
    END IF;

    v_fts_doc_filter := v_doc_filter;

    -- Adaptive pre-filter for selective positive facet filters (e.g. 1 equipment model = 200-3k chunks
    -- inside a 500k-chunk corpus): when <= v_prefilter_threshold chunks match, both vector search
    -- (exact cosine over idx_kb_chunks_doc_id -> 100% recall, zero HNSW iterative_scan starvation)
    -- and FTS (BitmapAnd of idx_kb_chunks_fts & idx_kb_chunks_doc_id) restrict strictly to matched_docs.
    -- Broad facets (> threshold) fall straight through to partial halfvec HNSW + GIN.
    IF v_ff.all_keys IS NOT NULL OR jsonb_array_length(v_ff.any_groups) > 0 THEN
        IF v_ff.all_keys IS NOT NULL THEN
            SELECT COUNT(*) INTO v_found_all
            FROM knowledgebase.facets
            WHERE facet_key = ANY(v_ff.all_keys);

            IF v_found_all < cardinality(v_ff.all_keys) THEN
                v_use_prefilter := TRUE;
                v_prefilter_doc_ids := '{}'::uuid[];
            ELSE
                SELECT ARRAY[f.id] INTO v_seed_facet_ids
                FROM knowledgebase.facets f
                WHERE f.facet_key = ANY(v_ff.all_keys)
                ORDER BY (
                    SELECT COUNT(*) FROM (
                        SELECT 1 FROM knowledgebase.document_facets df
                        WHERE df.facet_id = f.id
                        LIMIT 501
                    ) s
                ) ASC
                LIMIT 1;
            END IF;
        ELSE
            FOR v_grp IN SELECT elem FROM jsonb_array_elements(v_ff.any_groups) AS elem LOOP
                SELECT ARRAY(
                    SELECT f.id
                    FROM knowledgebase.facets f
                    WHERE f.facet_key = ANY(ARRAY(SELECT jsonb_array_elements_text(v_grp)))
                ) INTO v_cur_group_ids;

                IF COALESCE(cardinality(v_cur_group_ids), 0) = 0 THEN
                    v_use_prefilter := TRUE;
                    v_prefilter_doc_ids := '{}'::uuid[];
                    EXIT;
                END IF;

                SELECT COUNT(*) INTO v_cur_group_count
                FROM (
                    SELECT 1 FROM knowledgebase.document_facets df
                    WHERE df.facet_id = ANY(v_cur_group_ids)
                    LIMIT 501
                ) s;

                IF v_cur_group_count < v_best_group_count THEN
                    v_best_group_count := v_cur_group_count;
                    v_seed_facet_ids := v_cur_group_ids;
                END IF;
            END LOOP;
        END IF;

        IF NOT v_use_prefilter AND COALESCE(cardinality(v_seed_facet_ids), 0) > 0 THEN
            EXECUTE format($pf$
                WITH seed_docs AS (
                    SELECT DISTINCT df.document_id AS id
                    FROM knowledgebase.document_facets df
                    WHERE df.facet_id = ANY($1)
                ),
                matched_docs AS MATERIALIZED (
                    SELECT d.id
                    FROM seed_docs sd
                    JOIN knowledgebase.documents d ON d.id = sd.id
                    WHERE (
                          ($5 AND d.tenant_id IS NULL
                           AND (d.scope_id IS NULL OR $4 IS NULL OR d.scope_id = $4))
                          OR (d.tenant_id IS NOT NULL
                              AND ($3 IS NULL OR d.tenant_id = $3)
                              AND ($4 IS NULL OR d.scope_id = $4))
                      )
                      AND (
                          ($2 IS NOT NULL AND d.top_level_category = ANY($2))
                          OR ($2 IS NULL AND d.top_level_category IS DISTINCT FROM 'system')
                      )%s%s
                ),
                sampled_chunks AS (
                    SELECT 1
                    FROM matched_docs md
                    JOIN knowledgebase.chunks c ON c.document_id = md.id
                    LIMIT %s
                )
                SELECT
                    (SELECT COUNT(*)::INT FROM sampled_chunks),
                    CASE
                        WHEN (SELECT COUNT(*) FROM sampled_chunks) <= %s
                        THEN COALESCE((SELECT ARRAY_AGG(id) FROM matched_docs), '{}'::uuid[])
                        ELSE '{}'::uuid[]
                    END
            $pf$, v_facet_sql, v_acl_filter, v_prefilter_threshold + 1, v_prefilter_threshold)
            INTO v_prefilter_chunk_count, v_prefilter_doc_ids
            USING v_seed_facet_ids, p_allowed_categories, p_tenant_id, p_scope_id,
                  COALESCE(p_include_global, TRUE);

            IF v_prefilter_chunk_count <= v_prefilter_threshold THEN
                v_use_prefilter := TRUE;
            END IF;
        END IF;
    END IF;

    IF v_use_prefilter THEN
        IF COALESCE(cardinality(v_prefilter_doc_ids), 0) = 0 THEN
            v_fts_doc_filter := 'FALSE';
        ELSE
            v_fts_doc_filter := format('c.document_id = ANY(%L::uuid[])', v_prefilter_doc_ids);
        END IF;
    END IF;

    IF v_query_dim IS NOT NULL THEN
        IF v_use_prefilter AND COALESCE(cardinality(v_prefilter_doc_ids), 0) = 0 THEN
            v_vec_cte := 'SELECT NULL::UUID AS chunk_id, NULL::DOUBLE PRECISION AS vector_similarity, NULL::BIGINT AS vector_rank, NULL::TSVECTOR AS search_vector WHERE FALSE';
        ELSIF v_use_prefilter THEN
            -- Exact pre-filtered cosine scan over idx_kb_chunks_doc_id (the + 0.0 expression prevents
            -- Postgres from picking the global HNSW graph and guarantees 100% exact recall).
            v_vec_cte := format($v$
                SELECT
                    c.id AS chunk_id,
                    (1 - ((c.embedding::halfvec(%1$s)) <=> ($1::halfvec(%1$s))))::DOUBLE PRECISION AS vector_similarity,
                    ROW_NUMBER() OVER (ORDER BY ((c.embedding::halfvec(%1$s)) <=> ($1::halfvec(%1$s))) + 0.0) AS vector_rank,
                    c.search_vector
                FROM knowledgebase.chunks c
                WHERE c.document_id = ANY(%2$L::uuid[])
                  AND c.embedding IS NOT NULL
                  AND vector_dims(c.embedding) = %1$s
                  AND ($2 IS NULL OR (c.metadata ->> 'model') = $2)
                  AND ($3 IS NULL OR (1 - ((c.embedding::halfvec(%1$s)) <=> ($1::halfvec(%1$s)))) >= $3)
                ORDER BY ((c.embedding::halfvec(%1$s)) <=> ($1::halfvec(%1$s))) + 0.0
                LIMIT $4
            $v$, v_query_dim, v_prefilter_doc_ids);
        ELSIF v_eff_tenant_id IS NULL AND NOT v_eff_all_tenants AND v_eff_include_global THEN
            -- Global-only: hits partial HNSW idx_kb_chunks_hnsw_g_<dim>
            v_vec_cte := format($v$
                SELECT
                    c.id AS chunk_id,
                    (1 - ((c.embedding::halfvec(%1$s)) <=> ($1::halfvec(%1$s))))::DOUBLE PRECISION AS vector_similarity,
                    ROW_NUMBER() OVER (ORDER BY (c.embedding::halfvec(%1$s)) <=> ($1::halfvec(%1$s))) AS vector_rank,
                    c.search_vector
                FROM knowledgebase.chunks c
                WHERE c.embedding IS NOT NULL
                  AND c.tenant_id IS NULL
                  AND vector_dims(c.embedding) = %1$s
                  AND %2$s
                  AND ($2 IS NULL OR (c.metadata ->> 'model') = $2)
                  AND ($3 IS NULL OR (1 - ((c.embedding::halfvec(%1$s)) <=> ($1::halfvec(%1$s)))) >= $3)
                ORDER BY (c.embedding::halfvec(%1$s)) <=> ($1::halfvec(%1$s))
                LIMIT $4
            $v$, v_query_dim, v_doc_filter);
        ELSIF v_eff_tenant_id IS NOT NULL AND NOT v_eff_include_global THEN
            -- Single-tenant only: hits partial HNSW idx_kb_chunks_hnsw_t_<tenant>_<dim>
            v_vec_cte := format($v$
                SELECT
                    c.id AS chunk_id,
                    (1 - ((c.embedding::halfvec(%1$s)) <=> ($1::halfvec(%1$s))))::DOUBLE PRECISION AS vector_similarity,
                    ROW_NUMBER() OVER (ORDER BY (c.embedding::halfvec(%1$s)) <=> ($1::halfvec(%1$s))) AS vector_rank,
                    c.search_vector
                FROM knowledgebase.chunks c
                WHERE c.embedding IS NOT NULL
                  AND c.tenant_id = %2$L::uuid
                  AND vector_dims(c.embedding) = %1$s
                  AND %3$s
                  AND ($2 IS NULL OR (c.metadata ->> 'model') = $2)
                  AND ($3 IS NULL OR (1 - ((c.embedding::halfvec(%1$s)) <=> ($1::halfvec(%1$s)))) >= $3)
                ORDER BY (c.embedding::halfvec(%1$s)) <=> ($1::halfvec(%1$s))
                LIMIT $4
            $v$, v_query_dim, v_eff_tenant_id, v_doc_filter);
        ELSIF v_eff_tenant_id IS NOT NULL AND v_eff_include_global THEN
            -- Single-tenant + global: merges top-K from idx_kb_chunks_hnsw_g_<dim> and idx_kb_chunks_hnsw_t_<tenant>_<dim>
            v_vec_cte := format($v$
                SELECT
                    combined.chunk_id,
                    combined.vector_similarity,
                    ROW_NUMBER() OVER (ORDER BY combined.dist) AS vector_rank,
                    combined.search_vector
                FROM (
                    (
                        SELECT
                            c.id AS chunk_id,
                            ((c.embedding::halfvec(%1$s)) <=> ($1::halfvec(%1$s))) AS dist,
                            (1 - ((c.embedding::halfvec(%1$s)) <=> ($1::halfvec(%1$s))))::DOUBLE PRECISION AS vector_similarity,
                            c.search_vector
                        FROM knowledgebase.chunks c
                        WHERE c.embedding IS NOT NULL
                          AND c.tenant_id IS NULL
                          AND vector_dims(c.embedding) = %1$s
                          AND %3$s
                          AND ($2 IS NULL OR (c.metadata ->> 'model') = $2)
                          AND ($3 IS NULL OR (1 - ((c.embedding::halfvec(%1$s)) <=> ($1::halfvec(%1$s)))) >= $3)
                        ORDER BY (c.embedding::halfvec(%1$s)) <=> ($1::halfvec(%1$s))
                        LIMIT $4
                    )
                    UNION ALL
                    (
                        SELECT
                            c.id AS chunk_id,
                            ((c.embedding::halfvec(%1$s)) <=> ($1::halfvec(%1$s))) AS dist,
                            (1 - ((c.embedding::halfvec(%1$s)) <=> ($1::halfvec(%1$s))))::DOUBLE PRECISION AS vector_similarity,
                            c.search_vector
                        FROM knowledgebase.chunks c
                        WHERE c.embedding IS NOT NULL
                          AND c.tenant_id = %2$L::uuid
                          AND vector_dims(c.embedding) = %1$s
                          AND %3$s
                          AND ($2 IS NULL OR (c.metadata ->> 'model') = $2)
                          AND ($3 IS NULL OR (1 - ((c.embedding::halfvec(%1$s)) <=> ($1::halfvec(%1$s)))) >= $3)
                        ORDER BY (c.embedding::halfvec(%1$s)) <=> ($1::halfvec(%1$s))
                        LIMIT $4
                    )
                ) combined
                ORDER BY combined.dist
                LIMIT $4
            $v$, v_query_dim, v_eff_tenant_id, v_doc_filter);
        ELSIF NOT v_eff_include_global AND NOT v_eff_all_tenants THEN
            v_vec_cte := 'SELECT NULL::UUID AS chunk_id, NULL::DOUBLE PRECISION AS vector_similarity, NULL::BIGINT AS vector_rank, NULL::TSVECTOR AS search_vector WHERE FALSE';
        ELSE
            -- Multi-tenant without a specific p_tenant_id filter
            v_vec_cte := format($v$
                SELECT
                    c.id AS chunk_id,
                    (1 - ((c.embedding::halfvec(%1$s)) <=> ($1::halfvec(%1$s))))::DOUBLE PRECISION AS vector_similarity,
                    ROW_NUMBER() OVER (ORDER BY (c.embedding::halfvec(%1$s)) <=> ($1::halfvec(%1$s))) AS vector_rank,
                    c.search_vector
                FROM knowledgebase.chunks c
                WHERE c.embedding IS NOT NULL
                  AND vector_dims(c.embedding) = %1$s
                  AND %2$s
                  AND ($2 IS NULL OR (c.metadata ->> 'model') = $2)
                  AND ($3 IS NULL OR (1 - ((c.embedding::halfvec(%1$s)) <=> ($1::halfvec(%1$s)))) >= $3)
                ORDER BY (c.embedding::halfvec(%1$s)) <=> ($1::halfvec(%1$s))
                LIMIT $4
            $v$, v_query_dim, v_doc_filter);
        END IF;
    ELSE
        v_vec_cte := 'SELECT NULL::UUID AS chunk_id, NULL::DOUBLE PRECISION AS vector_similarity, NULL::BIGINT AS vector_rank, NULL::TSVECTOR AS search_vector WHERE FALSE';
    END IF;

    IF v_use_prefilter AND COALESCE(cardinality(v_prefilter_doc_ids), 0) = 0 THEN
        v_fts_ctes := $f$
        fts_candidates AS (
            SELECT NULL::UUID AS chunk_id, NULL::REAL AS fts_score, FALSE AS is_strict, NULL::BIGINT AS text_rank WHERE FALSE
        )
        $f$;
    ELSIF v_query_dim IS NOT NULL AND (v_tsquery_strict IS NOT NULL OR v_tsquery_or IS NOT NULL) THEN
        -- Hybrid mode: global strict-AND GIN scan (catches exact rare tokens outside HNSW top-K)
        -- PLUS zero-I/O in-pool relaxed-OR lexical rescoring over the materialized HNSW candidates.
        v_fts_ctes := format($f$
        fts_strict AS MATERIALIZED (
            SELECT c.id AS chunk_id, (2.0 * ts_rank_cd(c.search_vector, $5, 32))::REAL AS fts_score, TRUE AS is_strict
            FROM knowledgebase.chunks c
            WHERE $5 IS NOT NULL
              AND c.search_vector @@ $5
              AND %1$s
            ORDER BY ts_rank_cd(c.search_vector, $5, 32) DESC, c.id ASC
            LIMIT $4
        ),
        fts_in_pool AS (
            SELECT vc.chunk_id, ts_rank_cd(vc.search_vector, $6, 32)::REAL AS fts_score, FALSE AS is_strict
            FROM vector_candidates vc
            WHERE $6 IS NOT NULL
              AND vc.search_vector @@ $6
              AND NOT EXISTS (SELECT 1 FROM fts_strict fs WHERE fs.chunk_id = vc.chunk_id)
        ),
        fts_scored AS (
            SELECT chunk_id, fts_score, is_strict FROM fts_strict
            UNION ALL
            SELECT chunk_id, fts_score, is_strict FROM fts_in_pool
        ),
        fts_candidates AS (
            SELECT fs.chunk_id, fs.fts_score, fs.is_strict,
                   ROW_NUMBER() OVER (ORDER BY fs.is_strict DESC, fs.fts_score DESC, fs.chunk_id ASC) AS text_rank
            FROM fts_scored fs
            ORDER BY fs.is_strict DESC, fs.fts_score DESC, fs.chunk_id ASC
            LIMIT $4
        )
        $f$, v_fts_doc_filter);
    ELSIF v_tsquery_strict IS NOT NULL OR v_tsquery_or IS NOT NULL THEN
        -- FTS-only mode: strict-AND GIN scan with corpus-wide relaxed-OR fallback when strict returns 0 rows.
        v_fts_ctes := format($f$
        fts_strict AS MATERIALIZED (
            SELECT c.id AS chunk_id, (2.0 * ts_rank_cd(c.search_vector, $5, 32))::REAL AS fts_score, TRUE AS is_strict
            FROM knowledgebase.chunks c
            WHERE $5 IS NOT NULL
              AND c.search_vector @@ $5
              AND %1$s
            ORDER BY ts_rank_cd(c.search_vector, $5, 32) DESC, c.id ASC
            LIMIT $4
        ),
        fts_scored AS (
            SELECT chunk_id, fts_score, is_strict FROM fts_strict
            UNION ALL
            SELECT c.id, ts_rank_cd(c.search_vector, $6, 32)::REAL, FALSE
            FROM knowledgebase.chunks c
            WHERE NOT EXISTS (SELECT 1 FROM fts_strict)
              AND $6 IS NOT NULL
              AND c.search_vector @@ $6
              AND %1$s
        ),
        fts_candidates AS (
            SELECT fs.chunk_id, fs.fts_score, fs.is_strict,
                   ROW_NUMBER() OVER (ORDER BY fs.fts_score DESC, fs.chunk_id ASC) AS text_rank
            FROM fts_scored fs
            ORDER BY fs.fts_score DESC, fs.chunk_id ASC
            LIMIT $4
        )
        $f$, v_fts_doc_filter);
    ELSE
        v_fts_ctes := $f$
        fts_candidates AS (
            SELECT NULL::UUID AS chunk_id, NULL::REAL AS fts_score, FALSE AS is_strict, NULL::BIGINT AS text_rank WHERE FALSE
        )
        $f$;
    END IF;

    BEGIN
        RETURN QUERY EXECUTE format($q$
            WITH vector_candidates AS MATERIALIZED (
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
                            WHEN fc.text_rank IS NOT NULL THEN (($8 * 0.10 * LEAST(GREATEST(fc.fts_score::DOUBLE PRECISION, 0.0), 1.0)) / ($9 + fc.text_rank))
                            ELSE 0.0
                        END)
                        +
                        (%s)
                    )::DOUBLE PRECISION AS rrf_score
                FROM vector_candidates vc
                FULL OUTER JOIN fts_candidates fc ON vc.chunk_id = fc.chunk_id
            ),
            top_candidates AS (
                SELECT * FROM fused ORDER BY rrf_score DESC LIMIT $10
            )
            SELECT
                c.id, d.id, c.section_id, d.title, ds.heading, c.content,
                c.metadata ->> 'facet_path', c.metadata,
                tc.vector_similarity, tc.text_score, tc.rrf_score, tc.vector_rank, tc.text_rank
            FROM top_candidates tc
            JOIN knowledgebase.chunks c ON c.id = tc.chunk_id
            JOIN knowledgebase.documents d ON d.id = c.document_id
            LEFT JOIN knowledgebase.document_sections ds ON ds.id = c.section_id
            ORDER BY tc.rrf_score DESC, d.title ASC
        $q$, v_vec_cte, v_fts_ctes, v_prefer_sql)
        USING p_query_embedding, p_model_name, p_min_vector_similarity, v_candidate_count,
              v_tsquery_strict, v_tsquery_or,
              GREATEST(COALESCE(p_vector_weight, 1.0), 0.0),
              GREATEST(COALESCE(p_text_weight, 1.0), 0.0),
              GREATEST(COALESCE(p_rrf_k, 60), 1),
              v_limit, p_allowed_categories, p_tenant_id, p_scope_id, COALESCE(p_include_global, TRUE);
        PERFORM set_config('knowledgebase.token_hash', '', true);
    EXCEPTION WHEN OTHERS THEN
        PERFORM set_config('knowledgebase.token_hash', '', true);
        RAISE;
    END;
END;
$$;

DROP FUNCTION IF EXISTS knowledgebase.search_vector(
    VECTOR, INT, TEXT[], DOUBLE PRECISION, INT, UUID, UUID, BOOLEAN, TEXT[], TEXT, TEXT
);

-- Vector-only search (same access and filters as search_hybrid).
CREATE OR REPLACE FUNCTION knowledgebase.search_vector(
    p_query_embedding VECTOR,
    p_match_count INT DEFAULT 5,
    p_facet_filter JSONB DEFAULT NULL,
    p_min_vector_similarity DOUBLE PRECISION DEFAULT NULL,
    p_ef_search INT DEFAULT NULL,
    p_tenant_id UUID DEFAULT NULL,
    p_scope_id UUID DEFAULT NULL,
    p_include_global BOOLEAN DEFAULT TRUE,
    p_allowed_categories TEXT[] DEFAULT NULL,
    p_model_name TEXT DEFAULT NULL,
    p_kb_token TEXT DEFAULT NULL
)
RETURNS SETOF knowledgebase.search_result
LANGUAGE sql
SET search_path = pg_catalog, public, extensions, knowledgebase
AS $$
    SELECT r.chunk_id, r.document_id, r.section_id, r.document_title, r.section_title, r.chunk_text,
           r.facet_path, r.metadata, r.vector_score, NULL::REAL, r.hybrid_score, r.vector_rank, NULL::INT
    FROM knowledgebase.search_hybrid(
        p_query_embedding => p_query_embedding,
        p_match_count => p_match_count,
        p_facet_filter => p_facet_filter,
        p_candidate_count => GREATEST(COALESCE(p_match_count, 5), 1),
        p_text_weight => 0.0,
        p_min_vector_similarity => p_min_vector_similarity,
        p_ef_search => p_ef_search,
        p_tenant_id => p_tenant_id,
        p_scope_id => p_scope_id,
        p_include_global => p_include_global,
        p_allowed_categories => p_allowed_categories,
        p_model_name => p_model_name,
        p_kb_token => p_kb_token
    ) r
    ORDER BY r.hybrid_score DESC, r.vector_score DESC, r.document_title ASC;
$$;

DROP FUNCTION IF EXISTS knowledgebase.search_fts(
    TEXT, INT, TEXT[], TEXT, UUID, UUID, BOOLEAN, TEXT[], TEXT
);

-- Full-text-only search (same access and filters as search_hybrid).
CREATE OR REPLACE FUNCTION knowledgebase.search_fts(
    p_query TEXT,
    p_match_count INT DEFAULT 5,
    p_facet_filter JSONB DEFAULT NULL,
    p_fts_config TEXT DEFAULT 'english',
    p_tenant_id UUID DEFAULT NULL,
    p_scope_id UUID DEFAULT NULL,
    p_include_global BOOLEAN DEFAULT TRUE,
    p_allowed_categories TEXT[] DEFAULT NULL,
    p_kb_token TEXT DEFAULT NULL
)
RETURNS SETOF knowledgebase.search_result
LANGUAGE sql
SET search_path = pg_catalog, public, extensions, knowledgebase
AS $$
    SELECT r.chunk_id, r.document_id, r.section_id, r.document_title, r.section_title, r.chunk_text,
           r.facet_path, r.metadata, NULL::DOUBLE PRECISION, r.text_score, r.hybrid_score,
           NULL::INT, r.text_rank
    FROM knowledgebase.search_hybrid(
        p_query => p_query,
        p_match_count => p_match_count,
        p_facet_filter => p_facet_filter,
        p_candidate_count => GREATEST(COALESCE(p_match_count, 5), 1),
        p_vector_weight => 0.0,
        p_fts_config => p_fts_config,
        p_tenant_id => p_tenant_id,
        p_scope_id => p_scope_id,
        p_include_global => p_include_global,
        p_allowed_categories => p_allowed_categories,
        p_kb_token => p_kb_token
    ) r
    ORDER BY r.hybrid_score DESC, r.text_score DESC, r.document_title ASC;
$$;

DROP FUNCTION IF EXISTS knowledgebase.get_facets(TEXT, TEXT);

-- Facet tree with the number of documents the principal can read under each facet
-- (optionally narrowed by a CNF JSONB facet filter for dynamic faceted navigation).
CREATE OR REPLACE FUNCTION knowledgebase.get_facets(
    p_facet_type TEXT DEFAULT NULL,
    p_facet_filter JSONB DEFAULT NULL,
    p_kb_token TEXT DEFAULT NULL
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
BEGIN
    PERFORM knowledgebase._authorize(p_kb_token);
    BEGIN
        RETURN QUERY
        WITH readable AS MATERIALIZED (
            SELECT knowledgebase.readable_document_ids(p_facet_filter => p_facet_filter) AS id
        )
        SELECT f.id, f.facet_type, f.facet_key, f.label, f.parent_facet_id, f.sort_order,
               COUNT(r.id)
        FROM knowledgebase.facets f
        JOIN knowledgebase.document_facets df ON df.facet_id = f.id
        JOIN readable r ON r.id = df.document_id
        WHERE p_facet_type IS NULL OR f.facet_type = p_facet_type
        GROUP BY f.id, f.facet_type, f.facet_key, f.label, f.parent_facet_id, f.sort_order
        HAVING COUNT(r.id) > 0
        ORDER BY f.facet_type ASC, f.sort_order ASC, f.label ASC;
        PERFORM set_config('knowledgebase.token_hash', '', true);
    EXCEPTION WHEN OTHERS THEN
        PERFORM set_config('knowledgebase.token_hash', '', true);
        RAISE;
    END;
END;
$$;

-- All chunks of the given documents (in order), limited to documents the principal can read.
CREATE OR REPLACE FUNCTION knowledgebase.expand_context(
    p_document_ids UUID[],
    p_kb_token TEXT DEFAULT NULL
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
BEGIN
    PERFORM knowledgebase._authorize(p_kb_token);
    BEGIN
        RETURN QUERY
        SELECT c.document_id, c.section_id, c.chunk_index, c.content
        FROM knowledgebase.chunks c
        WHERE c.document_id IN (
            SELECT knowledgebase.readable_document_ids(
                p_document_ids => COALESCE(p_document_ids, '{}'::uuid[])
            )
        )
        ORDER BY c.document_id, c.chunk_index;
        PERFORM set_config('knowledgebase.token_hash', '', true);
    EXCEPTION WHEN OTHERS THEN
        PERFORM set_config('knowledgebase.token_hash', '', true);
        RAISE;
    END;
END;
$$;


-- Create the given facets (or find the existing ones) and return their ids, for linking to documents.
-- facet_key is unique across tenants while facets RLS hides rows the caller has no document for, so
-- this SECURITY DEFINER function is the only facet write path for ingestion. It answers solely for
-- the keys passed in and never says whether a row already existed.
-- An existing row is updated only when every document linked to it is writable by the caller, so one
-- tenant cannot relabel a facet another tenant uses.
--
-- p_facets: [{facet_type, facet_key, label, sort_order, metadata}]
CREATE OR REPLACE FUNCTION knowledgebase.ensure_facets(p_facets JSONB)
RETURNS TABLE (facet_key TEXT, facet_id UUID)
LANGUAGE plpgsql
SECURITY DEFINER
SET search_path = pg_catalog, public, extensions, knowledgebase
AS $$
#variable_conflict use_column
BEGIN
    IF NOT knowledgebase.can_manage_facets() THEN
        RAISE EXCEPTION 'ensure_facets: knowledgebase.ingest permission is required' USING ERRCODE = '42501';
    END IF;

    INSERT INTO knowledgebase.facets AS f (facet_type, facet_key, label, sort_order, metadata)
    SELECT DISTINCT ON (x.facet_key)
           x.facet_type, x.facet_key, x.label, COALESCE(x.sort_order, 0), COALESCE(x.metadata, '{}'::jsonb)
    FROM jsonb_to_recordset(COALESCE(p_facets, '[]'::jsonb)) AS x(
        facet_type TEXT, facet_key TEXT, label TEXT, sort_order INT, metadata JSONB
    )
    ORDER BY x.facet_key
    ON CONFLICT (facet_key) DO UPDATE SET
        facet_type = EXCLUDED.facet_type,
        label = EXCLUDED.label,
        sort_order = EXCLUDED.sort_order,
        metadata = EXCLUDED.metadata
    -- CASE: the per-document check runs only when something would change.
    WHERE CASE
        WHEN (f.facet_type, f.label, f.sort_order, f.metadata)
             IS NOT DISTINCT FROM (EXCLUDED.facet_type, EXCLUDED.label, EXCLUDED.sort_order, EXCLUDED.metadata)
        THEN FALSE
        ELSE NOT EXISTS (
            SELECT 1 FROM knowledgebase.document_facets df
            WHERE df.facet_id = f.id AND NOT knowledgebase.can_write_document(df.document_id)
        )
    END;

    RETURN QUERY
    SELECT f.facet_key, f.id
    FROM knowledgebase.facets f
    WHERE f.facet_key IN (SELECT x ->> 'facet_key' FROM jsonb_array_elements(COALESCE(p_facets, '[]'::jsonb)) AS x);
END;
$$;

-- ============================================================================
-- Ingestion API: one document = one transaction.
-- ============================================================================
-- Replaces a document's content atomically: the document row (with its ingestion
-- fingerprint), its section tree, its chunks and its facet links are written in one
-- transaction, so a failure leaves the previous version intact and the next sync
-- retries the document instead of skipping it on a fingerprint that was saved early.
--
-- SECURITY INVOKER: every write goes through the caller's RLS policies, exactly as
-- direct table writes would. Facets are the exception, see knowledgebase.ensure_facets.
--
-- p_document: {document_key, title, top_level_category, metadata, checksum,
--              tenant_id?, scope_id?, owner_id?}
--   document_key is looked up in one space only: the given tenant, or without tenant_id the
--   owner's personal documents / the global KB. Equal keys elsewhere are other documents.
--   owner_id key absent  -> new rows get auth.uid(), existing rows keep their owner;
--   owner_id key = null  -> public document.
-- p_sections: [{id, parent_section_id, heading, level, sort_order, metadata}]
--   ids are client-generated UUIDs; parents must reference ids in the same array.
-- p_chunks:   [{section_id, chunk_index, content, metadata, token_count, char_count, embedding}]
-- p_facets:   [{facet_type, facet_key, label, sort_order, metadata}]
CREATE OR REPLACE FUNCTION knowledgebase.sync_document(
    p_document JSONB,
    p_sections JSONB DEFAULT '[]'::jsonb,
    p_chunks JSONB DEFAULT '[]'::jsonb,
    p_facets JSONB DEFAULT '[]'::jsonb
)
RETURNS UUID
LANGUAGE plpgsql
SECURITY INVOKER
SET search_path = pg_catalog, public, extensions, knowledgebase
AS $$
DECLARE
    v_doc_id UUID;
    v_has_owner BOOLEAN := p_document ? 'owner_id';
    v_owner UUID := NULLIF(p_document ->> 'owner_id', '')::uuid;
    v_tenant UUID := NULLIF(p_document ->> 'tenant_id', '')::uuid;
BEGIN
    IF COALESCE(p_document ->> 'document_key', '') = '' THEN
        RAISE EXCEPTION 'sync_document: document_key is required' USING ERRCODE = '22023';
    END IF;

    IF NOT v_has_owner THEN
        v_owner := auth.uid();
        -- Nobody named an owner: a KB admin re-syncing a global document updates it in place
        -- instead of creating a personal copy.
        IF v_tenant IS NULL AND v_owner IS NOT NULL AND knowledgebase.is_kb_admin()
           AND NOT EXISTS (SELECT 1 FROM knowledgebase.documents g
                           WHERE g.document_key = p_document ->> 'document_key'
                             AND g.tenant_id IS NULL AND g.owner_id = v_owner)
           AND EXISTS (SELECT 1 FROM knowledgebase.documents g
                       WHERE g.document_key = p_document ->> 'document_key'
                         AND g.tenant_id IS NULL AND g.owner_id IS NULL) THEN
            v_owner := NULL;
        END IF;
    END IF;

    INSERT INTO knowledgebase.documents AS d
        (document_key, title, top_level_category, owner_id, tenant_id, scope_id, metadata, checksum)
    VALUES (
        p_document ->> 'document_key',
        p_document ->> 'title',
        p_document ->> 'top_level_category',
        v_owner,
        v_tenant,
        NULLIF(p_document ->> 'scope_id', '')::uuid,
        COALESCE(p_document -> 'metadata', '{}'::jsonb),
        p_document ->> 'checksum'
    )
    ON CONFLICT (document_key, tenant_id, (CASE WHEN tenant_id IS NULL THEN owner_id END)) DO UPDATE SET
        title = EXCLUDED.title,
        top_level_category = EXCLUDED.top_level_category,
        owner_id = CASE WHEN v_has_owner THEN EXCLUDED.owner_id ELSE d.owner_id END,
        scope_id = CASE WHEN p_document ? 'scope_id' THEN EXCLUDED.scope_id ELSE d.scope_id END,
        metadata = EXCLUDED.metadata,
        checksum = EXCLUDED.checksum
    RETURNING d.id INTO v_doc_id;

    -- Full replacement: chunks first (they reference sections), then the section tree.
    DELETE FROM knowledgebase.chunks WHERE document_id = v_doc_id;
    DELETE FROM knowledgebase.document_sections WHERE document_id = v_doc_id;
    DELETE FROM knowledgebase.document_facets WHERE document_id = v_doc_id;

    -- One statement: self-referencing parent FKs are checked at statement end.
    INSERT INTO knowledgebase.document_sections
        (id, document_id, parent_section_id, heading, level, sort_order, metadata)
    SELECT s.id, v_doc_id, s.parent_section_id, s.heading, s.level, s.sort_order,
           COALESCE(s.metadata, '{}'::jsonb)
    FROM jsonb_to_recordset(COALESCE(p_sections, '[]'::jsonb)) AS s(
        id UUID, parent_section_id UUID, heading TEXT, level INT, sort_order INT, metadata JSONB
    );

    INSERT INTO knowledgebase.chunks
        (document_id, section_id, chunk_index, content, metadata, token_count, char_count, embedding)
    SELECT v_doc_id, c.section_id, c.chunk_index, c.content, COALESCE(c.metadata, '{}'::jsonb),
           c.token_count, c.char_count, (c.embedding)::text::vector
    FROM jsonb_to_recordset(COALESCE(p_chunks, '[]'::jsonb)) AS c(
        section_id UUID, chunk_index INT, content TEXT, metadata JSONB,
        token_count INT, char_count INT, embedding JSONB
    );

    IF jsonb_array_length(COALESCE(p_facets, '[]'::jsonb)) > 0 THEN
        INSERT INTO knowledgebase.document_facets (document_id, facet_id)
        SELECT v_doc_id, e.facet_id FROM knowledgebase.ensure_facets(p_facets) AS e
        ON CONFLICT (document_id, facet_id) DO NOTHING;
    END IF;

    RETURN v_doc_id;
END;
$$;


-- ============================================================================
-- Grants: deny by default, then the public surface.
-- ============================================================================
REVOKE EXECUTE ON ALL FUNCTIONS IN SCHEMA knowledgebase FROM PUBLIC, anon, authenticated;
ALTER DEFAULT PRIVILEGES IN SCHEMA knowledgebase REVOKE EXECUTE ON FUNCTIONS FROM PUBLIC;
DO $$
BEGIN
    IF EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'service_role') THEN
        REVOKE EXECUTE ON ALL FUNCTIONS IN SCHEMA knowledgebase FROM service_role;
    END IF;
END $$;

-- Search API: anon (with p_kb_token) and authenticated.
GRANT EXECUTE ON FUNCTION knowledgebase.search_hybrid(
    TEXT, VECTOR, INT, JSONB, INT, INT, DOUBLE PRECISION, DOUBLE PRECISION, TEXT,
    DOUBLE PRECISION, INT, UUID, UUID, BOOLEAN, TEXT[], TEXT, TEXT
) TO anon, authenticated;
GRANT EXECUTE ON FUNCTION knowledgebase.search_vector(
    VECTOR, INT, JSONB, DOUBLE PRECISION, INT, UUID, UUID, BOOLEAN, TEXT[], TEXT, TEXT
) TO anon, authenticated;
GRANT EXECUTE ON FUNCTION knowledgebase.search_fts(
    TEXT, INT, JSONB, TEXT, UUID, UUID, BOOLEAN, TEXT[], TEXT
) TO anon, authenticated;
GRANT EXECUTE ON FUNCTION knowledgebase.get_facets(TEXT, JSONB, TEXT) TO anon, authenticated;
GRANT EXECUTE ON FUNCTION knowledgebase.expand_context(UUID[], TEXT) TO anon, authenticated;

-- Used by RLS policies (evaluated as the calling role) and by clients.
GRANT EXECUTE ON FUNCTION knowledgebase.is_dba() TO authenticated;
GRANT EXECUTE ON FUNCTION knowledgebase.is_kb_admin() TO authenticated;
GRANT EXECUTE ON FUNCTION knowledgebase.can_read_document_row(UUID, UUID, UUID, TEXT) TO authenticated;
GRANT EXECUTE ON FUNCTION knowledgebase.can_write_document_row(UUID, UUID, UUID, TEXT) TO authenticated;
GRANT EXECUTE ON FUNCTION knowledgebase.can_read_document(UUID) TO authenticated;
GRANT EXECUTE ON FUNCTION knowledgebase.can_write_document(UUID) TO authenticated;
GRANT EXECUTE ON FUNCTION knowledgebase.can_manage_facets() TO authenticated;
GRANT EXECUTE ON FUNCTION knowledgebase.list_vector_indexes(UUID) TO authenticated;

-- Ingestion (SECURITY INVOKER: the caller's RLS policies apply to every write).
GRANT EXECUTE ON FUNCTION knowledgebase.sync_document(JSONB, JSONB, JSONB, JSONB) TO authenticated;
-- SECURITY DEFINER, checks can_manage_facets() itself.
GRANT EXECUTE ON FUNCTION knowledgebase.ensure_facets(JSONB) TO authenticated;

-- KB-admin token management (checked inside).
GRANT EXECUTE ON FUNCTION knowledgebase.create_access_token(TEXT, UUID, UUID, BOOLEAN, TEXT[], TIMESTAMPTZ, BOOLEAN, JSONB) TO authenticated;
GRANT EXECUTE ON FUNCTION knowledgebase.revoke_access_token(TEXT) TO authenticated;
GRANT EXECUTE ON FUNCTION knowledgebase.list_access_tokens(UUID) TO authenticated;

-- Everything else (_authorize, active_token, has_permission*, readable_document_ids,
-- hash_access_token, build_fts_queries, ensure/drop_vector_index, triggers) is internal.
