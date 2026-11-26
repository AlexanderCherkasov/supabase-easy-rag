-- ============================================================================
-- Supabase Easy RAG: PostgreSQL RPC Functions
-- Security Token Audit + Vector, Full-Text, and Hybrid Search RPCs
-- Supports TWO auth modes (see 01_schema.sql RLS guide):
--   1) Service-role / Machine token (p_kb_token) via assert_retrieval_access
--   2) Fine-grained RLS via auth.uid() — no token needed (Supabase RAG with Permissions)
-- ============================================================================

-- Helper function: Hash Access Token (SHA-256)
CREATE OR REPLACE FUNCTION knowledgebase.hash_access_token(p_token TEXT)
RETURNS TEXT
LANGUAGE sql
IMMUTABLE
AS $$
    SELECT encode(sha256(p_token::bytea), 'hex');
$$;

-- Security Assertion Function: Validates Token & Audit Trail
-- If p_kb_token is null/empty but auth.uid() exists -> RLS mode, no token check.
CREATE OR REPLACE FUNCTION knowledgebase.assert_retrieval_access(p_kb_token TEXT)
RETURNS UUID
LANGUAGE plpgsql
SECURITY DEFINER
SET search_path = pg_catalog, public, extensions, knowledgebase
AS $$
DECLARE
    v_access_token_id UUID;
    v_role TEXT;
BEGIN
    v_role := COALESCE(current_setting('request.jwt.claim.role', true), 'service_role');

    -- RLS mode: no token, but authenticated user via JWT -> skip token check
    -- Caller relies on RLS policies (documents.owner_id = auth.uid())
    IF (p_kb_token IS NULL OR btrim(p_kb_token) = '') AND auth.uid() IS NOT NULL THEN
        RETURN NULL; -- signal RLS path
    END IF;

    IF p_kb_token IS NULL OR btrim(p_kb_token) = '' THEN
        INSERT INTO knowledgebase.access_token_audit (access_token_id, event_type, user_id, metadata)
        VALUES (
            NULL,
            'failed_validation',
            auth.uid(),
            jsonb_build_object(
                'reason', 'missing_token',
                'actor_role', v_role
            )
        );
        RAISE EXCEPTION 'Knowledgebase token is required (or authenticate via Supabase Auth for RLS)';
    END IF;

    SELECT id
    INTO v_access_token_id
    FROM knowledgebase.access_tokens
    WHERE token_hash = knowledgebase.hash_access_token(p_kb_token)
      AND is_active = TRUE
      AND (expires_at IS NULL OR expires_at > NOW())
    LIMIT 1;

    IF v_access_token_id IS NULL THEN
        INSERT INTO knowledgebase.access_token_audit (access_token_id, event_type, user_id, metadata)
        VALUES (
            NULL,
            'failed_validation',
            auth.uid(),
            jsonb_build_object(
                'reason', 'invalid_token',
                'actor_role', v_role
            )
        );
        RAISE EXCEPTION 'Invalid knowledgebase token';
    END IF;

    UPDATE knowledgebase.access_tokens
    SET last_used_at = NOW(), updated_at = NOW()
    WHERE id = v_access_token_id;

    INSERT INTO knowledgebase.access_token_audit (access_token_id, event_type, user_id, metadata)
    VALUES (
        v_access_token_id,
        'used',
        auth.uid(),
        jsonb_build_object(
            'actor_role', v_role
        )
    );

    RETURN v_access_token_id;
END;
$$;

-- Helper: check if request is RLS-authenticated (auth.uid() exists) vs token
CREATE OR REPLACE FUNCTION knowledgebase.is_rls_authenticated()
RETURNS BOOLEAN
LANGUAGE sql
STABLE
AS $$
    SELECT auth.uid() IS NOT NULL;
$$;


-- ============================================================================
-- Dynamic Vector Index Management Functions (Tenant + Dimension)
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

GRANT EXECUTE ON FUNCTION knowledgebase.ensure_vector_index(INT, UUID, INT, INT) TO service_role, authenticated;
GRANT EXECUTE ON FUNCTION knowledgebase.drop_vector_index(INT, UUID) TO service_role, authenticated;
GRANT EXECUTE ON FUNCTION knowledgebase.list_vector_indexes(UUID) TO service_role, authenticated, anon;


-- 3. Upgraded Search RPCs with dynamic dimension safety & model scoping
-- Drop old signatures to guarantee clean migration
DROP FUNCTION IF EXISTS knowledgebase.match_chunks_by_embedding(text, vector, integer, text[], double precision, integer, uuid, uuid, boolean, text[]);
DROP FUNCTION IF EXISTS knowledgebase.match_chunks_by_embedding(text, vector, integer, text[], double precision, integer, uuid, uuid, boolean, text[], text);
DROP FUNCTION IF EXISTS knowledgebase.match_chunks_by_embedding_rls(vector, integer, text[], double precision, integer, uuid, uuid, boolean, text[]);
DROP FUNCTION IF EXISTS knowledgebase.match_chunks_by_embedding_rls(vector, integer, text[], double precision, integer, uuid, uuid, boolean, text[], text);
DROP FUNCTION IF EXISTS knowledgebase.search_chunks_hybrid(text, text, vector, integer, text[], integer, integer, double precision, double precision, text, double precision, integer, uuid, uuid, boolean, text[]);
DROP FUNCTION IF EXISTS knowledgebase.search_chunks_hybrid(text, text, vector, integer, text[], integer, integer, double precision, double precision, text, double precision, integer, uuid, uuid, boolean, text[], text);
DROP FUNCTION IF EXISTS knowledgebase.search_chunks_hybrid_rls(text, vector, integer, text[], integer, integer, double precision, double precision, text, double precision, integer, uuid, uuid, boolean, text[]);
DROP FUNCTION IF EXISTS knowledgebase.search_chunks_hybrid_rls(text, vector, integer, text[], integer, integer, double precision, double precision, text, double precision, integer, uuid, uuid, boolean, text[], text);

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

    -- Filter out 1-2 char / pure numeric noise tokens from relaxed OR query so digits like "1"
    -- never hijack hybrid RRF rankings on cross-lingual or multi-sentence queries.
    SELECT ARRAY_AGG(tok)
    INTO v_filtered_tokens
    FROM unnest(string_to_array(COALESCE(v_plain::text, ''), ' & ')) AS tok
    WHERE length(btrim(tok, '''')) >= 3
      AND btrim(tok, '''') !~ '^[0-9]+$';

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
        FROM unnest(string_to_array(COALESCE(v_ru_plain::text, ''), ' & ')) AS tok
        WHERE length(btrim(tok, '''')) >= 3
          AND btrim(tok, '''') !~ '^[0-9]+$';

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

-- 3.1 Vector Search RPC (Service Role / Token) — uses HNSW expression cast dispatch
CREATE OR REPLACE FUNCTION knowledgebase.match_chunks_by_embedding(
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
    v_query_dim INT;
    v_limit INT;
    v_sql TEXT;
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

    IF p_query_embedding IS NULL THEN
        RAISE EXCEPTION 'Query embedding is required';
    END IF;

    v_query_dim := vector_dims(p_query_embedding);
    v_limit := GREATEST(COALESCE(p_match_count, 5), 1);

    BEGIN
        PERFORM set_config('hnsw.iterative_scan', 'relaxed_order', true);
        PERFORM set_config('hnsw.ef_search', GREATEST(COALESCE(p_ef_search, v_limit * 10), 40)::text, true);
    EXCEPTION WHEN OTHERS THEN
        NULL;
    END;

    v_sql := format($q$
        WITH authorized_docs AS MATERIALIZED (
            SELECT d.id, d.title
            FROM knowledgebase.documents d
            WHERE (
                ($5 IS NOT NULL AND ($6 IS NULL OR d.top_level_category = ANY($6)))
                OR ($7 AND (($8 IS NOT NULL AND d.top_level_category = ANY($8)) OR d.top_level_category IS DISTINCT FROM 'system'))
                OR ($5 IS NULL AND NOT $7)
            )
            AND (
                ($5 IS NULL AND NOT $7)
                OR ($5 IS NOT NULL AND (
                    ($9 IS NULL AND ($10 IS NULL OR d.tenant_id = $10))
                    OR ($9 IS NOT NULL AND d.tenant_id = $9)
                ))
                OR ($7 AND (
                    ($12 AND d.tenant_id IS NULL AND knowledgebase.can_read_document_row(d.tenant_id, d.scope_id, d.owner_id, d.top_level_category, d.id))
                    OR (d.tenant_id IS NOT NULL
                        AND ($10 IS NULL OR d.tenant_id = $10)
                        AND ($11 IS NULL OR d.scope_id = $11)
                        AND knowledgebase.can_read_document_row(d.tenant_id, d.scope_id, d.owner_id, d.top_level_category, d.id)
                    )
                ))
            )
            AND (
                $13 IS NULL
                OR EXISTS (
                    SELECT 1
                    FROM knowledgebase.document_facets df
                    JOIN knowledgebase.facets f ON f.id = df.facet_id
                    WHERE df.document_id = d.id AND f.facet_key = ANY($13)
                )
            )
        ),
        candidates AS (
            SELECT
                c.id,
                c.document_id,
                c.section_id,
                c.content,
                c.metadata,
                (1 - ((c.embedding::vector(%1$s)) <=> ($1::vector(%1$s)))) AS v_score,
                ROW_NUMBER() OVER (ORDER BY (c.embedding::vector(%1$s)) <=> ($1::vector(%1$s))) AS v_rank
            FROM knowledgebase.chunks c
            WHERE c.embedding IS NOT NULL
              AND vector_dims(c.embedding) = %1$s
              AND c.document_id IN (SELECT id FROM authorized_docs)
              AND ($2 IS NULL OR (c.metadata ->> 'model') = $2)
              AND ($3 IS NULL OR (1 - ((c.embedding::vector(%1$s)) <=> ($1::vector(%1$s)))) >= $3)
            ORDER BY (c.embedding::vector(%1$s)) <=> ($1::vector(%1$s))
            LIMIT $4
        )
        SELECT
            c.id AS chunk_id,
            ad.id AS document_id,
            ad.title AS document_title,
            ds.heading AS section_title,
            c.content AS chunk_text,
            c.metadata ->> 'facet_path' AS facet_path,
            c.metadata AS metadata,
            c.v_score::DOUBLE PRECISION AS vector_score,
            NULL::REAL AS text_score,
            c.v_score::DOUBLE PRECISION AS hybrid_score,
            c.v_rank::INT AS vector_rank,
            NULL::INT AS text_rank
        FROM candidates c
        JOIN authorized_docs ad ON ad.id = c.document_id
        LEFT JOIN knowledgebase.document_sections ds ON ds.id = c.section_id
        ORDER BY c.v_score DESC, ad.title ASC
    $q$, v_query_dim);

    RETURN QUERY EXECUTE v_sql
    USING p_query_embedding, p_model_name, p_min_vector_similarity, v_limit,
          v_token_id, v_token_categories, v_is_rls, p_allowed_categories,
          v_tenant_id, p_tenant_id, p_scope_id, p_include_global, p_facet_keys;
END;
$$;

-- 3.2 Vector Search RLS-only RPC (SECURITY INVOKER) — uses HNSW expression cast dispatch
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
DECLARE
    v_query_dim INT;
    v_limit INT;
    v_sql TEXT;
BEGIN
    IF p_query_embedding IS NULL THEN
        RAISE EXCEPTION 'Query embedding is required';
    END IF;

    v_query_dim := vector_dims(p_query_embedding);
    v_limit := GREATEST(COALESCE(p_match_count, 5), 1);

    BEGIN
        PERFORM set_config('hnsw.iterative_scan', 'relaxed_order', true);
        PERFORM set_config('hnsw.ef_search', GREATEST(COALESCE(p_ef_search, v_limit * 10), 40)::text, true);
    EXCEPTION WHEN OTHERS THEN
        NULL;
    END;

    v_sql := format($q$
        WITH authorized_docs AS MATERIALIZED (
            SELECT d.id, d.title
            FROM knowledgebase.documents d
            WHERE (
                ($5 IS NOT NULL AND d.top_level_category = ANY($5))
                OR d.top_level_category IS DISTINCT FROM 'system'
            )
            AND (
                ($8 AND d.tenant_id IS NULL)
                OR (d.tenant_id IS NOT NULL
                    AND ($6 IS NULL OR d.tenant_id = $6)
                    AND ($7 IS NULL OR d.scope_id = $7)
                )
            )
            AND (
                $9 IS NULL
                OR EXISTS (
                    SELECT 1 FROM knowledgebase.document_facets df
                    JOIN knowledgebase.facets f ON f.id = df.facet_id
                    WHERE df.document_id = d.id AND f.facet_key = ANY($9)
                )
            )
        ),
        candidates AS (
            SELECT
                c.id,
                c.document_id,
                c.section_id,
                c.content,
                c.metadata,
                (1 - ((c.embedding::vector(%1$s)) <=> ($1::vector(%1$s)))) AS v_score,
                ROW_NUMBER() OVER (ORDER BY (c.embedding::vector(%1$s)) <=> ($1::vector(%1$s))) AS v_rank
            FROM knowledgebase.chunks c
            WHERE c.embedding IS NOT NULL
              AND vector_dims(c.embedding) = %1$s
              AND c.document_id IN (SELECT id FROM authorized_docs)
              AND ($2 IS NULL OR (c.metadata ->> 'model') = $2)
              AND ($3 IS NULL OR (1 - ((c.embedding::vector(%1$s)) <=> ($1::vector(%1$s)))) >= $3)
            ORDER BY (c.embedding::vector(%1$s)) <=> ($1::vector(%1$s))
            LIMIT $4
        )
        SELECT
            c.id,
            ad.id,
            ad.title,
            ds.heading,
            c.content,
            c.metadata ->> 'facet_path',
            c.metadata,
            c.v_score::DOUBLE PRECISION,
            NULL::REAL,
            c.v_score::DOUBLE PRECISION,
            c.v_rank::INT,
            NULL::INT
        FROM candidates c
        JOIN authorized_docs ad ON ad.id = c.document_id
        LEFT JOIN knowledgebase.document_sections ds ON ds.id = c.section_id
        ORDER BY c.v_score DESC, ad.title ASC
    $q$, v_query_dim);

    RETURN QUERY EXECUTE v_sql
    USING p_query_embedding, p_model_name, p_min_vector_similarity, v_limit,
          p_allowed_categories, p_tenant_id, p_scope_id, p_include_global, p_facet_keys;
END;
$$;


-- ============================================================================
-- 2. Full-Text Search RPCs (BM25-like OR fallback + ×2 strict AND boost)
-- ============================================================================
CREATE OR REPLACE FUNCTION knowledgebase.search_chunks_full_text(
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

    IF p_query IS NULL OR btrim(p_query) = '' THEN
        RAISE EXCEPTION 'Full-text query is required';
    END IF;

    SELECT q.strict_query, q.relaxed_query
    INTO v_tsquery_strict, v_tsquery_or
    FROM knowledgebase.build_fts_queries(p_query, p_fts_config) q;

    IF v_tsquery_or IS NULL THEN
        RETURN;
    END IF;

    RETURN QUERY
    WITH authorized_docs AS MATERIALIZED (
        SELECT d.id, d.title
        FROM knowledgebase.documents d
        WHERE (
            (v_token_id IS NOT NULL AND (v_token_categories IS NULL OR d.top_level_category = ANY(v_token_categories)))
            OR (v_is_rls AND ((p_allowed_categories IS NOT NULL AND d.top_level_category = ANY(p_allowed_categories)) OR d.top_level_category IS DISTINCT FROM 'system'))
            OR (v_token_id IS NULL AND NOT v_is_rls)
        )
        AND (
            (v_token_id IS NULL AND NOT v_is_rls)
            OR (v_token_id IS NOT NULL AND (
                (v_tenant_id IS NULL AND (p_tenant_id IS NULL OR d.tenant_id = p_tenant_id))
                OR (v_tenant_id IS NOT NULL AND d.tenant_id = v_tenant_id)
            ))
            OR (v_is_rls AND (
                (p_include_global AND d.tenant_id IS NULL AND knowledgebase.can_read_document_row(d.tenant_id, d.scope_id, d.owner_id, d.top_level_category, d.id))
                OR (d.tenant_id IS NOT NULL
                    AND (p_tenant_id IS NULL OR d.tenant_id = p_tenant_id)
                    AND (p_scope_id IS NULL OR d.scope_id = p_scope_id)
                    AND knowledgebase.can_read_document_row(d.tenant_id, d.scope_id, d.owner_id, d.top_level_category, d.id)
                )
            ))
        )
        AND (
            p_facet_keys IS NULL
            OR EXISTS (
                SELECT 1
                FROM knowledgebase.document_facets df
                JOIN knowledgebase.facets f ON f.id = df.facet_id
                WHERE df.document_id = d.id AND f.facet_key = ANY(p_facet_keys)
            )
        )
    ),
    scored AS (
        SELECT
            c.id,
            c.document_id,
            c.section_id,
            c.content,
            c.metadata,
            (
                (CASE WHEN v_tsquery_strict IS NOT NULL AND c.search_vector @@ v_tsquery_strict THEN 2.0 ELSE 1.0 END)
                * ts_rank_cd(c.search_vector, v_tsquery_or, 32)
            )::REAL AS t_score
        FROM knowledgebase.chunks c
        WHERE c.search_vector @@ v_tsquery_or
          AND c.document_id IN (SELECT id FROM authorized_docs)
    ),
    candidates AS (
        SELECT
            s.*,
            ROW_NUMBER() OVER (ORDER BY s.t_score DESC, s.id ASC) AS t_rank
        FROM scored s
        ORDER BY s.t_score DESC, s.id ASC
        LIMIT GREATEST(COALESCE(p_match_count, 5), 1)
    )
    SELECT
        c.id AS chunk_id,
        ad.id AS document_id,
        ad.title AS document_title,
        ds.heading AS section_title,
        c.content AS chunk_text,
        c.metadata ->> 'facet_path' AS facet_path,
        c.metadata AS metadata,
        NULL::DOUBLE PRECISION AS vector_score,
        c.t_score AS text_score,
        c.t_score::DOUBLE PRECISION AS hybrid_score,
        NULL::INT AS vector_rank,
        c.t_rank::INT AS text_rank
    FROM candidates c
    JOIN authorized_docs ad ON ad.id = c.document_id
    LEFT JOIN knowledgebase.document_sections ds ON ds.id = c.section_id
    ORDER BY c.t_score DESC, ad.title ASC;
END;
$$;

-- Full-Text Search RLS-only RPC (SECURITY INVOKER)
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
DECLARE
    v_tsquery_strict tsquery;
    v_tsquery_or tsquery;
BEGIN
    IF p_query IS NULL OR btrim(p_query) = '' THEN
        RAISE EXCEPTION 'Full-text query is required';
    END IF;

    SELECT q.strict_query, q.relaxed_query
    INTO v_tsquery_strict, v_tsquery_or
    FROM knowledgebase.build_fts_queries(p_query, p_fts_config) q;

    IF v_tsquery_or IS NULL THEN
        RETURN;
    END IF;

    RETURN QUERY
    WITH authorized_docs AS MATERIALIZED (
        SELECT d.id, d.title
        FROM knowledgebase.documents d
        WHERE (
            (p_allowed_categories IS NOT NULL AND d.top_level_category = ANY(p_allowed_categories))
            OR d.top_level_category IS DISTINCT FROM 'system'
        )
        AND (
            (p_include_global AND d.tenant_id IS NULL)
            OR (d.tenant_id IS NOT NULL
                AND (p_tenant_id IS NULL OR d.tenant_id = p_tenant_id)
                AND (p_scope_id IS NULL OR d.scope_id = p_scope_id)
            )
        )
        AND (
            p_facet_keys IS NULL
            OR EXISTS (
                SELECT 1 FROM knowledgebase.document_facets df
                JOIN knowledgebase.facets f ON f.id = df.facet_id
                WHERE df.document_id = d.id AND f.facet_key = ANY(p_facet_keys)
            )
        )
    ),
    scored AS (
        SELECT
            c.id,
            c.document_id,
            c.section_id,
            c.content,
            c.metadata,
            (
                (CASE WHEN v_tsquery_strict IS NOT NULL AND c.search_vector @@ v_tsquery_strict THEN 2.0 ELSE 1.0 END)
                * ts_rank_cd(c.search_vector, v_tsquery_or, 32)
            )::REAL AS t_score
        FROM knowledgebase.chunks c
        WHERE c.search_vector @@ v_tsquery_or
          AND c.document_id IN (SELECT id FROM authorized_docs)
    ),
    candidates AS (
        SELECT
            s.*,
            ROW_NUMBER() OVER (ORDER BY s.t_score DESC, s.id ASC) AS t_rank
        FROM scored s
        ORDER BY s.t_score DESC, s.id ASC
        LIMIT GREATEST(COALESCE(p_match_count, 5), 1)
    )
    SELECT
        c.id,
        ad.id,
        ad.title,
        ds.heading,
        c.content,
        c.metadata ->> 'facet_path',
        c.metadata,
        NULL::DOUBLE PRECISION,
        c.t_score,
        c.t_score::DOUBLE PRECISION,
        NULL::INT,
        c.t_rank::INT
    FROM candidates c
    JOIN authorized_docs ad ON ad.id = c.document_id
    LEFT JOIN knowledgebase.document_sections ds ON ds.id = c.section_id
    ORDER BY c.t_score DESC, ad.title ASC;
END;
$$;


-- ============================================================================
-- 3. Hybrid Search RPC (HNSW Expression Cast + Bilingual FTS OR-Fallback + RRF)
-- ============================================================================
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
    v_tsquery_strict tsquery;
    v_tsquery_or tsquery;
    v_token_id UUID;
    v_tenant_id UUID;
    v_token_meta JSONB;
    v_token_categories TEXT[];
    v_is_rls BOOLEAN;
    v_candidate_count INT;
    v_rrf_k INT;
    v_vector_weight DOUBLE PRECISION;
    v_text_weight DOUBLE PRECISION;
    v_query_dim INT;
    v_limit INT;
    v_vec_cte TEXT;
    v_sql TEXT;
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

    v_sql := format($q$
        WITH authorized_docs AS MATERIALIZED (
            SELECT d.id, d.title
            FROM knowledgebase.documents d
            WHERE (
                ($10 IS NOT NULL AND ($11 IS NULL OR d.top_level_category = ANY($11)))
                OR ($12 AND (($13 IS NOT NULL AND d.top_level_category = ANY($13)) OR d.top_level_category IS DISTINCT FROM 'system'))
                OR ($10 IS NULL AND NOT $12)
            )
            AND (
                ($10 IS NULL AND NOT $12)
                OR ($10 IS NOT NULL AND (
                    ($14 IS NULL AND ($15 IS NULL OR d.tenant_id = $15))
                    OR ($14 IS NOT NULL AND d.tenant_id = $14)
                ))
                OR ($12 AND (
                    ($17 AND d.tenant_id IS NULL AND knowledgebase.can_read_document_row(d.tenant_id, d.scope_id, d.owner_id, d.top_level_category, d.id))
                    OR (d.tenant_id IS NOT NULL
                        AND ($15 IS NULL OR d.tenant_id = $15)
                        AND ($16 IS NULL OR d.scope_id = $16)
                        AND knowledgebase.can_read_document_row(d.tenant_id, d.scope_id, d.owner_id, d.top_level_category, d.id)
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
        ),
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
                        WHEN fc.text_rank IS NOT NULL THEN (($8 * 0.35) / ($9 + fc.text_rank))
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
    $q$, v_vec_cte);

    RETURN QUERY EXECUTE v_sql
    USING p_query_embedding, p_model_name, p_min_vector_similarity, v_candidate_count,
          v_tsquery_strict, v_tsquery_or, v_vector_weight, v_text_weight, v_rrf_k,
          v_token_id, v_token_categories, v_is_rls, p_allowed_categories,
          v_tenant_id, p_tenant_id, p_scope_id, p_include_global, p_facet_keys, v_limit;
END;
$$;

-- 3.4 Hybrid Search RLS-only RPC (SECURITY INVOKER)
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

    v_sql := format($q$
        WITH authorized_docs AS MATERIALIZED (
            SELECT d.id, d.title
            FROM knowledgebase.documents d
            WHERE (
                ($10 IS NOT NULL AND d.top_level_category = ANY($10))
                OR d.top_level_category IS DISTINCT FROM 'system'
            )
            AND (
                ($13 AND d.tenant_id IS NULL)
                OR (d.tenant_id IS NOT NULL
                    AND ($11 IS NULL OR d.tenant_id = $11)
                    AND ($12 IS NULL OR d.scope_id = $12)
                )
            )
            AND (
                $14 IS NULL
                OR EXISTS (
                    SELECT 1 FROM knowledgebase.document_facets df
                    JOIN knowledgebase.facets f ON f.id = df.facet_id
                    WHERE df.document_id = d.id AND f.facet_key = ANY($14)
                )
            )
        ),
        vector_candidates AS (
            %s
        ),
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
        ),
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
                        WHEN fc.text_rank IS NOT NULL THEN (($8 * 0.35) / ($9 + fc.text_rank))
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
            LIMIT $15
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
    $q$, v_vec_cte);

    RETURN QUERY EXECUTE v_sql
    USING p_query_embedding, p_model_name, p_min_vector_similarity, v_candidate_count,
          v_tsquery_strict, v_tsquery_or, v_vector_weight, v_text_weight, v_rrf_k,
          p_allowed_categories, p_tenant_id, p_scope_id, p_include_global, p_facet_keys, v_limit;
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
        COUNT(df.document_id) AS document_count
    FROM knowledgebase.facets f
    LEFT JOIN knowledgebase.document_facets df ON df.facet_id = f.id
    LEFT JOIN knowledgebase.documents d ON d.id = df.document_id
    WHERE (p_facet_type IS NULL OR f.facet_type = p_facet_type)
      AND (v_tenant_id IS NULL OR d.owner_id = v_tenant_id)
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

GRANT EXECUTE ON ALL FUNCTIONS IN SCHEMA knowledgebase TO authenticated, service_role;
REVOKE EXECUTE ON ALL FUNCTIONS IN SCHEMA knowledgebase FROM anon;
GRANT EXECUTE ON FUNCTION knowledgebase.get_navigation_facets_rls(TEXT) TO anon;
