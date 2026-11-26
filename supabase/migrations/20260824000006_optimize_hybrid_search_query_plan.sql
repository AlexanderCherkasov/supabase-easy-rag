-- ============================================================================
-- Migration: 20260824000006_optimize_hybrid_search_query_plan.sql
-- 1. Adds general HNSW indexes for standard dimensions (1024, 1536) covering all chunks
-- 2. Optimizes search_chunks_hybrid and search_chunks_hybrid_rls with top_candidates CTE
--    to prevent full table scans and redundant RLS evaluations during final joins
-- ============================================================================

CREATE INDEX IF NOT EXISTS idx_kb_chunks_hnsw_all_1024
    ON knowledgebase.chunks USING hnsw (((embedding)::vector(1024)) vector_cosine_ops)
    WITH (m = 16, ef_construction = 64)
    WHERE vector_dims(embedding) = 1024;

CREATE INDEX IF NOT EXISTS idx_kb_chunks_hnsw_all_1536
    ON knowledgebase.chunks USING hnsw (((embedding)::vector(1536)) vector_cosine_ops)
    WITH (m = 16, ef_construction = 64)
    WHERE vector_dims(embedding) = 1536;

-- Optimized search_chunks_hybrid (token-based / service search)
CREATE OR REPLACE FUNCTION knowledgebase.search_chunks_hybrid(
    p_query TEXT,
    p_query_embedding VECTOR,
    p_match_count INT DEFAULT 5,
    p_kb_token TEXT DEFAULT NULL,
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
    v_token_categories TEXT[];
    v_is_rls BOOLEAN := FALSE;
    v_tenant_id UUID;
    v_tsquery tsquery;
    v_candidate_count INT;
    v_rrf_k INT;
    v_vector_weight DOUBLE PRECISION;
    v_text_weight DOUBLE PRECISION;
    v_regconfig regconfig;
    v_query_dim INT;
BEGIN
    IF p_query_embedding IS NULL AND (p_query IS NULL OR btrim(p_query) = '') THEN
        RAISE EXCEPTION 'Query text or query embedding is required';
    END IF;

    IF p_query_embedding IS NOT NULL THEN
        v_query_dim := vector_dims(p_query_embedding);
    END IF;

    IF p_kb_token IS NOT NULL THEN
        SELECT t.id, t.allowed_categories, t.tenant_id
        INTO v_token_id, v_token_categories, v_tenant_id
        FROM knowledgebase.access_tokens t
        WHERE t.token_hash = extensions.digest(p_kb_token, 'sha256')
          AND t.is_active = TRUE
          AND (t.expires_at IS NULL OR t.expires_at > NOW());

        IF v_token_id IS NULL THEN
            RAISE EXCEPTION 'Invalid or expired knowledge base token';
        END IF;
    ELSE
        IF auth.uid() IS NULL THEN
            RAISE EXCEPTION 'Authentication required: provide p_kb_token or authenticate';
        END IF;
        v_is_rls := TRUE;
    END IF;

    v_candidate_count := LEAST(COALESCE(p_candidate_count, GREATEST(COALESCE(p_match_count, 5) * 10, 50)), 500);
    v_rrf_k := GREATEST(COALESCE(p_rrf_k, 60), 1);
    v_vector_weight := GREATEST(COALESCE(p_vector_weight, 1.0), 0.0);
    v_text_weight := GREATEST(COALESCE(p_text_weight, 1.0), 0.0);
    BEGIN
        v_regconfig := COALESCE(NULLIF(btrim(p_fts_config), ''), 'english')::regconfig;
    EXCEPTION WHEN OTHERS THEN
        v_regconfig := 'simple'::regconfig;
    END;

    BEGIN
        PERFORM set_config('hnsw.iterative_scan', 'relaxed_order', true);
        PERFORM set_config('hnsw.ef_search', GREATEST(COALESCE(p_ef_search, v_candidate_count * 2), 40)::text, true);
    EXCEPTION WHEN OTHERS THEN
        NULL;
    END;

    IF p_query IS NOT NULL AND btrim(p_query) <> '' THEN
        v_tsquery := websearch_to_tsquery(v_regconfig, p_query);
        IF v_tsquery IS NULL OR length(v_tsquery::text) = 0 THEN
            v_tsquery := plainto_tsquery(v_regconfig, p_query);
        END IF;
        IF v_tsquery IS NULL OR length(v_tsquery::text) = 0 THEN
            v_tsquery := plainto_tsquery('simple'::regconfig, p_query);
        END IF;
    END IF;

    RETURN QUERY
    WITH vector_candidates AS (
        SELECT
            c.id AS chunk_id,
            (1 - (c.embedding <=> p_query_embedding)) AS vector_similarity,
            ROW_NUMBER() OVER (ORDER BY c.embedding <=> p_query_embedding) AS vector_rank
        FROM knowledgebase.chunks c
        JOIN knowledgebase.documents d ON d.id = c.document_id
        WHERE p_query_embedding IS NOT NULL
          AND c.embedding IS NOT NULL
          AND vector_dims(c.embedding) = v_query_dim
          AND (p_model_name IS NULL OR (c.metadata ->> 'model') = p_model_name)
          AND (p_min_vector_similarity IS NULL OR (1 - (c.embedding <=> p_query_embedding)) >= p_min_vector_similarity)
          AND (
            (v_token_id IS NOT NULL AND (
                v_token_categories IS NULL OR d.top_level_category = ANY(v_token_categories)
            ))
            OR (v_is_rls AND (
                (p_allowed_categories IS NOT NULL AND d.top_level_category = ANY(p_allowed_categories))
                OR (d.top_level_category IS DISTINCT FROM 'system')
            ))
            OR (v_token_id IS NULL AND NOT v_is_rls)
          )
          AND (
            (v_token_id IS NULL AND NOT v_is_rls)
            OR (v_token_id IS NOT NULL AND (
                (v_tenant_id IS NULL AND (p_tenant_id IS NULL OR d.tenant_id = p_tenant_id))
                OR (v_tenant_id IS NOT NULL AND d.tenant_id = v_tenant_id)
            ))
            OR (v_is_rls AND (
                (p_include_global AND d.tenant_id IS NULL AND knowledgebase.can_read_document(d.id))
                OR (d.tenant_id IS NOT NULL
                    AND (p_tenant_id IS NULL OR d.tenant_id = p_tenant_id)
                    AND (p_scope_id IS NULL OR d.scope_id = p_scope_id)
                    AND knowledgebase.can_read_document(d.id)
                )
            ))
          )
          AND (
            p_facet_keys IS NULL
            OR EXISTS (
                SELECT 1
                FROM knowledgebase.document_facets df
                JOIN knowledgebase.facets f ON f.id = df.facet_id
                WHERE df.document_id = d.id
                  AND f.facet_key = ANY (p_facet_keys)
            )
          )
        ORDER BY c.embedding <=> p_query_embedding
        LIMIT v_candidate_count
    ),
    fts_candidates AS (
        SELECT
            c.id AS chunk_id,
            ts_rank_cd(c.search_vector, v_tsquery) AS fts_score,
            ROW_NUMBER() OVER (ORDER BY ts_rank_cd(c.search_vector, v_tsquery) DESC, c.id ASC) AS text_rank
        FROM knowledgebase.chunks c
        JOIN knowledgebase.documents d ON d.id = c.document_id
        WHERE v_tsquery IS NOT NULL
          AND c.search_vector @@ v_tsquery
          AND (
            (v_token_id IS NOT NULL AND (
                v_token_categories IS NULL OR d.top_level_category = ANY(v_token_categories)
            ))
            OR (v_is_rls AND (
                (p_allowed_categories IS NOT NULL AND d.top_level_category = ANY(p_allowed_categories))
                OR (d.top_level_category IS DISTINCT FROM 'system')
            ))
            OR (v_token_id IS NULL AND NOT v_is_rls)
          )
          AND (
            (v_token_id IS NULL AND NOT v_is_rls)
            OR (v_token_id IS NOT NULL AND (
                (v_tenant_id IS NULL AND (p_tenant_id IS NULL OR d.tenant_id = p_tenant_id))
                OR (v_tenant_id IS NOT NULL AND d.tenant_id = v_tenant_id)
            ))
            OR (v_is_rls AND (
                (p_include_global AND d.tenant_id IS NULL AND knowledgebase.can_read_document(d.id))
                OR (d.tenant_id IS NOT NULL
                    AND (p_tenant_id IS NULL OR d.tenant_id = p_tenant_id)
                    AND (p_scope_id IS NULL OR d.scope_id = p_scope_id)
                    AND knowledgebase.can_read_document(d.id)
                )
            ))
          )
          AND (
            p_facet_keys IS NULL
            OR EXISTS (
                SELECT 1
                FROM knowledgebase.document_facets df
                JOIN knowledgebase.facets f ON f.id = df.facet_id
                WHERE df.document_id = d.id
                  AND f.facet_key = ANY (p_facet_keys)
            )
          )
        ORDER BY ts_rank_cd(c.search_vector, v_tsquery) DESC
        LIMIT v_candidate_count
    ),
    fused AS (
        SELECT
            COALESCE(vc.chunk_id, fc.chunk_id) AS chunk_id,
            vc.vector_similarity,
            fc.fts_score AS text_score,
            vc.vector_rank::INT AS vector_rank,
            fc.text_rank::INT AS text_rank,
            (
                (CASE WHEN vc.vector_rank IS NOT NULL THEN (v_vector_weight / (v_rrf_k + vc.vector_rank)) ELSE 0.0 END)
                +
                (CASE WHEN fc.text_rank IS NOT NULL THEN (v_text_weight / (v_rrf_k + fc.text_rank)) ELSE 0.0 END)
            ) AS rrf_score
        FROM vector_candidates vc
        FULL OUTER JOIN fts_candidates fc ON vc.chunk_id = fc.chunk_id
    ),
    top_candidates AS (
        SELECT *
        FROM fused
        ORDER BY rrf_score DESC
        LIMIT GREATEST(COALESCE(p_match_count, 5), 1)
    )
    SELECT
        c.id AS chunk_id,
        d.id AS document_id,
        d.title AS document_title,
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
    JOIN knowledgebase.documents d ON d.id = c.document_id
    LEFT JOIN knowledgebase.document_sections ds ON ds.id = c.section_id
    ORDER BY tc.rrf_score DESC, d.title ASC;
END;
$$;

-- Optimized search_chunks_hybrid_rls (end-user RLS search)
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
    v_tsquery tsquery;
    v_candidate_count INT;
    v_rrf_k INT;
    v_vector_weight DOUBLE PRECISION;
    v_text_weight DOUBLE PRECISION;
    v_regconfig regconfig;
    v_query_dim INT;
BEGIN
    IF p_query_embedding IS NULL AND (p_query IS NULL OR btrim(p_query) = '') THEN
        RAISE EXCEPTION 'Query text or query embedding is required';
    END IF;

    IF p_query_embedding IS NOT NULL THEN
        v_query_dim := vector_dims(p_query_embedding);
    END IF;

    v_candidate_count := LEAST(COALESCE(p_candidate_count, GREATEST(COALESCE(p_match_count, 5) * 10, 50)), 500);
    v_rrf_k := GREATEST(COALESCE(p_rrf_k, 60), 1);
    v_vector_weight := GREATEST(COALESCE(p_vector_weight, 1.0), 0.0);
    v_text_weight := GREATEST(COALESCE(p_text_weight, 1.0), 0.0);
    BEGIN
        v_regconfig := COALESCE(NULLIF(btrim(p_fts_config), ''), 'english')::regconfig;
    EXCEPTION WHEN OTHERS THEN
        v_regconfig := 'simple'::regconfig;
    END;

    BEGIN
        PERFORM set_config('hnsw.iterative_scan', 'relaxed_order', true);
        PERFORM set_config('hnsw.ef_search', GREATEST(COALESCE(p_ef_search, v_candidate_count * 2), 40)::text, true);
    EXCEPTION WHEN OTHERS THEN
        NULL;
    END;

    IF p_query IS NOT NULL AND btrim(p_query) <> '' THEN
        v_tsquery := websearch_to_tsquery(v_regconfig, p_query);
        IF v_tsquery IS NULL OR length(v_tsquery::text) = 0 THEN
            v_tsquery := plainto_tsquery(v_regconfig, p_query);
        END IF;
        IF v_tsquery IS NULL OR length(v_tsquery::text) = 0 THEN
            v_tsquery := plainto_tsquery('simple'::regconfig, p_query);
        END IF;
    END IF;

    RETURN QUERY
    WITH vector_candidates AS (
        SELECT
            c.id AS chunk_id,
            (1 - (c.embedding <=> p_query_embedding)) AS vector_similarity,
            ROW_NUMBER() OVER (ORDER BY c.embedding <=> p_query_embedding) AS vector_rank
        FROM knowledgebase.chunks c
        JOIN knowledgebase.documents d ON d.id = c.document_id
        WHERE p_query_embedding IS NOT NULL
          AND c.embedding IS NOT NULL
          AND vector_dims(c.embedding) = v_query_dim
          AND (p_model_name IS NULL OR (c.metadata ->> 'model') = p_model_name)
          AND (p_min_vector_similarity IS NULL OR (1 - (c.embedding <=> p_query_embedding)) >= p_min_vector_similarity)
          AND (
            (p_allowed_categories IS NOT NULL AND d.top_level_category = ANY(p_allowed_categories))
            OR (d.top_level_category IS DISTINCT FROM 'system')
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
                WHERE df.document_id = d.id AND f.facet_key = ANY (p_facet_keys)
            )
          )
        ORDER BY c.embedding <=> p_query_embedding
        LIMIT v_candidate_count
    ),
    fts_candidates AS (
        SELECT
            c.id AS chunk_id,
            ts_rank_cd(c.search_vector, v_tsquery) AS fts_score,
            ROW_NUMBER() OVER (ORDER BY ts_rank_cd(c.search_vector, v_tsquery) DESC, c.id ASC) AS text_rank
        FROM knowledgebase.chunks c
        JOIN knowledgebase.documents d ON d.id = c.document_id
        WHERE v_tsquery IS NOT NULL
          AND c.search_vector @@ v_tsquery
          AND (
            (p_allowed_categories IS NOT NULL AND d.top_level_category = ANY(p_allowed_categories))
            OR (d.top_level_category IS DISTINCT FROM 'system')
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
                WHERE df.document_id = d.id AND f.facet_key = ANY (p_facet_keys)
            )
          )
        ORDER BY ts_rank_cd(c.search_vector, v_tsquery) DESC
        LIMIT v_candidate_count
    ),
    fused AS (
        SELECT
            COALESCE(vc.chunk_id, fc.chunk_id) AS chunk_id,
            vc.vector_similarity,
            fc.fts_score AS text_score,
            vc.vector_rank::INT AS vector_rank,
            fc.text_rank::INT AS text_rank,
            (
                (CASE WHEN vc.vector_rank IS NOT NULL THEN (v_vector_weight / (v_rrf_k + vc.vector_rank)) ELSE 0.0 END)
                +
                (CASE WHEN fc.text_rank IS NOT NULL THEN (v_text_weight / (v_rrf_k + fc.text_rank)) ELSE 0.0 END)
            ) AS rrf_score
        FROM vector_candidates vc
        FULL OUTER JOIN fts_candidates fc ON vc.chunk_id = fc.chunk_id
    ),
    top_candidates AS (
        SELECT *
        FROM fused
        ORDER BY rrf_score DESC
        LIMIT GREATEST(COALESCE(p_match_count, 5), 1)
    )
    SELECT
        c.id AS chunk_id,
        d.id AS document_id,
        d.title AS document_title,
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
    JOIN knowledgebase.documents d ON d.id = c.document_id
    LEFT JOIN knowledgebase.document_sections ds ON ds.id = c.section_id
    ORDER BY tc.rrf_score DESC, d.title ASC;
END;
$$;

NOTIFY pgrst, 'reload schema';
