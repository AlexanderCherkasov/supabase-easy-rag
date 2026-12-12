-- 0.9.6. Apply after the two 20261205 migrations, in a single transaction.
-- A facet belongs to the project of its document, or to its personal/global space.
CREATE OR REPLACE FUNCTION knowledgebase.facet_space(tenant UUID, scope UUID, owner_id UUID)
RETURNS TEXT LANGUAGE sql IMMUTABLE PARALLEL SAFE SET search_path = pg_catalog AS $$
    SELECT (CASE WHEN tenant IS NOT NULL THEN 'tenant/' || tenant
                 WHEN owner_id IS NOT NULL THEN 'personal/' || owner_id
                 ELSE 'global' END) || COALESCE('/scope/' || scope, '');
$$;

DO $$
BEGIN
    IF EXISTS (SELECT FROM pg_attribute WHERE attrelid = 'knowledgebase.facets'::regclass
               AND attname = 'space_key' AND NOT attisdropped) THEN
        RETURN;
    END IF;
    LOCK TABLE knowledgebase.documents, knowledgebase.document_facets, knowledgebase.facets
        IN SHARE ROW EXCLUSIVE MODE;
    ALTER TABLE knowledgebase.facets ADD COLUMN space_key TEXT NOT NULL DEFAULT 'global';
    ALTER TABLE knowledgebase.facets DROP CONSTRAINT facets_facet_key_key;
    CREATE UNIQUE INDEX facets_key_per_space ON knowledgebase.facets (facet_key, space_key);

    -- Preserve ids for unambiguous rows. Retain the original of each shared row as
    -- an unlinked, admin-only record: its label and metadata have no reliable owner.
    CREATE TEMP TABLE kb_facet_map ON COMMIT DROP AS
    WITH spaces AS (
        SELECT DISTINCT df.facet_id AS old_id,
            knowledgebase.facet_space(d.tenant_id, d.scope_id, d.owner_id) AS space_key
        FROM knowledgebase.document_facets df JOIN knowledgebase.documents d ON d.id = df.document_id
    )
    SELECT old_id, space_key,
        CASE WHEN count(*) OVER (PARTITION BY old_id) = 1 THEN old_id ELSE gen_random_uuid() END AS new_id
    FROM spaces;
    CREATE UNIQUE INDEX ON kb_facet_map (old_id, space_key);

    UPDATE knowledgebase.facets f SET space_key = COALESCE(
        (SELECT m.space_key FROM kb_facet_map m WHERE m.old_id = f.id AND m.new_id = f.id), 'legacy');
    INSERT INTO knowledgebase.facets (id, space_key, facet_type, facet_key, label)
    SELECT m.new_id, m.space_key, f.facet_type, f.facet_key, f.facet_key
    FROM kb_facet_map m JOIN knowledgebase.facets f ON f.id = m.old_id
    WHERE m.new_id <> m.old_id;
    UPDATE knowledgebase.facets f SET parent_facet_id = parent.new_id
    FROM kb_facet_map child JOIN knowledgebase.facets orig ON orig.id = child.old_id
    LEFT JOIN kb_facet_map parent ON parent.old_id = orig.parent_facet_id AND parent.space_key = child.space_key
    WHERE f.id = child.new_id AND orig.parent_facet_id IS NOT NULL;
    UPDATE knowledgebase.document_facets df SET facet_id = m.new_id
    FROM knowledgebase.documents d JOIN kb_facet_map m
      ON m.space_key = knowledgebase.facet_space(d.tenant_id, d.scope_id, d.owner_id)
    WHERE df.document_id = d.id AND df.facet_id = m.old_id AND m.new_id <> m.old_id;
    DROP TABLE pg_temp.kb_facet_map;
END;
$$;

-- Direct link writes must obey the same boundary as sync_document.
CREATE OR REPLACE FUNCTION knowledgebase.check_facet_link()
RETURNS TRIGGER LANGUAGE plpgsql SECURITY DEFINER SET search_path = pg_catalog AS $$
BEGIN
    PERFORM 1 FROM knowledgebase.documents d JOIN knowledgebase.facets f
      ON f.space_key = knowledgebase.facet_space(d.tenant_id, d.scope_id, d.owner_id)
    WHERE d.id = NEW.document_id AND f.id = NEW.facet_id FOR SHARE OF d;
    IF NOT FOUND THEN
        RAISE EXCEPTION 'Facet does not belong to this document space' USING ERRCODE = '23514';
    END IF;
    RETURN NEW;
END;
$$;
DROP TRIGGER IF EXISTS check_facet_link ON knowledgebase.document_facets;
CREATE TRIGGER check_facet_link BEFORE INSERT OR UPDATE ON knowledgebase.document_facets
FOR EACH ROW EXECUTE FUNCTION knowledgebase.check_facet_link();

CREATE OR REPLACE FUNCTION knowledgebase.detach_moved_facets()
RETURNS TRIGGER LANGUAGE plpgsql SECURITY DEFINER SET search_path = pg_catalog AS $$
BEGIN
    DELETE FROM knowledgebase.document_facets WHERE document_id = OLD.id;
    RETURN NEW;
END;
$$;
DROP TRIGGER IF EXISTS detach_moved_facets ON knowledgebase.documents;
CREATE TRIGGER detach_moved_facets AFTER UPDATE OF owner_id, tenant_id, scope_id ON knowledgebase.documents
FOR EACH ROW WHEN (knowledgebase.facet_space(OLD.tenant_id, OLD.scope_id, OLD.owner_id)
                <> knowledgebase.facet_space(NEW.tenant_id, NEW.scope_id, NEW.owner_id))
EXECUTE FUNCTION knowledgebase.detach_moved_facets();

-- FOR ALL also covers SELECT. Keep the existing read policies independent of ingestion.
DO $$
DECLARE
    tab TEXT;
BEGIN
    FOREACH tab IN ARRAY ARRAY['document_sections', 'chunks', 'document_facets'] LOOP
        EXECUTE format('DROP POLICY IF EXISTS %I ON knowledgebase.%I', tab || '_write', tab);
        EXECUTE format('DROP POLICY IF EXISTS %I ON knowledgebase.%I', tab || '_insert', tab);
        EXECUTE format('DROP POLICY IF EXISTS %I ON knowledgebase.%I', tab || '_update', tab);
        EXECUTE format('DROP POLICY IF EXISTS %I ON knowledgebase.%I', tab || '_delete', tab);
        EXECUTE format('CREATE POLICY %I ON knowledgebase.%I FOR INSERT TO authenticated
            WITH CHECK (knowledgebase.can_write_document(document_id))', tab || '_insert', tab);
        EXECUTE format('CREATE POLICY %I ON knowledgebase.%I FOR UPDATE TO authenticated
            USING (knowledgebase.can_write_document(document_id))
            WITH CHECK (knowledgebase.can_write_document(document_id))', tab || '_update', tab);
        EXECUTE format('CREATE POLICY %I ON knowledgebase.%I FOR DELETE TO authenticated
            USING (knowledgebase.can_write_document(document_id))', tab || '_delete', tab);
    END LOOP;
END;
$$;

-- The caller supplies a document, never a trusted space identifier.
CREATE OR REPLACE FUNCTION knowledgebase.ensure_facets(p_facets JSONB, p_document_id UUID)
RETURNS TABLE (facet_key TEXT, facet_id UUID)
LANGUAGE plpgsql SECURITY DEFINER SET search_path = pg_catalog AS $$
#variable_conflict use_column
DECLARE
    v_space TEXT;
BEGIN
    IF p_document_id IS NULL THEN
        IF NOT knowledgebase.can_manage_facets() THEN
            RAISE EXCEPTION 'ensure_facets: knowledgebase.ingest permission is required' USING ERRCODE = '42501';
        END IF;
        v_space := CASE WHEN knowledgebase.is_kb_admin() THEN 'global'
                        ELSE knowledgebase.facet_space(NULL, NULL, auth.uid()) END;
    ELSE
        SELECT knowledgebase.facet_space(d.tenant_id, d.scope_id, d.owner_id) INTO v_space
        FROM knowledgebase.documents d WHERE d.id = p_document_id AND
            knowledgebase.can_write_document_row(d.tenant_id, d.scope_id, d.owner_id, d.top_level_category)
        FOR SHARE;
        IF NOT FOUND THEN
            RAISE EXCEPTION 'ensure_facets: document write permission is required' USING ERRCODE = '42501';
        END IF;
    END IF;

    -- Allocate all ids first so parents can follow children in the input.
    INSERT INTO knowledgebase.facets AS f (space_key, facet_type, facet_key, label, sort_order, metadata)
    SELECT DISTINCT ON (x.facet_key) v_space, x.facet_type, x.facet_key, x.label,
        COALESCE(x.sort_order, 0), COALESCE(x.metadata, '{}'::jsonb)
    FROM jsonb_to_recordset(p_facets) AS x(facet_type TEXT, facet_key TEXT, label TEXT, sort_order INT, metadata JSONB)
    ORDER BY x.facet_key
    ON CONFLICT (facet_key, space_key) DO UPDATE SET
        facet_type = EXCLUDED.facet_type, label = EXCLUDED.label,
        sort_order = EXCLUDED.sort_order, metadata = EXCLUDED.metadata
    WHERE (f.facet_type, f.label, f.sort_order, f.metadata)
       IS DISTINCT FROM (EXCLUDED.facet_type, EXCLUDED.label, EXCLUDED.sort_order, EXCLUDED.metadata);

    UPDATE knowledgebase.facets child SET parent_facet_id = parent.id
    FROM jsonb_array_elements(p_facets) AS x(item)
    LEFT JOIN knowledgebase.facets parent
        ON parent.space_key = v_space AND parent.facet_key = x.item ->> 'parent_facet_key'
    WHERE child.space_key = v_space AND child.facet_key = x.item ->> 'facet_key'
      AND x.item ? 'parent_facet_key' AND child.parent_facet_id IS DISTINCT FROM parent.id;

    RETURN QUERY SELECT f.facet_key, f.id FROM knowledgebase.facets f
    WHERE f.space_key = v_space AND f.facet_key IN
        (SELECT x ->> 'facet_key' FROM jsonb_array_elements(p_facets) AS x);
END;
$$;

-- The legacy one-argument form can only address personal or admin-global rows.
CREATE OR REPLACE FUNCTION knowledgebase.ensure_facets(p_facets JSONB)
RETURNS TABLE (facet_key TEXT, facet_id UUID)
LANGUAGE sql SECURITY INVOKER SET search_path = pg_catalog AS $$
    SELECT * FROM knowledgebase.ensure_facets(p_facets, NULL::uuid);
$$;
-- Atomic ingestion for write-only users. Keep table SELECT restricted to readers.
CREATE OR REPLACE FUNCTION knowledgebase.sync_document(
    p_document JSONB,
    p_sections JSONB DEFAULT '[]'::jsonb,
    p_chunks JSONB DEFAULT '[]'::jsonb,
    p_facets JSONB DEFAULT '[]'::jsonb
)
RETURNS UUID
LANGUAGE plpgsql
SECURITY DEFINER
SET search_path = pg_catalog, extensions, public, pg_temp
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

    -- Check the proposed destination before touching a row. Check the existing
    -- row under its conflict lock too, including its original scope and category.
    IF knowledgebase.can_write_document_row(v_tenant, NULLIF(p_document ->> 'scope_id', '')::uuid,
            v_owner, p_document ->> 'top_level_category') IS NOT TRUE THEN
        RAISE EXCEPTION 'sync_document: row-level security denied document write' USING ERRCODE = '42501';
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
    WHERE knowledgebase.can_write_document_row(d.tenant_id, d.scope_id, d.owner_id, d.top_level_category)
    RETURNING d.id INTO v_doc_id;

    -- The effective row can retain the original scope or owner if omitted.
    IF v_doc_id IS NULL OR NOT knowledgebase.can_write_document(v_doc_id) THEN
        RAISE EXCEPTION 'sync_document: row-level security denied document write' USING ERRCODE = '42501';
    END IF;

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

    -- Section references may only target the replacement tree.
    IF EXISTS (
        SELECT s.parent_section_id FROM knowledgebase.document_sections s
        WHERE s.document_id = v_doc_id AND s.parent_section_id IS NOT NULL
        UNION
        SELECT c.section_id FROM knowledgebase.chunks c
        WHERE c.document_id = v_doc_id AND c.section_id IS NOT NULL
        EXCEPT
        SELECT id FROM knowledgebase.document_sections WHERE document_id = v_doc_id
    ) THEN
        RAISE EXCEPTION 'sync_document: section outside the document' USING ERRCODE = '23503';
    END IF;

    IF jsonb_array_length(COALESCE(p_facets, '[]'::jsonb)) > 0 THEN
        INSERT INTO knowledgebase.document_facets (document_id, facet_id)
        SELECT v_doc_id, e.facet_id FROM knowledgebase.ensure_facets(p_facets, v_doc_id) AS e
        ON CONFLICT (document_id, facet_id) DO NOTHING;
    END IF;

    RETURN v_doc_id;
END;
$$;

REVOKE ALL ON FUNCTION knowledgebase.ensure_facets(JSONB, UUID),
    knowledgebase.ensure_facets(JSONB), knowledgebase.sync_document(JSONB, JSONB, JSONB, JSONB),
    knowledgebase.check_facet_link(), knowledgebase.detach_moved_facets(),
    knowledgebase.facet_space(UUID, UUID, UUID) FROM PUBLIC, anon;
GRANT EXECUTE ON FUNCTION knowledgebase.ensure_facets(JSONB, UUID),
    knowledgebase.ensure_facets(JSONB), knowledgebase.sync_document(JSONB, JSONB, JSONB, JSONB) TO authenticated;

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
            SELECT COUNT(DISTINCT facet_key) INTO v_found_all
            FROM knowledgebase.facets
            WHERE facet_key = ANY(v_ff.all_keys);

            IF v_found_all < cardinality(v_ff.all_keys) THEN
                v_use_prefilter := TRUE;
                v_prefilter_doc_ids := '{}'::uuid[];
            ELSE
                -- A key can have multiple ids across readable spaces. Seed from
                -- every id for one selective key. ACL filtering still follows.
                SELECT ARRAY(
                    SELECT f.id FROM knowledgebase.facets f
                    WHERE f.facet_key = (
                        SELECT k FROM unnest(v_ff.all_keys) AS keys(k)
                        ORDER BY (
                            SELECT COUNT(*) FROM (
                                SELECT 1 FROM knowledgebase.facets sf
                                JOIN knowledgebase.document_facets df ON df.facet_id = sf.id
                                WHERE sf.facet_key = k LIMIT 501
                            ) sample
                        ) LIMIT 1
                    )
                ) INTO v_seed_facet_ids;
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

-- Preserve the existing three-argument RPC for older clients and dependent views.
-- Scoped clients supply all six parameters, so overload resolution is unambiguous.
CREATE OR REPLACE FUNCTION knowledgebase.get_facets(
    p_facet_type TEXT,
    p_facet_filter JSONB,
    p_kb_token TEXT,
    p_tenant_id UUID,
    p_scope_id UUID,
    p_include_global BOOLEAN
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
            SELECT knowledgebase.readable_document_ids(
                p_tenant_id, p_scope_id, p_include_global, p_facet_filter => p_facet_filter
            ) AS id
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

REVOKE ALL ON FUNCTION knowledgebase.get_facets(TEXT, JSONB, TEXT, UUID, UUID, BOOLEAN) FROM PUBLIC;
GRANT EXECUTE ON FUNCTION knowledgebase.get_facets(TEXT, JSONB, TEXT, UUID, UUID, BOOLEAN) TO anon, authenticated;
DO $$
BEGIN
    IF EXISTS (SELECT FROM pg_roles WHERE rolname = 'service_role') THEN
        REVOKE EXECUTE ON ALL FUNCTIONS IN SCHEMA knowledgebase FROM service_role;
    END IF;
END;
$$;
NOTIFY pgrst, 'reload schema';
