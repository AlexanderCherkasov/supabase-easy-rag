-- Run on the 0.9.5 schema in disposable CI PostgreSQL before applying 0.9.6.
BEGIN;
INSERT INTO knowledgebase.documents (document_key, title, checksum, tenant_id, scope_id)
SELECT 'upgrade-' || n, 'Upgrade', 'unchanged', tenant, scope
FROM (VALUES
    (1, '10000000-0000-0000-0000-000000000001'::uuid, NULL::uuid),
    (2, '10000000-0000-0000-0000-000000000001', '30000000-0000-0000-0000-000000000003'),
    (3, '20000000-0000-0000-0000-000000000002', NULL)
) t(n, tenant, scope);
INSERT INTO knowledgebase.chunks(document_id, content, embedding)
SELECT id, 'preserved', '[1,2,3]'::vector FROM knowledgebase.documents WHERE document_key LIKE 'upgrade-%';
INSERT INTO knowledgebase.facets(facet_type, facet_key, label, metadata)
VALUES ('topic', 'upgrade-parent', 'Shared', '{"old":true}'),
       ('topic', 'upgrade-child', 'Old label', '{"old":true}'),
       ('topic', 'upgrade-single', 'Original', '{"own":true}');
UPDATE knowledgebase.facets SET parent_facet_id =
    (SELECT id FROM knowledgebase.facets WHERE facet_key = 'upgrade-parent')
WHERE facet_key = 'upgrade-child';
INSERT INTO knowledgebase.document_facets(document_id, facet_id)
SELECT d.id, f.id FROM knowledgebase.documents d CROSS JOIN knowledgebase.facets f
WHERE d.document_key LIKE 'upgrade-%' AND f.facet_key LIKE 'upgrade-%'
  AND (f.facet_key <> 'upgrade-single' OR d.document_key = 'upgrade-1');

\ir ../supabase/migrations/20261212000003_scoped_facets.sql
\ir ../supabase/migrations/20261212000003_scoped_facets.sql
DO $$
BEGIN
    IF (SELECT count(*) FROM knowledgebase.chunks c JOIN knowledgebase.documents d ON d.id = c.document_id
        WHERE d.document_key LIKE 'upgrade-%' AND d.checksum = 'unchanged' AND c.content = 'preserved'
          AND c.embedding::text = '[1,2,3]') <> 3 THEN
        RAISE EXCEPTION 'Document or vector changed during upgrade';
    END IF;
    IF (SELECT count(*) FROM knowledgebase.document_facets df JOIN knowledgebase.facets f ON df.facet_id = f.id
        JOIN knowledgebase.documents d ON d.id = df.document_id
        WHERE f.facet_key LIKE 'upgrade-%' AND f.space_key = knowledgebase.facet_space(d.tenant_id,d.scope_id,d.owner_id)
          AND ((f.facet_key = 'upgrade-single' AND f.label = 'Original' AND f.metadata = '{"own":true}')
            OR (f.facet_key <> 'upgrade-single' AND f.label = f.facet_key AND f.metadata = '{}'))) <> 7 THEN
        RAISE EXCEPTION 'Links or labels were not migrated correctly';
    END IF;
    IF (SELECT count(*) FROM knowledgebase.facets c JOIN knowledgebase.facets p ON p.id = c.parent_facet_id
        WHERE c.facet_key = 'upgrade-child' AND c.space_key <> 'legacy' AND p.space_key = c.space_key) <> 3 THEN
        RAISE EXCEPTION 'Missing or mixed parent links';
    END IF;
    IF NOT EXISTS (SELECT FROM knowledgebase.facets WHERE space_key = 'legacy' AND label = 'Old label'
                   AND metadata = '{"old":true}') THEN
        RAISE EXCEPTION 'Original ambiguous metadata was lost';
    END IF;
END;
$$;
ROLLBACK;
