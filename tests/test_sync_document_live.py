"""Live checks of knowledgebase.sync_document: section tree, per-section chunks, atomic replace."""

from __future__ import annotations

import json
import unittest
import uuid

from tests.test_dynamic_dimensions import _get_postgres_conn_info, _run_psql_query


def _lit(value: object) -> str:
    return "'" + json.dumps(value).replace("'", "''") + "'::jsonb"


def _call(doc: dict, sections: list, chunks: list) -> str:
    return f"SELECT knowledgebase.sync_document({_lit(doc)}, {_lit(sections)}, {_lit(chunks)}, '[]'::jsonb);"


class TestSyncDocumentLive(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.conn = _get_postgres_conn_info()
        if not cls.conn:
            raise unittest.SkipTest("No PostgreSQL instance available for live tests")

    def _q(self, sql: str) -> str:
        res = _run_psql_query(sql, self.conn)
        self.assertEqual(res.returncode, 0, res.stderr)
        return res.stdout

    def test_replace_is_atomic_and_keeps_section_attribution(self):
        key = f"live-sync-{uuid.uuid4()}"
        doc = {"document_key": key, "title": "Guide", "checksum": "fp-1", "owner_id": None}
        parent, child, other = (str(uuid.uuid4()) for _ in range(3))
        sections = [
            {"id": parent, "parent_section_id": None, "heading": "Usage", "level": 2, "sort_order": 0},
            {"id": child, "parent_section_id": parent, "heading": "Basics", "level": 3, "sort_order": 1},
            {"id": other, "parent_section_id": None, "heading": "Faq", "level": 2, "sort_order": 2},
        ]
        emb = [0.1, 0.2, 0.3]
        chunks = [
            {"section_id": None, "chunk_index": 0, "content": "# Guide intro", "embedding": emb},
            {"section_id": child, "chunk_index": 1, "content": "### Basics\nUse giraffe.", "embedding": emb},
            {"section_id": other, "chunk_index": 2, "content": "## Faq\nOctopus.", "embedding": emb},
        ]
        try:
            self._q(_call(doc, sections, chunks))
            out = self._q(
                f"""SELECT c.chunk_index, coalesce(s.heading, '-'), coalesce(p.heading, '-')
                FROM knowledgebase.chunks c
                JOIN knowledgebase.documents d ON d.id = c.document_id
                LEFT JOIN knowledgebase.document_sections s ON s.id = c.section_id
                LEFT JOIN knowledgebase.document_sections p ON p.id = s.parent_section_id
                WHERE d.document_key = '{key}' ORDER BY c.chunk_index;"""
            )
            self.assertIn("1 | Basics   | Usage", out)
            self.assertIn("2 | Faq      | -", out)

            # A failing replacement (chunk points at an unknown section) must leave v1 intact,
            # including its fingerprint, so the next sync retries instead of skipping.
            broken = [dict(chunks[0]), {**chunks[1], "section_id": str(uuid.uuid4())}]
            res = _run_psql_query(_call({**doc, "checksum": "fp-2"}, sections[:1], broken), self.conn)
            self.assertNotEqual(res.returncode, 0)
            state = self._q(
                f"""SELECT d.checksum, (SELECT count(*) FROM knowledgebase.chunks c WHERE c.document_id = d.id),
                       (SELECT count(*) FROM knowledgebase.document_sections s WHERE s.document_id = d.id)
                FROM knowledgebase.documents d WHERE d.document_key = '{key}';"""
            )
            self.assertRegex(state, r"fp-1\s*\|\s*3\s*\|\s*3")

            # A smaller valid version replaces sections and chunks completely.
            self._q(_call({**doc, "checksum": "fp-3"}, sections[2:], [chunks[0], {**chunks[2], "chunk_index": 1}]))
            state = self._q(
                f"""SELECT d.checksum, (SELECT count(*) FROM knowledgebase.chunks c WHERE c.document_id = d.id),
                       (SELECT count(*) FROM knowledgebase.document_sections s WHERE s.document_id = d.id)
                FROM knowledgebase.documents d WHERE d.document_key = '{key}';"""
            )
            self.assertRegex(state, r"fp-3\s*\|\s*2\s*\|\s*1")
        finally:
            _run_psql_query(f"DELETE FROM knowledgebase.documents WHERE document_key = '{key}';", self.conn)


if __name__ == "__main__":
    unittest.main()
