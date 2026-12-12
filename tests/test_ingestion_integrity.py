"""Section attribution, ingestion fingerprint and the single-RPC write path."""

from __future__ import annotations

import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import MagicMock, patch

from supabase_easy_rag.core.models import ParsedDocument
from supabase_easy_rag.ingestion.chunker import chunk_document
from supabase_easy_rag.ingestion.facets import build_facets_for_file, normalize_key
from supabase_easy_rag.ingestion.parser import (
    checksum_for_text,
    extract_sections,
    split_section_blocks,
)
from supabase_easy_rag.ingestion.syncer import DocumentSyncer, ingestion_fingerprint
from supabase_easy_rag.providers.base import BaseEmbeddingProvider

DOC = """# Title

Intro paragraph before any section.

## Metadata
- **Category**: Tech
---

## Alpha
Alpha body text.

## Parent
### Child
Child body text.

## Beta
Beta body text.
"""


class Provider(BaseEmbeddingProvider):
    def __init__(self, model: str = "model-a") -> None:
        self._model_name = model

    def embed_texts(self, texts):
        return [[0.1, 0.2] for _ in texts]


def _parsed(content: str = DOC, key: str = "doc") -> ParsedDocument:
    return ParsedDocument(
        document_key=key, title="Title", top_level_category=None, metadata={},
        checksum=checksum_for_text(content), content=content, sections=extract_sections(content),
        facets=[], facet_path=None, token_count=len(content.split()), char_count=len(content),
    )


class SectionAttribution(unittest.TestCase):
    def test_blocks_follow_headings_and_metadata_is_sectionless(self):
        sections = extract_sections(DOC)
        by_heading = {s.heading: s.id for s in sections}
        blocks = split_section_blocks(DOC, sections)
        self.assertEqual(blocks[0][0], None)
        self.assertIn("Intro paragraph", blocks[0][1])
        self.assertEqual(blocks[1][0], None)  # metadata block
        self.assertIn("**Category**", blocks[1][1])
        self.assertEqual([b[0] for b in blocks[2:]], [by_heading[h] for h in ("Alpha", "Parent", "Child", "Beta")])

    def test_every_chunk_carries_its_own_section(self):
        sections = extract_sections(DOC)
        by_id = {s.id: s.heading for s in sections}
        chunks = chunk_document(DOC, sections, chunk_size=800, chunk_overlap=100)
        self.assertEqual([c.chunk_index for c in chunks], list(range(len(chunks))))
        owner: dict[str | None, str] = {}
        for c in chunks:
            key = by_id.get(c.section_id) if c.section_id else None
            owner[key] = owner.get(key, "") + c.content + "\n"
        self.assertIn("Alpha body", owner["Alpha"])
        self.assertIn("Child body", owner["Child"])
        self.assertIn("Beta body", owner["Beta"])
        self.assertNotIn("Parent", owner)  # heading-only block yields no chunk
        self.assertIn("Intro paragraph", owner[None])
        self.assertIn("**Category**", owner[None])
        self.assertNotIn("Beta", owner["Alpha"])

    def test_long_section_splits_without_leaking_into_next(self):
        doc = "## A\n" + ("alpha words here. " * 120) + "\n\n## B\nbeta tail."
        sections = extract_sections(doc)
        chunks = chunk_document(doc, sections, chunk_size=300, chunk_overlap=50)
        a_id, b_id = sections[0].id, sections[1].id
        self.assertGreater(sum(c.section_id == a_id for c in chunks), 1)
        self.assertTrue(all("beta" not in c.content for c in chunks if c.section_id == a_id))
        self.assertEqual([c.content for c in chunks if c.section_id == b_id], ["## B\nbeta tail."])

    def test_chunking_disabled_keeps_one_sectionless_chunk(self):
        chunks = chunk_document(DOC, extract_sections(DOC), enable_chunking=False)
        self.assertEqual(len(chunks), 1)
        self.assertIsNone(chunks[0].section_id)


def _sync(syncer: DocumentSyncer, docs: list[ParsedDocument], existing: list[dict] | None = None, **kwargs):
    table = syncer.client.schema.return_value.table.return_value
    table.insert.return_value.execute.return_value.data = [{"id": "run-1", "user_id": "me"}]
    table.select.return_value.in_.return_value.is_.return_value.execute.return_value.data = existing or []
    with patch("pathlib.Path.rglob", return_value=[Path(f"/fake/{d.document_key}.md") for d in docs]), \
         patch("pathlib.Path.is_file", return_value=True), \
         patch("supabase_easy_rag.ingestion.syncer.parse_markdown_document", side_effect=docs):
        return syncer.sync_directory(source_root=Path("/fake"), **kwargs)


class SyncWritePath(unittest.TestCase):
    def _syncer(self, model: str = "model-a", **kwargs) -> DocumentSyncer:
        return DocumentSyncer(postgrest_client=MagicMock(), embedding_provider=Provider(model), **kwargs)

    def test_one_rpc_carries_sections_with_parents_and_chunk_sections(self):
        syncer = self._syncer()
        _sync(syncer, [_parsed()])
        rpc = syncer.client.schema.return_value.rpc
        fn, params = rpc.call_args[0]
        self.assertEqual(fn, "sync_document")
        sections = {s["heading"]: s for s in params["p_sections"]}
        self.assertEqual(sections["Child"]["parent_section_id"], sections["Parent"]["id"])
        section_ids = {s["id"] for s in params["p_sections"]}
        chunk_sections = [c["section_id"] for c in params["p_chunks"]]
        self.assertIn(None, chunk_sections)
        self.assertTrue({s for s in chunk_sections if s} <= section_ids)
        self.assertGreater(len({s for s in chunk_sections if s}), 1)

    def test_fingerprint_reindexes_when_config_changes(self):
        doc = _parsed()
        first = self._syncer()
        _sync(first, [doc])
        stored = first.client.schema.return_value.rpc.call_args[0][1]["p_document"]["checksum"]
        self.assertNotEqual(stored, doc.checksum)
        existing = [{"id": "d1", "document_key": "doc", "checksum": stored, "owner_id": "me"}]

        same = self._syncer()
        self.assertEqual(_sync(same, [_parsed()], existing)["files_changed"], 0)
        self.assertEqual(_sync(self._syncer("model-b"), [_parsed()], existing)["files_changed"], 1)
        self.assertEqual(_sync(self._syncer(chunk_size=400), [_parsed()], existing)["files_changed"], 1)
        self.assertEqual(_sync(self._syncer(), [_parsed()], existing, chunk_overlap=10)["files_changed"], 1)
        self.assertEqual(_sync(self._syncer(enable_chunking=False), [_parsed()], existing)["files_changed"], 1)

    def test_change_detection_compares_the_document_of_the_same_space(self):
        first = self._syncer()
        _sync(first, [_parsed()])
        stored = first.client.schema.return_value.rpc.call_args[0][1]["p_document"]["checksum"]

        def changed(owners: dict[str | None, str], **kwargs) -> int:
            rows = [{"id": str(o), "document_key": "doc", "checksum": c, "owner_id": o} for o, c in owners.items()]
            return _sync(self._syncer(), [_parsed()], rows, **kwargs)["files_changed"]

        # Someone else's document with the same key and text is not ours.
        self.assertEqual(changed({"other": stored}), 1)
        # A private sync only considers the personal copy.
        self.assertEqual(changed({None: stored, "me": "old"}), 1)
        self.assertEqual(changed({None: "old", "me": stored}), 0)
        self.assertEqual(changed({None: stored}), 1)
        # An explicit space is compared only with itself.
        self.assertEqual(changed({"me": stored}, visibility="public"), 1)
        self.assertEqual(changed({None: stored, "me": "old"}, visibility="public"), 0)
        self.assertEqual(changed({None: stored}, owner_id="me"), 1)

    def test_private_sync_sets_owner_even_when_a_global_document_exists(self):
        syncer = self._syncer()
        _sync(syncer, [_parsed()])
        params = syncer.client.schema.return_value.rpc.call_args.args[1]
        self.assertEqual(params["p_document"]["owner_id"], "me")

    def test_explicit_zero_overlap_and_complete_embedding_input(self):
        syncer = self._syncer(chunk_overlap=0)
        self.assertEqual(syncer._fingerprint_config()["chunk_overlap"], 0)
        self.assertEqual(self._syncer()._fingerprint_config(chunk_overlap=0)["chunk_overlap"], 0)
        override = self._syncer(chunk_overlap=5)
        _sync(override, [_parsed("a" * 30)], chunk_size=10, chunk_overlap=0)
        chunks = override.client.schema.return_value.rpc.call_args.args[1]["p_chunks"]
        self.assertEqual(len(chunks), 3)
        for text, enabled in [("a" * 5100, False), ("## " + "x" * 5100, True)]:
            with patch.object(syncer.provider, "embed_texts", wraps=syncer.provider.embed_texts) as embed:
                _sync(syncer, [_parsed(text)], enable_chunking=enabled)
                params = syncer.client.schema.return_value.rpc.call_args.args[1]
                self.assertEqual(embed.call_args.args[0], [text])
                self.assertEqual(params["p_chunks"][0]["content"], text)

    def test_unicode_keys_and_parent_chain(self):
        self.assertEqual(normalize_key(" A-B C "), "a_b_c")
        self.assertEqual(normalize_key("CAFÉ"), normalize_key("cafe\u0301"))
        root = Path("/fake")
        facets, _, _ = build_facets_for_file(root / "Dept" / "Archive" / "doc.md",
                                             root, {"tags": "Отчёты, Договоры"})
        self.assertEqual([f.facet_key for f in facets if f.facet_type == "tags"],
                         ["tags:отчёты", "tags:договоры"])
        syncer = self._syncer()
        _sync(syncer, [replace(_parsed(), facets=facets)])
        params = syncer.client.schema.return_value.rpc.call_args.args[1]
        self.assertEqual(params["p_facets"][1]["parent_facet_key"], "path:dept")

    def test_fingerprint_is_stable_and_content_sensitive(self):
        cfg = {"a": 1}
        self.assertEqual(ingestion_fingerprint("x", cfg), ingestion_fingerprint("x", {"a": 1}))
        self.assertNotEqual(ingestion_fingerprint("x", cfg), ingestion_fingerprint("y", cfg))

    def test_failed_rpc_marks_run_failed_and_writes_nothing_else(self):
        syncer = self._syncer()
        syncer.client.schema.return_value.rpc.return_value.execute.side_effect = RuntimeError("boom")
        with self.assertRaises(Exception):
            _sync(syncer, [_parsed()])
        table = syncer.client.schema.return_value.table.return_value
        table.upsert.assert_not_called()
        table.delete.assert_not_called()
        status = table.update.call_args[0][0]["status"]
        self.assertEqual(status, "failed")


if __name__ == "__main__":
    unittest.main()
