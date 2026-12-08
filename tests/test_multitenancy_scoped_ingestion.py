import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from supabase_easy_rag.client import EasyRagClient
from supabase_easy_rag.ingestion.syncer import DocumentSyncer


class TestMultitenancyScopedIngestion(unittest.TestCase):
    def setUp(self):
        self.tenant_id = "11111111-2222-3333-4444-555555555555"
        self.scope_id = "66666666-7777-8888-9999-000000000000"
        self.user_id = "user-123"

    def test_syncer_accepts_and_forwards_multitenancy_scope(self):
        from supabase_easy_rag.core.models import ParsedDocument

        mock_postgrest = MagicMock()
        mock_table = MagicMock()
        mock_postgrest.schema.return_value.table.return_value = mock_table

        mock_provider = MagicMock()
        mock_provider.embed_texts.return_value = [[0.1, 0.2, 0.3]]

        syncer = DocumentSyncer(
            postgrest_client=mock_postgrest,
            embedding_provider=mock_provider,
        )

        with patch("pathlib.Path.rglob") as mock_rglob, \
             patch("pathlib.Path.is_file", return_value=True), \
             patch("supabase_easy_rag.ingestion.syncer.parse_markdown_document") as mock_parse:

            fake_file = Path("/fake/docs/user_guide.md")
            mock_rglob.return_value = [fake_file]

            parsed_doc = ParsedDocument(
                document_key="user_guide",
                title="User Guide",
                top_level_category="docs",
                metadata={},
                checksum="hash-123",
                content="# User Guide\nContent",
                sections=[],
                facets=[],
                facet_path=None,
                token_count=10,
                char_count=20,
            )
            mock_parse.return_value = parsed_doc

            # Mock ingestion_runs insert
            mock_run_res = MagicMock()
            mock_run_res.data = [{"id": "run-999"}]
            mock_table.insert.return_value.execute.return_value = mock_run_res
            mock_table.select.return_value.eq.return_value.execute.return_value.data = []

            res = syncer.sync_directory(
                source_root=Path("/fake/docs"),
                owner_id=self.user_id,
                tenant_id=self.tenant_id,
                scope_id=self.scope_id,
            )

            self.assertEqual(res["status"], "completed")

    def test_syncer_scopes_existing_lookup_and_uses_current_doc_chunk_count(self):
        from supabase_easy_rag.core.models import ParsedDocument

        mock_postgrest = MagicMock()
        mock_table = MagicMock()
        mock_postgrest.schema.return_value.table.return_value = mock_table

        mock_provider = MagicMock()
        mock_provider.embed_texts.return_value = [[0.1, 0.2], [0.3, 0.4], [0.5, 0.6]]

        syncer = DocumentSyncer(
            postgrest_client=mock_postgrest,
            embedding_provider=mock_provider,
        )

        # Existing doc lookup returns doc_a with old checksum
        select_query = mock_table.select.return_value
        in_query = select_query.in_.return_value
        eq_tenant = in_query.eq.return_value
        eq_scope = eq_tenant.eq.return_value
        eq_scope.execute.return_value.data = [
            {"id": "doc-a-id", "document_key": "doc_a", "checksum": "old-hash"}
        ]
        mock_table.insert.return_value.execute.return_value.data = [{"id": "run-1"}]
        mock_table.upsert.return_value.execute.return_value.data = [{"id": "doc-b-id"}]

        doc_a = ParsedDocument(
            document_key="doc_a",
            title="Doc A",
            top_level_category="docs",
            metadata={},
            checksum="new-hash-a",
            content="Short doc A",
            sections=[],
            facets=[],
            facet_path=None,
            token_count=5,
            char_count=11,
        )
        doc_b = ParsedDocument(
            document_key="doc_b",
            title="Doc B",
            top_level_category="docs",
            metadata={},
            checksum="new-hash-b",
            content=("Paragraph B. " * 200),
            sections=[],
            facets=[],
            facet_path=None,
            token_count=400,
            char_count=2600,
        )

        with patch("pathlib.Path.rglob", return_value=[Path("/fake/a.md"), Path("/fake/b.md")]), \
             patch("pathlib.Path.is_file", return_value=True), \
             patch("supabase_easy_rag.ingestion.syncer.parse_markdown_document", side_effect=[doc_a, doc_b]):
            res = syncer.sync_directory(
                source_root=Path("/fake"),
                owner_id=self.user_id,
                tenant_id=self.tenant_id,
                scope_id=self.scope_id,
                chunk_size=1500,
                chunk_overlap=50,
            )

        self.assertEqual(res["status"], "completed")
        # Verify existing doc query was scoped to tenant_id and scope_id
        in_query.eq.assert_called_with("tenant_id", self.tenant_id)
        eq_tenant.eq.assert_called_with("scope_id", self.scope_id)
        # Every changed document is written by exactly one atomic sync_document RPC,
        # never by separate table writes that could leave a half-updated document.
        rpc = mock_postgrest.schema.return_value.rpc
        self.assertEqual([c[0][0] for c in rpc.call_args_list], ["sync_document", "sync_document"])
        mock_table.update.assert_called_once()  # only the ingestion_runs status update
        mock_table.delete.assert_not_called()
        mock_table.upsert.assert_not_called()
        by_key = {c[0][1]["p_document"]["document_key"]: c[0][1] for c in rpc.call_args_list}
        self.assertEqual(len(by_key["doc_a"]["p_chunks"]), 1)
        self.assertGreater(len(by_key["doc_b"]["p_chunks"]), 1)
        self.assertEqual(by_key["doc_a"]["p_document"]["tenant_id"], self.tenant_id)
        self.assertEqual(by_key["doc_a"]["p_document"]["scope_id"], self.scope_id)
        self.assertEqual(by_key["doc_a"]["p_document"]["owner_id"], self.user_id)

if __name__ == "__main__":
    unittest.main()
