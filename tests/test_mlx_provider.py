import unittest
from unittest.mock import MagicMock

import pytest

mx = pytest.importorskip("mlx.core")

from supabase_easy_rag.providers.mlx_provider import MlxQwenEmbeddingProvider


class TestMlxQwenEmbeddingProvider(unittest.TestCase):
    def test_dynamic_batch_sizing_heuristics(self):
        provider = MlxQwenEmbeddingProvider(min_batch_size=16, max_batch_size=32, lazy_load=True)

        # Empty texts -> min_batch_size
        self.assertEqual(provider._calculate_dynamic_batch_size([]), 16)

        # Very long texts (> 1000 chars avg) -> min_batch_size 16
        long_texts = ["a" * 1200 for _ in range(20)]
        self.assertEqual(provider._calculate_dynamic_batch_size(long_texts), 16)

        # Short texts (< 300 chars avg) -> max_batch_size 32
        short_texts = ["hello world" for _ in range(40)]
        self.assertEqual(provider._calculate_dynamic_batch_size(short_texts), 32)

        # Intermediate texts (e.g. 650 chars avg) -> dynamic between 16 and 32
        medium_texts = ["m" * 650 for _ in range(20)]
        batch_size = provider._calculate_dynamic_batch_size(medium_texts)
        self.assertGreaterEqual(batch_size, 16)
        self.assertLessEqual(batch_size, 32)

    def test_embed_batch_tokens_bf16_and_normalization(self):
        provider = MlxQwenEmbeddingProvider(lazy_load=True, use_bf16=True)

        # Mock tokenizer
        mock_tokenizer = MagicMock()
        mock_tokenizer.encode.side_effect = lambda t: [101, 102, 103] if len(t) > 5 else [101, 102]
        mock_tokenizer.pad_token_id = 0

        # Fake callable model returning hidden states of shape (batch, seq_len, hidden_dim)
        class FakeModel:
            def __call__(self, tokens_mx):
                b, s = tokens_mx.shape
                return mx.ones((b, s, 8), dtype=mx.bfloat16)

        provider._tokenizer = mock_tokenizer
        provider._model = FakeModel()

        texts = ["short", "longer text query"]
        embeddings = provider.embed_texts(texts)

        self.assertEqual(len(embeddings), 2)
        self.assertEqual(len(embeddings[0]), 8)
        self.assertEqual(len(embeddings[1]), 8)

        # In BF16 precision (16-bit float with 7-bit mantissa), precision is ~0.001 (places=3)
        vec1 = mx.array(embeddings[0])
        norm1 = float(mx.linalg.norm(vec1))
        self.assertAlmostEqual(norm1, 1.0, places=3)

        vec2 = mx.array(embeddings[1])
        norm2 = float(mx.linalg.norm(vec2))
        self.assertAlmostEqual(norm2, 1.0, places=3)

    def test_last_token_pooling_selects_final_non_pad_token(self):
        provider = MlxQwenEmbeddingProvider(lazy_load=True, dtype="float32", pooling="last_token")
        mock_tokenizer = MagicMock()
        mock_tokenizer.encode.side_effect = lambda t: [10, 20] if t == "short" else [10, 20, 30, 40]
        mock_tokenizer.pad_token_id = 0
        mock_tokenizer.eos_token_id = 99

        class PositionEncodedModel:
            def __call__(self, tokens_mx):
                # Output unique vectors per position so last-token vs mean pooling differs clearly
                b, s = tokens_mx.shape
                arr = mx.zeros((b, s, 4), dtype=mx.float32)
                vals = []
                for bi in range(b):
                    row = []
                    for si in range(s):
                        row.append([float(si + 1), 0.0, 0.0, 1.0 if si == 2 else 0.0])
                    vals.append(row)
                return mx.array(vals, dtype=mx.float32)

        provider._tokenizer = mock_tokenizer
        provider._model = PositionEncodedModel()
        embs = provider.embed_texts(["short", "longer"])
        # "short" gets [10, 20, 99] -> last non-pad index is 2 -> raw vector [3, 0, 0, 1] -> dim 3 > 0
        self.assertGreater(embs[0][3], 0.25)
        # "longer" gets [10, 20, 30, 40, 99] -> last non-pad index is 4 -> raw vector [5, 0, 0, 0] -> dim 3 == 0
        self.assertAlmostEqual(embs[1][3], 0.0, places=5)

    def test_embed_query(self):
        provider = MlxQwenEmbeddingProvider(lazy_load=True, use_bf16=True)
        provider.embed_texts = MagicMock(return_value=[[0.1] * 8])

        # 1. Raw query without instruction
        res = provider.embed_query("search query")
        self.assertEqual(res, [0.1] * 8)
        provider.embed_texts.assert_called_once_with(["search query"])

        # 2. Explicit instruction passed to embed_query
        provider.embed_texts.reset_mock()
        inst = "Given a web search query, retrieve relevant passages that answer the query"
        res_inst = provider.embed_query("search query", instruction=inst)
        self.assertEqual(res_inst, [0.1] * 8)
        expected_query = f"Instruct: {inst}\nQuery: search query"
        provider.embed_texts.assert_called_once_with([expected_query])

        # 3. Provider with default_instruction configured
        provider_default = MlxQwenEmbeddingProvider(
            lazy_load=True,
            use_bf16=True,
            default_instruction=inst,
        )
        provider_default.embed_texts = MagicMock(return_value=[[0.1] * 8])
        res_def = provider_default.embed_query("search query")
        self.assertEqual(res_def, [0.1] * 8)
        provider_default.embed_texts.assert_called_once_with([expected_query])

    def test_int8_quantization_flag(self):
        provider = MlxQwenEmbeddingProvider(lazy_load=True, quantize_int8=True)
        self.assertTrue(provider.quantize_int8)
        provider_no_quant = MlxQwenEmbeddingProvider(lazy_load=True, quantize_int8=False)
        self.assertFalse(provider_no_quant.quantize_int8)

    def test_custom_dtype_and_quantization(self):
        # Test Literal dtype options
        p_f16 = MlxQwenEmbeddingProvider(lazy_load=True, dtype="float16", quantization=None)
        self.assertEqual(p_f16.dtype, "float16")
        self.assertIsNone(p_f16.quantization)
        self.assertFalse(p_f16.use_bf16)
        self.assertFalse(p_f16.quantize_int8)

        p_f32 = MlxQwenEmbeddingProvider(lazy_load=True, dtype="float32", quantization=4)
        self.assertEqual(p_f32.dtype, "float32")
        self.assertEqual(p_f32.quantization, 4)

    def test_batch_size_and_max_length(self):
        p_fixed = MlxQwenEmbeddingProvider(
            lazy_load=True,
            batch_size=20,
            max_length=4096,
        )
        self.assertEqual(p_fixed.batch_size, 20)
        self.assertEqual(p_fixed.max_length, 4096)
        # Fixed batch size should override dynamic batch sizing
        self.assertEqual(p_fixed._calculate_dynamic_batch_size(["sample"] * 100), 20)

    def test_mlx_disables_syncer_multithreading(self):
        import tempfile
        import threading
        from pathlib import Path
        from unittest.mock import MagicMock

        from supabase_easy_rag.ingestion.syncer import DocumentSyncer

        provider = MlxQwenEmbeddingProvider(lazy_load=True)
        self.assertFalse(provider.supports_multithreading)

        caller_tid = threading.get_ident()
        observed_tids: list[int] = []

        def fake_embed_texts(texts):
            observed_tids.append(threading.get_ident())
            return [[0.1] * 4 for _ in texts]

        provider.embed_texts = fake_embed_texts  # type: ignore[method-assign]

        # Minimal mock PostgREST client that returns empty existing docs and succeeds inserts
        mock_client = MagicMock()
        table = mock_client.schema.return_value.table.return_value
        table.insert.return_value.execute.return_value.data = [{"id": "doc-1"}]
        table.select.return_value.in_.return_value.execute.return_value.data = []
        table.upsert.return_value.execute.return_value.data = [
            {"id": f"doc-{i}", "document_key": f"d{i}.md"} for i in range(4)
        ]
        table.delete.return_value.in_.return_value.execute.return_value.data = []
        table.update.return_value.eq.return_value.execute.return_value.data = []

        syncer = DocumentSyncer(mock_client, provider)
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            for i in range(4):
                (root / f"d{i}.md").write_text(f"# Doc {i}\n\nHello world content {i}.", encoding="utf-8")

            res = syncer.sync_directory(root, batch_size=1, max_workers=4)

        self.assertEqual(res["status"], "completed")
        self.assertEqual(res["files_seen"], 4)
        self.assertTrue(observed_tids)
        self.assertTrue(all(tid == caller_tid for tid in observed_tids))



