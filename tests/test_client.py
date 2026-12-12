"""Unit tests for the EasyRag client: principal resolution, RPC payloads, expansion, key safety."""

from __future__ import annotations

import asyncio
import base64
import json
import unittest
from typing import Any

from supabase_easy_rag import AsyncEasyRagClient, EasyRagClient, EasyRagConfig
from supabase_easy_rag.client import assert_not_service_role_key, build_headers
from supabase_easy_rag.core.exceptions import EasyRagAccessError, EasyRagConfigurationError, EasyRagError
from supabase_easy_rag.providers.base import BaseEmbeddingProvider

TENANT = "11111111-1111-1111-1111-111111111111"


class Provider(BaseEmbeddingProvider):
    model_name = "test-model"

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        return [[0.1, 0.2, 0.3] for _ in texts]


def _jwt(payload: dict[str, Any]) -> str:
    def enc(obj: dict[str, Any]) -> str:
        return base64.urlsafe_b64encode(json.dumps(obj).encode()).decode().rstrip("=")

    return f"{enc({'alg': 'HS256'})}.{enc(payload)}.sig"


USER_JWT = _jwt({"role": "authenticated", "sub": "u"})


def _config(**overrides: Any) -> EasyRagConfig:
    base = {"supabase_url": "http://localhost:54321", "supabase_anon_key": "sb_publishable_x"}
    base.update(overrides)
    return EasyRagConfig(**base)


class Recorder:
    """Stands in for EasyRagClient.rpc and records calls."""

    def __init__(self, responses: dict[str, Any] | None = None):
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.responses = responses or {}

    def __call__(self, fn: str, params: dict[str, Any]) -> Any:
        self.calls.append((fn, params))
        return self.responses.get(fn, [])


def _client(**kwargs: Any) -> tuple[EasyRagClient, Recorder]:
    responses = kwargs.pop("responses", None)
    client = EasyRagClient(config=kwargs.pop("config", _config()), embedding_provider=Provider(), **kwargs)
    rec = Recorder(responses)
    client.rpc = rec  # type: ignore[method-assign]
    return client, rec


ROW = {"chunk_id": "c1", "document_id": "d1", "section_id": "s1", "document_title": "T", "chunk_text": "x"}


class PrincipalResolution(unittest.TestCase):
    def test_user_jwt_is_the_principal_and_env_token_is_ignored(self):
        client, rec = _client(config=_config(knowledgebase_access_token="kb_live_env"), user_jwt=USER_JWT)
        client.search_fts("q")
        self.assertIsNone(rec.calls[0][1]["p_kb_token"])
        self.assertEqual(client.headers["Authorization"], f"Bearer {USER_JWT}")

    def test_configured_token_is_used_without_user(self):
        client, rec = _client(config=_config(knowledgebase_access_token="kb_live_env"))
        client.search_fts("q")
        self.assertEqual(rec.calls[0][1]["p_kb_token"], "kb_live_env")
        self.assertNotIn("Authorization", client.headers)

    def test_explicit_token_wins_over_user(self):
        client, rec = _client(user_jwt=USER_JWT, kb_token="kb_live_agent")
        client.search_fts("q")
        self.assertEqual(rec.calls[0][1]["p_kb_token"], "kb_live_agent")

    def test_per_call_token_overrides_client_default(self):
        client, rec = _client(user_jwt=USER_JWT)
        client.search_fts("q", kb_token="kb_live_call")
        self.assertEqual(rec.calls[0][1]["p_kb_token"], "kb_live_call")

    def test_explicit_none_token_clears_client_default_for_call(self):
        client, rec = _client(user_jwt=USER_JWT, kb_token="kb_live_default")
        client.search_fts("q", kb_token=None)
        client.get_facets(kb_token=None)
        self.assertIsNone(rec.calls[0][1]["p_kb_token"])
        self.assertIsNone(rec.calls[1][1]["p_kb_token"])

    def test_facets_follow_the_clients_search_scope(self):
        client, rec = _client(user_jwt=USER_JWT, tenant_id=TENANT, scope_id=TENANT, include_global=False)
        client.get_facets()
        self.assertEqual(rec.calls[0][1]["p_tenant_id"], TENANT)
        self.assertEqual(rec.calls[0][1]["p_scope_id"], TENANT)
        self.assertFalse(rec.calls[0][1]["p_include_global"])

    def test_for_user_and_for_token_switch_principal(self):
        base = EasyRagClient(config=_config(), kb_token="kb_live_a", tenant_id=TENANT)
        as_user = base.for_user(USER_JWT)
        self.assertIsNone(as_user.kb_token)
        self.assertEqual(as_user.tenant_id, TENANT)
        as_token = as_user.for_token("kb_live_b", tenant_id=None)
        self.assertEqual(as_token.kb_token, "kb_live_b")
        self.assertIsNone(as_token.user_jwt)
        self.assertIsNone(as_token.tenant_id)
        with self.assertRaises(EasyRagConfigurationError):
            base.for_token(" ")

    def test_for_token_drops_configured_user_jwt(self):
        base = EasyRagClient(config=_config(user_jwt=USER_JWT))
        self.assertEqual(base.user_jwt, USER_JWT)
        as_token = base.for_token("kb_live_b")
        self.assertIsNone(as_token.user_jwt)
        self.assertNotIn("Authorization", as_token.headers)
        self.assertNotIn("Authorization", as_token.postgrest.session.headers)


class Payloads(unittest.TestCase):
    def test_hybrid_payload(self):
        client, rec = _client(tenant_id=TENANT)
        client.search_hybrid("q", match_count=3, facet_filter=["f"], allowed_categories=["a"], rrf_k=10)
        fn, p = rec.calls[0]
        self.assertEqual(fn, "search_hybrid")
        self.assertEqual(p["p_query"], "q")
        self.assertEqual(p["p_query_embedding"], [0.1, 0.2, 0.3])
        self.assertEqual(p["p_model_name"], "test-model")
        self.assertEqual((p["p_match_count"], p["p_rrf_k"], p["p_tenant_id"]), (3, 10, TENANT))
        self.assertEqual((p["p_facet_filter"], p["p_allowed_categories"]), ({"any": ["f"]}, ["a"]))

    def test_vector_and_fts_payloads_only_carry_their_parameters(self):
        client, rec = _client()
        client.search_vector("q")
        client.search_fts("q", fts_config="russian")
        (vfn, vp), (ffn, fp) = rec.calls
        self.assertEqual((vfn, ffn), ("search_vector", "search_fts"))
        self.assertNotIn("p_query", vp)
        self.assertNotIn("p_query_embedding", fp)
        self.assertEqual(fp["p_fts_config"], "russian")

    def test_vector_search_requires_provider(self):
        client = EasyRagClient(config=_config())
        client.rpc = Recorder()  # type: ignore[method-assign]
        with self.assertRaises(EasyRagError):
            client.search_vector("q")

    def test_hybrid_falls_back_to_fts_when_embedding_fails(self):
        class Broken(Provider):
            def embed_texts(self, texts: list[str]) -> list[list[float]]:
                raise RuntimeError("down")

        client = EasyRagClient(config=_config(), embedding_provider=Broken())
        rec = Recorder()
        client.rpc = rec  # type: ignore[method-assign]
        client.search_hybrid("q")
        self.assertIsNone(rec.calls[0][1]["p_query_embedding"])

    def test_invalid_uuid_rejected(self):
        client, _ = _client()
        with self.assertRaises(ValueError):
            client.search_fts("q", tenant_id="nope")


class Expansion(unittest.TestCase):
    def test_section_expansion_uses_expand_context_rpc_with_same_principal(self):
        client, rec = _client(
            kb_token="kb_live_a",
            responses={
                "search_fts": [ROW],
                "expand_context": [
                    {"document_id": "d1", "section_id": "s1", "content": "one"},
                    {"document_id": "d1", "section_id": "s1", "content": "two"},
                    {"document_id": "d1", "section_id": "s2", "content": "other"},
                ],
            },
        )
        [result] = client.search_fts("q", expand_context="section")
        self.assertEqual(result.expanded_text, "one\n\ntwo")
        self.assertEqual(rec.calls[1], ("expand_context", {"p_document_ids": ["d1"], "p_kb_token": "kb_live_a"}))

    def test_document_expansion(self):
        client, _ = _client(responses={
            "search_fts": [ROW],
            "expand_context": [
                {"document_id": "d1", "section_id": "s1", "content": "one"},
                {"document_id": "d1", "section_id": "s2", "content": "two"},
            ],
        })
        [result] = client.search_fts("q", expand_context="document")
        self.assertEqual(result.expanded_text, "one\n\ntwo")

    def test_no_expansion_call_without_results(self):
        client, rec = _client()
        client.search_fts("q", expand_context="document")
        self.assertEqual(len(rec.calls), 1)


class Tokens(unittest.TestCase):
    def test_create_token_payload_and_parse(self):
        client, rec = _client(responses={"create_access_token": [{"id": "t", "raw_token": "kb_live_x"}]})
        raw, record = client.create_token("agent", tenant_id=TENANT, allowed_categories=["a"])
        self.assertEqual((raw, record), ("kb_live_x", {"id": "t"}))
        p = rec.calls[0][1]
        self.assertEqual((p["p_token_name"], p["p_tenant_id"], p["p_all_tenants"]), ("agent", TENANT, False))

    def test_create_token_requires_raw_token(self):
        client, _ = _client(responses={"create_access_token": []})
        with self.assertRaises(EasyRagError):
            client.create_token("agent")


class Keys(unittest.TestCase):
    def test_secret_and_service_role_keys_rejected(self):
        for key in ("sb_secret_abc", _jwt({"role": "service_role"})):
            with self.assertRaises(EasyRagConfigurationError):
                assert_not_service_role_key(key)
            with self.assertRaises(EasyRagConfigurationError):
                EasyRagClient(config=_config(supabase_anon_key=key))
        with self.assertRaises(EasyRagConfigurationError):
            EasyRagClient(config=_config(), user_jwt=_jwt({"role": "service_role"}))

    def test_headers(self):
        self.assertNotIn("Authorization", build_headers("sb_publishable_x", None))
        legacy_anon = _jwt({"role": "anon"})
        self.assertEqual(build_headers(legacy_anon, None)["Authorization"], f"Bearer {legacy_anon}")
        self.assertEqual(build_headers("sb_publishable_x", USER_JWT)["Authorization"], f"Bearer {USER_JWT}")

    def test_missing_url_or_key(self):
        with self.assertRaises(EasyRagConfigurationError):
            EasyRagClient(config=EasyRagConfig())


class Errors(unittest.TestCase):
    def test_access_errors_are_classified(self):
        client = EasyRagClient(config=_config())

        class Boom:
            def __init__(self, msg: str):
                self.msg = msg

            def schema(self, *_: Any) -> Any:
                raise RuntimeError(self.msg)

        client.postgrest = Boom("Invalid knowledgebase token")  # type: ignore[assignment]
        with self.assertRaises(EasyRagAccessError):
            client.search_fts("q")
        client.postgrest = Boom("connection reset")  # type: ignore[assignment]
        with self.assertRaises(EasyRagError) as ctx:
            client.search_fts("q")
        self.assertNotIsInstance(ctx.exception, EasyRagAccessError)


class AsyncClient(unittest.TestCase):
    def test_async_client_builds_same_calls(self):
        client = AsyncEasyRagClient(config=_config(), embedding_provider=Provider(), kb_token="kb_live_a")
        calls: list[tuple[str, dict[str, Any]]] = []

        async def rpc(fn: str, params: dict[str, Any]) -> Any:
            calls.append((fn, params))
            return [ROW] if fn.startswith("search_") else [{"document_id": "d1", "content": "full"}]

        client.rpc = rpc  # type: ignore[method-assign]
        [result] = asyncio.run(client.search_hybrid("q", expand_context="document"))
        self.assertEqual([c[0] for c in calls], ["search_hybrid", "expand_context"])
        self.assertEqual(calls[0][1]["p_kb_token"], "kb_live_a")
        self.assertEqual(result.expanded_text, "full")

    def test_async_embedding_runs_off_the_event_loop_thread(self):
        import threading

        seen: list[threading.Thread] = []

        class ThreadRecorder(Provider):
            def embed_texts(self, texts):
                seen.append(threading.current_thread())
                return super().embed_texts(texts)

        class SerialProvider(ThreadRecorder):
            supports_multithreading = False

        for provider in (ThreadRecorder(), SerialProvider()):
            client = AsyncEasyRagClient(config=_config(), embedding_provider=provider, kb_token="kb_live_a")

            async def rpc(fn: str, params: dict[str, Any]) -> Any:
                return []

            client.rpc = rpc  # type: ignore[method-assign]

            async def run() -> threading.Thread:
                await client.search_vector("q")
                await client.search_vector("q2")
                return threading.current_thread()

            loop_thread = asyncio.run(run())
            self.assertTrue(seen)
            self.assertTrue(all(t is not loop_thread for t in seen))
            if not provider.supports_multithreading:
                self.assertEqual(len({t.ident for t in seen[-2:]}), 1)
            seen.clear()


if __name__ == "__main__":
    unittest.main()
