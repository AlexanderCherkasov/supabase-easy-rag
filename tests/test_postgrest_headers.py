"""PostgREST headers for legacy anon JWT keys, opaque publishable keys, and service_role rejection."""

import unittest

from supabase_easy_rag.core.exceptions import EasyRagConfigurationError
from supabase_easy_rag.retrieval.postgrest_client import (
    _build_rls_headers,
    create_async_postgrest_client,
    create_postgrest_client,
)

URL = "http://127.0.0.1:55321"
LEGACY_ANON_JWT = "eyJhbGciOiJIUzI1NiJ9.eyJyb2xlIjoiYW5vbiJ9.sig"
LEGACY_SERVICE_JWT = "eyJhbGciOiJIUzI1NiJ9.eyJyb2xlIjoic2VydmljZV9yb2xlIn0.sig"
SECRET_KEY = "sb_secret_abc123"
PUBLISHABLE_KEY = "sb_publishable_xyz789"
USER_JWT = "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiJ1c2VyIiwicm9sZSI6ImF1dGhlbnRpY2F0ZWQifQ.sig"


class TestPostgrestHeaders(unittest.TestCase):
    def test_opaque_publishable_key_without_user_jwt_is_not_sent_as_bearer(self):
        headers = _build_rls_headers(PUBLISHABLE_KEY, None)
        self.assertEqual(headers["apikey"], PUBLISHABLE_KEY)
        self.assertNotIn("Authorization", headers)

    def test_opaque_publishable_key_with_user_jwt_uses_jwt_as_bearer(self):
        headers = _build_rls_headers(PUBLISHABLE_KEY, USER_JWT)
        self.assertEqual(headers["apikey"], PUBLISHABLE_KEY)
        self.assertEqual(headers["Authorization"], f"Bearer {USER_JWT}")

    def test_legacy_anon_jwt_keeps_bearer_for_backward_compatibility(self):
        headers = _build_rls_headers(LEGACY_ANON_JWT, None)
        self.assertEqual(headers["apikey"], LEGACY_ANON_JWT)
        self.assertEqual(headers["Authorization"], f"Bearer {LEGACY_ANON_JWT}")

    def test_secret_and_service_role_keys_are_rejected(self):
        for bad_key in (SECRET_KEY, LEGACY_SERVICE_JWT):
            with self.assertRaises(EasyRagConfigurationError):
                _build_rls_headers(bad_key, None)
            with self.assertRaises(EasyRagConfigurationError):
                create_postgrest_client(URL, bad_key)
            with self.assertRaises(EasyRagConfigurationError):
                create_async_postgrest_client(URL, bad_key, user_jwt=USER_JWT)

    def test_sync_and_async_clients_apply_the_same_rule(self):
        sync_client = create_postgrest_client(URL, PUBLISHABLE_KEY)
        async_client = create_async_postgrest_client(URL, PUBLISHABLE_KEY, user_jwt=USER_JWT)
        sync_headers = {k.lower(): v for k, v in sync_client.session.headers.items()}
        async_headers = {k.lower(): v for k, v in async_client.session.headers.items()}
        self.assertNotIn("authorization", sync_headers)
        self.assertEqual(sync_headers["apikey"], PUBLISHABLE_KEY)
        self.assertEqual(async_headers["authorization"], f"Bearer {USER_JWT}")


if __name__ == "__main__":
    unittest.main()
