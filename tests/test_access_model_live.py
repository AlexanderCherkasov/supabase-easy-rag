"""Live access-model matrix on a real Postgres + pgvector instance.

Run with POSTGRES_URL pointing at a disposable database (e.g. `docker compose -f docker-compose.test.yml up`).
supabase-multitenancy is replaced by a stub (api.has_access / api.authorized_tenant_ids) driven by a
grants table, so every rule of knowledgebase.can_read_document_row is exercised through the public RPCs,
through table RLS, and for kb_live_ tokens.
"""

from __future__ import annotations

import json
import os
import subprocess
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
POSTGRES_URL = os.environ.get("POSTGRES_URL")

T1 = "a0000000-0000-0000-0000-000000000001"
T2 = "a0000000-0000-0000-0000-000000000002"
SCOPE = "b0000000-0000-0000-0000-000000000001"

ADMIN = "c0000000-0000-0000-0000-000000000001"
STAFF = "c0000000-0000-0000-0000-000000000002"  # read T1 + global
OTHER = "c0000000-0000-0000-0000-000000000003"  # read T2 only
PARENT = "c0000000-0000-0000-0000-000000000004"  # no permissions, owns a personal doc
SYSREADER = "c0000000-0000-0000-0000-000000000005"  # read + system.read in T1
INGESTER = "c0000000-0000-0000-0000-000000000006"  # ingest T1
SCOPED = "c0000000-0000-0000-0000-000000000007"  # read T1 only within SCOPE

WORD = "zebracorn"
ALL_CATS = "ARRAY['articles','system']"

FIXTURES = f"""
DROP SCHEMA IF EXISTS api CASCADE;
CREATE SCHEMA api;
CREATE TABLE api.test_grants (user_id uuid, tenant_id uuid, permission text, scope_id uuid);
CREATE FUNCTION api.has_access(p_tenant uuid, p_perm text, p_scopes uuid[], p_level text)
RETURNS boolean LANGUAGE sql STABLE AS $$
  SELECT EXISTS (SELECT 1 FROM api.test_grants g
                 WHERE g.user_id = auth.uid() AND g.tenant_id = p_tenant AND g.permission = p_perm
                   AND (g.scope_id IS NULL OR g.scope_id = ANY(COALESCE(p_scopes, '{{}}'))))
$$;
CREATE FUNCTION api.authorized_tenant_ids(p_perm text, p_level text)
RETURNS uuid[] LANGUAGE sql STABLE AS $$
  SELECT COALESCE(array_agg(DISTINCT tenant_id), '{{}}') FROM api.test_grants
  WHERE user_id = auth.uid() AND permission = p_perm
$$;
INSERT INTO api.test_grants VALUES
  ('{STAFF}', '{T1}', 'knowledgebase.read', NULL),
  ('{STAFF}', '{T1}', 'knowledgebase.global.read', NULL),
  ('{OTHER}', '{T2}', 'knowledgebase.read', NULL),
  ('{SYSREADER}', '{T1}', 'knowledgebase.read', NULL),
  ('{SYSREADER}', '{T1}', 'knowledgebase.system.read', NULL),
  ('{INGESTER}', '{T1}', 'knowledgebase.ingest', NULL),
  ('{SCOPED}', '{T1}', 'knowledgebase.read', '{SCOPE}');

DELETE FROM knowledgebase.documents WHERE document_key LIKE 'acl-%';
DELETE FROM knowledgebase.access_tokens WHERE token_name LIKE 'acl-%';
DELETE FROM auth.users WHERE id::text LIKE 'c0000000-%';
INSERT INTO auth.users (id) SELECT unnest(ARRAY['{ADMIN}','{STAFF}','{OTHER}','{PARENT}','{SYSREADER}','{INGESTER}','{SCOPED}']::uuid[]);

INSERT INTO knowledgebase.documents (document_key, title, top_level_category, owner_id, tenant_id, scope_id, checksum) VALUES
  ('acl-global',     'global',     'articles', NULL,        NULL,    NULL,    'x'),
  ('acl-global-sys', 'global-sys', 'system',   NULL,        NULL,    NULL,    'x'),
  ('acl-t1',         't1',         'articles', NULL,        '{T1}',  NULL,    'x'),
  ('acl-t1-scope',   't1-scope',   'articles', NULL,        '{T1}',  '{SCOPE}', 'x'),
  ('acl-t1-sys',     't1-sys',     'system',   NULL,        '{T1}',  NULL,    'x'),
  ('acl-t2',         't2',         'articles', NULL,        '{T2}',  NULL,    'x'),
  ('acl-personal',   'personal',   'articles', '{PARENT}',  NULL,    NULL,    'x');
INSERT INTO knowledgebase.chunks (document_id, content)
SELECT id, '{WORD} ' || title FROM knowledgebase.documents WHERE document_key LIKE 'acl-%';
"""

TEARDOWN = """
DELETE FROM knowledgebase.documents WHERE document_key LIKE 'acl-%';
DELETE FROM knowledgebase.access_token_audit WHERE access_token_id IN
  (SELECT id FROM knowledgebase.access_tokens WHERE token_name LIKE 'acl-%');
DELETE FROM knowledgebase.access_tokens WHERE token_name LIKE 'acl-%';
DELETE FROM auth.users WHERE id::text LIKE 'c0000000-%';
DROP SCHEMA IF EXISTS api CASCADE;
"""


def psql(sql: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["psql", POSTGRES_URL or "", "-v", "ON_ERROR_STOP=1", "-q", "-t", "-A", "-c", sql],
        capture_output=True,
        text=True,
    )


def ok(sql: str) -> str:
    res = psql(sql)
    if res.returncode != 0:
        raise AssertionError(res.stderr)
    return res.stdout.strip()


def as_principal(sql: str, *, user: str | None = None, role: str = "authenticated", claims: dict | None = None) -> subprocess.CompletedProcess[str]:
    jwt = dict(claims or {})
    jwt["role"] = role
    if user:
        jwt["sub"] = user
    wrapped = (
        "BEGIN;"
        f"SELECT set_config('request.jwt.claims', '{json.dumps(jwt)}', true) \\g /dev/null\n"
        f"SET LOCAL ROLE {role};"
        f"{sql};"
        "ROLLBACK;"
    )
    return subprocess.run(
        ["psql", POSTGRES_URL or "", "-v", "ON_ERROR_STOP=1", "-q", "-t", "-A"],
        input=wrapped,
        capture_output=True,
        text=True,
    )


def titles_sql(extra: str = "") -> str:
    return (
        "SELECT COALESCE(string_agg(DISTINCT document_title, ',' ORDER BY document_title), '') "
        f"FROM knowledgebase.search_fts('{WORD}', 50, p_allowed_categories => {ALL_CATS}{extra})"
    )


@unittest.skipUnless(POSTGRES_URL, "POSTGRES_URL not set: live access-model tests need a disposable Postgres")
class AccessModelLive(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        from supabase_easy_rag.sql_files import sql_paths

        shim = ROOT / "sql" / "local_init" / "00_init_supabase_shim.sql"
        if not ok("SELECT to_regnamespace('auth') IS NOT NULL") == "t":
            ok(shim.read_text())
        for _ in range(2):  # the install must be idempotent
            for sql_path in sql_paths():
                res = subprocess.run(
                    ["psql", POSTGRES_URL or "", "-v", "ON_ERROR_STOP=1", "-q", "-f", str(sql_path)],
                    capture_output=True, text=True,
                )
                if res.returncode != 0:
                    raise RuntimeError(f"{sql_path.name}: {res.stderr}")
        ok(FIXTURES)

    @classmethod
    def tearDownClass(cls) -> None:
        psql(TEARDOWN)

    def read(self, user: str | None = None, *, claims: dict | None = None, extra: str = "") -> set[str]:
        res = as_principal(titles_sql(extra), user=user, claims=claims)
        self.assertEqual(res.returncode, 0, res.stderr)
        return {t for t in res.stdout.strip().split(",") if t}

    def table_read(self, user: str) -> set[str]:
        res = as_principal(
            "SELECT string_agg(title, ',') FROM knowledgebase.documents WHERE document_key LIKE 'acl-%'", user=user
        )
        self.assertEqual(res.returncode, 0, res.stderr)
        return {t for t in res.stdout.strip().split(",") if t}

    def token(self, **kwargs: str) -> str:
        args = ", ".join(f"{k} => {v}" for k, v in kwargs.items())
        return ok(
            f"SELECT raw_token FROM knowledgebase.create_access_token('acl-{len(kwargs)}-{abs(hash(args))}'"
            f"{', ' + args if args else ''})"
        )

    def token_read(self, token: str, extra: str = "") -> set[str]:
        res = as_principal(titles_sql(f", p_kb_token => '{token}'{extra}"), role="anon")
        self.assertEqual(res.returncode, 0, res.stderr)
        return {t for t in res.stdout.strip().split(",") if t}

    # ---------------------------------------------------------------- users

    def test_user_matrix(self):
        expected = {
            PARENT: {"personal"},
            STAFF: {"global", "t1", "t1-scope"},
            OTHER: {"t2"},
            SYSREADER: {"t1", "t1-scope", "t1-sys"},
            INGESTER: set(),
            SCOPED: {"t1-scope"},
        }
        for user, docs in expected.items():
            with self.subTest(user=user):
                self.assertEqual(self.read(user), docs)
                self.assertEqual(self.table_read(user), docs, "RLS and search must agree")

    def test_kb_admin_reads_everything(self):
        everything = {"global", "global-sys", "t1", "t1-scope", "t1-sys", "t2", "personal"}
        self.assertEqual(self.read(ADMIN, claims={"app_metadata": {"is_kb_admin": True}}), everything)

    def test_user_metadata_claims_grant_nothing(self):
        self.assertEqual(self.read(PARENT, claims={"user_metadata": {"is_kb_admin": True}}), {"personal"})

    def test_system_category_excluded_unless_requested(self):
        res = as_principal(
            f"SELECT string_agg(DISTINCT document_title, ',') FROM knowledgebase.search_fts('{WORD}', 50)",
            user=SYSREADER,
        )
        self.assertEqual(set(res.stdout.strip().split(",")), {"t1", "t1-scope"})

    def test_removed_tenant_member_cannot_read_tenant_doc_they_uploaded(self):
        # A tenant document whose owner_id is a user without knowledgebase.read in that tenant
        # (e.g. an ex-member who originally uploaded it, or an ingest-only user) must not be readable
        # via owner_id bypass — tenant_id takes precedence over owner_id.
        ok(
            "INSERT INTO knowledgebase.documents "
            "(document_key, title, top_level_category, owner_id, tenant_id, scope_id, checksum) "
            f"VALUES ('acl-t1-exmember', 't1-exmember', 'articles', '{OTHER}', '{T1}', NULL, 'x')"
        )
        ok(
            "INSERT INTO knowledgebase.chunks (document_id, content) "
            f"SELECT id, '{WORD} t1-exmember' FROM knowledgebase.documents WHERE document_key = 'acl-t1-exmember'"
        )
        try:
            self.assertNotIn("t1-exmember", self.read(OTHER))
            self.assertNotIn("t1-exmember", self.table_read(OTHER))
            self.assertIn("t1-exmember", self.read(STAFF))
            self.assertIn("t1-exmember", self.table_read(STAFF))
        finally:
            ok("DELETE FROM knowledgebase.documents WHERE document_key = 'acl-t1-exmember'")

    def test_filters_only_narrow(self):
        self.assertEqual(self.read(STAFF, extra=f", p_tenant_id => '{T1}', p_include_global => false"), {"t1", "t1-scope"})
        self.assertEqual(self.read(STAFF, extra=f", p_tenant_id => '{T2}'"), {"global"})

    def test_global_hook_replaces_rbac(self):
        ok("CREATE FUNCTION api.can_read_global_kb(uuid, text) RETURNS boolean LANGUAGE sql AS 'SELECT true'")
        try:
            self.assertIn("global", self.read(PARENT))
            self.assertNotIn("global-sys", self.read(PARENT))
        finally:
            ok("DROP FUNCTION api.can_read_global_kb(uuid, text)")

    def test_without_multitenancy_only_owners_read(self):
        ok("ALTER SCHEMA api RENAME TO api_off")
        try:
            self.assertEqual(self.read(STAFF), set())
            self.assertEqual(self.read(PARENT), {"personal"})
        finally:
            ok("ALTER SCHEMA api_off RENAME TO api")

    # ---------------------------------------------------------------- tokens

    def test_token_matrix(self):
        cases = [
            ({}, {"global"}),
            ({"p_tenant_id": f"'{T1}'"}, {"global", "t1", "t1-scope"}),
            ({"p_tenant_id": f"'{T1}'", "p_include_global": "false"}, {"t1", "t1-scope"}),
            ({"p_tenant_id": f"'{T1}'", "p_scope_id": f"'{SCOPE}'"}, {"t1-scope"}),
            ({"p_all_tenants": "true"}, {"global", "t1", "t1-scope", "t2"}),
            ({"p_tenant_id": f"'{T1}'", "p_allowed_categories": "ARRAY['system']"}, {"global-sys", "t1-sys"}),
        ]
        for grant, docs in cases:
            with self.subTest(grant=grant):
                self.assertEqual(self.token_read(self.token(**grant)), docs)

    def test_token_wins_over_user_jwt(self):
        tok = self.token(p_tenant_id=f"'{T2}'", p_include_global="false")
        res = as_principal(titles_sql(f", p_kb_token => '{tok}'"), user=STAFF)
        self.assertEqual(res.stdout.strip(), "t2")

    def test_token_never_reads_personal_documents(self):
        self.assertNotIn("personal", self.token_read(self.token(p_all_tenants="true")))

    def test_invalid_revoked_expired_tokens_fail(self):
        revoked = self.token(p_tenant_id=f"'{T1}'")
        ok(f"SELECT knowledgebase.revoke_access_token(id::text) FROM knowledgebase.access_tokens "
           f"WHERE token_hash = knowledgebase.hash_access_token('{revoked}')")
        expired = self.token(p_expires_at="now() - interval '1 minute'")
        for tok in ("kb_live_nope", revoked, expired):
            res = as_principal(titles_sql(f", p_kb_token => '{tok}'"), role="anon")
            self.assertNotEqual(res.returncode, 0)
            self.assertIn("Invalid knowledgebase token", res.stderr)

    def test_token_usage_throttles_last_used_and_skips_per_select_audit(self):
        tok = self.token()
        # First call stamps last_used_at without writing a per-SELECT 'used' audit row
        res = as_principal(
            f"SELECT knowledgebase.get_facets(p_kb_token => '{tok}') \\g /dev/null\n"
            "SELECT (t.last_used_at IS NOT NULL)::text || ',' || "
            "(SELECT count(*) FROM knowledgebase.access_token_audit a WHERE a.access_token_id = t.id AND a.event_type = 'used')::text "
            f"FROM knowledgebase.access_tokens t WHERE t.token_hash = knowledgebase.hash_access_token('{tok}')",
            role="postgres",
        )
        self.assertEqual(res.stdout.strip().splitlines()[-1], "true,0")
        # Subsequent call within 5 minutes does not overwrite last_used_at
        res2 = as_principal(
            f"SELECT knowledgebase.get_facets(p_kb_token => '{tok}') \\g /dev/null\n"
            f"SELECT t.last_used_at FROM knowledgebase.access_tokens t WHERE t.token_hash = knowledgebase.hash_access_token('{tok}'); "
            "SELECT pg_sleep(0.02) \\g /dev/null\n"
            f"SELECT knowledgebase.get_facets(p_kb_token => '{tok}') \\g /dev/null\n"
            f"SELECT t.last_used_at FROM knowledgebase.access_tokens t WHERE t.token_hash = knowledgebase.hash_access_token('{tok}')",
            role="postgres",
        )
        ts_lines = [l.strip() for l in res2.stdout.strip().splitlines() if l.strip()]
        self.assertEqual(ts_lines[-2], ts_lines[-1])

    def test_expand_context_respects_principal(self):
        ids = ok("SELECT string_agg(quote_literal(id), ',') FROM knowledgebase.documents WHERE document_key LIKE 'acl-%'")
        sql = f"SELECT string_agg(DISTINCT content, ',') FROM knowledgebase.expand_context(ARRAY[{ids}]::uuid[]"
        res = as_principal(sql + ")", user=OTHER)
        self.assertEqual(res.stdout.strip(), f"{WORD} t2")
        tok = self.token()
        res = as_principal(sql + f", '{tok}')", role="anon")
        self.assertEqual(res.stdout.strip(), f"{WORD} global")

    def test_facet_counts_respect_principal(self):
        ok("""
            INSERT INTO knowledgebase.document_facets (document_id, facet_id)
            SELECT d.id, e.facet_id FROM knowledgebase.documents d
            CROSS JOIN LATERAL knowledgebase.ensure_facets(
                '[{"facet_type":"t","facet_key":"acl-facet","label":"f"}]', d.id) e
            WHERE d.document_key LIKE 'acl-%';
            INSERT INTO knowledgebase.document_facets (document_id, facet_id)
            SELECT d.id, e.facet_id FROM knowledgebase.documents d
            CROSS JOIN LATERAL knowledgebase.ensure_facets(
                '[{"facet_type":"t","facet_key":"acl-t2-only","label":"t2 only"}]', d.id) e
            WHERE d.document_key = 'acl-t2';
        """)
        try:
            res = as_principal(
                "SELECT sum(document_count) FROM knowledgebase.get_facets() WHERE facet_key = 'acl-facet'", user=STAFF
            )
            self.assertEqual(res.stdout.strip(), "3")
            # Tenant-2-only facet must not leak via get_facets() OR direct table SELECT
            res_leak = as_principal(
                "SELECT count(*) FROM knowledgebase.get_facets() WHERE facet_key = 'acl-t2-only'", user=STAFF
            )
            self.assertEqual(res_leak.stdout.strip(), "0")
            res_table_leak_staff = as_principal(
                "SELECT count(*) FROM knowledgebase.facets WHERE facet_key = 'acl-t2-only'", user=STAFF
            )
            self.assertEqual(res_table_leak_staff.stdout.strip(), "0")
            res_table_leak_parent = as_principal(
                "SELECT count(*) FROM knowledgebase.facets WHERE facet_key = 'acl-t2-only'", user=PARENT
            )
            self.assertEqual(res_table_leak_parent.stdout.strip(), "0")
            # Only users who can read a linked doc (OTHER) select it; ingest rights in another tenant do not help
            res_table_other = as_principal(
                "SELECT count(*) FROM knowledgebase.facets WHERE facet_key = 'acl-t2-only'", user=OTHER
            )
            self.assertEqual(res_table_other.stdout.strip(), "1")
            res_table_ingester = as_principal(
                "SELECT count(*) FROM knowledgebase.facets WHERE facet_key = 'acl-t2-only'", user=INGESTER
            )
            self.assertEqual(res_table_ingester.stdout.strip(), "0")
            tok_t1 = self.token(p_tenant_id=f"'{T1}'", p_include_global="false")
            res_tok_leak = as_principal(
                f"SELECT count(*) FROM knowledgebase.get_facets(p_kb_token => '{tok_t1}') WHERE facet_key = 'acl-t2-only'",
                role="anon",
            )
            self.assertEqual(res_tok_leak.stdout.strip(), "0")
        finally:
            ok("DELETE FROM knowledgebase.facets WHERE facet_key IN ('acl-facet', 'acl-t2-only')")

    def test_scoped_facets_and_write_only_import(self):
        def sync(tenant, label, scope=None):
            doc = json.dumps(dict(document_key="acl-import", title=label, tenant_id=tenant,
                                  checksum=label, scope_id=scope, top_level_category="articles"))
            facets = json.dumps([
                dict(facet_type="t", facet_key="acl-child", label=label, parent_facet_key="acl-parent",
                     metadata={"name": label}),
                dict(facet_type="t", facet_key="acl-parent", label="parent"),
                dict(facet_type="t", facet_key="acl-parent", label="parent"),
            ])
            chunks = json.dumps([{"chunk_index": 0, "content": WORD}])
            return f"SELECT knowledgebase.sync_document('{doc}', '[]', '{chunks}', '{facets}')"

        def save(sql, user):
            res = as_principal(sql + " \\g /dev/null\nCOMMIT; BEGIN", user=user)
            self.assertEqual(res.returncode, 0, res.stderr)

        def label_for(user):
            res = as_principal("""SELECT c.label, p.facet_key, c.metadata ->> 'name'
                FROM knowledgebase.facets c JOIN knowledgebase.facets p ON c.parent_facet_id = p.id
                WHERE c.facet_key = 'acl-child'""", user=user)
            self.assertEqual(res.returncode, 0, res.stderr)
            return res.stdout.strip()

        ok(f"INSERT INTO api.test_grants VALUES ('{OTHER}', '{T2}', 'knowledgebase.ingest', NULL)")
        try:
            save(sync(T1, "old"), INGESTER)
            save(sync(T2, "second"), OTHER)
            save(sync(T1, "first"), INGESTER)
            self.assertEqual(label_for(STAFF), "first|acl-parent|first")
            self.assertEqual(label_for(OTHER), "second|acl-parent|second")
            for table in ("documents", "chunks", "facets", "document_facets"):
                res = as_principal(f"SELECT count(*) FROM knowledgebase.{table}", user=INGESTER)
                self.assertEqual(res.stdout.strip(), "0", res.stderr)
            # All matching ids must participate in the selective prefilter, even for one key.
            for user, title in ((STAFF, "first"), (OTHER, "second")):
                res = as_principal(titles_sql(""", p_facet_filter => '{"all":["acl-child"]}'"""), user=user)
                self.assertEqual(res.stdout.strip(), title, res.stderr)
            # A principal who can read both tenants still gets only the requested project.
            scoped = f"SELECT label FROM knowledgebase.get_facets('t', NULL, NULL, '{T2}', NULL, false) " \
                     "WHERE facet_key = 'acl-child'"
            self.assertEqual(ok(scoped), "second")
            self.assertEqual(as_principal(scoped, user=STAFF).stdout.strip(), "")
            self.assertNotEqual(as_principal(sync(T2, "wrong"), user=INGESTER).returncode, 0)
            self.assertEqual(label_for(OTHER), "second|acl-parent|second")
            f2 = ok(f"""SELECT f.id FROM knowledgebase.facets f JOIN knowledgebase.document_facets df
                ON df.facet_id=f.id JOIN knowledgebase.documents d ON d.id=df.document_id
                WHERE f.facet_key='acl-child' AND d.tenant_id='{T2}'""")
            d1 = ok("SELECT id FROM knowledgebase.documents WHERE document_key='acl-t1'")
            res = as_principal(f"INSERT INTO knowledgebase.document_facets VALUES ('{d1}', '{f2}')", user=INGESTER)
            self.assertIn("document space", res.stderr)
            self.assertIn("permission is required", as_principal(
                f"SELECT * FROM knowledgebase.ensure_facets('[]', '{d1}')", user=OTHER).stderr)
            self.assertIn("permission denied", as_principal(
                "SELECT * FROM knowledgebase.ensure_facets('[]', NULL)", role="anon").stderr)
            self.assertIn("row-level security", as_principal(
                "INSERT INTO knowledgebase.facets (facet_type, facet_key, label) VALUES ('t','acl-direct','x')",
                user=INGESTER).stderr)
            # A user authorized in one scope cannot replace a row from another scope.
            ok(f"INSERT INTO api.test_grants VALUES ('{SCOPED}', '{T1}', 'knowledgebase.ingest', '{SCOPE}')")
            self.assertNotEqual(as_principal(sync(T1, "moved", SCOPE), user=SCOPED).returncode, 0)
            self.assertEqual(label_for(STAFF), "first|acl-parent|first")
        finally:
            ok(f"DELETE FROM api.test_grants WHERE user_id IN ('{OTHER}', '{SCOPED}') "
               "AND permission = 'knowledgebase.ingest'")
            ok("DELETE FROM knowledgebase.documents WHERE document_key = 'acl-import'")
            ok("DELETE FROM knowledgebase.facets WHERE facet_key IN ('acl-parent','acl-child')")

    # ---------------------------------------------------------------- document_key spaces

    def test_document_key_is_unique_per_tenant_and_per_owner(self):
        both = "c0000000-0000-0000-0000-000000000008"  # read + ingest in T1 and T2
        leaver = "c0000000-0000-0000-0000-000000000009"
        ok(f"INSERT INTO auth.users (id) VALUES ('{both}'), ('{leaver}')")
        ok(f"INSERT INTO api.test_grants SELECT '{both}', t::uuid, p, NULL "
           f"FROM unnest(ARRAY['{T1}','{T2}']) t, unnest(ARRAY['knowledgebase.read','knowledgebase.ingest']) p")
        ok(f"INSERT INTO api.test_grants VALUES ('{INGESTER}', '{T1}', 'knowledgebase.read', NULL)")

        def sync(user: str, title: str, claims: dict | None = None, **doc) -> subprocess.CompletedProcess[str]:
            payload = json.dumps({"document_key": "acl-same", "title": title, "checksum": title,
                                  "top_level_category": "articles", **doc})
            chunks = json.dumps([{"chunk_index": 0, "content": title}])
            return as_principal(
                f"SELECT knowledgebase.sync_document('{payload}', '[]', '{chunks}') \\g /dev/null\nCOMMIT; BEGIN",
                user=user, claims=claims)

        def state() -> str:
            return ok("SELECT string_agg(concat_ws('/', CASE d.tenant_id WHEN "
                      f"'{T1}' THEN 'T1' WHEN '{T2}' THEN 'T2' ELSE COALESCE('u' || right(d.owner_id::text, 1), 'global') END, "
                      "d.title, c.content), ',' ORDER BY d.title) FROM knowledgebase.documents d "
                      "JOIN knowledgebase.chunks c ON c.document_id = d.id WHERE d.document_key = 'acl-same'")

        admin = {"app_metadata": {"is_kb_admin": True}}
        try:
            for res in (
                sync(INGESTER, "a", tenant_id=T1),
                sync(both, "b", tenant_id=T2),  # used to take the T1 document over
                sync(PARENT, "c"),
                sync(STAFF, "d"),
                sync(ADMIN, "e", admin, owner_id=None),
            ):
                self.assertEqual(res.returncode, 0, res.stderr)
            self.assertEqual(state(), "T1/a/a,T2/b/b,u4/c/c,u2/d/d,global/e/e")

            # Re-syncing updates in place, whoever of the tenant's ingesters does it. An admin who
            # names no owner updates the global document.
            for res in (sync(both, "a2", tenant_id=T1), sync(PARENT, "c2"), sync(ADMIN, "e2", admin)):
                self.assertEqual(res.returncode, 0, res.stderr)
            self.assertEqual(state(), "T1/a2/a2,T2/b/b,u4/c2/c2,u2/d/d,global/e2/e2")

            # No ingest permission in T2: refused, and the T2 document is untouched.
            self.assertIn("row-level security", sync(INGESTER, "x", tenant_id=T2).stderr)
            self.assertIn("T2/b/b", state())

            # Deleting a user must not fail on the global document with the same key.
            self.assertEqual(sync(leaver, "f").returncode, 0)
            ok(f"DELETE FROM auth.users WHERE id = '{leaver}'")
            self.assertEqual(ok("SELECT document_key LIKE 'orphaned/%/acl-same' FROM knowledgebase.documents "
                                "WHERE title = 'f'"), "t")
            self.assertIn("global/e2/e2", state())
        finally:
            ok("DELETE FROM knowledgebase.documents WHERE document_key LIKE '%acl-same'")
            ok(f"DELETE FROM api.test_grants WHERE user_id = '{both}' "
               f"OR (user_id = '{INGESTER}' AND permission = 'knowledgebase.read')")
            ok(f"DELETE FROM auth.users WHERE id IN ('{both}', '{leaver}')")

    # ---------------------------------------------------------------- writes

    def insert(self, user: str, tenant: str | None, owner: str = "DEFAULT", claims: dict | None = None) -> bool:
        tenant_sql = f"'{tenant}'" if tenant else "NULL"
        res = as_principal(
            "INSERT INTO knowledgebase.documents (document_key, title, top_level_category, tenant_id, owner_id, checksum) "
            f"VALUES ('acl-new', 'n', 'articles', {tenant_sql}, {owner}, 'x')",
            user=user, claims=claims,
        )
        return res.returncode == 0

    def test_write_rules(self):
        self.assertTrue(self.insert(INGESTER, T1))
        self.assertFalse(self.insert(INGESTER, T2))
        self.assertFalse(self.insert(STAFF, T1))
        self.assertFalse(self.insert(STAFF, None, owner="NULL"), "only KB admins write the shared global KB")
        self.assertTrue(self.insert(PARENT, None), "personal document owned by the caller")
        self.assertTrue(self.insert(ADMIN, None, owner="NULL", claims={"app_metadata": {"is_kb_admin": True}}))

    def test_token_cannot_write_and_does_not_leak_guc_across_statements(self):
        tok = self.token(p_all_tenants="true")
        # Direct write as anon is blocked at grant level; token GUC is cleared after RPC returns
        res_anon = as_principal(
            "INSERT INTO knowledgebase.documents (document_key, title, checksum) VALUES ('acl-tok-w', 'x', 'x')",
            role="anon",
        )
        self.assertIn("permission denied", res_anon.stderr)
        res = as_principal(
            f"SELECT knowledgebase.search_fts('{WORD}', p_kb_token => '{tok}') \\g /dev/null\n"
            "SELECT COALESCE(current_setting('knowledgebase.token_hash', true), '')",
            user=INGESTER,
        )
        self.assertEqual(res.stdout.strip(), "")
        # Even if token_hash is set in-transaction, can_write_document_row denies writes
        res_write = as_principal(
            "SELECT set_config('knowledgebase.token_hash', 'deadbeef', true) \\g /dev/null\n"
            "SELECT knowledgebase.can_write_document_row(NULL, NULL, NULL, 'articles')",
            user=ADMIN,
            claims={"app_metadata": {"is_kb_admin": True}},
        )
        self.assertEqual(res_write.stdout.strip(), "f")

    def test_revoke_token_ignores_non_uuid_36_char_names(self):
        res = as_principal(
            "SELECT knowledgebase.revoke_access_token('------------------------------------')",
            user=ADMIN,
            claims={"app_metadata": {"is_kb_admin": True}},
        )
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertEqual(res.stdout.strip(), "f")

    # ---------------------------------------------------------------- grants

    def test_anon_needs_a_token(self):
        res = as_principal(titles_sql(), role="anon")
        self.assertIn("Authentication required", res.stderr)
        res = as_principal("SELECT count(*) FROM knowledgebase.documents", role="anon")
        self.assertIn("permission denied", res.stderr)

    def test_internal_functions_and_token_table_are_closed(self):
        for sql in (
            "SELECT knowledgebase._authorize(NULL)",
            "SELECT * FROM knowledgebase.readable_document_ids()",
            "SELECT * FROM knowledgebase.access_tokens",
            "SELECT knowledgebase.ensure_vector_index(8)",
        ):
            with self.subTest(sql=sql):
                self.assertIn("permission denied", as_principal(sql, user=STAFF).stderr)

    def test_token_management_requires_kb_admin(self):
        res = as_principal("SELECT knowledgebase.create_access_token('acl-x')", user=STAFF)
        self.assertIn("Forbidden", res.stderr)

    def test_service_role_has_no_privileges(self):
        if ok("SELECT count(*) FROM pg_roles WHERE rolname = 'service_role'") != "1":
            self.skipTest("no service_role in this database")
        self.assertEqual(
            ok("SELECT count(*) FROM information_schema.role_table_grants "
               "WHERE grantee = 'service_role' AND table_schema = 'knowledgebase'"),
            "0",
        )
        self.assertEqual(
            ok("SELECT count(*) FROM pg_proc p JOIN pg_namespace n ON n.oid = p.pronamespace "
               "WHERE n.nspname = 'knowledgebase' AND has_function_privilege('service_role', p.oid, 'EXECUTE')"),
            "0",
        )

    def test_public_surface_is_exactly_five_search_rpcs_for_anon(self):
        names = ok(
            "SELECT string_agg(DISTINCT p.proname, ',' ORDER BY p.proname) FROM pg_proc p "
            "JOIN pg_namespace n ON n.oid = p.pronamespace "
            "WHERE n.nspname = 'knowledgebase' AND has_function_privilege('anon', p.oid, 'EXECUTE')"
        )
        self.assertEqual(names, "expand_context,get_facets,search_fts,search_hybrid,search_vector")


if __name__ == "__main__":
    unittest.main()
