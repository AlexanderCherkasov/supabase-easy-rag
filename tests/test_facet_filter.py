"""Unit and live PostgreSQL tests for CNF JSONB facet filters (FacetFilter + p_facet_filter)."""

from __future__ import annotations

import json
import os
import subprocess
import unittest
from pathlib import Path

from supabase_easy_rag import FacetFilter as F, normalize_facet_filter

ROOT = Path(__file__).resolve().parent.parent
POSTGRES_URL = os.environ.get("POSTGRES_URL")


class FacetFilterUnitTests(unittest.TestCase):
    def test_operators_and_or_not_and_prefer(self):
        f = (
            F("age:3_5")
            & (F("lang:ru") | F("lang:en"))
            & (F("topic:sleep") | F("topic:routine"))
            & ~F("status:draft")
        ).prefer("lang:ru", boost=0.004)

        self.assertEqual(
            f.to_dict(),
            {
                "all": ["age:3_5"],
                "any_of": [["lang:ru", "lang:en"], ["topic:sleep", "topic:routine"]],
                "none": ["status:draft"],
                "prefer": ["lang:ru"],
                "prefer_boost": 0.004,
            },
        )

    def test_single_or_group_compiles_to_compact_any(self):
        f = F("lang:ru") | F("lang:en") | F("lang:he")
        self.assertEqual(f.to_dict(), {"any": ["lang:ru", "lang:en", "lang:he"]})

    def test_de_morgan_negation_of_or_group(self):
        f = ~(F("status:draft") | F("status:archived"))
        self.assertEqual(f.to_dict(), {"none": ["status:draft", "status:archived"]})

    def test_by_axis_syntax_and_zero_key_collision(self):
        f = F.by_axis(
            lang=["ru", "en"],
            age="3_5",
            topic=["sleep", "topic:routine"],
            exclude=["status:draft"],
            prefer=["lang:ru"],
        )
        self.assertEqual(
            f.to_dict(),
            {
                "all": ["age:3_5"],
                "any_of": [["lang:ru", "lang:en"], ["topic:sleep", "topic:routine"]],
                "none": ["status:draft"],
                "prefer": ["lang:ru"],
            },
        )
        # Explicit by_axis supports axes literally named "all" or "none" without collision.
        axis_collision = F.by_axis({"all": "yes", "none": ["a", "b"]})
        self.assertEqual(
            axis_collision.to_dict(),
            {"all": ["all:yes"], "any": ["none:a", "none:b"]},
        )

    def test_normalize_accepts_all_three_forms_and_rejects_typos(self):
        self.assertIsNone(normalize_facet_filter(None))
        self.assertEqual(normalize_facet_filter(["lang:ru", "lang:en"]), {"any": ["lang:ru", "lang:en"]})
        self.assertEqual(normalize_facet_filter("age:3_5"), {"all": ["age:3_5"]})
        self.assertEqual(
            normalize_facet_filter({"all": ["age:3_5"], "any": ["lang:ru", "lang:en"], "none": ["status:draft"]}),
            {"all": ["age:3_5"], "any": ["lang:ru", "lang:en"], "none": ["status:draft"]},
        )
        self.assertEqual(normalize_facet_filter(F("age:3_5") & ~F("status:draft")), {"all": ["age:3_5"], "none": ["status:draft"]})

        with self.assertRaises(ValueError):
            normalize_facet_filter({"exclude": ["status:draft"]})

    def test_invalid_operator_nesting_raises_clear_error(self):
        with self.assertRaises(ValueError):
            _ = (F("a") & F("b")) | F("c")
        with self.assertRaises(ValueError):
            _ = ~(~F("a"))


@unittest.skipUnless(POSTGRES_URL, "set POSTGRES_URL to run live Postgres facet filter tests")
class FacetFilterLivePostgresTests(unittest.TestCase):
    """Exercises CNF JSONB p_facet_filter (all, any, any_of, none, prefer) in real Postgres 16 + pgvector."""

    @classmethod
    def _psql(cls, sql: str, *, expect_ok: bool = True) -> subprocess.CompletedProcess[str]:
        res = subprocess.run(
            ["psql", POSTGRES_URL, "-v", "ON_ERROR_STOP=1", "-q", "-t", "-A", "-c", sql],
            capture_output=True,
            text=True,
        )
        if expect_ok and res.returncode != 0:
            raise AssertionError(f"psql failed:\n{res.stderr}\nSQL:\n{sql}")
        return res

    @classmethod
    def setUpClass(cls):
        # Ensure schema + functions are loaded
        for sql_file in (
            ROOT / "sql" / "local_init" / "00_init_supabase_shim.sql",
            ROOT / "supabase" / "migrations" / "20261205000001_knowledgebase_schema.sql",
            ROOT / "supabase" / "migrations" / "20261205000002_knowledgebase_functions.sql",
            ROOT / "supabase" / "migrations" / "20261212000003_scoped_facets.sql",
        ):
            r = subprocess.run(
                ["psql", POSTGRES_URL, "-v", "ON_ERROR_STOP=1", "-q", "-f", str(sql_file)],
                capture_output=True,
                text=True,
            )
            if r.returncode != 0:
                raise AssertionError(f"Failed applying {sql_file}:\n{r.stderr}")

        vec_literal = "[" + ",".join(["0.5"] * 1024) + "]"
        cls._psql(
            f"""
            DELETE FROM knowledgebase.documents WHERE document_key LIKE 'ff_test_%';
            DELETE FROM knowledgebase.facets WHERE facet_key LIKE 'ff_%';

            INSERT INTO knowledgebase.facets (facet_type, facet_key, label) VALUES
                ('lang',   'ff_lang:ru',      'Russian'),
                ('lang',   'ff_lang:en',      'English'),
                ('lang',   'ff_lang:he',      'Hebrew'),
                ('age',    'ff_age:3_5',      'Ages 3-5'),
                ('age',    'ff_age:6_10',     'Ages 6-10'),
                ('topic',  'ff_topic:sleep',  'Sleep'),
                ('topic',  'ff_topic:food',   'Food'),
                ('status', 'ff_status:draft', 'Draft');

            INSERT INTO knowledgebase.documents (id, document_key, title, top_level_category, owner_id, tenant_id, checksum) VALUES
                ('f0000000-0000-0000-0000-000000000001', 'ff_test_ru_sleep',       'RU Sleep 3-5',       'guides', NULL, NULL, 'c1'),
                ('f0000000-0000-0000-0000-000000000002', 'ff_test_en_sleep',       'EN Sleep 3-5',       'guides', NULL, NULL, 'c2'),
                ('f0000000-0000-0000-0000-000000000003', 'ff_test_en_sleep_draft', 'EN Sleep 3-5 Draft', 'guides', NULL, NULL, 'c3'),
                ('f0000000-0000-0000-0000-000000000004', 'ff_test_he_sleep',       'HE Sleep 3-5',       'guides', NULL, NULL, 'c4'),
                ('f0000000-0000-0000-0000-000000000005', 'ff_test_ru_food_older',  'RU Food 6-10',       'guides', NULL, NULL, 'c5');

            INSERT INTO knowledgebase.chunks (document_id, chunk_index, content, embedding) VALUES
                ('f0000000-0000-0000-0000-000000000001', 0, 'facetfilterprobe bedtime routine guide', '{vec_literal}'::vector),
                ('f0000000-0000-0000-0000-000000000002', 0, 'facetfilterprobe bedtime routine guide', '{vec_literal}'::vector),
                ('f0000000-0000-0000-0000-000000000003', 0, 'facetfilterprobe bedtime routine guide', '{vec_literal}'::vector),
                ('f0000000-0000-0000-0000-000000000004', 0, 'facetfilterprobe bedtime routine guide', '{vec_literal}'::vector),
                ('f0000000-0000-0000-0000-000000000005', 0, 'facetfilterprobe bedtime routine guide', '{vec_literal}'::vector);

            INSERT INTO knowledgebase.document_facets (document_id, facet_id)
            SELECT d.id, f.id
            FROM (VALUES
                ('ff_test_ru_sleep',       'ff_lang:ru'),
                ('ff_test_ru_sleep',       'ff_age:3_5'),
                ('ff_test_ru_sleep',       'ff_topic:sleep'),
                ('ff_test_en_sleep',       'ff_lang:en'),
                ('ff_test_en_sleep',       'ff_age:3_5'),
                ('ff_test_en_sleep',       'ff_topic:sleep'),
                ('ff_test_en_sleep_draft', 'ff_lang:en'),
                ('ff_test_en_sleep_draft', 'ff_age:3_5'),
                ('ff_test_en_sleep_draft', 'ff_topic:sleep'),
                ('ff_test_en_sleep_draft', 'ff_status:draft'),
                ('ff_test_he_sleep',       'ff_lang:he'),
                ('ff_test_he_sleep',       'ff_age:3_5'),
                ('ff_test_he_sleep',       'ff_topic:sleep'),
                ('ff_test_ru_food_older',  'ff_lang:ru'),
                ('ff_test_ru_food_older',  'ff_age:6_10'),
                ('ff_test_ru_food_older',  'ff_topic:food')
            ) AS v(doc_key, fkey)
            JOIN knowledgebase.documents d ON d.document_key = v.doc_key
            JOIN knowledgebase.facets f ON f.facet_key = v.fkey;
            """
        )

    @classmethod
    def tearDownClass(cls):
        cls._psql(
            """
            DELETE FROM knowledgebase.documents WHERE document_key LIKE 'ff_test_%';
            DELETE FROM knowledgebase.facets WHERE facet_key LIKE 'ff_%';
            """
        )

    def _search_titles(self, ff: F | dict | list[str]) -> list[str]:
        payload = json.dumps(normalize_facet_filter(ff)).replace("'", "''")
        vec_literal = "[" + ",".join(["0.5"] * 1024) + "]"
        res = self._psql(
            f"""
            SELECT document_title
            FROM knowledgebase.search_hybrid(
                p_query => 'facetfilterprobe',
                p_query_embedding => '{vec_literal}'::vector,
                p_match_count => 10,
                p_facet_filter => '{payload}'::jsonb
            );
            """
        )
        return [line for line in res.stdout.splitlines() if line]

    def test_cnf_and_or_not_live(self):
        # (ff_lang:ru OR ff_lang:en) AND ff_age:3_5 AND ff_topic:sleep AND NOT ff_status:draft
        ff = (
            (F("ff_lang:ru") | F("ff_lang:en"))
            & F("ff_age:3_5")
            & F("ff_topic:sleep")
            & ~F("ff_status:draft")
        )
        self.assertEqual(set(self._search_titles(ff)), {"RU Sleep 3-5", "EN Sleep 3-5"})

    def test_multiple_any_of_groups_live(self):
        ff = F.by_axis(
            {"ff_lang": ["ru", "he"], "ff_topic": ["sleep", "food"]},
            exclude=["ff_status:draft"],
        )
        self.assertEqual(
            set(self._search_titles(ff)),
            {"RU Sleep 3-5", "HE Sleep 3-5", "RU Food 6-10"},
        )

    def test_all_requires_every_facet_live(self):
        ff = F.all("ff_lang:ru", "ff_age:6_10")
        self.assertEqual(self._search_titles(ff), ["RU Food 6-10"])

    def test_prefer_soft_boost_promotes_without_excluding_live(self):
        # All 4 non-draft docs share identical text & vector; prefer ff_lang:ru must rank RU docs first
        # while still keeping EN & HE docs in the result set!
        ff = (F("ff_age:3_5") & ~F("ff_status:draft")).prefer("ff_lang:ru")
        titles = self._search_titles(ff)
        self.assertEqual(len(titles), 3)
        self.assertEqual(titles[0], "RU Sleep 3-5")
        self.assertEqual(set(titles), {"RU Sleep 3-5", "EN Sleep 3-5", "HE Sleep 3-5"})

    def test_array_shorthand_and_get_facets_filtering_live(self):
        # Shorthand list -> OR
        titles = self._search_titles(["ff_lang:he", "ff_age:6_10"])
        self.assertEqual(set(titles), {"HE Sleep 3-5", "RU Food 6-10"})

        # Dynamic get_facets counts narrowed by CNF filter
        payload = json.dumps(normalize_facet_filter(F("ff_age:3_5") & ~F("ff_status:draft"))).replace("'", "''")
        res = self._psql(
            f"""
            SELECT facet_key || '=' || document_count
            FROM knowledgebase.get_facets(p_facet_type => 'lang', p_facet_filter => '{payload}'::jsonb)
            WHERE facet_key LIKE 'ff_%'
            ORDER BY facet_key;
            """
        )
        self.assertEqual(
            res.stdout.splitlines(),
            ["ff_lang:en=1", "ff_lang:he=1", "ff_lang:ru=1"],
        )

    def test_unknown_key_rejected_by_sql(self):
        res = self._psql(
            """
            SELECT * FROM knowledgebase.search_fts(
                p_query => 'facetfilterprobe',
                p_facet_filter => '{"bogus": ["ff_lang:ru"]}'::jsonb
            );
            """,
            expect_ok=False,
        )
        self.assertNotEqual(res.returncode, 0)
        self.assertIn("Unknown key in p_facet_filter", res.stderr)

    def test_nonexistent_facet_key_short_circuits_cleanly(self):
        self.assertEqual(self._search_titles(F("ff_model:does_not_exist")), [])
        self.assertEqual(self._search_titles(F.all("ff_lang:ru", "ff_model:does_not_exist")), [])

    def test_narrow_facet_uses_prefilter_doc_id_index_plan(self):
        vec_literal = "[" + ",".join(["0.5"] * 1024) + "]"
        res = self._psql(
            f"""
            LOAD 'auto_explain';
            SET auto_explain.log_min_duration = 0;
            SET auto_explain.log_nested_statements = on;
            SET client_min_messages = log;
            SELECT document_title
            FROM knowledgebase.search_vector(
                p_query_embedding => '{vec_literal}'::vector,
                p_match_count => 5,
                p_facet_filter => '{{"all": ["ff_lang:he"]}}'::jsonb
            );
            """
        )
        self.assertIn("HE Sleep 3-5", res.stdout)
        # Adaptive pre-filter executes exact cosine over pre-resolved document_ids (no HNSW post-filter scan).
        self.assertIn("document_id = ANY", res.stderr)
        self.assertNotIn("idx_kb_chunks_hnsw_g_1024", res.stderr)


if __name__ == "__main__":
    unittest.main()
