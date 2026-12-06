"""MLAIRE-XQuAD (12-Language Parallel Retrieval) Dataset Fetcher.

Downloads the complete Google DeepMind XQuAD dataset across all 12 parallel languages
(ar, de, el, en, es, hi, ro, ru, th, tr, vi, zh) from the official repository and aligns
passages by (article_idx, paragraph_idx) so every passage has a shared `passage_group_id`
across all 12 languages.

Full dataset:
- 240 parallel Wikipedia paragraphs x 12 languages = 2,880 documents
- 1,190 parallel questions x 12 languages = 14,280 queries
"""

from __future__ import annotations

import hashlib
import json
import urllib.request
from pathlib import Path
from typing import Any

XQUAD_LANGUAGES: tuple[tuple[str, str], ...] = (
    ("ar", "arabic"),
    ("de", "german"),
    ("el", "greek"),
    ("en", "english"),
    ("es", "spanish"),
    ("hi", "hindi"),
    ("ro", "romanian"),
    ("ru", "russian"),
    ("th", "thai"),
    ("tr", "turkish"),
    ("vi", "vietnamese"),
    ("zh", "chinese"),
)

PG_FTS_MAP: dict[str, str] = {
    "ar": "arabic",
    "de": "german",
    "el": "greek",
    "en": "english",
    "es": "spanish",
    "hi": "simple",
    "ro": "romanian",
    "ru": "russian",
    "th": "simple",
    "tr": "turkish",
    "vi": "simple",
    "zh": "simple",
}

RAW_BASE_URL = "https://raw.githubusercontent.com/google-deepmind/xquad/master"


def fetch_xquad_corpus(dest_dir: Path) -> tuple[Path, Path]:
    dest_dir.mkdir(parents=True, exist_ok=True)
    raw_dir = dest_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    passages_path = dest_dir / "xquad_passages.json"
    queries_path = dest_dir / "xquad_queries.json"

    if passages_path.exists() and queries_path.exists():
        passages = json.loads(passages_path.read_text(encoding="utf-8"))
        queries = json.loads(queries_path.read_text(encoding="utf-8"))
        if len(passages) >= 2800 and len(queries) >= 14000:
            print(f"[XQuAD] Using cached corpus: {len(passages):,} passages, {len(queries):,} queries")
            return passages_path, queries_path

    passages: list[dict[str, Any]] = []
    queries: list[dict[str, Any]] = []

    for lang_code, lang_name in XQUAD_LANGUAGES:
        raw_file = raw_dir / f"xquad.{lang_code}.json"
        if not raw_file.exists():
            url = f"{RAW_BASE_URL}/xquad.{lang_code}.json"
            req = urllib.request.Request(url, headers={"User-Agent": "supabase-easy-rag-eval"})
            with urllib.request.urlopen(req, timeout=30) as resp:
                raw_file.write_bytes(resp.read())

        blob = json.loads(raw_file.read_text(encoding="utf-8"))
        fts_cfg = PG_FTS_MAP.get(lang_code, "simple")

        for art_idx, article in enumerate(blob.get("data", [])):
            title = (article.get("title") or f"Article {art_idx}").strip()
            for para_idx, paragraph in enumerate(article.get("paragraphs", [])):
                context = (paragraph.get("context") or "").strip()
                if not context:
                    continue
                group_id = f"xquad_a{art_idx:03d}_p{para_idx:03d}"
                doc_key = f"{group_id}_{lang_code}.md"
                checksum = hashlib.sha256(f"{doc_key}:{context}".encode("utf-8")).hexdigest()

                passages.append({
                    "document_key": doc_key,
                    "passage_group_id": group_id,
                    "title": title,
                    "language": lang_code,
                    "language_name": lang_name,
                    "fts_config": fts_cfg,
                    "checksum": checksum,
                    "context": context,
                })

                for qa in paragraph.get("qas", []):
                    question = (qa.get("question") or "").strip()
                    if not question:
                        continue
                    gold_answers = [
                        (ans.get("text") or "").strip()
                        for ans in qa.get("answers", [])
                        if (ans.get("text") or "").strip()
                    ]
                    queries.append({
                        "id": f"{qa.get('id', '')}_{lang_code}",
                        "parallel_qa_id": str(qa.get("id", "")),
                        "question": question,
                        "language": lang_code,
                        "language_name": lang_name,
                        "fts_config": fts_cfg,
                        "passage_group_id": group_id,
                        "expected_same_lang_key": doc_key,
                        "gold_answers": gold_answers,
                    })

    passages_path.write_text(json.dumps(passages, ensure_ascii=False), encoding="utf-8")
    queries_path.write_text(json.dumps(queries, ensure_ascii=False), encoding="utf-8")
    print(f"[XQuAD] Prepared {len(passages):,} parallel passages across {len(XQUAD_LANGUAGES)} languages and {len(queries):,} queries")
    return passages_path, queries_path


if __name__ == "__main__":
    default_dest = Path(__file__).resolve().parent / "xquad_full_corpus"
    fetch_xquad_corpus(default_dest)
