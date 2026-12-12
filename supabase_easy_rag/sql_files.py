"""Paths to the Supabase migration SQL shipped with this package version.

    python -m supabase_easy_rag.sql_files   # prints the files in apply order
"""

from __future__ import annotations

from pathlib import Path

SQL_FILES = (
    "20261205000001_knowledgebase_schema.sql",
    "20261205000002_knowledgebase_functions.sql",
    "20261212000003_scoped_facets.sql",
)


def sql_dir() -> Path:
    packaged = Path(__file__).resolve().parent / "migrations"
    return packaged if packaged.is_dir() else Path(__file__).resolve().parent.parent / "supabase" / "migrations"


def sql_paths() -> list[Path]:
    """The Supabase migration SQL files in apply order (for `supabase db push`)."""
    return [sql_dir() / name for name in SQL_FILES]


if __name__ == "__main__":
    print("\n".join(str(p) for p in sql_paths()))
