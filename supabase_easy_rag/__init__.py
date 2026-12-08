"""
supabase-easy-rag: Production-ready Hybrid RAG engine for Supabase.
"""

from supabase_easy_rag.config import EasyRagConfig, get_config
from supabase_easy_rag.client import AsyncEasyRagClient, EasyRagClient, SearchOptions
from supabase_easy_rag.core.exceptions import (
    EasyRagAccessError,
    EasyRagConfigurationError,
    EasyRagError,
)
from supabase_easy_rag.core.filters import FacetFilter, FacetFilterInput, normalize_facet_filter
from supabase_easy_rag.core.models import (
    FacetDefinition,
    ParsedDocument,
    SearchResult,
    SectionDefinition,
)

__version__ = "0.9.4"


__all__ = [
    "AsyncEasyRagClient",
    "EasyRagAccessError",
    "EasyRagClient",
    "EasyRagConfig",
    "EasyRagConfigurationError",
    "EasyRagError",
    "FacetDefinition",
    "FacetFilter",
    "FacetFilterInput",
    "ParsedDocument",
    "SearchOptions",
    "SearchResult",
    "SectionDefinition",
    "get_config",
    "normalize_facet_filter",
]

