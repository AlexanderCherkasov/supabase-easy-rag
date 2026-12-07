"""Ergonomic CNF facet filter builder and normalizer for Supabase Easy RAG.

Compiles any of three Python forms into the canonical JSONB payload accepted by
``knowledgebase.search_hybrid``, ``search_vector``, ``search_fts``, and ``get_facets``:

1. ``FacetFilter`` with Python operators (``&``, ``|``, ``~``) or fluent methods::

       from supabase_easy_rag import FacetFilter as F

       f = (F("age:3_5") & (F("lang:ru") | F("lang:en")) & ~F("status:draft")).prefer("lang:ru")

2. Axis-oriented dictionary / kwargs (explicit constructor prevents key collisions)::

       f = F.by_axis(lang=["ru", "en"], age="3_5", exclude=["status:draft"], prefer=["lang:ru"])

3. Canonical ``dict`` or ``list[str]`` shorthand (simple OR)::

       client.search_hybrid("sleep", facet_filter=["lang:ru", "lang:en"])
       client.search_hybrid("sleep", facet_filter={"all": ["age:3_5"], "any": ["lang:ru", "lang:en"], "none": ["status:draft"]})
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, TypeAlias

_ALLOWED_DICT_KEYS = frozenset({"all", "any", "any_of", "none", "prefer", "prefer_boost"})


def _dedupe(items: Sequence[str]) -> tuple[str, ...]:
    out: list[str] = []
    seen: set[str] = set()
    for raw in items:
        if not isinstance(raw, str):
            raise TypeError(f"Facet key must be a string, got {type(raw).__name__}")
        key = raw.strip()
        if not key or key in seen:
            continue
        seen.add(key)
        out.append(key)
    return tuple(out)


def _dedupe_groups(groups: Sequence[tuple[str, ...]]) -> tuple[tuple[str, ...], ...]:
    out: list[tuple[str, ...]] = []
    seen: set[tuple[str, ...]] = set()
    for g in groups:
        cleaned = _dedupe(g)
        if not cleaned or cleaned in seen:
            continue
        seen.add(cleaned)
        out.append(cleaned)
    return tuple(out)


def _format_axis_value(axis: str, value: str) -> str:
    val = value.strip()
    if not val:
        return ""
    return val if ":" in val else f"{axis.strip()}:{val}"


def _as_key_list(value: str | Sequence[str] | None, *, field: str) -> tuple[str, ...]:
    if value is None:
        return ()
    if isinstance(value, str):
        return _dedupe([value])
    if isinstance(value, Sequence) and not isinstance(value, (bytes, bytearray)):
        return _dedupe(list(value))
    raise TypeError(f"{field} must be a string or sequence of strings")


@dataclass(frozen=True)
class FacetFilter:
    """Immutable CNF facet filter (AND of OR-groups + NOT exclusions + soft prefer boost)."""

    all_keys: tuple[str, ...] = ()
    any_groups: tuple[tuple[str, ...], ...] = ()
    none_keys: tuple[str, ...] = ()
    prefer_keys: tuple[str, ...] = ()
    prefer_boost: float | None = None

    def __init__(
        self,
        key: str | None = None,
        *,
        all_keys: Sequence[str] = (),
        any_groups: Sequence[Sequence[str]] = (),
        none_keys: Sequence[str] = (),
        prefer_keys: Sequence[str] = (),
        prefer_boost: float | None = None,
    ) -> None:
        initial_all = list(all_keys)
        if key is not None:
            initial_all.insert(0, key)
        if prefer_boost is not None:
            if isinstance(prefer_boost, bool) or not isinstance(prefer_boost, (int, float)):
                raise TypeError("prefer_boost must be a number")
            if prefer_boost < 0.0:
                raise ValueError("prefer_boost must be >= 0.0")
            prefer_boost = float(prefer_boost)
        object.__setattr__(self, "all_keys", _dedupe(initial_all))
        object.__setattr__(self, "any_groups", _dedupe_groups([tuple(g) for g in any_groups]))
        object.__setattr__(self, "none_keys", _dedupe(none_keys))
        object.__setattr__(self, "prefer_keys", _dedupe(prefer_keys))
        object.__setattr__(self, "prefer_boost", prefer_boost)

    # ---- constructors ----

    @classmethod
    def all(cls, *keys: str) -> FacetFilter:
        """Document must match EVERY key in ``keys`` (AND)."""
        return cls(all_keys=keys)

    @classmethod
    def any(cls, *keys: str) -> FacetFilter:
        """Document must match AT LEAST ONE key in ``keys`` (OR)."""
        cleaned = _dedupe(keys)
        return cls(any_groups=(cleaned,) if cleaned else ())

    @classmethod
    def none(cls, *keys: str) -> FacetFilter:
        """Document must match NONE of the keys in ``keys`` (NOT)."""
        return cls(none_keys=keys)

    @classmethod
    def by_axis(
        cls,
        axes: Mapping[str, str | Sequence[str]] | None = None,
        *,
        exclude: str | Sequence[str] | None = None,
        prefer: str | Sequence[str] | None = None,
        prefer_boost: float | None = None,
        **axis_kwargs: str | Sequence[str],
    ) -> FacetFilter:
        """Build a CNF filter from axis -> value(s) pairs.

        - Scalar value (``age="3_5"``) adds ``age:3_5`` to ``all`` (AND).
        - Sequence value (``lang=["ru", "en"]``) adds an OR-group ``["lang:ru", "lang:en"]``.
        - Values already containing ``:`` are kept verbatim.
        - ``exclude`` maps to ``none``; ``prefer`` maps to soft ``prefer`` boost.
        """
        combined: dict[str, str | Sequence[str]] = {}
        if axes is not None:
            combined.update(axes)
        combined.update(axis_kwargs)

        all_list: list[str] = []
        any_list: list[tuple[str, ...]] = []
        for axis, raw in combined.items():
            if not isinstance(axis, str) or not axis.strip():
                raise ValueError("Axis name must be a non-empty string")
            if isinstance(raw, str):
                formatted = _format_axis_value(axis, raw)
                if formatted:
                    all_list.append(formatted)
            elif isinstance(raw, Sequence) and not isinstance(raw, (bytes, bytearray)):
                formatted_items = _dedupe([_format_axis_value(axis, str(v)) for v in raw])
                if len(formatted_items) == 1:
                    all_list.append(formatted_items[0])
                elif len(formatted_items) > 1:
                    any_list.append(formatted_items)
            elif raw is not None:
                raise TypeError(f"Axis '{axis}' value must be a string or sequence of strings")

        return cls(
            all_keys=all_list,
            any_groups=any_list,
            none_keys=_as_key_list(exclude, field="exclude"),
            prefer_keys=_as_key_list(prefer, field="prefer"),
            prefer_boost=prefer_boost,
        )

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> FacetFilter:
        """Validate and parse a canonical JSONB facet filter dictionary."""
        if not isinstance(data, Mapping):
            raise TypeError("facet_filter dict must be a mapping")
        unknown = set(data.keys()) - _ALLOWED_DICT_KEYS
        if unknown:
            raise ValueError(f"Unknown key(s) in facet_filter: {', '.join(sorted(unknown))}")

        all_keys: list[str] = []
        if data.get("all") is not None:
            if isinstance(data["all"], str) or not isinstance(data["all"], Sequence):
                raise TypeError("facet_filter['all'] must be a sequence of strings")
            all_keys.extend(data["all"])

        any_groups: list[tuple[str, ...]] = []
        if data.get("any") is not None:
            if isinstance(data["any"], str) or not isinstance(data["any"], Sequence):
                raise TypeError("facet_filter['any'] must be a sequence of strings")
            grp = _dedupe(list(data["any"]))
            if grp:
                any_groups.append(grp)

        if data.get("any_of") is not None:
            if isinstance(data["any_of"], str) or not isinstance(data["any_of"], Sequence):
                raise TypeError("facet_filter['any_of'] must be a sequence of string sequences")
            for raw_grp in data["any_of"]:
                if isinstance(raw_grp, str) or not isinstance(raw_grp, Sequence):
                    raise TypeError("Each element of facet_filter['any_of'] must be a sequence of strings")
                grp = _dedupe(list(raw_grp))
                if grp:
                    any_groups.append(grp)

        none_keys: list[str] = []
        if data.get("none") is not None:
            if isinstance(data["none"], str) or not isinstance(data["none"], Sequence):
                raise TypeError("facet_filter['none'] must be a sequence of strings")
            none_keys.extend(data["none"])

        prefer_keys: list[str] = []
        if data.get("prefer") is not None:
            if isinstance(data["prefer"], str) or not isinstance(data["prefer"], Sequence):
                raise TypeError("facet_filter['prefer'] must be a sequence of strings")
            prefer_keys.extend(data["prefer"])

        prefer_boost = data.get("prefer_boost")
        return cls(
            all_keys=all_keys,
            any_groups=any_groups,
            none_keys=none_keys,
            prefer_keys=prefer_keys,
            prefer_boost=prefer_boost,
        )

    # ---- fluent chainers ----

    def and_all(self, *keys: str) -> FacetFilter:
        return self & FacetFilter.all(*keys)

    def and_any(self, *keys: str) -> FacetFilter:
        return self & FacetFilter.any(*keys)

    def and_none(self, *keys: str) -> FacetFilter:
        return self & FacetFilter.none(*keys)

    def prefer(self, *keys: str, boost: float | None = None) -> FacetFilter:
        """Attach soft-boost facet preferences (boosts ranking without excluding docs)."""
        return FacetFilter(
            all_keys=self.all_keys,
            any_groups=self.any_groups,
            none_keys=self.none_keys,
            prefer_keys=(*self.prefer_keys, *keys),
            prefer_boost=boost if boost is not None else self.prefer_boost,
        )

    # ---- Python boolean operators (&, |, ~) ----

    def __and__(self, other: FacetFilter) -> FacetFilter:
        if not isinstance(other, FacetFilter):
            return NotImplemented
        return FacetFilter(
            all_keys=(*self.all_keys, *other.all_keys),
            any_groups=(*self.any_groups, *other.any_groups),
            none_keys=(*self.none_keys, *other.none_keys),
            prefer_keys=(*self.prefer_keys, *other.prefer_keys),
            prefer_boost=other.prefer_boost if other.prefer_boost is not None else self.prefer_boost,
        )

    def _extract_or_terms(self) -> tuple[str, ...] | None:
        if self.none_keys or self.prefer_keys or self.prefer_boost is not None:
            return None
        if len(self.all_keys) == 1 and not self.any_groups:
            return self.all_keys
        if not self.all_keys and len(self.any_groups) == 1:
            return self.any_groups[0]
        if not self.all_keys and not self.any_groups:
            return ()
        return None

    def __or__(self, other: FacetFilter) -> FacetFilter:
        if not isinstance(other, FacetFilter):
            return NotImplemented
        left = self._extract_or_terms()
        right = other._extract_or_terms()
        if left is None or right is None:
            raise ValueError(
                "'|' combines facet keys within an OR-group (e.g. F('lang:ru') | F('lang:en')); "
                "use '&' to combine separate groups, exclusions, or preferences."
            )
        merged = _dedupe((*left, *right))
        return FacetFilter(any_groups=(merged,) if merged else ())

    def __invert__(self) -> FacetFilter:
        if self.none_keys or self.prefer_keys or self.prefer_boost is not None:
            raise ValueError("'~' can only negate positive facet key(s) or a single OR-group.")
        if self.all_keys and not self.any_groups:
            if len(self.all_keys) == 1:
                return FacetFilter(none_keys=self.all_keys)
            raise ValueError("'~' cannot negate an AND conjunction directly; negate individual keys (~F('a') & ~F('b')).")
        if not self.all_keys and len(self.any_groups) == 1:
            # De Morgan: NOT (a OR b) == (NOT a) AND (NOT b)
            return FacetFilter(none_keys=self.any_groups[0])
        raise ValueError("'~' can only negate a single facet key or a single OR-group.")

    # ---- serialization ----

    def is_empty(self) -> bool:
        return not (self.all_keys or self.any_groups or self.none_keys or self.prefer_keys)

    def to_dict(self) -> dict[str, Any] | None:
        """Compile to canonical JSONB dictionary for PostgREST / PostgreSQL RPCs."""
        if self.is_empty():
            return None
        out: dict[str, Any] = {}
        if self.all_keys:
            out["all"] = list(self.all_keys)
        if len(self.any_groups) == 1:
            out["any"] = list(self.any_groups[0])
        elif len(self.any_groups) > 1:
            out["any_of"] = [list(g) for g in self.any_groups]
        if self.none_keys:
            out["none"] = list(self.none_keys)
        if self.prefer_keys:
            out["prefer"] = list(self.prefer_keys)
            if self.prefer_boost is not None:
                out["prefer_boost"] = self.prefer_boost
        return out


FacetFilterInput: TypeAlias = FacetFilter | Mapping[str, Any] | Sequence[str] | str


def normalize_facet_filter(value: FacetFilterInput | None) -> dict[str, Any] | None:
    """Normalize any accepted Python facet filter form into canonical JSONB dict (or ``None``)."""
    if value is None:
        return None
    if isinstance(value, FacetFilter):
        return value.to_dict()
    if isinstance(value, str):
        key = value.strip()
        return {"all": [key]} if key else None
    if isinstance(value, Mapping):
        return FacetFilter.from_dict(value).to_dict()
    if isinstance(value, Sequence) and not isinstance(value, (bytes, bytearray)):
        keys = _dedupe(list(value))
        return {"any": list(keys)} if keys else None
    raise TypeError(
        f"facet_filter must be a FacetFilter, dict, list of facet keys, or string; got {type(value).__name__}"
    )
