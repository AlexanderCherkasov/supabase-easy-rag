from __future__ import annotations

import hashlib
import itertools
import re
import uuid
from pathlib import Path
from typing import Any

from supabase_easy_rag.core.models import (
    ParsedDocument,
    SectionDefinition,
)

_METADATA_LINE_RE = re.compile(r"^-\s+\*\*(.+?)\*\*:\s*(.+?)\s*$")
_HEADING_RE = re.compile(r"^(#{1,6})\s+(.*\S)\s*$")
_SECTION_HEADING_RE = re.compile(r"^(#{2,6})\s+(.*\S)\s*$")
_SPLIT_LIST_RE = re.compile(r"\s*,\s*")


def normalize_key(value: str) -> str:
    normalized = re.sub(r"[^a-zA-Z0-9]+", "_", value.strip().lower())
    normalized = re.sub(r"_+", "_", normalized).strip("_")
    return normalized or "unknown"


def display_label(value: str) -> str:
    trimmed = re.sub(r"^\d+[_\-\s]*", "", value.strip())
    cleaned = re.sub(r"[_\-]+", " ", trimmed).strip()
    return cleaned or value.strip()


def document_key_for_path(file_path: Path, source_root: Path) -> str:
    return file_path.resolve().relative_to(source_root.resolve()).as_posix().lower()


def checksum_for_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def first_heading(markdown: str, fallback: str) -> str:
    for line in markdown.splitlines():
        match = _HEADING_RE.match(line.strip())
        if match and len(match.group(1)) == 1:
            return match.group(2).strip()
    return display_label(Path(fallback).stem)


def extract_metadata_block(markdown: str) -> dict[str, Any]:
    lines = markdown.splitlines()
    inside_metadata = False
    metadata: dict[str, Any] = {}

    for line in lines:
        stripped = line.strip()
        if stripped.lower() == "## metadata":
            inside_metadata = True
            continue
        if inside_metadata and stripped.startswith("## "):
            break
        if inside_metadata and stripped == "---":
            if metadata:
                break
            continue
        if inside_metadata:
            match = _METADATA_LINE_RE.match(stripped)
            if not match:
                continue
            raw_key, raw_value = match.groups()
            metadata[normalize_key(raw_key)] = raw_value.strip()

    return metadata


def _iter_section_headings(lines: list[str]):
    """Yield (line_index, level, heading) for every H2-H6 heading, metadata included."""
    for index, line in enumerate(lines):
        match = _SECTION_HEADING_RE.match(line.strip())
        if match:
            yield index, len(match.group(1)), match.group(2).strip()


def _is_metadata_heading(heading: str) -> bool:
    return heading.lower() == "metadata"


def extract_sections(markdown: str) -> list[SectionDefinition]:
    sections: list[SectionDefinition] = []
    parent_stack: dict[int, str] = {}

    for _, heading_level, heading in _iter_section_headings(markdown.splitlines()):
        if _is_metadata_heading(heading):
            continue
        section_id = str(uuid.uuid4())
        parent_section_id = None
        for candidate_level in range(heading_level - 1, 1, -1):
            if candidate_level in parent_stack:
                parent_section_id = parent_stack[candidate_level]
                break
        parent_stack[heading_level] = section_id
        for candidate_level in list(parent_stack.keys()):
            if candidate_level > heading_level:
                parent_stack.pop(candidate_level, None)
        sections.append(
            SectionDefinition(
                id=section_id,
                heading=heading,
                level=heading_level,
                sort_order=len(sections),
                parent_section_id=parent_section_id,
                metadata={"anchor": normalize_key(heading)},
            )
        )

    return sections


def split_section_blocks(
    markdown: str, sections: list[SectionDefinition]
) -> list[tuple[str | None, str]]:
    """Split a document into (section_id, text) blocks in document order.

    Each block runs from a section heading (inclusive) to the next H2-H6 heading.
    Text before the first section and the metadata block belong to no section
    (section_id None). `sections` must come from extract_sections() on the same text.
    """
    lines = markdown.splitlines()
    remaining = iter(sections)
    boundaries: list[tuple[int, str | None]] = [(0, None)]
    for line_index, _, heading in _iter_section_headings(lines):
        if _is_metadata_heading(heading):
            boundaries.append((line_index, None))
            continue
        section = next(remaining, None)
        if section is None or section.heading != heading:
            raise ValueError("sections do not match the document headings")
        boundaries.append((line_index, section.id))
    boundaries.append((len(lines), None))

    blocks: list[tuple[str | None, str]] = []
    for (start, section_id), (end, _) in itertools.pairwise(boundaries):
        text = "\n".join(lines[start:end])
        if text.strip():
            blocks.append((section_id, text))
    return blocks


def parse_markdown_document(
    file_path: Path, source_root: Path
) -> ParsedDocument:
    from supabase_easy_rag.ingestion.facets import build_facets_for_file

    content = file_path.read_text(encoding="utf-8")
    metadata = extract_metadata_block(content)
    all_facets, top_level_category, facet_path = build_facets_for_file(
        file_path=file_path, source_root=source_root, metadata=metadata
    )
    chunk_metadata = dict(metadata)
    if facet_path:
        chunk_metadata["facet_path"] = facet_path
    # owner_id can be specified via metadata block: - **Owner ID**: <uuid>
    # If not set, documents are public (owner_id IS NULL) or default auth.uid() on insert
    owner_id = metadata.get("owner_id") or metadata.get("owner") or None

    return ParsedDocument(
        document_key=document_key_for_path(file_path, source_root),
        title=first_heading(content, file_path.name),
        top_level_category=top_level_category,
        metadata=chunk_metadata,
        checksum=checksum_for_text(content),
        content=content,
        sections=extract_sections(content),
        facets=all_facets,
        facet_path=facet_path,
        token_count=len(re.findall(r"\S+", content)),
        char_count=len(content),
        owner_id=owner_id,
    )
