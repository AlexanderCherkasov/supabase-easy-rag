from __future__ import annotations

import re
from dataclasses import dataclass, replace

# Bump whenever chunk boundaries or section attribution change: it is part of the
# ingestion fingerprint, so the next sync re-indexes documents chunked the old way.
CHUNKER_VERSION = "2-sections"


@dataclass(frozen=True)
class Chunk:
    content: str
    chunk_index: int
    char_count: int
    token_count: int
    section_id: str | None = None


def _find_best_break(text: str, start: int, end: int) -> int:
    """Find best break point near end, preferring markdown/sentence/word boundaries."""
    window = text[start:end]
    # Prefer in order: double newline, heading, single newline, sentence end, whitespace
    for sep in ["\n\n", "\n## ", "\n### ", "\n", ". ", "! ", "? ", " "]:
        idx = window.rfind(sep)
        # Only use separator if it's not too far from end (at least 50% of chunk)
        if idx != -1 and idx > len(window) * 0.5:
            return start + idx + len(sep)
    # Fallback: never split inside a word if any whitespace exists in the window
    ws_idx = window.rfind(" ")
    if ws_idx > 0:
        return start + ws_idx + 1
    return end


def _snap_to_word_start(text: str, pos: int, min_pos: int, max_pos: int) -> int:
    """Snap an overlap start position forward to a clean word/line boundary."""
    if pos <= min_pos or pos >= max_pos:
        return pos
    # Already right after whitespace -> clean start
    if text[pos - 1].isspace():
        while pos < max_pos and text[pos].isspace():
            pos += 1
        return pos
    # Inside a word: advance to next whitespace, then skip whitespace
    cursor = pos
    while cursor < max_pos and not text[cursor].isspace():
        cursor += 1
    while cursor < max_pos and text[cursor].isspace():
        cursor += 1
    if cursor < max_pos:
        return cursor
    # No whitespace found in overlap window (e.g. contiguous hash/base64 string) -> keep raw overlap
    return pos


def chunk_text(
    text: str,
    chunk_size: int = 800,
    chunk_overlap: int = 100,
    section_id: str | None = None,
    enable_chunking: bool = True,
) -> list[Chunk]:
    if not text or not text.strip():
        return []
    chunk_size = max(10, chunk_size)
    chunk_overlap = max(0, min(chunk_overlap, chunk_size - 1))
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    if not enable_chunking or len(text) <= chunk_size:
        return [Chunk(content=text, chunk_index=0, char_count=len(text), token_count=len(re.findall(r"\S+", text)), section_id=section_id)]

    chunks: list[Chunk] = []
    start = 0
    idx = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        if end < len(text):
            end = _find_best_break(text, start, end)
        if end <= start:
            end = min(start + chunk_size, len(text))
        chunk_str = text[start:end].strip()
        if chunk_str:
            chunks.append(Chunk(content=chunk_str, chunk_index=idx, char_count=len(chunk_str), token_count=len(re.findall(r"\S+", chunk_str)), section_id=section_id))
            idx += 1
        if end >= len(text):
            break
        raw_next = end - chunk_overlap
        next_start = _snap_to_word_start(text, raw_next, start + 1, end)
        if next_start <= start:
            next_start = end
        start = next_start
    return chunks


def chunk_document(
    content: str,
    sections: list,
    chunk_size: int = 800,
    chunk_overlap: int = 100,
    enable_chunking: bool = True,
) -> list[Chunk]:
    """Chunk a document section by section so every chunk carries its own section_id.

    Chunks never span two sections. Text before the first section heading (title,
    intro, metadata block) gets section_id None. A section whose block holds only its
    heading (e.g. a parent immediately followed by a subsection) yields no chunk; the
    heading still lives in the section tree. With enable_chunking=False the whole
    document is stored as one chunk without a section.
    """
    if not enable_chunking:
        return chunk_text(content, chunk_size, chunk_overlap, section_id=None, enable_chunking=False)

    from supabase_easy_rag.ingestion.parser import split_section_blocks

    chunks: list[Chunk] = []
    for section_id, block in split_section_blocks(content, sections):
        if section_id is not None and len(block.strip().splitlines()) == 1:
            continue
        for piece in chunk_text(block, chunk_size, chunk_overlap, section_id=section_id):
            chunks.append(replace(piece, chunk_index=len(chunks)))
    return chunks
