"""Loads the repair and quality manuals, splits them into sections, and finds the sections that match a
defect. Kept in memory: a plant's manuals are small. Move to pgvector when they are not."""

import logging
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)
_HEADING = re.compile(r"^(#{1,6})\s+(.*\S)\s*$")


@dataclass(frozen=True)
class Chunk:
    source: str
    heading: str
    text: str


def _pack(body: str, max_chars: int) -> list[str]:
    parts, current = [], ""
    for paragraph in re.split(r"\n\s*\n", body):
        paragraph = paragraph.strip()
        if current and len(current) + len(paragraph) > max_chars:
            parts.append(current)
            current = ""
        current = f"{current}\n\n{paragraph}".strip()
    if current:
        parts.append(current)
    return parts


def split_markdown(source: str, text: str, max_chars: int = 900) -> list[Chunk]:
    """One chunk per section (long sections are split on paragraphs), each tagged with its heading."""
    chunks: list[Chunk] = []
    heading, lines = source, []

    def flush():
        body = "\n".join(lines).strip()
        chunks.extend(Chunk(source, heading, part) for part in _pack(body, max_chars) if body)
        lines.clear()

    for line in text.splitlines():
        match = _HEADING.match(line)
        if match:
            flush()
            heading = match.group(2)
        else:
            lines.append(line)
    flush()
    return chunks


class ManualIndex:
    def __init__(self, chunks: list[Chunk], embeddings):
        self.chunks = chunks
        self._embeddings = embeddings
        texts = [f"{c.heading}\n{c.heading}\n{c.text}" for c in chunks]  # heading twice: it names the topic
        self._matrix = embeddings.embed(texts) if chunks else np.zeros((0, 1), dtype=np.float32)

    @classmethod
    def from_directory(cls, directory: str, embeddings) -> "ManualIndex":
        folder = Path(directory)
        if not folder.is_dir():
            log.warning("Manuals folder %s not found; investigations will run without manual excerpts", folder)
            return cls([], embeddings)
        chunks = []
        for path in sorted([*folder.glob("*.md"), *folder.glob("*.txt")]):
            chunks += split_markdown(path.name, path.read_text(encoding="utf-8"))
        log.info("Indexed %d manual sections from %s", len(chunks), folder)
        return cls(chunks, embeddings)

    def search(self, query: str, k: int = 3) -> list[tuple[Chunk, float]]:
        if not self.chunks:
            return []
        scores = self._matrix @ self._embeddings.embed([query])[0]
        best = np.argsort(-scores)[:k]
        return [(self.chunks[i], float(scores[i])) for i in best if scores[i] > 0]
