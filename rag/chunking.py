"""Chunking strategies. Week 1 baseline is fixed-size; weeks 2 to 3 compare alternatives.

What a chunk is: the unit we embed and retrieve. Each chunk becomes one row in `chunks`
with one vector. A search returns chunks, and the LLM answers from those chunks only.

Why the size matters:
* The embedding model has a hard input limit. bge-small reads at most 512 tokens and
  silently drops the rest, so anything past 512 tokens is invisible to search.
* Smaller chunks give more precise matches (one vector = one idea), but each one carries
  less context for the LLM. Bigger chunks are the opposite. Weeks 2 to 3 measure this.

The week 1 baseline (chunk_fixed): windows of about 450 tokens that overlap by about 50,
counted with bge's own tokenizer, never crossing a section boundary. The overlap means a
sentence cut at the end of one chunk also appears whole at the start of the next.

Every chunk's text starts with a one-line header naming where it came from, e.g.
"NYC Health Code Article 81 §81.09 Potentially hazardous ... foods." The body alone
("(b) Cooling. Cooked food must be...") does not say which rule or city it is about; with
the header, both the vector and the LLM know.

    python -m rag.chunking "some text"    prints the chunks and their token counts
"""

from __future__ import annotations

import re
from bisect import bisect_right
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

MODEL_MAX_TOKENS = 512  # bge-small-en-v1.5 input limit, including 2 special tokens
CHUNK_TOKENS = 450  # body tokens per chunk (the header comes on top)
OVERLAP_TOKENS = 50


@dataclass
class Chunk:
    text: str  # header line + body: exactly what is embedded and shown to the LLM
    jurisdiction: str  # "federal", "us-ny", "us-ny-nyc", ...
    source: str  # short document name, e.g. "NYC Health Code Article 81"
    section: str | None  # e.g. "81.09"; None for text before the first section
    heading: str | None
    page_start: int | None  # PDF pages the chunk came from; None for eCFR XML
    page_end: int | None
    url: str  # citation link
    token_count: int


@lru_cache
def tokenizer() -> Any:
    """bge's own tokenizer. Token counts differ between models (bge uses WordPiece, GPT
    models use BPE), so we count with the tokenizer of the model that embeds."""
    import transformers

    from rag.embeddings import _model

    # We tokenize whole sections (often > 512 tokens) only to count and slice them, so the
    # "sequence is longer than the maximum" warning does not apply here.
    transformers.logging.set_verbosity_error()
    return _model().tokenizer


def count_tokens(text: str) -> int:
    return len(tokenizer()(text, add_special_tokens=False)["input_ids"])


def _snap(text: str, start: int, end: int, slack: int = 40) -> tuple[int, int]:
    """Move a cut to the nearest whitespace so we never split a word in half.
    (WordPiece tokens can start mid-word: "refrigeration" = "refrigerat" + "##ion".)"""
    for i in range(start, max(0, start - slack), -1):
        if i == 0 or text[i - 1].isspace():
            start = i
            break
    for j in range(end, min(len(text), end + slack)):
        if j == len(text) or text[j].isspace():
            end = j
            break
    return start, end


def chunk_fixed(
    text: str, size: int = CHUNK_TOKENS, overlap: int = OVERLAP_TOKENS
) -> list[tuple[int, int]]:
    """Split text into overlapping windows of `size` tokens.

    Returns (start, end) character positions, so the caller keeps the original text
    (and can work out which PDF page each chunk starts and ends on).
    """
    if not text.strip():
        return []
    offsets = tokenizer()(text, add_special_tokens=False, return_offsets_mapping=True)[
        "offset_mapping"
    ]
    if len(offsets) <= size:
        return [(0, len(text))]
    spans = []
    step = size - overlap
    for first in range(0, len(offsets), step):
        last = min(first + size, len(offsets)) - 1
        spans.append(_snap(text, offsets[first][0], offsets[last][1]))
        if last == len(offsets) - 1:
            break
    return spans


def chunk_section(
    section: dict[str, Any], jurisdiction: str, source: str, doc_url: str
) -> list[Chunk]:
    """Chunk one parsed section (a line of data/processed/*.jsonl) with chunk_fixed."""
    # Join the section's pages, remembering where each page starts in the joined text.
    page_starts: list[int] = []
    page_numbers: list[int | None] = []
    parts: list[str] = []
    position = 0
    for page in section["pages"]:
        page_starts.append(position)
        page_numbers.append(page["page"])
        parts.append(page["text"])
        position += len(page["text"]) + 1  # +1 for the "\n" between pages
    # Form blanks ("________") and table-of-contents dot leaders ("........ 83") carry no
    # meaning but cost many tokens. Shorten each run to 3 characters, padded with spaces
    # (which cost no tokens) so every character keeps its position and page_at stays right.
    text = re.sub(r"[_.]{4,}", lambda m: m.group(0)[:3].ljust(len(m.group(0))), "\n".join(parts))

    def page_at(char: int) -> int | None:
        return page_numbers[bisect_right(page_starts, char) - 1]

    # "NYC Health Code Article 81 81.09 Potentially hazardous ... foods."
    header = " ".join(p for p in (source, section["section"], section["heading"]) if p)
    header_tokens = count_tokens(header)
    # Keep header + body + 2 special tokens under the model limit, with a small margin
    # for the word-boundary snapping in _snap.
    body_size = min(CHUNK_TOKENS, MODEL_MAX_TOKENS - 2 - header_tokens - 15)

    chunks = []
    for start, end in chunk_fixed(text, size=body_size):
        body = re.sub(r"[ \t]{2,}", " ", text[start:end]).strip()
        first_page, last_page = page_at(start), page_at(max(start, end - 1))
        if section.get("url"):
            url = section["url"]
        elif first_page is not None:
            url = f"{doc_url}#page={first_page}"
        else:
            url = doc_url
        content = f"{header}\n{body}"
        # Safety net: snapping to whitespace can add a few tokens. Never exceed the model
        # limit, or the end of the chunk would be silently ignored by the embedding.
        while count_tokens(content) + 2 > MODEL_MAX_TOKENS:
            content = content[: int(len(content) * 0.95)]
        chunks.append(
            Chunk(
                text=content,
                jurisdiction=jurisdiction,
                source=source,
                section=section["section"],
                heading=section["heading"],
                page_start=first_page,
                page_end=last_page,
                url=url,
                token_count=count_tokens(content),
            )
        )
    return chunks


def chunk_section_aware(text: str) -> list[str]:
    raise NotImplementedError("Weeks 2 to 3 experiment")


if __name__ == "__main__":
    import sys

    sample = " ".join(sys.argv[1:]) or "Cold food must be held at 41 degrees or below. " * 60
    for i, (s, e) in enumerate(chunk_fixed(sample, size=100, overlap=20)):
        print(f"chunk {i}: chars {s}-{e}, {count_tokens(sample[s:e])} tokens")
