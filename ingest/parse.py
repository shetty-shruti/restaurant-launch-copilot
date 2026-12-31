"""Step 2 of RAG ingestion: turn each downloaded document into sections of clean text.

    python -m ingest.parse                     # every document in the `documents` table
    python -m ingest.parse --only "NYC Health Code Article 81"

Why sections, and not just "all the text"? A rule is cited by its section: "Article 81,
§81.09" or "Food Code 3-501.16". If we know which section every piece of text came from,
the chunks we build next can carry that id, and every answer can cite it exactly.

Output: one JSON line per section in data/processed/{jurisdiction}/{file}.jsonl, e.g.

    {"section": "81.09", "heading": "Potentially hazardous (...) foods.",
     "page_start": 12, "page_end": 15,
     "pages": [{"page": 12, "text": "..."}, {"page": 13, "text": "..."}, ...]}

Text is kept page by page, so the chunker can later give each chunk its own exact page
range (a section can span several pages). Page numbers are the PDF's physical pages
(1 = first page of the file), which is what a "#page=12" link opens; the number printed
on the page can differ (the Food Code's page 100 is printed "72").

Two kinds of input:

* eCFR XML (federal regulations): the structure is explicit. Every section is a <DIV8>
  element with its number and heading, so parsing is just walking the tree.
* PDF: a PDF is only positioned text, with no idea what a "section" is. We extract the text
  with PyMuPDF, delete page furniture (running headers, footers, page numbers), then find
  headings with a regex per document (from data/sources.yaml). This is the messy part;
  comparing it with the XML path shows why structured sources are worth looking for.
"""

from __future__ import annotations

import argparse
import json
import re
import xml.etree.ElementTree as ET
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import pymupdf

from ingest.db import connect
from ingest.download import PROJECT_DIR, load_manifest

PROCESSED_DIR = PROJECT_DIR / "data" / "processed"

# A heading this long is really a sentence that starts with a section number.
MAX_HEADING_CHARS = 150


@dataclass
class Section:
    section: str | None  # e.g. '3-501.16'; None for text before the first heading
    heading: str | None
    pages: list[dict[str, Any]] = field(default_factory=list)  # [{"page": 12, "text": "..."}]
    url: str | None = None  # set only when the section has its own page (eCFR)

    @property
    def text(self) -> str:
        return "\n".join(p["text"] for p in self.pages)

    def add(self, page: int | None, line: str) -> None:
        if self.pages and self.pages[-1]["page"] == page:
            self.pages[-1]["text"] += "\n" + line
        else:
            self.pages.append({"page": page, "text": line})

    def to_json(self) -> dict[str, Any]:
        numbered = [p["page"] for p in self.pages if p["page"] is not None]
        out = asdict(self)
        out["page_start"] = min(numbered, default=None)
        out["page_end"] = max(numbered, default=None)
        return out


# =========================================================================== eCFR XML

# Elements that hold citations and authority notes, not rule text.
ECFR_SKIP = {"HEAD", "CITA", "SECAUTH", "AUTH", "SOURCE"}
# Elements that are one block of text (a paragraph, a heading, a table). Anything else
# is a wrapper (EXTRACT, NOTE, ...) whose blocks we look inside.
ECFR_BLOCKS = {"P", "FP", "HD1", "HD2", "HD3", "TABLE", "GPOTABLE", "FTNT", "E"}


def _blocks(element: ET.Element) -> Any:
    for child in element:
        if child.tag in ECFR_SKIP:
            continue
        if child.tag in ECFR_BLOCKS or len(child) == 0:
            yield child
        else:
            yield from _blocks(child)


def _flat(element: ET.Element) -> str:
    return " ".join("".join(element.itertext()).split())


def _xml_text(element: ET.Element) -> str:
    """Text of one block element. Tables become one line per row, cells joined by " | "
    (eCFR uses two table formats: GPOTABLE/ROW/ENT and HTML-style TABLE/TR/TD)."""
    if element.tag == "GPOTABLE":
        return "\n".join(" | ".join(_flat(c) for c in row) for row in element.iter("ROW"))
    if element.tag == "TABLE":
        return "\n".join(" | ".join(_flat(c) for c in row) for row in element.iter("TR"))
    return _flat(element)


def parse_ecfr(path: Path, title: int) -> list[Section]:
    """Every <DIV8 TYPE="SECTION"> and appendix <DIV9> becomes one Section.

    Some sections carry long appendices inside them (1910.1200 has Appendices A to H,
    ~300k chars). Each starts with an <HD1> heading "Appendix A to § 1910.1200 ...", and
    gets its own Section, so a question about Appendix C can cite Appendix C.
    """
    root = ET.parse(path).getroot()
    sections = []
    for div in root.iter():
        if div.tag not in ("DIV8", "DIV9"):
            continue
        head = div.find("HEAD")
        number = div.get("N", "")
        # "§ 531.52 General restrictions on ..." -> "General restrictions on ..."
        heading = re.sub(r"^§+\s*[\d.]+\s*", "", _flat(head) if head is not None else "")
        if div.tag == "DIV8":
            url = f"https://www.ecfr.gov/current/title-{title}/section-{number}"
        else:  # appendices have no page of their own; link the part
            url = f"https://www.ecfr.gov/current/title-{title}/part-{number.split()[-1]}"
            number = re.sub(r" of Part \d+$", "", number)  # "Appendix A to Subpart L"
        section = Section(section=number, heading=heading, url=url)
        sections.append(section)
        for child in _blocks(div):
            text = _xml_text(child)
            if not text:
                continue
            if child.tag == "HD1" and (m := re.match(r"Appendix [A-Z]+\b", text)):
                section = Section(section=f"{number} {m.group(0)}", heading=text, url=url)
                sections.append(section)
            section.add(None, text)
    return [s for s in sections if s.pages]


# =========================================================================== PDF


def _cell_text(words: list[tuple[Any, ...]], bbox: tuple[float, ...] | None) -> str:
    """Rebuild a table cell's text from the words inside its box.

    PyMuPDF's own table.extract() glues words together on some PDFs ("NYCHC8123(a)"), so
    we place each word (with its position) into the cell whose box holds its centre.
    """
    if bbox is None:
        return ""
    x0, y0, x1, y1 = bbox
    inside = [w for w in words if x0 <= (w[0] + w[2]) / 2 <= x1 and y0 <= (w[1] + w[3]) / 2 <= y1]
    inside.sort(key=lambda w: (round(w[3]), w[0]))  # top to bottom, then left to right
    return " ".join(w[4] for w in inside)


def page_lines(page: pymupdf.Page, tables: bool) -> list[str]:
    """The page's text as lines, top to bottom. Each table row becomes one line."""
    items: list[tuple[float, str]] = []  # (y position, line)
    table_boxes = []
    if tables:
        words = page.get_text("words")
        for table in page.find_tables().tables:
            table_boxes.append(pymupdf.Rect(table.bbox))
            for row in table.rows:
                # Empty cells are dropped: "08A | | | NYCHC 81.23(a)" -> "08A | NYCHC 81.23(a)"
                cells = [text for cell in row.cells if (text := _cell_text(words, cell))]
                if cells:
                    items.append((row.bbox[1], " | ".join(cells)))
    # Text blocks outside every table (a block is a paragraph-ish group of lines). A block
    # counts as inside a table only if most of it is: a heading just above a table can
    # touch its box (Chapter 23 p39, "APPENDIX 23-C", overlaps by 3%) and must be kept.
    for x0, y0, x1, y1, text, *_ in page.get_text("blocks", sort=True):
        block = pymupdf.Rect(x0, y0, x1, y1)
        if any(abs(block & box) > 0.5 * abs(block) for box in table_boxes):
            continue
        for i, line in enumerate(text.splitlines()):
            items.append((y0 + i * 0.01, line))  # keep a block's lines in order
    items.sort(key=lambda item: item[0])
    lines = [" ".join(line.split()) for _, line in items]
    return [line for line in lines if line]


def _furniture_key(line: str) -> str:
    """Compare lines with digits masked, so 'Page 6 of 31' matches 'Page 7 of 31'."""
    return re.sub(r"\d+", "#", line.lower())


def strip_furniture(pages: list[list[str]], edge: int = 3) -> list[list[str]]:
    """Remove running headers, footers and page numbers.

    A line in the top or bottom `edge` lines of a page that repeats on many pages
    ("FDA Food Code 2026", "Chapter 3. Food", "Page 6 of 31") is furniture, not content.
    Left in, it would land in many chunks and pull unrelated questions towards them.
    """
    counts: Counter[str] = Counter()
    for lines in pages:
        counts.update({_furniture_key(line) for line in lines[:edge] + lines[-edge:]})
    threshold = max(3, len(pages) // 4)
    cleaned = []
    for lines in pages:
        top, bottom = set(range(edge)), set(range(len(lines) - edge, len(lines)))
        kept = []
        for i, line in enumerate(lines):
            at_edge = i in top or i in bottom
            key = _furniture_key(line)
            if at_edge and (counts[key] >= threshold or re.fullmatch(r"[#ivxlc]{1,6}", key)):
                continue  # repeated header/footer, or a bare page number like "72" or "iv"
            kept.append(line)
        cleaned.append(kept)
    return cleaned


def _page_part(
    lines: list[str], pattern: re.Pattern[str] | None, repeated: set[str] | None = None
) -> str | None:
    """The part named in the page's running header, e.g. 'Annex 3' (checked before the
    header is stripped as furniture). The first group that matched is the part's name.

    With `repeated`, only a line that repeats on other pages counts: a running header
    does, a table-of-contents line ('Annex 3. Public Health ... 265') does not.
    """
    if pattern is None:
        return None
    for line in lines[:5]:
        if repeated is not None and _furniture_key(line) not in repeated:
            continue
        if m := pattern.match(line):
            return next((g for g in m.groups() if g), m.group(0))
    return None


def page_parts(raw: list[list[str]], pattern: re.Pattern[str] | None) -> list[str | None]:
    """The part of every page. A page whose header names no part (a blank "This page is
    intentionally left blank." page has no header) belongs to the part before it."""
    counts: Counter[str] = Counter()
    for lines in raw:
        counts.update({_furniture_key(line) for line in lines[:5]})
    repeated = {key for key, n in counts.items() if n >= 2}
    parts: list[str | None] = []
    for lines in raw:
        part = _page_part(lines, pattern, repeated)
        parts.append(part if part is not None or not parts else parts[-1])
    return parts


def part_titles(
    raw: list[list[str]], parts: list[str | None], pattern: re.Pattern[str]
) -> dict[str, str]:
    """A title for each part, from its running header.

    'Annex 4. Management of Food Safety Practices - Achieving' wraps onto a second header
    line on every page of the part ('Active Managerial Control of ...'); a line right after
    the header line that repeats on at least half of the part's pages is that wrap.
    """
    first: dict[str, Counter[str]] = {}
    after: dict[str, Counter[str]] = {}
    pages: Counter[str] = Counter()
    for lines, part in zip(raw, parts, strict=True):
        if part is None:
            continue
        for i, line in enumerate(lines[:5]):
            if pattern.match(line):
                pages[part] += 1
                first.setdefault(part, Counter())[line] += 1
                if i + 1 < len(lines):
                    after.setdefault(part, Counter())[lines[i + 1]] += 1
                break
    titles = {}
    for part, counts in first.items():
        title = counts.most_common(1)[0][0]
        if part in after:
            line, n = after[part].most_common(1)[0]
            if n * 2 >= pages[part] and not re.search(r"\d", line):
                title = f"{title} {line}"
        # 'Annex 4. Management of ...' -> 'Management of ...'; 'Index' stays 'Index'
        rest = title[len(part) :].lstrip(" .:-") if title.startswith(part) else title
        titles[part] = rest or part
    return titles


def bold_lines(page: pymupdf.Page) -> set[str]:
    """The page's lines that are set in bold, whitespace collapsed (to match page_lines).

    Some parts number their headings the same way as their lists: in the Food Code's
    Guide 3-B, '36. Thermometers provided and accurate.' is a heading (bold) and
    '1. Certification by an ACCREDITED PROGRAM ...' just below item 1 is a list item.
    """
    out = set()
    for block in page.get_text("dict")["blocks"]:
        for line in block.get("lines", []):
            spans = [s for s in line["spans"] if s["text"].strip()]
            if spans and all("Bold" in s["font"] or s["flags"] & 16 for s in spans):
                out.add(" ".join("".join(s["text"] for s in spans).split()))
    return out


def _heading(rest: str) -> str:
    """The title part of a heading line.

    'Approved sources of food. Food shall be...' -> 'Approved sources of food.'
    A very long "title" is really a sentence that starts with a section number
    ('§ 1. Subchapter F of chapter 2 of title 6 ...'), so it is cut short.
    """
    heading = rest.split(". ", 1)[0] + "." if ". " in rest else rest
    if len(heading) > MAX_HEADING_CHARS:
        heading = heading[:80].rsplit(" ", 1)[0] + "..."
    return heading


@dataclass
class PartRule:
    """How headings are found inside one part of a document (the `parts:` option).

    pattern: replaces the document's section regex in this part; None means the part has
        no headings of its own and is kept as one section named after the part.
    bold: only bold lines can be headings (see bold_lines).
    skip: leave the part out (e.g. the back-of-book index: page numbers, not rules).
    """

    pattern: re.Pattern[str] | None
    bold: bool = False
    skip: bool = False


def _number(m: re.Match[str], current: Section, part: str | None) -> str | None:
    """The section id a heading match gives.

    A match on the named group `item` is a numbered item of the heading before it in the
    same part: '36. Thermometers ...' after 'Guide 3-B ...' is 'Annex 7 Guide 3-B item 36'.
    """
    groups = m.groupdict()
    if groups.get("item"):
        parent = current.section if current.section and current.section != part else part
        if parent and " item " in parent:
            parent = parent.rsplit(" item ", 1)[0]
        return f"{parent} item {groups['item']}" if parent else f"item {groups['item']}"
    number = next((g for g in m.groups() if g), None)
    if number is None:
        return None
    return f"{part} {number}" if part else number


def split_sections(
    pages: list[list[str]],
    parts: list[str | None],
    pattern: re.Pattern[str],
    rules: dict[str, PartRule] | None = None,
    titles: dict[str, str] | None = None,
    bold: list[set[str]] | None = None,
) -> list[Section]:
    """Walk the lines in order and start a new Section at every heading the regex finds.

    A new part (the running header changes from 'Annex 3' to 'Annex 4') always starts a
    new section named after the part, even before its first heading. Without that, a part
    with no numbered headings (Annex 4 to 6, the index) is filed under the last heading of
    the part before it, and its text is cited as e.g. 'Annex 3 8-501.20, pp. 559-682'.
    """
    rules = rules or {}
    titles = titles or {}
    flat = [(page_no, line) for page_no, lines in enumerate(pages, start=1) for line in lines]
    current = Section(section=None, heading=None)
    sections = [current]
    part_now = parts[0] if parts else None
    i = 0
    while i < len(flat):
        page_no, line = flat[i]
        i += 1
        part = parts[page_no - 1]
        rule = rules.get(part) if part else None
        if part != part_now:
            part_now = part
            current = Section(section=part, heading=titles.get(part, part) if part else None)
            sections.append(current)
        if rule and rule.skip:
            continue
        regex = rule.pattern if rule else pattern
        bold_only = bool(rule and rule.bold and bold is not None)
        m = regex.match(line) if regex else None
        if m and bold_only and line not in bold[page_no - 1]:  # type: ignore[index]
            m = None
        number = _number(m, current, part) if m else None
        rest = line[m.end() :].lstrip(" :.-").rstrip() if m else ""
        # A real heading's title starts with a capital (or is on the next line).
        # "201 and over" in a table, or a cross-reference that wraps to the start of a
        # line ("3-501.19 and ..."), starts lowercase and is just text.
        if number is None or (rest and not rest[0].isupper()):
            current.add(page_no, line)
            continue
        section_id = number
        if section_id == current.section:  # e.g. "§81.10 Table 1." inside §81.10
            current.add(page_no, line)
            continue
        heading = _heading(rest)
        current = Section(section=section_id, heading=heading)
        sections.append(current)
        current.add(page_no, line)  # the heading line stays in the text too
        # Headings that wrap onto the next line: "3-501.17 Ready-to-Eat, ... Date" "Marking."
        # Stop at the next heading or at a subdivision such as "(a) Sidewalk Cafes."
        while not heading.endswith(".") and i < len(flat):
            next_page, next_line = flat[i]
            if parts[next_page - 1] != part:
                break
            if regex.match(next_line) or next_line.startswith("(") or " | " in next_line:  # type: ignore[union-attr]
                break
            if heading and len(next_line) >= 60:
                break
            if bold_only and next_line not in bold[next_page - 1]:  # type: ignore[index]
                break  # a bold heading wraps onto bold lines only
            heading = current.heading = _heading(f"{heading} {next_line}".strip())
            current.add(next_page, next_line)
            i += 1
    return [s for s in sections if s.pages]


def drop_table_of_contents(sections: list[Section]) -> list[Section]:
    """Remove the copies of headings that a table of contents leaves behind.

    1. When the same section id appears more than once, keep only the longest copy: the
       real section has the text, the table-of-contents entry has (almost) none.
    2. Drop sections that are only a heading line with no text under it (e.g. the Food
       Code annexes list some sections just to keep the numbering).
    """
    longest: dict[str, Section] = {}
    for s in sections:
        if s.section and len(s.text) > len(longest.get(s.section, Section(None, None)).text):
            longest[s.section] = s
    kept = [s for s in sections if s.section is None or longest[s.section] is s]
    return [s for s in kept if s.section is None or _body_chars(s) >= 20]


def _body_chars(s: Section) -> int:
    """Characters of text beyond the section number and heading."""
    return len(s.text) - len(s.section or "") - len(s.heading or "")


def parse_pdf(path: Path, options: dict[str, Any]) -> list[Section]:
    tables = bool(options.get("tables"))
    part_re = re.compile(options["part"]) if options.get("part") else None
    rules = {
        name: PartRule(
            pattern=re.compile(rule["section"]) if rule.get("section") else None,
            bold=bool(rule.get("bold")),
            skip=bool(rule.get("skip")),
        )
        for name, rule in (options.get("parts") or {}).items()
    }
    with pymupdf.open(path) as doc:
        raw = [page_lines(page, tables) for page in doc]
        bold = [bold_lines(page) for page in doc] if any(r.bold for r in rules.values()) else None
    parts = page_parts(raw, part_re)
    titles = part_titles(raw, parts, part_re) if part_re else {}
    pages = strip_furniture(raw)
    if not options.get("section"):  # no headings to find: one section, page by page
        whole = Section(section=None, heading=None)
        for page_no, lines in enumerate(pages, start=1):
            for line in lines:
                whole.add(page_no, line)
        return [whole]
    sections = split_sections(pages, parts, re.compile(options["section"]), rules, titles, bold)
    return drop_table_of_contents(sections)


# =========================================================================== main


def latest_documents(only: str | None) -> list[dict[str, Any]]:
    """The newest version of each document, from the `documents` table."""
    with connect() as conn:
        rows = conn.execute(
            "SELECT DISTINCT ON (jurisdiction, source) id, jurisdiction, source, version, "
            "local_path, url FROM documents ORDER BY jurisdiction, source, retrieved_at DESC"
        ).fetchall()
    keys = ["id", "jurisdiction", "source", "version", "local_path", "url"]
    docs = [dict(zip(keys, row, strict=True)) for row in rows]
    return [d for d in docs if not only or d["source"] == only]


def processed_path(doc: dict[str, Any]) -> Path:
    """Where the parsed sections of a document are written: data/processed/{jur}/{file}.jsonl"""
    return PROCESSED_DIR / doc["jurisdiction"] / (Path(doc["local_path"]).stem + ".jsonl")


def parse_document(doc: dict[str, Any], options: dict[str, Any], ecfr_title: int | None):
    path = PROJECT_DIR / doc["local_path"]
    if path.suffix == ".xml":
        assert ecfr_title is not None
        sections = parse_ecfr(path, ecfr_title)
    else:
        sections = parse_pdf(path, options)
    out = processed_path(doc)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for s in sections:
            record = {"document_id": doc["id"], "source": doc["source"], **s.to_json()}
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    return sections, out


def main() -> None:
    parser = argparse.ArgumentParser(description="Split downloaded documents into sections")
    parser.add_argument("--only", help="just the document with this source name")
    args = parser.parse_args()

    manifest = {s.source: s for s in load_manifest()}
    for doc in latest_documents(args.only):
        entry = manifest.get(doc["source"])
        options = (entry.parse if entry else None) or {}
        ecfr_title = int(entry.ecfr["title"]) if entry and entry.ecfr else None
        sections, out = parse_document(doc, options, ecfr_title)
        chars = sum(len(s.text) for s in sections)
        named = sum(1 for s in sections if s.section)
        print(
            f"{doc['source']:<34} {len(sections):>5} sections ({named} with an id), "
            f"{chars:>9,} chars -> {out.relative_to(PROJECT_DIR).as_posix()}"
        )


if __name__ == "__main__":
    main()
