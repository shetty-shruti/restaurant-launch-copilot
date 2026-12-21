"""Step 1 of RAG ingestion: get the source documents and record what we got.

    python -m ingest.download                 # everything in data/sources.yaml
    python -m ingest.download --refresh       # re-download, to pick up changed files
    python -m ingest.download --only "29 CFR 531"

For each entry in data/sources.yaml it:

1. Downloads the file to data/raw/{jurisdiction}/{file}. PDFs come straight from the
   publisher's URL. eCFR parts come as XML from the eCFR API, because XML keeps the
   structure (part > subpart > section > paragraph) that a PDF flattens into lines of text.
   Week 1's parser will show the difference.
2. Hashes the file (SHA-256). The hash is the document's fingerprint: if a re-download
   gives the same hash, nothing changed and later steps (parse, chunk, embed) can skip it.
3. Upserts one row into `documents`, keyed on (jurisdiction, source, version).

Nothing here reads the text yet; that is the parser's job.
"""

from __future__ import annotations

import argparse
import hashlib
import time
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

import httpx
import pymupdf
import yaml

from ingest.db import connect

PROJECT_DIR = Path(__file__).resolve().parents[1]
MANIFEST = PROJECT_DIR / "data" / "sources.yaml"
RAW_DIR = PROJECT_DIR / "data" / "raw"

ECFR_API = "https://www.ecfr.gov/api/versioner/v1"
USER_AGENT = "restaurant-launch-copilot/0.1 (personal learning project)"


@dataclass
class Source:
    """One entry of data/sources.yaml."""

    source: str
    title: str
    jurisdiction: str
    publisher: str
    doc_type: str
    file: str
    url: str | None = None
    ecfr: dict[str, Any] | None = None
    version: str | None = None
    effective_date: str | None = None
    parse: dict[str, Any] | None = None  # how ingest/parse.py splits a PDF into sections

    @property
    def local_path(self) -> Path:
        return RAW_DIR / self.jurisdiction / self.file


def load_manifest(path: Path = MANIFEST) -> list[Source]:
    entries = yaml.safe_load(path.read_text(encoding="utf-8"))["documents"]
    sources = [Source(**entry) for entry in entries]
    for s in sources:
        if (s.url is None) == (s.ecfr is None):
            raise ValueError(f"{s.source}: give exactly one of url or ecfr")
    return sources


# --------------------------------------------------------------------------- HTTP


def make_client() -> httpx.Client:
    return httpx.Client(headers={"User-Agent": USER_AGENT}, timeout=120.0, follow_redirects=True)


def get(client: httpx.Client, url: str, **params: Any) -> httpx.Response:
    """GET with a few retries for rate limits (429) and server hiccups (5xx)."""
    for attempt in range(4):
        response = client.get(url, params=params or None)
        if response.status_code == 429 or response.status_code >= 500:
            time.sleep(2**attempt)
            continue
        response.raise_for_status()
        return response
    response.raise_for_status()
    return response


# --------------------------------------------------------------------------- eCFR


def ecfr_citation_url(ecfr: dict[str, Any]) -> str:
    """The human-readable eCFR page, used as the citation link."""
    base = f"https://www.ecfr.gov/current/title-{ecfr['title']}"
    if "section" in ecfr:
        return f"{base}/section-{ecfr['section']}"
    if "subpart" in ecfr:
        return f"{base}/part-{ecfr['part']}/subpart-{ecfr['subpart']}"
    return f"{base}/part-{ecfr['part']}"


def ecfr_scope(ecfr: dict[str, Any]) -> dict[str, str]:
    """Query parameters that narrow an eCFR request to one part, subpart or section."""
    return {k: str(ecfr[k]) for k in ("part", "subpart", "section") if k in ecfr}


def ecfr_versions(client: httpx.Client, ecfr: dict[str, Any]) -> tuple[str, str]:
    """Return (as_of, last_amended) for a part of the CFR.

    eCFR is updated daily, but a given part changes rarely. `as_of` is the newest date
    eCFR has published for the whole title (what we download). `last_amended` is the
    newest amendment date of *this* part, which is a stable version label: it only
    changes when the rule text actually changes.
    """
    titles = get(client, f"{ECFR_API}/titles.json").json()["titles"]
    as_of = next(t["up_to_date_as_of"] for t in titles if t["number"] == int(ecfr["title"]))
    versions = get(
        client, f"{ECFR_API}/versions/title-{ecfr['title']}.json", **ecfr_scope(ecfr)
    ).json()["content_versions"]
    # eCFR also lists amendments that take effect in the future; ignore those.
    last_amended = max(v["amendment_date"] for v in versions if v["amendment_date"] <= as_of)
    return as_of, last_amended


def download_ecfr(client: httpx.Client, ecfr: dict[str, Any], as_of: str) -> bytes:
    url = f"{ECFR_API}/full/{as_of}/title-{ecfr['title']}.xml"
    return get(client, url, **ecfr_scope(ecfr)).content


# --------------------------------------------------------------------------- PDFs


def pdf_info(path: Path) -> tuple[int, str | None]:
    """Page count, and the date the PDF was last modified (from its metadata), if any."""
    with pymupdf.open(path) as doc:
        mod = doc.metadata.get("modDate") or ""  # looks like "D:20250911103839-04'00'"
        modified = f"{mod[2:6]}-{mod[6:8]}-{mod[8:10]}" if mod.startswith("D:") else None
        return doc.page_count, modified


# --------------------------------------------------------------------------- main step


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fetch(client: httpx.Client, s: Source, refresh: bool) -> dict[str, Any]:
    """Make sure the file is on disk and return the metadata for its `documents` row."""
    path = s.local_path
    path.parent.mkdir(parents=True, exist_ok=True)
    have_file = path.exists() and path.stat().st_size > 0
    effective: str | None

    if s.ecfr:
        as_of, last_amended = ecfr_versions(client, s.ecfr)
        if refresh or not have_file:
            path.write_bytes(download_ecfr(client, s.ecfr, as_of))
        version = s.version or f"amended {last_amended}"
        effective = s.effective_date or last_amended
        url, pages = ecfr_citation_url(s.ecfr), None
    else:
        assert s.url
        if refresh or not have_file:
            response = get(client, s.url)
            # A dead link often answers 200 with an HTML "page not found": catch that here.
            if not response.content.startswith(b"%PDF"):
                raise RuntimeError(f"{s.url} did not return a PDF")
            path.write_bytes(response.content)
        pages, modified = pdf_info(path)
        version = s.version or (f"pdf modified {modified}" if modified else "")
        effective = s.effective_date
        url = s.url

    return {
        "jurisdiction": s.jurisdiction,
        "source": s.source,
        "title": s.title,
        "publisher": s.publisher,
        "doc_type": s.doc_type,
        "url": url,
        "local_path": path.relative_to(PROJECT_DIR).as_posix(),
        "version": version,
        "effective_date": date.fromisoformat(effective) if effective else None,
        "content_sha256": sha256(path),
        "page_count": pages,
    }


UPSERT = """
INSERT INTO documents (jurisdiction, source, title, publisher, doc_type, url, local_path,
                       version, effective_date, content_sha256, page_count, retrieved_at)
VALUES (%(jurisdiction)s, %(source)s, %(title)s, %(publisher)s, %(doc_type)s, %(url)s,
        %(local_path)s, %(version)s, %(effective_date)s, %(content_sha256)s, %(page_count)s,
        now())
ON CONFLICT (jurisdiction, source, version) DO UPDATE SET
    title = EXCLUDED.title, publisher = EXCLUDED.publisher, doc_type = EXCLUDED.doc_type,
    url = EXCLUDED.url, local_path = EXCLUDED.local_path,
    effective_date = EXCLUDED.effective_date, content_sha256 = EXCLUDED.content_sha256,
    page_count = EXCLUDED.page_count, retrieved_at = now()
"""


def register(conn: Any, row: dict[str, Any]) -> str:
    """Upsert the row; return 'new', 'changed' or 'unchanged' by comparing hashes."""
    old = conn.execute(
        "SELECT content_sha256 FROM documents WHERE jurisdiction = %s AND source = %s "
        "AND version = %s",
        (row["jurisdiction"], row["source"], row["version"]),
    ).fetchone()
    conn.execute(UPSERT, row)
    if old is None:
        return "new"
    return "unchanged" if old[0] == row["content_sha256"] else "changed"


def main() -> None:
    parser = argparse.ArgumentParser(description="Download rule documents into data/raw/")
    parser.add_argument("--refresh", action="store_true", help="re-download existing files")
    parser.add_argument("--only", help="just the entry with this source name")
    args = parser.parse_args()

    sources = [s for s in load_manifest() if not args.only or s.source == args.only]
    failed = 0
    with make_client() as client, connect() as conn:
        for s in sources:
            try:
                row = fetch(client, s, args.refresh)
                status = register(conn, row)
                conn.commit()
            except Exception as exc:  # report and keep going with the other documents
                conn.rollback()
                failed += 1
                print(f"FAIL       {s.source}: {type(exc).__name__}: {exc}")
                continue
            size_kb = s.local_path.stat().st_size // 1024
            pages = f"{row['page_count']} pages" if row["page_count"] else "XML"
            print(f"{status:<10} {s.source} [{row['version']}] {pages}, {size_kb:,} KB")
    print(f"\n{len(sources) - failed}/{len(sources)} documents downloaded and registered")
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
