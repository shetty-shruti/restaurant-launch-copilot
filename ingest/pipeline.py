"""Python ingestion path used by `make ingest` until the Kafka path exists (weeks 5 to 6).

Rule documents (the RAG side):
  1. download   data/sources.yaml -> data/raw/ + `documents` rows      (ingest/download.py)
  2. parse      PDF pages / eCFR XML -> sections with page numbers      (ingest/parse.py)
  3. chunk      sections -> ~450-token chunks with 50-token overlap     (ingest/index.py)
  4. embed      chunks -> bge-small vectors in `chunks`                 (ingest/index.py)
     (450, not the plan's 800: bge-small reads at most 512 tokens and ignores the rest)

Inspections (the exact-numbers side):
  city open data API -> `inspections`                                   (ingest/inspections.py)
"""

from app.config import get_settings
from ingest import download, index, inspections, parse


def main() -> None:
    download.main()
    parse.main()
    index.main()
    for city in get_settings().city_list:
        inspections.load_city(city)


if __name__ == "__main__":
    main()
