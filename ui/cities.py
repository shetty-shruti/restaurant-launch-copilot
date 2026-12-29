"""Which city a question is about, so the page can search that city's rules.

Only New York City is loaded today. To add a city, ingest its documents under a new
jurisdiction id (e.g. "us-ma-boston") and add it to COVERED with the names people use
for it; then take it out of NOT_COVERED.
"""

from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class City:
    name: str  # shown on the page
    jurisdiction: str  # what the API searches: the city plus its state and federal rules
    aliases: tuple[str, ...]  # names in a question that mean this city


COVERED = (
    City(
        "New York City",
        "us-ny-nyc",
        (
            "new york city",
            "new york",
            "nyc",
            "manhattan",
            "brooklyn",
            "queens",
            "the bronx",
            "bronx",
            "staten island",
        ),
    ),
)
DEFAULT = COVERED[0]

# Large US cities people may ask about that we have no documents for yet.
NOT_COVERED = (
    "Atlanta", "Austin", "Baltimore", "Boston", "Buffalo", "Charlotte", "Chicago",
    "Cleveland", "Columbus", "Dallas", "Denver", "Detroit", "Fort Worth", "Houston",
    "Indianapolis", "Jacksonville", "Jersey City", "Las Vegas", "Los Angeles", "Memphis",
    "Miami", "Milwaukee", "Minneapolis", "Nashville", "New Orleans", "Newark",
    "Oakland", "Orlando", "Philadelphia", "Phoenix", "Pittsburgh", "Portland",
    "Rochester", "Sacramento", "Salt Lake City", "San Antonio", "San Diego",
    "San Francisco", "San Jose", "Seattle", "St. Louis", "Tampa", "Washington, D.C.",
    "Washington DC",
)  # fmt: skip


def _mentions(question: str, name: str) -> bool:
    return re.search(rf"(?<!\w){re.escape(name.lower())}(?!\w)", question.lower()) is not None


def find_city(question: str) -> tuple[City | None, str | None]:
    """(covered city, None) if the question names one we have, or the default when it names
    no city; (None, city name) if it names a city we don't cover yet."""
    for city in COVERED:
        if any(_mentions(question, alias) for alias in city.aliases):
            return city, None
    for name in NOT_COVERED:
        if _mentions(question, name):
            return None, name
    return DEFAULT, None
