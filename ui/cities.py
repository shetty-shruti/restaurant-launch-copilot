"""The cities the page lets you pick, and the cities it has no rules for yet.

The city comes from the picker on the page. The API searches that city's rules together
with its state's and federal rules, in one search, and gives one answer.

Only New York City is loaded today. To add a city, ingest its documents under a new
jurisdiction id (e.g. "us-ma-boston"), add it to COVERED with the names people use for it,
add its name to CITY_NAMES and CITY_ALIASES in rag/retrieval.py (the search adds the
city's name to the question), and take it out of NOT_COVERED.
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


def by_name(name: str) -> City:
    return next(c for c in COVERED if c.name == name)


def uncovered_city(question: str, picked: City) -> str | None:
    """The name of a city we have no rules for, if the question asks about one.

    "Atlanta" alone means Atlanta, but a question that also names the picked city (e.g. a
    restaurant on "Atlanta Avenue, Brooklyn") is about the picked city."""
    if any(_mentions(question, alias) for alias in picked.aliases):
        return None
    return next((name for name in NOT_COVERED if _mentions(question, name)), None)
