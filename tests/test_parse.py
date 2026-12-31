"""Tests for the PDF section splitter (ingest/parse.py), on small made-up pages."""

import re

from ingest.parse import PartRule, page_parts, part_titles, split_sections

CODE = re.compile(r"^(\d-\d{3}\.\d{2,3})\s")
PART = re.compile(r"^(Annex \d+)\.|^(Index|Summary of Changes)$")


def ids(sections):
    return [s.section for s in sections]


def test_new_part_starts_a_section_named_after_it():
    # Annex 4 has no numbered headings: its text must not be filed under Annex 3's last one.
    pages = [
        ["8-501.20 Restriction or Exclusion.", "See discussion in Annex 3."],
        ["Annex 4 text with no numbered heading."],
    ]
    sections = split_sections(pages, ["Annex 3", "Annex 4"], CODE, titles={"Annex 4": "Management"})
    assert ids(sections) == ["Annex 3 8-501.20", "Annex 4"]
    assert sections[0].to_json()["page_end"] == 1
    assert sections[1].heading == "Management"


def test_skipped_part_is_left_out_and_unsplit_part_is_one_section():
    pages = [
        ["8-501.40 Removal of Exclusions.", "The regulatory authority shall release..."],
        ["Index", "Thermometers, 112"],
        ["Summary of Changes", "3-501.12 Amended to clarify."],
    ]
    rules = {
        "Index": PartRule(pattern=None, skip=True),
        "Summary of Changes": PartRule(pattern=None),
    }
    sections = split_sections(pages, [None, "Index", "Summary of Changes"], CODE, rules)
    assert ids(sections) == ["8-501.40", "Summary of Changes"]
    assert "Thermometers" not in "".join(s.text for s in sections)
    assert "3-501.12 Amended" in sections[1].text


def test_bold_items_belong_to_the_heading_before_them():
    pattern = re.compile(r"^((?:FORM|Guide|Chart) \d-[A-Z])\s|^(?P<item>\d{1,2})\.\s")
    page = [
        "Guide 3-B Instructions for Marking.",
        "1. Person in Charge present.",
        "1. Certification by an ACCREDITED PROGRAM.",  # a list inside item 1, not bold
        "2. Complying with this Code by having no",
        "Applicable Code Section:",
        "3-501.12 Time/Temperature Control, Slacking (C)",  # a reference, not a section
        "36. Thermometers provided and accurate.",
    ]
    bold = {page[0], page[1], page[6], page[5]}
    rules = {"Annex 7": PartRule(pattern=pattern, bold=True)}
    sections = split_sections([page], ["Annex 7"], CODE, rules, bold=[bold])
    assert ids(sections) == [
        "Annex 7 Guide 3-B",
        "Annex 7 Guide 3-B item 1",
        "Annex 7 Guide 3-B item 36",
    ]
    assert "Certification" in sections[1].text and "Slacking" in sections[1].text
    assert sections[2].heading == "Thermometers provided and accurate."


def test_page_parts_ignore_contents_lines_and_fill_blank_pages():
    raw = [
        ["FDA Food Code 2026", "Contents", "Annex 3. Public Health Reasons ..... 265"],
        ["FDA Food Code 2026", "Chapter 1", "1-101.10 Food Code."],
        ["FDA Food Code 2026", "Annex 3. Public Health Reasons/Administrative", "Guidelines"],
        ["This page is intentionally left blank."],
        ["FDA Food Code 2026", "Annex 3. Public Health Reasons/Administrative", "Guidelines"],
        ["FDA Food Code 2026", "Index", "Index-1"],
        ["FDA Food Code 2026", "Index", "Index-2"],
    ]
    parts = page_parts(raw, PART)
    assert parts == [None, None, "Annex 3", "Annex 3", "Annex 3", "Index", "Index"]
    titles = part_titles(raw, parts, PART)
    assert titles["Annex 3"] == "Public Health Reasons/Administrative Guidelines"
    assert titles["Index"] == "Index"
