"""The reference pattern used by rag.retrieval.with_references (no database needed)."""

from rag.retrieval import ANNEX_SECTION, REFERENCE


def test_reference_formats():
    text = (
        "Parking spaces shall comply with Table 208.2. As required by §81.09 and "
        "§§ 81.10, see Section 5-04. Discard food as specified under ¶ 3-501.17(A) "
        "and Subparagraph 3-501.19(B)(1); in accordance with 3-501.16."
    )
    assert REFERENCE.findall(text) == [
        "208.2",
        "81.09",
        "81.10",
        "5-04",
        "3-501.17",
        "3-501.19",
        "3-501.16",
    ]


def test_money_and_plain_numbers_are_not_references():
    assert REFERENCE.findall("Pay $15.80 an hour, 41°F, 7 days, page 3.5") == []


def test_annex_section_names_the_rule():
    assert ANNEX_SECTION.match("Annex 3 3-201.11").group(1) == "3-201.11"
    assert ANNEX_SECTION.match("Annex 5") is None
