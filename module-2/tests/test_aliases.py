"""Tests for src.aliases.

The load-bearing test is :func:`test_every_alias_target_exists_in_the_taxonomy`. The
alias tables are hand-written, so the only thing standing between a plausible-looking
entry and a silent run-time miss is that assertion.
"""

from __future__ import annotations

import pytest

from src import aliases as A
from src.normalize import fold
from src.taxonomy import Taxonomy

DATA = "data/places.csv"


@pytest.fixture(scope="module")
def taxonomy() -> Taxonomy:
    return Taxonomy.load(DATA)


def test_every_alias_target_exists_in_the_taxonomy(taxonomy: Taxonomy) -> None:
    """No alias may point at a name that is not a real node at its declared level."""
    problems = A.validate(taxonomy)
    assert problems == [], "\n".join(problems)


def test_code_tables_are_keyed_by_uppercase_literal() -> None:
    """Codes are matched against raw upper-cased tokens, never folded text."""
    for table in (
        A.ISO3_TO_COUNTRY,
        A.ISO2_TO_COUNTRY,
        A.NONSTANDARD_COUNTRY_CODES,
        A.US_STATE_ABBR,
        A.CA_PROVINCE_ABBR,
        A.AU_STATE_ABBR,
    ):
        for key in table:
            assert key == key.upper(), f"{key!r} is not upper-case"


def test_name_tables_are_keyed_by_folded_text() -> None:
    """Name lookups must be fold-stable, so every key is already folded."""
    for table in (A.CITY_ALIASES, A.COUNTRY_ALIASES, A.ADMIN1_ALIASES, A.REGION_TERMS):
        for key in table:
            assert key == fold(key), f"{key!r} is not folded"


def test_iso_codes_have_expected_shape() -> None:
    assert all(len(k) == 3 for k in A.ISO3_TO_COUNTRY)
    assert all(len(k) == 2 for k in A.ISO2_TO_COUNTRY)
    # One entry per country in both directions; no code collides with another.
    assert len(A.ISO3_TO_COUNTRY) == len(set(A.ISO3_TO_COUNTRY.values()))
    assert len(A.ISO2_TO_COUNTRY) == len(set(A.ISO2_TO_COUNTRY.values()))


@pytest.mark.parametrize(
    ("code", "expected"),
    [
        ("USA", "United States"),
        ("GBR", "United Kingdom"),
        ("DEU", "Germany"),
        ("AUT", "Austria"),   # 'Vienna, AUT' in validation.csv
        ("HKG", "Hong Kong"),  # 'Hong Kong, HKG' in validation.csv
        ("SGP", "Singapore"),
        ("KOR", "South Korea"),
        ("DNK", "Denmark"),
        ("NLD", "The Netherlands"),  # not "Netherlands"
        ("CZE", "Czechia"),          # not "Czech Republic"
        ("CIV", "Ivory Coast"),
        ("CPV", "Cabo Verde"),
    ],
)
def test_known_iso3_codes(code: str, expected: str) -> None:
    assert A.ISO3_TO_COUNTRY[code] == expected


def test_nonstandard_codes_seen_in_the_data() -> None:
    """'Timisoara, ROM' and 'Dubai, UAE' are real test.csv rows; neither is ISO 3166."""
    assert A.NONSTANDARD_COUNTRY_CODES["ROM"] == "Romania"
    assert A.NONSTANDARD_COUNTRY_CODES["UAE"] == "United Arab Emirates"
    assert "ROM" not in A.ISO3_TO_COUNTRY
    assert A.ISO3_TO_COUNTRY["ROU"] == "Romania"


def test_two_letter_ambiguity_is_detected() -> None:
    """DE is both Germany and Delaware; both readings occur in test.csv."""
    assert "DE" in A.AMBIGUOUS_TWO_LETTER
    assert A.ISO2_TO_COUNTRY["DE"] == "Germany"
    assert A.US_STATE_ABBR["DE"] == "Delaware"
    # The collision set is large enough that a matcher cannot just prefer one table.
    assert len(A.AMBIGUOUS_TWO_LETTER) > 20
    for code in ("CA", "IN", "LA", "MD", "MT", "VA"):
        assert code in A.AMBIGUOUS_TWO_LETTER


def test_na_is_treated_as_noise_not_namibia() -> None:
    """'Gauteng, NA - South Africa, ...' is a real row; NA there means 'not applicable'."""
    assert "NA" in A.NOISE_CODES
    assert A.ISO2_TO_COUNTRY["NA"] == "Namibia"  # the collision is real, hence the guard


@pytest.mark.parametrize(
    ("alias", "expected"),
    [
        ("nyc", "New York City"),
        ("brooklyn", "New York City"),      # no sub-city tier exists; roll up
        ("long island city", "New York City"),
        ("the big apple", "New York City"),
        ("sf", "San Francisco"),
        ("wien", "Vienna"),
        ("munchen", "Munich"),
        ("praha", "Prague"),
        ("moskva", "Moscow"),
        ("peking", "Beijing"),
        ("北京", "Beijing"),                 # CJK survives folding
        ("bombay", "Mumbai"),
        ("saigon", "Ho Chi Minh City"),
        ("constantinople", "Istanbul"),
        ("seville", "Sevilla"),             # taxonomy keeps the Spanish spelling
    ],
)
def test_city_aliases(alias: str, expected: str) -> None:
    assert A.CITY_ALIASES[fold(alias)] == expected


def test_city_aliases_resolve_to_a_single_obvious_node(taxonomy: Taxonomy) -> None:
    """Each alias target must exist, and ranking must put the intended city first."""
    for alias, target in A.CITY_ALIASES.items():
        nodes = taxonomy.by_name(fold(target), "city")
        assert nodes, f"{alias!r} -> {target!r} matched no city"
        assert taxonomy.rank(nodes)[0].name == target or fold(
            taxonomy.rank(nodes)[0].name
        ) == fold(target)


def test_country_alias_spelling_traps() -> None:
    assert A.COUNTRY_ALIASES[fold("Holland")] == "The Netherlands"
    assert A.COUNTRY_ALIASES[fold("Netherlands")] == "The Netherlands"
    assert A.COUNTRY_ALIASES[fold("Czech Republic")] == "Czechia"
    assert A.COUNTRY_ALIASES[fold("Deutschland")] == "Germany"
    assert A.COUNTRY_ALIASES[fold("Schweiz")] == "Switzerland"


def test_admin1_alias_direction_follows_the_data(taxonomy: Taxonomy) -> None:
    """German admin1 names are inconsistently anglicised, so direction flips per row."""
    assert A.ADMIN1_ALIASES[fold("Bayern")] == "Bavaria"
    assert A.ADMIN1_ALIASES[fold("Rhineland-Palatinate")] == "Rheinland-Pfalz"
    assert taxonomy.by_name(fold("Bavaria"), "admin1")
    assert taxonomy.by_name(fold("Rheinland-Pfalz"), "admin1")
    # Vest-Agder was merged into Agder in 2020; the old name is a real test.csv token.
    assert A.ADMIN1_ALIASES[fold("Vest-Agder")] == "Agder"


def test_region_terms_roll_up_rather_than_abstain(taxonomy: Taxonomy) -> None:
    """The answer key maps vague regions to the smallest containing node, never blank."""
    assert A.REGION_TERMS[fold("NoVa")] == ("admin1", "Virginia")
    assert A.REGION_TERMS[fold("Silicon Valley")] == ("admin1", "California")
    assert A.REGION_TERMS[fold("Nordics")] == ("continent", "Europe")
    for level, target in A.REGION_TERMS.values():
        assert taxonomy.by_name(fold(target), level), f"{target!r} missing at {level}"
