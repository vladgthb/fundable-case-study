"""Tests for src.parser against the real data/places.csv.

Organised by the five parser responsibilities — split, strip noise, extract postal
codes, tag, rewrite metro forms — followed by the cross-cutting invariants (candidate
ordering, determinism) and a smoke pass over both shipped corpora.

Every expected node id below was read out of data/places.csv and is stable for this
dataset. Nothing here asserts a *resolution*: the parser tags and attaches candidates,
and choosing between them is src.deterministic's job.
"""

from __future__ import annotations

import csv
from pathlib import Path

import pytest

from src.parser import parse
from src.taxonomy import Taxonomy
from src.types import (
    SIGNAL_FR_POSTAL,
    SIGNAL_REMOTE,
    SIGNAL_STREET,
    SIGNAL_US_ZIP,
    SIGNAL_WORKDAY_OTHER,
    Parsed,
)

ROOT = Path(__file__).resolve().parents[1]
PLACES_CSV = ROOT / "data" / "places.csv"

# Node ids pinned to the shipped data/places.csv.
BOSTON_MA = 35034
NEW_YORK_STATE = 3905
NEW_YORK_CITY = 35578
TEXAS = 3892
DELAWARE = 3880
GERMANY = 64
BERLIN = 13132
UAE = 9
UKRAINE = 238
AUSTRIA = 19
AUSTRALIA = 20
UNITED_STATES = 241
EUROPE = 3
PARIS_FR = 15311
PRAGUE = 12068
LOS_ANGELES = 36153
LONDON_UK = 16165
LONDON_ON = 8371
MOSCOW_RU = 30165
MOSCOW_ID = 36498
ENGLAND = 1294
UNITED_KINGDOM = 84
HONG_KONG_CITY = 17221
HONG_KONG_COUNTRY = 102
ZURICH_CITY = 8898
ZURICH_CANTON = 798
CALIFORNIA = 3910
THARAKA_NITHI = 1808  # admin1 whose name contains " - "
BONAIRE = 37  # country whose name contains ", "
LYON_02 = 15756  # city whose name ends in digits
METRO_ID = 17783  # city literally called "Metro"
VILLEURBANNE = 15133
BENGALURU = 20660

#: The ten rows the coverage audit reported as fully unresolvable before the parser.
DEAD_ROWS = (
    "Tonawanda, NY 14150",
    "31 Beaver Street, Cooperstown, NY 13326",
    "Greater Boston Area",
    "Itasca, IL 60143",
    "Centroamérica y Caribe, Regional",
    "69100 Villeurbanne",
    "75012 Paris",
    "75008 Paris 8e",
    "Paris (75)",
    "Bengaluru / Bangalore",
)

#: Kinds that carry a resolvable reading (i.e. not zip / unknown).
TAGGED_KINDS = (
    "continent", "country", "admin1", "city", "iso2", "iso3", "state_abbr", "region",
)


@pytest.fixture(scope="module")
def tax() -> Taxonomy:
    return Taxonomy.load(PLACES_CSV)


def kinds(parsed: Parsed) -> list[str]:
    return [segment.kind for segment in parsed.segments]


def texts(parsed: Parsed) -> list[str]:
    return [segment.text for segment in parsed.segments]


def first(parsed: Parsed, kind: str):
    matches = parsed.of_kind(kind)
    assert matches, f"no {kind} segment in {parsed.raw!r}: {list(zip(texts(parsed), kinds(parsed)))}"
    return matches[0]


def corpus(name: str) -> list[str]:
    with open(ROOT / "data" / name, newline="", encoding="utf-8") as handle:
        return [row["raw_text"] for row in csv.DictReader(handle)]


# --------------------------------------------------------------------------------
# 1. Splitting
# --------------------------------------------------------------------------------


def test_splits_on_commas_and_preserves_left_to_right_order(tax: Taxonomy) -> None:
    parsed = parse("Pittsburgh, Pennsylvania, United States, North America", tax)
    assert texts(parsed) == ["Pittsburgh", "Pennsylvania", "United States", "North America"]
    assert kinds(parsed) == ["city", "admin1", "country", "continent"]


def test_splits_on_slash_when_the_whole_string_does_not_resolve(tax: Taxonomy) -> None:
    parsed = parse("Bengaluru / Bangalore", tax)
    assert texts(parsed) == ["Bengaluru", "Bangalore"]
    # Both spellings denote the same node; the parser reports both, decides neither.
    assert parsed.segments[0].node_ids == parsed.segments[1].node_ids


def test_segments_keep_the_text_they_were_matched_on(tax: Taxonomy) -> None:
    parsed = parse("Selb, Bayern", tax)
    assert texts(parsed) == ["Selb", "Bayern"]
    assert [s.folded for s in parsed.segments] == ["selb", "bayern"]


def test_a_node_name_containing_a_spaced_hyphen_is_not_split(tax: Taxonomy) -> None:
    """Splitting is lazy: 'Tharaka - Nithi' is a real admin1, 'TX - Other' is not."""
    parsed = parse("Tharaka - Nithi", tax)
    assert len(parsed.segments) == 1
    assert parsed.segments[0].node_ids == (THARAKA_NITHI,)


def test_a_node_name_containing_a_slash_is_not_split(tax: Taxonomy) -> None:
    parsed = parse("Zürich (Kreis 11) / Seebach", tax)
    assert len(parsed.segments) == 1
    assert parsed.segments[0].kind == "city"


def test_a_node_name_containing_a_comma_is_rejoined(tax: Taxonomy) -> None:
    """Four node names contain ', '; the comma split has to be undone for them."""
    parsed = parse("Bonaire, Saint Eustatius and Saba", tax)
    assert len(parsed.segments) == 1
    assert parsed.segments[0].node_ids == (BONAIRE,)


def test_an_alias_spanning_the_comma_is_rejoined(tax: Taxonomy) -> None:
    parsed = parse("255 Greenwich Street, Manhattan, NY 10007", tax)
    assert texts(parsed) == ["Manhattan, NY", "10007"]
    assert parsed.segments[0].node_ids == (NEW_YORK_CITY,)


def test_rejoining_needs_an_exact_whole_name_hit(tax: Taxonomy) -> None:
    """'Suzhou, Shanghai' is a city plus a filter, not one name — it must stay split."""
    parsed = parse("Suzhou, Shanghai, CHN", tax)
    assert texts(parsed) == ["Suzhou", "Shanghai", "CHN"]


@pytest.mark.parametrize("raw", ["", "   ", " , , "])
def test_empty_input_yields_no_segments(tax: Taxonomy, raw: str) -> None:
    parsed = parse(raw, tax)
    assert parsed.segments == ()
    assert parsed.raw == raw


# --------------------------------------------------------------------------------
# 2. Noise stripping
# --------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "raw, expected",
    [
        ("Remote (US)", ["US"]),
        ("San Francisco/Remote", ["San Francisco"]),
        ("Hybrid - London or Remote", ["London"]),
        ("HQ: Austin TX", ["Austin", "TX"]),
        ("Work from home, Austin", ["Austin"]),
        ("Onsite - Dallas", ["Dallas"]),
        ("Remote - EU", ["EU"]),
    ],
)
def test_remote_filler_is_stripped_and_signalled(
    tax: Taxonomy, raw: str, expected: list[str]
) -> None:
    parsed = parse(raw, tax)
    assert texts(parsed) == expected
    assert SIGNAL_REMOTE in parsed.signals


def test_remote_alone_leaves_nothing_but_the_signal(tax: Taxonomy) -> None:
    parsed = parse("Remote", tax)
    assert parsed.segments == ()
    assert parsed.signals == frozenset({SIGNAL_REMOTE})


def test_remote_us_keeps_the_country_it_names(tax: Taxonomy) -> None:
    """'(US)' is filler *and* a country code; the code must survive the strip."""
    parsed = parse("Remote (US)", tax)
    assert first(parsed, "iso2").node_ids == (UNITED_STATES,)


def test_workday_other_filler_is_dropped_with_a_signal(tax: Taxonomy) -> None:
    parsed = parse("Amarillo, TX - Other, USA", tax)
    assert texts(parsed) == ["Amarillo", "TX", "USA"]
    assert SIGNAL_WORKDAY_OTHER in parsed.signals


def test_bare_na_is_workday_filler_not_namibia(tax: Taxonomy) -> None:
    """'Gauteng, NA - South Africa, ...' is a real row; NA there is 'not applicable'."""
    parsed = parse("Gauteng, NA - South Africa, South Africa, Africa", tax)
    assert texts(parsed) == ["Gauteng", "South Africa", "South Africa", "Africa"]
    assert SIGNAL_WORKDAY_OTHER in parsed.signals
    assert all("Namibia" not in tax.get(i).chain_str
               for segment in parsed.segments for i in segment.node_ids)


def test_regional_is_filler(tax: Taxonomy) -> None:
    parsed = parse("Centroamérica y Caribe, Regional", tax)
    assert texts(parsed) == ["Centroamérica y Caribe"]
    assert SIGNAL_WORKDAY_OTHER in parsed.signals


def test_noise_is_never_emitted_as_a_segment(tax: Taxonomy) -> None:
    for raw in corpus("test.csv") + corpus("validation.csv"):
        assert parse(raw, tax).of_kind("noise") == ()


@pytest.mark.parametrize(
    "raw, expected",
    [
        ("5123 East 3rd Avenue, Spokane Valley, WA 99212", ["Spokane Valley", "WA", "99212"]),
        ("31 Beaver Street, Cooperstown, NY 13326", ["Cooperstown", "NY", "13326"]),
        ("1674 Putnam Avenue, New York, NY", ["New York", "NY"]),
        ("401 Broadway FL 25, New York, NY 10013", ["New York", "NY", "10013"]),
        ("2 Lafayette St, Manhattan, NY 10007", ["Manhattan, NY", "10007"]),
        ("350 Jay Street, Brooklyn, NY 11201", ["Brooklyn", "NY", "11201"]),
        ("5009 Fort Avenue, Waco, TX 76710", ["Waco", "TX", "76710"]),
    ],
)
def test_street_addresses_are_dropped_with_a_signal(
    tax: Taxonomy, raw: str, expected: list[str]
) -> None:
    parsed = parse(raw, tax)
    assert texts(parsed) == expected
    assert SIGNAL_STREET in parsed.signals


def test_a_name_that_merely_starts_with_a_digit_is_not_an_address(tax: Taxonomy) -> None:
    """'6th of October City' is a real node; the street rule needs a number *and* a
    street-type word."""
    parsed = parse("6th of October City", tax)
    assert SIGNAL_STREET not in parsed.signals
    assert parsed.segments[0].kind == "city"


# --------------------------------------------------------------------------------
# 3. Postal codes
# --------------------------------------------------------------------------------


def test_state_zip_compound_emits_the_state_as_its_own_segment(tax: Taxonomy) -> None:
    """The single rule that revives 'Tonawanda, NY 14150' — a fully dead row before."""
    parsed = parse("Tonawanda, NY 14150", tax)
    assert texts(parsed) == ["Tonawanda", "NY", "14150"]
    assert kinds(parsed) == ["unknown", "state_abbr", "zip"]
    assert first(parsed, "state_abbr").node_ids == (NEW_YORK_STATE,)
    assert SIGNAL_US_ZIP in parsed.signals


def test_the_zip_itself_carries_no_candidates(tax: Taxonomy) -> None:
    parsed = parse("Boston, MA 02108", tax)
    assert first(parsed, "zip").node_ids == ()


@pytest.mark.parametrize(
    "raw, expected_dept, expected_texts",
    [
        ("75012 Paris", "75", ["75012", "Paris"]),
        ("69100 Villeurbanne", "69", ["69100", "Villeurbanne"]),
    ],
)
def test_leading_french_postcode(
    tax: Taxonomy, raw: str, expected_dept: str, expected_texts: list[str]
) -> None:
    parsed = parse(raw, tax)
    assert texts(parsed) == expected_texts
    assert parsed.fr_department == expected_dept
    assert SIGNAL_FR_POSTAL in parsed.signals
    # A leading five-digit block is French, so the US ZIP signal must NOT fire.
    assert SIGNAL_US_ZIP not in parsed.signals


def test_villeurbanne_resolves_behind_its_postcode(tax: Taxonomy) -> None:
    assert first(parse("69100 Villeurbanne", tax), "city").node_ids == (VILLEURBANNE,)


@pytest.mark.parametrize(
    "raw, expected_dept, expected_texts",
    [("Paris (75)", "75", ["Paris"]), ("Wissous (91)", "91", ["Wissous"])],
)
def test_trailing_parenthesised_french_department(
    tax: Taxonomy, raw: str, expected_dept: str, expected_texts: list[str]
) -> None:
    parsed = parse(raw, tax)
    assert texts(parsed) == expected_texts
    assert parsed.fr_department == expected_dept
    assert SIGNAL_FR_POSTAL in parsed.signals


def test_department_is_the_first_two_digits_of_a_five_digit_code(tax: Taxonomy) -> None:
    assert parse("75008 Paris 8e", tax).fr_department == "75"


@pytest.mark.parametrize(
    "raw, expected_text, expected_id",
    [("75008 Paris 8e", "Paris", PARIS_FR), ("Praha 9", "Praha", PRAGUE)],
)
def test_arrondissement_suffixes_are_stripped(
    tax: Taxonomy, raw: str, expected_text: str, expected_id: int
) -> None:
    parsed = parse(raw, tax)
    city = first(parsed, "city")
    assert city.text == expected_text
    assert city.node_ids[0] == expected_id


def test_a_node_name_ending_in_digits_survives_the_arrondissement_rule(
    tax: Taxonomy,
) -> None:
    """'Lyon 02' is a real city; the number strip only fires after a whole-name miss."""
    parsed = parse("Lyon 02", tax)
    assert texts(parsed) == ["Lyon 02"]
    assert parsed.segments[0].node_ids == (LYON_02,)


# --------------------------------------------------------------------------------
# 4. Tagging
# --------------------------------------------------------------------------------


def test_uae_is_the_emirates_and_never_ukraine(tax: Taxonomy) -> None:
    """The hazard: variants('UAE') contracts 'ue' -> 'u', and 'UA' is Ukraine's ISO2.

    Codes are matched on the raw upper-case token, so variants() never sees one.
    """
    parsed = parse("Dubai, UAE", tax)
    code = first(parsed, "iso3")
    assert code.text == "UAE"
    assert code.node_ids == (UAE,)
    assert UKRAINE not in {i for s in parsed.segments for i in s.node_ids}


@pytest.mark.parametrize(
    "raw, expected_id",
    [("Vienna, AUT", AUSTRIA), ("Melbourne, AUS", AUSTRALIA)],
)
def test_codes_map_by_table_not_by_string_similarity(
    tax: Taxonomy, raw: str, expected_id: int
) -> None:
    """AUT and AUS are one edit apart and opposite hemispheres."""
    assert first(parse(raw, tax), "iso3").node_ids == (expected_id,)


def test_two_letter_country_code(tax: Taxonomy) -> None:
    assert first(parse("Remote (US)", tax), "iso2").node_ids == (UNITED_STATES,)


def test_unambiguous_state_abbreviation(tax: Taxonomy) -> None:
    assert first(parse("Dallas, TX", tax), "state_abbr").node_ids == (TEXAS,)


def test_ambiguous_two_letter_token_keeps_both_readings(tax: Taxonomy) -> None:
    """'DE' is Delaware and Germany. Rule 7 leads with the state in this US-heavy
    corpus, but the country reading has to stay reachable — 'Berlin, DE' is Germany."""
    segment = first(parse("Berlin, DE", tax), "state_abbr")
    assert segment.node_ids == (DELAWARE, GERMANY)
    assert tax.get(segment.node_ids[0]).level == "admin1"
    assert tax.get(segment.node_ids[1]).level == "country"


def test_the_left_segment_is_unaffected_by_the_two_letter_collision(tax: Taxonomy) -> None:
    assert first(parse("Berlin, DE", tax), "city").node_ids == (BERLIN,)


def test_state_abbreviations_are_pinned_to_their_own_country(tax: Taxonomy) -> None:
    """'FL' -> Florida matches admin1s in Puerto Rico, the US and Uruguay; only the US
    one is the state abbreviation's meaning."""
    segment = first(parse("Tallahassee, FL", tax), "state_abbr")
    assert [tax.country_of(i).name for i in segment.node_ids] == ["United States"]


def test_a_lower_case_token_is_not_read_as_a_code(tax: Taxonomy) -> None:
    parsed = parse("Nice, fra", tax)
    assert kinds(parsed) == ["city", "unknown"]


@pytest.mark.parametrize(
    "raw, expected_level, expected_name",
    [
        ("NoVa", "admin1", "Virginia"),
        ("SF Bay Area", "admin1", "California"),
        ("Remote - EU", "continent", "Europe"),
        ("Benelux", "continent", "Europe"),
    ],
)
def test_region_terms(
    tax: Taxonomy, raw: str, expected_level: str, expected_name: str
) -> None:
    segment = first(parse(raw, tax), "region")
    node = tax.get(segment.node_ids[0])
    assert (node.level, node.name) == (expected_level, expected_name)


def test_region_term_beats_the_metro_rewrite(tax: Taxonomy) -> None:
    """'Bay Area' is a curated region term, not 'Bay' plus a suffix."""
    assert first(parse("Bay Area, California", tax), "region").node_ids[0] == CALIFORNIA


@pytest.mark.parametrize(
    "raw, expected_kind, expected_ids",
    [
        ("Hong Kong", "city", (HONG_KONG_CITY, HONG_KONG_COUNTRY)),
        ("Zürich", "city", (ZURICH_CITY, ZURICH_CANTON)),
    ],
)
def test_cross_level_names_take_the_specific_kind_and_keep_the_coarse_reading(
    tax: Taxonomy, raw: str, expected_kind: str, expected_ids: tuple[int, ...]
) -> None:
    segment = parse(raw, tax).segments[0]
    assert segment.kind == expected_kind
    assert segment.node_ids == expected_ids


def test_a_bare_admin1_name_still_offers_its_admin1_reading(tax: Taxonomy) -> None:
    """'Florida' is three cities and three admin1s. The parser hands over all six, in
    level order, and lets the deterministic layer apply the bare-name priority."""
    segment = parse("Florida", tax).segments[0]
    levels = [tax.get(i).level for i in segment.node_ids]
    assert levels == ["city", "city", "city", "admin1", "admin1", "admin1"]
    assert any(tax.country_of(i).name == "United States" for i in segment.node_ids)


def test_an_alias_and_a_real_node_name_are_merged_most_specific_first(
    tax: Taxonomy,
) -> None:
    """'England' is a real admin1 *and* the COUNTRY_ALIASES route to the UK."""
    segment = first(parse("London, England", tax), "admin1")
    assert segment.node_ids == (ENGLAND, UNITED_KINGDOM)


def test_a_city_alias_outranks_a_colliding_code(tax: Taxonomy) -> None:
    """'LA' is Louisiana and Laos; in this corpus it is Los Angeles."""
    segment = parse("LA", tax).segments[0]
    assert segment.kind == "city"
    assert segment.node_ids[0] == LOS_ANGELES


@pytest.mark.parametrize(
    "raw, expected_order",
    [
        ("London", (LONDON_UK, LONDON_ON)),
        ("Moscow", (MOSCOW_RU, MOSCOW_ID)),
    ],
)
def test_candidates_come_back_in_house_rank_order(
    tax: Taxonomy, raw: str, expected_order: tuple[int, ...]
) -> None:
    assert parse(raw, tax).segments[0].node_ids[: len(expected_order)] == expected_order


def test_kind_always_matches_the_level_of_the_first_candidate(tax: Taxonomy) -> None:
    """The invariant that makes ``kind`` trustworthy for the four level kinds."""
    for raw in corpus("test.csv") + corpus("validation.csv"):
        for segment in parse(raw, tax).segments:
            if segment.kind in ("city", "admin1", "country", "continent"):
                assert segment.node_ids, f"{raw!r}: {segment}"
                assert tax.get(segment.node_ids[0]).level == segment.kind


def test_candidate_lists_have_no_duplicates(tax: Taxonomy) -> None:
    for raw in corpus("test.csv") + corpus("validation.csv"):
        for segment in parse(raw, tax).segments:
            assert len(set(segment.node_ids)) == len(segment.node_ids)


# --------------------------------------------------------------------------------
# 5. Metro-area rewrites
# --------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "raw, expected_text",
    [
        ("Greater Boston Area", "Boston"),
        ("Seattle Area", "Seattle"),
        ("Detroit Metro", "Detroit"),
        ("Metro Detroit", "Detroit"),
    ],
)
def test_metro_area_wrappers_are_removed(
    tax: Taxonomy, raw: str, expected_text: str
) -> None:
    parsed = parse(raw, tax)
    assert texts(parsed) == [expected_text]
    assert parsed.segments[0].kind == "city"


def test_greater_boston_area_reaches_boston(tax: Taxonomy) -> None:
    assert parse("Greater Boston Area", tax).segments[0].node_ids[0] == BOSTON_MA


def test_greater_london_stays_an_alias(tax: Taxonomy) -> None:
    """The alias table already maps 'Greater London'; the rewrite must not pre-empt it."""
    segment = parse("Greater London", tax).segments[0]
    assert segment.text == "Greater London"
    assert segment.node_ids[0] == LONDON_UK


def test_a_city_actually_called_metro_survives(tax: Taxonomy) -> None:
    parsed = parse("Metro", tax)
    assert parsed.segments[0].node_ids == (METRO_ID,)


# --------------------------------------------------------------------------------
# Corpus-wide behaviour
# --------------------------------------------------------------------------------


@pytest.mark.parametrize("name", ["test.csv", "validation.csv"])
def test_parse_never_raises_on_the_shipped_corpora(tax: Taxonomy, name: str) -> None:
    rows = corpus(name)
    assert rows
    for raw in rows:
        parsed = parse(raw, tax)
        assert parsed.raw == raw
        assert all(segment.kind in
                   ("continent", "country", "admin1", "city", "iso2", "iso3",
                    "state_abbr", "zip", "region", "noise", "unknown")
                   for segment in parsed.segments)


def test_parse_is_deterministic(tax: Taxonomy) -> None:
    """Same input, same output — no set or dict iteration may leak into the result."""
    rows = corpus("test.csv")
    assert [parse(raw, tax) for raw in rows] == [parse(raw, tax) for raw in rows]


def test_nine_of_the_ten_dead_rows_now_yield_something(tax: Taxonomy) -> None:
    """The tenth, 'Centroamérica y Caribe, Regional', is world knowledge: it names no
    node at any tier and belongs to the LLM layer, not to the parser."""
    revived = []
    for raw in DEAD_ROWS:
        parsed = parse(raw, tax)
        usable = any(s.kind in TAGGED_KINDS and s.node_ids for s in parsed.segments)
        if usable or parsed.fr_department is not None:
            revived.append(raw)
    assert set(DEAD_ROWS) - set(revived) == {"Centroamérica y Caribe, Regional"}


def test_the_only_test_row_with_nothing_usable_is_the_regional_one(tax: Taxonomy) -> None:
    stranded = [
        raw
        for raw in corpus("test.csv")
        if not any(
            s.kind in TAGGED_KINDS and s.node_ids for s in parse(raw, tax).segments
        )
        and parse(raw, tax).fr_department is None
    ]
    assert stranded == ["Centroamérica y Caribe, Regional"]
