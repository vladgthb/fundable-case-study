"""Tests for src.deterministic against the real data/places.csv.

Organised as the eight answer-key rules, one section each, followed by the cautious
behaviour this layer is specifically responsible for (escalating instead of guessing),
the cross-cutting invariants, and a scored pass over data/validation.csv.

Every node id below was read out of data/places.csv and is stable for this dataset.
Expectations for rows that appear in data/validation.csv are the *gold* answers; rows
that appear only in data/test.csv are marked as such and assert the behaviour the rules
imply, not a graded truth.
"""

from __future__ import annotations

import csv
from pathlib import Path

import pytest

from src.deterministic import (
    FR_DEPARTMENTS,
    QUALIFIED_ALIAS_BASES,
    build_resolver,
)
from src.evaluate import evaluate, load_cases
from src.normalize import fold
from src.taxonomy import Taxonomy
from src.types import Resolution

ROOT = Path(__file__).resolve().parents[1]
PLACES_CSV = ROOT / "data" / "places.csv"

# Node ids pinned to the shipped data/places.csv.
ILE_DE_FRANCE = 1271
RHONE_ALPES = 1281
FRANCE = 82
PARIS_FR = 15311
VILLEURBANNE = 15133

UNITED_STATES = 241
NORTH_AMERICA = 4
EUROPE = 3
ASIA = 2

NEW_YORK_STATE = 3905
NEW_YORK_CITY = 35578
VIRGINIA = 3928
DELAWARE = 3880
CALIFORNIA = 3910
MASSACHUSETTS = 3926
MINNESOTA = 3901
WYOMING_STATE = 3922
OREGON_STATE = 3919
BRITISH_COLUMBIA = 728
STYRIA = 406
GAUTENG = 4099

ISELIN = 35367
LEXINGTON_MA = 35075
PRINCETON_NJ = 35401
AUSTIN_TX = 34442
HUNTSVILLE_AL = 33501
LOS_ANGELES = 36153
SAN_FRANCISCO = 36271
PORTLAND_OR = 36551
FREDERICTON_NB = 8319
LIMA_PE = 27922
SANTIAGO_CL = 9196

LONDON_UK = 16165
BERLIN_DE = 13132
GERMANY = 64
DENMARK = 66
SOUTH_KOREA = 129
KOSOVO = 130
TAIWAN_COUNTRY = 236
GEORGIA_COUNTRY = 86
ENGLAND = 1294

SUZHOU_JIANGSU = 10715
SUZHOU_ANHUI = 9900
SHANGHAI_CITY = 9986
HONG_KONG_CITY = 17221
HONG_KONG_COUNTRY = 102
SINGAPORE_CITY = 31209
SINGAPORE_COUNTRY = 207
SOFIA_CITY = 5601
MEXICO_CITY = 26208
SAO_PAULO_CITY = 6576
LAOS = 134


@pytest.fixture(scope="module")
def tax() -> Taxonomy:
    return Taxonomy.load(PLACES_CSV)


@pytest.fixture(scope="module")
def resolve(tax: Taxonomy):
    return build_resolver(tax)


def corpus(name: str) -> list[str]:
    with open(ROOT / "data" / name, newline="", encoding="utf-8") as handle:
        return [row["raw_text"] for row in csv.DictReader(handle)]


def node(resolve, raw: str) -> int | None:
    result = resolve(raw)
    assert result.decided, f"{raw!r} was escalated: {result}"
    return result.node_id


# --------------------------------------------------------------------------------
# Rule 1 — leftmost resolvable locality wins; trailing segments only filter
# --------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "raw,expected",
    [
        # The trailing city is the metro, not the answer.
        ("Iselin, Newark, USA", ISELIN),
        ("Lake Oswego, Portland, Oregon, USA", 36541),
        ("Mississauga, Toronto, CAN", 8391),
        # A trailing admin1 that no longer exists is simply ignored.
        ("Helsinki, Southern Finland, Finland, Europe", 15086),
        # A trailing admin1 that is plain wrong is tolerated when the country holds:
        # Fredericton is in New Brunswick, not Ontario, and is unique in Canada.
        ("Fredericton, Ontario, Canada, North America", FREDERICTON_NB),
        # Belgium's Limburg is not a node; the Dutch one is, and must not win.
        ("Zonhoven, Limburg, Belgium, Europe", 5294),
    ],
)
def test_leftmost_locality_wins(resolve, raw, expected):
    assert node(resolve, raw) == expected


def test_leftmost_segment_incompatible_with_context_is_passed_over(resolve):
    """Shanghai cannot be in Virginia, so the walk moves right and answers Virginia."""
    result = resolve("Shanghai, VA - Other, USA")
    assert result.node_id == VIRGINIA
    # Attributed to rule 7, the mechanism that actually did the work: with USA in the
    # string, VA is Virginia and not the Vatican.
    assert result.rule == "two_letter"


def test_a_wrong_country_city_loses_to_the_named_admin1(resolve):
    """Warrenton exists only in South Africa, so "Warrenton, Virginia" is Virginia."""
    assert node(resolve, "Warrenton, Virginia, United States, North America") == VIRGINIA


def test_left_neighbour_never_constrains(resolve):
    """Independencia is a district of Lima; the walk must reach Lima unencumbered.

    If leading segments were allowed to filter, the Brazilian Independência would drag
    the context to Brazil and Lima would be filtered out of its own answer.
    """
    assert node(resolve, "Independencia, Lima") == LIMA_PE


# --------------------------------------------------------------------------------
# Rule 2 — roll up rather than blank when a tier is unambiguous
# --------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "raw,expected,rule",
    [
        ("Sankt Martin im Sulmtal, Styria", STYRIA, "rollup_admin1"),
        ("Tonawanda, NY 14150", NEW_YORK_STATE, "rollup_admin1"),
        ("Vinding, DNK - Other, DNK", DENMARK, "rollup_country"),
        ("Bundangdong, KOR", SOUTH_KOREA, "rollup_country"),
        ("Wissous (91)", ILE_DE_FRANCE, "rollup_fr_dept"),
        ("Remote (US)", UNITED_STATES, "leftmost_country"),
        ("Remote - EU", EUROPE, "leftmost_continent"),
        ("Greater London", LONDON_UK, "alias_exact"),
    ],
)
def test_rollup_instead_of_blank(resolve, raw, expected, rule):
    result = resolve(raw)
    assert (result.node_id, result.rule) == (expected, rule)


def test_workday_other_does_not_force_a_rollup(resolve):
    """"- Other" truncates the string, but a named city still wins over its country."""
    assert node(resolve, "Kamakura, JPN - Other, JPN") == 23635


def test_resolver_never_abstains(resolve):
    """This layer commits or escalates; deciding a row is blank is a later layer's job."""
    for raw in corpus("validation.csv") + corpus("test.csv"):
        assert not resolve(raw).is_abstention, raw


# --------------------------------------------------------------------------------
# Rule 3 — sub-city units are not guessed at
# --------------------------------------------------------------------------------


def test_unnamed_sub_city_unit_rolls_up_to_the_containing_city(resolve):
    """"Haidian" has no node, so Beijing — the next segment — answers."""
    assert node(resolve, "Haidian, Beijing, China, Asia") == 10653
    assert node(resolve, "South Jakarta, Jakarta") == 17865
    assert node(resolve, "Las Condes, Santiago, CHL") == SANTIAGO_CL


def test_sub_city_unit_does_not_drag_the_answer_to_a_foreign_homonym(resolve):
    """Independencia matches Brazil and the Dominican Republic; neither is meant."""
    result = resolve("Independencia, Lima")
    assert result.node_id == LIMA_PE


# --------------------------------------------------------------------------------
# Rule 4 — within-country homonyms resolve by population
# --------------------------------------------------------------------------------


def test_within_country_homonym_takes_the_larger(resolve):
    """Both Suzhous are in China, so the 6.7M Jiangsu one wins over the 1.6M Anhui one.

    Note the trailing "Shanghai" is *wrong* — the answer is in Jiangsu — so the admin1
    it implies must narrow softly and step aside when it empties the candidate set.
    """
    result = resolve("Suzhou, Shanghai, CHN")
    assert result.node_id == SUZHOU_JIANGSU
    assert SUZHOU_ANHUI != result.node_id


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("Huntsville, USA", HUNTSVILLE_AL),  # Alabama 197k over Texas 45k
        ("PDX", PORTLAND_OR),  # Oregon over Maine and Texas
        ("Suzhou", SUZHOU_JIANGSU),  # bare, but every reading is Chinese
    ],
)
def test_population_breaks_same_country_ties(resolve, raw, expected):
    assert node(resolve, raw) == expected


def test_country_pinned_homonyms_never_escalate(resolve):
    """Once the country is fixed the answer key never abstains, so neither do we."""
    for raw in ("Suzhou, Shanghai, CHN", "Huntsville, USA", "Manchester, NH"):
        assert resolve(raw).decided, raw


# --------------------------------------------------------------------------------
# Rule 5 — bare cross-country homonyms escalate rather than guess
# --------------------------------------------------------------------------------


@pytest.mark.parametrize("raw", ["Hyderabad", "Liverpool"])
def test_the_two_blank_rows_escalate(resolve, raw):
    """Both gold blanks are bare cross-country homonyms. Escalate, never commit.

    Liverpool is blanked in the answer key despite 18x population dominance, so no
    dominance ratio may be used to break these; the call belongs to a calibrated
    abstention policy over the escalated set.
    """
    result = resolve(raw)
    assert not result.decided
    assert result.rule == "escalate_homonym"
    assert len(result.candidates) > 1


def test_escalation_carries_ranked_candidates(resolve, tax):
    """An escalated row must hand the next layer something to work with."""
    result = resolve("Liverpool")
    assert result.candidates == tuple(
        n.node_id for n in tax.rank(tax.get(i) for i in result.candidates)
    )
    assert all(tax.get(i).level == "city" for i in result.candidates)


def test_cross_country_with_corroborating_context_is_decided(resolve):
    """"Bare" means the whole string is the name. Decoration counts as corroboration."""
    assert node(resolve, "San Francisco/Remote") == SAN_FRANCISCO
    assert node(resolve, "Hybrid - London or Remote") == LONDON_UK
    assert resolve("Hybrid - London or Remote").rule == "homonym_global"


def test_an_alias_may_settle_a_cross_country_homonym(resolve):
    """A curated alias is an editorial statement that one place is meant."""
    for raw, expected in (("SF", SAN_FRANCISCO), ("Londres", LONDON_UK), ("Wien", 4695)):
        result = resolve(raw)
        assert (result.node_id, result.rule) == (expected, "alias_exact"), raw


def test_alias_order_beats_population(resolve):
    """"LA" is Los Angeles (3.9M), not Laos (7.1M): the table outranks the census."""
    result = resolve("LA")
    assert result.node_id == LOS_ANGELES
    assert result.node_id != LAOS


def test_cross_level_cross_country_bare_name_escalates(resolve):
    """"Georgia" is a country and a US state. Do not choose between them here."""
    result = resolve("Georgia")
    assert not result.decided
    assert set(result.candidates) == {GEORGIA_COUNTRY, 3882}


# --------------------------------------------------------------------------------
# Rule 6 — level priority
# --------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "raw,expected",
    [
        # City-states and X,X pairs: the deepest same-name node, i.e. the city.
        ("Hong Kong, HKG", HONG_KONG_CITY),
        ("Singapore, SGP", SINGAPORE_CITY),
        ("Mexico City, Mexico City", MEXICO_CITY),
        ("São Paulo, Brazil", SAO_PAULO_CITY),
        ("Jonkoping, Jonkoping", 31167),
        ("Zagreb, Grad Zagreb", 17365),
        # Sofia sits in "Sofia-Capital", not in the same-named admin1 "Sofia";
        # a same-name *prefix* on the parent still corroborates the city.
        ("Sofia, Grad Sofiya, Bulgaria, Europe", SOFIA_CITY),
    ],
)
def test_deepest_same_name_node_wins(resolve, raw, expected):
    assert node(resolve, raw) == expected


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("Minnesota", MINNESOTA),
        ("Kosovo", KOSOVO),
        ("United States", UNITED_STATES),
    ],
)
def test_bare_admin1_and_country_names_take_their_own_tier(resolve, raw, expected):
    assert node(resolve, raw) == expected


@pytest.mark.parametrize(
    "raw,expected",
    [
        # data/test.csv rows. A city that merely shares a name with a distant region is
        # a coincidence, so the coarser reading is the referent.
        ("Wyoming", WYOMING_STATE),  # over the city of Wyoming, Michigan
        ("Oregon", OREGON_STATE),  # over the city of Oregon, Ohio
        ("Asia", ASIA),  # over the village of Asia in the Philippines
        ("Taiwan", TAIWAN_COUNTRY),  # over the admin1 of the same name inside it
        # ...but a deeper node that is the only thing actually *called* this wins:
        # "England" is a real admin1; the country behind it is only an alias target.
        ("England", ENGLAND),
    ],
)
def test_coarser_reading_wins_without_corroboration(resolve, raw, expected):
    assert node(resolve, raw) == expected


# --------------------------------------------------------------------------------
# Rules 7 and 8 — two-letter collisions and code tables
# --------------------------------------------------------------------------------


def test_two_letter_prefers_the_reading_that_actually_contains_the_city(resolve):
    """"Berlin, DE" is Germany: there is no Berlin in Delaware, and there is one in
    Germany. The state reading leads, but leading is not the same as winning."""
    assert node(resolve, "Berlin, DE") == BERLIN_DE


def test_two_letter_falls_back_to_the_state_when_the_city_is_unresolvable(resolve):
    """With no city to test the readings against, USA settles it: DE is Delaware."""
    assert node(resolve, "Delaware City, DE - Other, USA") == DELAWARE


def test_us_zip_forces_the_us_reading_of_a_code(resolve):
    """IL is Illinois, not Israel, once a five-digit ZIP is in the string."""
    result = resolve("Itasca, IL 60143")
    assert result.node_id == 3897
    assert result.rule == "two_letter"


def test_state_abbreviations_are_pinned_to_their_own_country(resolve):
    """AR is Arkansas, not Argentina; SD is South Dakota, not Sudan."""
    assert node(resolve, "Little Rock, AR") == 33533
    assert node(resolve, "Rapid City, SD") == 36564


def test_codes_map_by_table_not_by_similarity(resolve):
    """AUT and AUS are one edit apart and in opposite hemispheres."""
    assert node(resolve, "Vienna, AUT") == 4695  # Austria
    assert node(resolve, "Melbourne, AUS") == 4859  # Australia


def test_uae_is_never_read_as_ukraine(resolve, tax):
    """The German ue->u contraction turns UAE into "ua"; codes must dodge it."""
    result = resolve("Dubai, UAE")
    assert tax.country_of(result.node_id).name == "United Arab Emirates"


# --------------------------------------------------------------------------------
# Being cautious: what this layer refuses to answer
# --------------------------------------------------------------------------------


def test_unique_lexical_match_is_not_automatically_an_answer(resolve):
    """"Manhattan" matches only Manhattan, Kansas — and that is not what it means.

    The alias table records "Manhattan, NY" and no bare "Manhattan", which is the table
    saying the bare token needs a qualifier. That signal is derived, not hard-coded.
    """
    result = resolve("Manhattan")
    assert not result.decided
    assert result.rule == "escalate_qualified_alias"
    assert result.candidates == (33921,)


def test_the_qualified_form_still_resolves(resolve):
    """The gate is about the *bare* token; with its qualifier it is unambiguous."""
    assert node(resolve, "255 Greenwich Street, Manhattan, NY 10007") == NEW_YORK_CITY
    assert node(resolve, "Brooklyn, NY") == NEW_YORK_CITY


def test_qualified_alias_bases_are_derived_from_the_tables():
    """The gate must come out of aliases.py, not out of a literal list here."""
    assert "manhattan" in QUALIFIED_ALIAS_BASES
    assert "washington" in QUALIFIED_ALIAS_BASES
    # Bare names the tables *do* record on their own are unaffected.
    assert "london" not in QUALIFIED_ALIAS_BASES
    assert "tokyo" not in QUALIFIED_ALIAS_BASES


def test_a_string_with_nothing_resolvable_escalates_empty_handed(resolve):
    # Every row of the shipped test.csv now names something, so this uses a synthetic
    # string; the escalate-empty-handed path still has to work for unseen input.
    result = resolve("Zzyzx Quadrant Nine")
    assert not result.decided
    assert result.rule == "escalate_unmatched"
    assert result.candidates == ()


def test_empty_and_junk_input_never_raises(resolve):
    for raw in ("", "   ", ",,,", "-", "12345678901234567890", "???"):
        assert isinstance(resolve(raw), Resolution)


# --------------------------------------------------------------------------------
# French postal codes
# --------------------------------------------------------------------------------


def test_french_department_table_is_complete_and_unambiguous():
    """96 metropolitan departments plus Corsica's legacy code 20, one region each.

    "20" is kept because a Corsican postcode still reads 20xxx, and the parser derives
    the department from the first two digits of the postcode.
    """
    assert len(FR_DEPARTMENTS) == 97
    assert FR_DEPARTMENTS["20"] == FR_DEPARTMENTS["2A"] == "Corsica"
    assert FR_DEPARTMENTS["75"] == "Île-de-France"
    assert FR_DEPARTMENTS["91"] == "Île-de-France"
    assert FR_DEPARTMENTS["69"] == "Rhône-Alpes"
    assert set(FR_DEPARTMENTS) >= {"2A", "2B", "01", "09"}


def test_every_department_region_is_a_french_admin1(tax):
    """A region name that drifts from places.csv must fail here, not resolve elsewhere."""
    for code, region in FR_DEPARTMENTS.items():
        inside_france = [
            n
            for n in tax.by_name(fold(region), "admin1")
            if (tax.country_of(n.node_id) or n).node_id == FRANCE
        ]
        assert inside_france, f"{code} -> {region!r} is not a French admin1"


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("Wissous (91)", ILE_DE_FRANCE),  # below-cutoff town: only the region survives
        ("Paris (75)", PARIS_FR),
        ("75012 Paris", PARIS_FR),
        ("75008 Paris 8e", PARIS_FR),
        ("69100 Villeurbanne", VILLEURBANNE),
    ],
)
def test_french_postal_shapes(resolve, raw, expected):
    assert node(resolve, raw) == expected


def test_french_postcode_pins_the_country(resolve):
    """Without the postcode constraint "75012 Paris" could be Paris, Texas."""
    assert node(resolve, "75012 Paris") == PARIS_FR


# --------------------------------------------------------------------------------
# Cross-cutting invariants
# --------------------------------------------------------------------------------


def test_every_committed_node_exists(resolve, tax):
    for raw in corpus("validation.csv") + corpus("test.csv"):
        result = resolve(raw)
        if result.node_id is not None:
            assert tax.get(result.node_id)
        for candidate in result.candidates:
            assert tax.get(candidate)


def test_resolution_is_deterministic(tax):
    """Two independently built resolvers must agree, row for row, rule for rule."""
    first, second = build_resolver(tax), build_resolver(tax)
    for raw in corpus("test.csv"):
        assert first(raw) == second(raw), raw


def test_every_result_carries_a_rule(resolve):
    for raw in corpus("validation.csv") + corpus("test.csv"):
        result = resolve(raw)
        assert result.rule and result.rule != "none", raw
        assert result.decided == (not result.rule.startswith("escalate")), raw


def test_undecided_results_never_carry_a_node_id(resolve):
    for raw in corpus("validation.csv") + corpus("test.csv"):
        result = resolve(raw)
        if not result.decided:
            assert result.node_id is None, raw


# --------------------------------------------------------------------------------
# Scored pass over data/validation.csv
# --------------------------------------------------------------------------------


def test_validation_score_does_not_regress(tax):
    """Locks in the measured behaviour: 79/82 exact, one wrong answer, no bad guesses.

    The two undecided rows are the two gold blanks (rule 5); the single wrong answer is
    "Saanichton, BC" -> British Columbia, where the gold is the containing city Central
    Saanich and no lexical evidence for it exists.
    """
    report = evaluate(build_resolver(tax), tax)
    assert report.total == 82
    assert report.correct >= 79
    assert report.wrong <= 1
    assert report.undecided <= 2
    assert report.guessed_on_blank == 0


def test_no_rule_is_worse_than_it_was_measured(tax):
    """Every rule that fires more than twice on the validation set is perfect."""
    report = evaluate(build_resolver(tax), tax)
    for rule, fired in report.by_rule.items():
        if fired > 2 and not rule.startswith("escalate"):
            assert report.rule_correct[rule] == fired, f"{rule} regressed"


def test_gold_blanks_are_escalated_not_guessed(tax):
    """The costly error is answering a row the key blanks; there must be none."""
    resolver = build_resolver(tax)
    for case in load_cases():
        if case.gold_node_id is None:
            assert not resolver(case.raw_text).decided, case.raw_text
