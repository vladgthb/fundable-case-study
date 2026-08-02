"""Tests for src.resolver.Pipeline — the abstention policy and the layer boundaries.

This is the highest-stakes rule in the submission: a wrong blank costs one row, but a
confident answer on a row the graders blank costs the same *and* signals that the
resolver cannot tell "ambiguous" from "hard". So the threshold is tested from both
sides, and tested for *causality* — every "it blanks" assertion is paired with a run at
a different ``dominance_threshold`` that flips the outcome, which is the only way to
show the threshold is doing the work rather than some other rule coincidentally firing.

Three boundaries are also pinned here because they are the ones a refactor breaks
silently:

* THE COARSE-READING RULES RUN BEFORE THE HOMONYM RULE. ``Florida``/``Ontario``/
  ``Puerto Rico`` and ``Moscow``/``Madrid``/``San Juan`` all look exactly like
  ``Liverpool`` to the homonym rule; only the ordering saves them. *Which* reading wins
  is decided by ``Pipeline._weight``, which puts every candidate on one scale — an
  ``admin1`` in this data carries no population at all, so ranking the coarse tier by
  population degrades to "lowest node_id wins" and hands bare ``Florida`` to a Puerto
  Rican region with no cities in it.
* THE LLM IS NEVER CONSULTED ON A DECIDED ROW. Enforced with adjudicators that record
  the call and then raise ``Tripwire`` from ``choose``, so a regression is a test
  failure and not a silently larger API bill.
* EVERY LAYER IS OPTIONAL. ``Pipeline(taxonomy)`` with no retriever and no adjudicator
  must still score the deterministic rows and still blank the two gold blanks.

No network, no model download, no real Embedder and no real LLMAdjudicator: retrieval
and adjudication are hand-written fakes with the same duck type. The real
``data/places.csv`` is loaded once per module — node ids below were read out of it and
are stable for this dataset.
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Sequence

import pytest

from src.deterministic import build_resolver
from src.evaluate import evaluate, load_cases
from src.resolver import DOMINANCE_THRESHOLD, LLM_CANDIDATE_K, Pipeline, PipelineStats
from src.taxonomy import Taxonomy
from src.types import Resolution

ROOT = Path(__file__).resolve().parents[1]
PLACES_CSV = ROOT / "data" / "places.csv"

# --- cross-country city homonyms, the Liverpool shape -----------------------
LIVERPOOL_UK = 16171        # pop 496,770
LIVERPOOL_AU = 4867         # pop 27,545   -> 18.0x, gold blank
HYDERABAD_IN = 19923        # pop 6,993,262
HYDERABAD_PK = 28764        # pop 1,921,275 -> 3.6x, gold blank
LONDON_UK = 16165           # pop 8,961,989
LONDON_CA = 8371            # pop 422,324  -> 21.2x, resolves
PARIS_FR = 15311            # pop 2,138,551
PARIS_TX = 34552            # pop 24,782   -> 86.3x, resolves
SYDNEY_AU = 4802            # 52.4x, resolves

# --- same-name coarser node, the coarse-reading shapes ----------------------
# No admin1 anywhere in this data carries a population, so every weight below that is
# not None is the summed population of the node's descendant cities.
FLORIDA_US_STATE = 3881     # admin1, population empty, weight 13,283,333 over 248 cities
FLORIDA_PR = 2870           # admin1, population empty, weight 0 — it has NO cities
FLORIDA_UY = 3941           # admin1, population empty, weight 32,234 over one city
FLORIDA_CU_CITY = 11952     # city, pop 63,007 — the largest place *named* Florida
MOSCOW_OBLAST = 3055        # admin1, population empty, weight 18,253,870
MOSCOW_CITY_RU = 30165      # city, pop 10,381,222, inside the oblast
MOSCOW_ID_US = 36498        # city, pop 25,060
ONTARIO_PROVINCE = 734      # admin1, population empty, weight 15,503,808
ONTARIO_CA_CITY = 36201     # city, pop 171,214 (California, not Canada)
PUERTO_RICO_COUNTRY = 190   # country, pop 3,195,153 — a coarse node with its own number
PUERTO_RICO_CO_CITY = 11608
PUERTO_RICO_AR_CITY = 4463
GEORGIA_COUNTRY = 86        # country, pop 3,704,500
GEORGIA_US_STATE = 3882     # admin1, population empty, weight 3,456,593 — the near miss
MADRID_PROVINCE = 1213      # admin1, population empty, weight 12,573,658
MADRID_CITY = 14470         # city, pop 3,255,944, inside the province
SAN_JUAN_PR_PROVINCE = 2907 # admin1, population empty, weight 418,140 (one city)
SAN_JUAN_PR_CITY = 29278    # city, pop 418,140, inside it
SAN_JUAN_AR_PROVINCE = 386  # admin1, weight 361,618 — lower id, so rank() picked it
ALEXANDRIA_EG_GOV = 1190    # admin1, population empty, weight 5,369,848
ALEXANDRIA_EG_CITY = 13962  # city, pop 5,263,542, inside it

# --- a city that outweighs every coarse reading of its own name -------------
MANCHESTER_UK = 16147       # city, pop 568,996
MANCHESTER_NH_US = 35326    # city, pop 110,229   -> 5.2x, blanks
MANCHESTER_JM_PARISH = 1740 # admin1, population empty, weight 47,115 over one city
BIRMINGHAM_UK = 16515       # city, pop 1,157,603 -> 5.9x, blanks; no coarse homonym

# --- the retrieval-gap shape ------------------------------------------------
MANHATTAN_KS = 33921        # the only lexical match for bare "Manhattan"
NEW_YORK_CITY = 35578       # what the shipped run's LLM actually picked
UNITED_STATES = 241

# A string with no lexical match anywhere in the taxonomy: the deterministic layer
# escalates it with zero candidates, so it is pure retrieval-gap territory.
NO_LEXICAL_MATCH = "Zzyzx Quadrant Nine"

# Rows that reach the abstention/coarse-reading rules, i.e. the ones this module owns.
BLANKING_ROWS = ("Liverpool", "Hyderabad")
DOMINANT_ROWS = ("London", "Paris", "Sydney")

#: raw text -> (rule, winning node_id) for every row a coarse reading decides.
#: ``level_priority`` is the coarse node committing itself; ``city_state`` is the coarse
#: node winning the weigh-in and then handing over to a same-name city nested inside it.
COARSE_RULE_ROWS: dict[str, tuple[str, int]] = {
    "Florida": ("level_priority", FLORIDA_US_STATE),
    "Ontario": ("level_priority", ONTARIO_PROVINCE),
    "Puerto Rico": ("level_priority", PUERTO_RICO_COUNTRY),
    "Moscow": ("city_state", MOSCOW_CITY_RU),
    "Madrid": ("city_state", MADRID_CITY),
    "San Juan": ("city_state", SAN_JUAN_PR_CITY),
    "Alexandria": ("city_state", ALEXANDRIA_EG_CITY),
}
LEVEL_PRIORITY_ROWS = tuple(r for r, (rule, _) in COARSE_RULE_ROWS.items() if rule == "level_priority")
CITY_STATE_ROWS = tuple(r for r, (rule, _) in COARSE_RULE_ROWS.items() if rule == "city_state")
COARSE_ROWS = tuple(COARSE_RULE_ROWS)


# =========================================================================== #
# Fakes. Same duck type as Embedder / LLMAdjudicator, none of the machinery.
# =========================================================================== #


class Tripwire(BaseException):
    """A "this call should never have happened" signal the Pipeline cannot swallow.

    ``Pipeline._ask_llm`` and ``Pipeline._retrieve`` both wrap their optional layer in
    ``except Exception`` so a dying provider costs one row instead of the run. That
    guard is correct, but it also silently absorbs an ``AssertionError`` raised by a
    fake to mean "you were not supposed to call me" — which would turn the
    never-called guarantees below into tests that pass no matter what. Deriving from
    ``BaseException`` puts the tripwire outside the guard, so a forbidden call still
    fails the test that forbade it. The fakes also *record* the forbidden call, so the
    guarantee is pinned twice over.
    """


class FakeRetriever:
    """Records every query. ``available=False`` makes any query a test failure."""

    def __init__(self, node_ids: Sequence[int] = (), available: bool = True) -> None:
        self._node_ids = list(node_ids)
        self._available = available
        self.queries: list[tuple[str, int]] = []

    @property
    def available(self) -> bool:
        return self._available

    def candidates(self, query: str, k: int = LLM_CANDIDATE_K) -> list[tuple[int, float]]:
        self.queries.append((query, k))
        if not self._available:
            raise Tripwire(f"unavailable retriever was queried with {query!r}")
        return [(node_id, 0.9 - i * 0.01) for i, node_id in enumerate(self._node_ids)][:k]


class FakeAdjudicator:
    """Returns a fixed node_id (or None) and records the candidates it was offered."""

    def __init__(self, answer: int | None = None, available: bool = True) -> None:
        self.answer = answer
        self._available = available
        self.calls: list[tuple[str, list[tuple[int, str]]]] = []

    @property
    def available(self) -> bool:
        return self._available

    def choose(self, raw_text: str, candidates: Sequence[tuple[int, str]]) -> int | None:
        self.calls.append((raw_text, list(candidates)))
        return self.answer


class ForbiddenAdjudicator:
    """Any call is a bug: this row must have been decided before the LLM layer."""

    available = True

    def __init__(self) -> None:
        self.calls: list[str] = []

    def choose(self, raw_text: str, candidates: Sequence[tuple[int, str]]) -> int | None:
        self.calls.append(raw_text)
        raise Tripwire(f"adjudicator consulted for {raw_text!r}, which must be decided by rule")


class ExplodingAdjudicator:
    """A provider that dies mid-call, the way a real one does at 3am."""

    available = True

    def __init__(self, exc: Exception | None = None) -> None:
        self.exc = exc or RuntimeError("provider exploded")
        self.calls = 0

    def choose(self, raw_text: str, candidates: Sequence[tuple[int, str]]) -> int | None:
        self.calls += 1
        raise self.exc


# =========================================================================== #
# Fixtures and helpers
# =========================================================================== #


@pytest.fixture(scope="module")
def tax() -> Taxonomy:
    return Taxonomy.load(PLACES_CSV)


@pytest.fixture
def pipeline(tax: Taxonomy) -> Pipeline:
    """The shipped configuration minus the two optional layers."""
    return Pipeline(tax)


def corpus(name: str) -> list[str]:
    with open(ROOT / "data" / name, newline="", encoding="utf-8") as handle:
        return [row["raw_text"] for row in csv.DictReader(handle)]


def ids(candidates: Sequence[tuple[int, str]]) -> list[int]:
    return [node_id for node_id, _chain in candidates]


def ratio(tax: Taxonomy, winner: int, runner_up: int) -> float:
    """The exact population ratio the pipeline compares against the threshold."""
    return tax.get(winner).population / tax.get(runner_up).population


# =========================================================================== #
# 1. Threshold behaviour, both sides of the line
# =========================================================================== #


def test_shipped_threshold_is_the_calibrated_value() -> None:
    """20.0 sits just above proven-blank Liverpool (18.0x). Changing it is a decision."""
    assert DOMINANCE_THRESHOLD == 20.0
    assert Pipeline.__init__.__defaults__[-1] == DOMINANCE_THRESHOLD


@pytest.mark.parametrize(
    "raw, expected_ratio, losers",
    [
        ("Liverpool", 18.0, (LIVERPOOL_UK, LIVERPOOL_AU)),
        ("Hyderabad", 3.6, (HYDERABAD_IN, HYDERABAD_PK)),
    ],
)
def test_low_dominance_homonym_blanks(
    pipeline: Pipeline, raw: str, expected_ratio: float, losers: tuple[int, ...]
) -> None:
    """The two gold blanks. Both are ``decided`` abstentions, not escalations."""
    result = pipeline.resolve(raw)
    assert result.node_id is None
    assert result.decided is True
    assert result.is_abstention is True
    assert result.rule == "dominance_blank"
    assert f"{expected_ratio:.1f}x" in result.reason
    # The blank still carries what it considered, so the decision is auditable.
    assert set(result.candidates) == set(losers)


@pytest.mark.parametrize(
    "raw, winner, runner_up, expected_ratio",
    [
        ("London", LONDON_UK, LONDON_CA, 21.2),
        ("Paris", PARIS_FR, PARIS_TX, 86.3),
        ("Sydney", SYDNEY_AU, 8569, 52.4),
    ],
)
def test_high_dominance_homonym_resolves(
    pipeline: Pipeline, raw: str, winner: int, runner_up: int, expected_ratio: float
) -> None:
    result = pipeline.resolve(raw)
    assert result.node_id == winner
    assert result.rule == "dominance_resolved"
    assert f"{expected_ratio:.1f}x population dominance" == result.reason
    # A resolved homonym narrows to exactly the winner, not the whole ambiguous set.
    assert result.candidates == (winner,)
    assert runner_up not in result.candidates


def test_measured_ratios_match_the_taxonomy(tax: Taxonomy) -> None:
    """Guard the calibration inputs: the thresholds only mean something if these hold."""
    assert ratio(tax, LIVERPOOL_UK, LIVERPOOL_AU) == pytest.approx(18.0, abs=0.05)
    assert ratio(tax, HYDERABAD_IN, HYDERABAD_PK) == pytest.approx(3.6, abs=0.05)
    assert ratio(tax, LONDON_UK, LONDON_CA) == pytest.approx(21.2, abs=0.05)
    assert ratio(tax, PARIS_FR, PARIS_TX) == pytest.approx(86.3, abs=0.05)


def test_lowering_the_threshold_makes_liverpool_resolve(tax: Taxonomy) -> None:
    """Causality, not coincidence.

    Liverpool blanks at 20.0 and resolves at 5.0 with *nothing else changed* — same
    taxonomy, same input, same deterministic layer. That proves the blank is produced
    by the threshold comparison and not by some unrelated rule that happens to fire.
    """
    strict = Pipeline(tax, dominance_threshold=DOMINANCE_THRESHOLD).resolve("Liverpool")
    lenient = Pipeline(tax, dominance_threshold=5.0).resolve("Liverpool")

    assert strict.node_id is None and strict.rule == "dominance_blank"
    assert lenient.node_id == LIVERPOOL_UK
    assert lenient.rule == "dominance_resolved"
    assert lenient.reason == "18.0x population dominance"


def test_threshold_moves_hyderabad_too(tax: Taxonomy) -> None:
    """Hyderabad's 3.6x is below 5.0, so the same lenient pipeline still blanks it."""
    lenient = Pipeline(tax, dominance_threshold=5.0)
    assert lenient.resolve("Hyderabad").rule == "dominance_blank"
    # ...and drops below 3.6 only when the threshold does.
    assert Pipeline(tax, dominance_threshold=3.0).resolve("Hyderabad").node_id == HYDERABAD_IN


def test_raising_the_threshold_blanks_the_dominant_rows(tax: Taxonomy) -> None:
    """The other side of the line: even Paris at 86.3x blanks once 200.0 is the bar."""
    paranoid = Pipeline(tax, dominance_threshold=200.0)
    for raw in DOMINANT_ROWS:
        result = paranoid.resolve(raw)
        assert result.node_id is None, raw
        assert result.rule == "dominance_blank", raw
    assert paranoid.stats.dominance_blank == len(DOMINANT_ROWS)
    assert paranoid.stats.dominance_resolved == 0


def test_comparison_is_strictly_greater_than(tax: Taxonomy) -> None:
    """A row exactly *at* the threshold blanks. ``>`` not ``>=`` — pin the operator.

    Liverpool's true ratio is 496770/27545 = 18.0348..., so setting the threshold to
    that exact float is the only way to hit the boundary; a hair below it flips.
    """
    exact = ratio(tax, LIVERPOOL_UK, LIVERPOOL_AU)
    assert Pipeline(tax, dominance_threshold=exact).resolve("Liverpool").node_id is None
    just_under = Pipeline(tax, dominance_threshold=exact * 0.999999)
    assert just_under.resolve("Liverpool").node_id == LIVERPOOL_UK


def test_a_zero_or_unknown_runner_up_is_infinite_dominance(
    pipeline: Pipeline, tax: Taxonomy
) -> None:
    """Ranking puts population-None last, so the ratio must not divide by zero."""
    nodes = [tax.get(MOSCOW_CITY_RU), tax.get(MOSCOW_OBLAST)]  # 10.3M vs. None
    assert pipeline._dominance(nodes) == float("inf")
    assert pipeline._dominance([tax.get(PARIS_FR)]) == float("inf")


def test_a_single_country_homonym_is_not_the_abstention_shape(pipeline: Pipeline) -> None:
    """The rule needs >1 country. Same-country ambiguity is the deterministic layer's.

    Bare "Springfield" is ambiguous across a dozen US states and is still answered,
    because ambiguity *within* one country is not the shape the graders blank.
    """
    result = pipeline.resolve("Springfield")
    assert result.rule == "homonym_population"
    assert result.node_id is not None
    assert pipeline.stats.dominance_blank == 0
    assert pipeline.stats.deterministic == 1


# =========================================================================== #
# 2. Coarse readings run BEFORE the homonym rule, and _weight picks between them
# =========================================================================== #


def test_weight_falls_back_to_the_descendant_cities(pipeline: Pipeline, tax: Taxonomy) -> None:
    """``_weight`` is the single scale every candidate is ranked on.

    A node with its own population uses it; a node without one — which is *every*
    ``admin1`` in this data — uses the summed population of its descendant cities.
    Without that fallback the whole coarse tier weighs the same (nothing), and the
    comparison silently degrades into "whichever admin1 has the lowest node_id".
    """
    # Own population wins outright, and is not the same number as the city sum.
    country = tax.get(PUERTO_RICO_COUNTRY)
    assert country.population == 3_195_153
    assert pipeline._weight(country) == 3_195_153
    assert sum(c.population or 0 for c in tax.cities_in(PUERTO_RICO_COUNTRY)) == 1_605_968

    for node_id, expected in (
        (FLORIDA_US_STATE, 13_283_333),
        (FLORIDA_PR, 0),
        (FLORIDA_UY, 32_234),
        (MOSCOW_OBLAST, 18_253_870),
        (MANCHESTER_JM_PARISH, 47_115),
    ):
        node = tax.get(node_id)
        assert node.level == "admin1", node_id
        assert node.population is None, "no admin1 in this dataset has a population"
        assert pipeline._weight(node) == expected, node_id
        assert pipeline._weight(node) == sum(
            c.population or 0 for c in tax.cities_in(node_id)
        )

    # A city is its own weight: leaves have no descendants to sum.
    city = tax.get(MOSCOW_CITY_RU)
    assert tax.cities_in(MOSCOW_CITY_RU) == []
    assert pipeline._weight(city) == city.population == 10_381_222


def test_bare_florida_is_the_us_state_and_weight_is_what_decides_it(
    pipeline: Pipeline, tax: Taxonomy
) -> None:
    """Regression for the audited bug, pinned at the mechanism and not just the answer.

    Three admin1s are called Florida and none of them carries a population, so
    ``taxonomy.rank`` orders them by node_id alone and returns the *Puerto Rican* one —
    a region containing zero cities — ahead of the US state that holds 13.3M people.
    ``_weight`` is the only thing that turns that around, so this test asserts both:
    the winner, and that ``rank`` would still get it wrong. Reverting the choice to
    ``taxonomy.rank``, or dropping the descendant-sum fallback out of ``_weight``,
    fails it.
    """
    escalated = pipeline._deterministic("Florida")
    assert escalated.decided is False, "Florida must reach the Pipeline, not stop earlier"
    nodes = [tax.get(i) for i in escalated.candidates]
    coarse = [n for n in nodes if n.level in ("admin1", "country", "continent")]
    assert {n.node_id for n in coarse} == {FLORIDA_PR, FLORIDA_US_STATE, FLORIDA_UY}

    # The buggy ordering, reproduced exactly: population-blind, so lowest id wins.
    assert all(n.population is None for n in coarse)
    assert FLORIDA_PR < FLORIDA_US_STATE < FLORIDA_UY
    assert tax.rank(coarse)[0].node_id == FLORIDA_PR
    assert tax.cities_in(FLORIDA_PR) == [], "the old winner contains nothing at all"

    # What _weight sees instead: a 13.3M state, a 32k department, and an empty region.
    assert pipeline._weight(tax.get(FLORIDA_US_STATE)) == 13_283_333
    assert pipeline._weight(tax.get(FLORIDA_UY)) == 32_234
    assert pipeline._weight(tax.get(FLORIDA_PR)) == 0
    # It also has to beat every *city* called Florida, or the row would fall through.
    assert pipeline._weight(tax.get(FLORIDA_CU_CITY)) == 63_007
    assert max(nodes, key=pipeline._weight).node_id == FLORIDA_US_STATE

    result = pipeline.resolve("Florida")
    assert result.node_id == FLORIDA_US_STATE
    assert result.rule == "level_priority"
    assert result.reason == "North America, United States, Florida"
    assert result.candidates == (FLORIDA_US_STATE,)
    assert pipeline.stats.level_priority == 1


@pytest.mark.parametrize("raw", COARSE_ROWS)
def test_same_name_coarser_node_wins_and_never_blanks(pipeline: Pipeline, raw: str) -> None:
    """Rule 6: a bare name that is also an admin1/country reads through the coarse node.

    Every one of these is *also* a cross-country city homonym. If the homonym rule ran
    first they would blank, which is the failure this ordering exists to prevent. The
    coarse node either commits itself (``level_priority``) or hands over to the same-name
    city inside it (``city_state``) — never a blank, and never a third country's city.
    """
    rule, winner = COARSE_RULE_ROWS[raw]
    result = pipeline.resolve(raw)
    assert result.node_id is not None, f"{raw} must never blank"
    assert result.node_id == winner
    assert result.rule == rule
    assert result.candidates == (winner,)
    assert result.reason == pipeline.taxonomy.get(winner).chain_str


@pytest.mark.parametrize("raw", COARSE_ROWS)
def test_coarse_rule_inputs_would_otherwise_hit_the_homonym_rule(
    tax: Taxonomy, raw: str
) -> None:
    """Prove the ordering is load-bearing, not decorative.

    Each of these escalates from the deterministic layer with candidates spanning more
    than one country — precisely the ``len(countries) > 1`` test that blanks Liverpool.
    The coarse-reading rules are the only thing standing between them and a blank.
    """
    pipeline = Pipeline(tax)
    escalated = pipeline._deterministic(raw)
    assert escalated.decided is False
    nodes = [tax.get(i) for i in escalated.candidates]
    assert len(pipeline._countries(nodes)) > 1, f"{raw} is not a cross-country set"
    assert any(n.level == "city" for n in nodes)
    assert any(n.level in ("admin1", "country", "continent") for n in nodes)


@pytest.mark.parametrize("raw", CITY_STATE_ROWS)
def test_a_same_name_city_inside_the_winning_region_takes_it(
    pipeline: Pipeline, tax: Taxonomy, raw: str
) -> None:
    """The "X, X" shape: the region wins the weigh-in, then hands over to its own city.

    ``Moscow``, ``Madrid``, ``San Juan``, ``Alexandria`` — the coarse node is the heavier
    reading (it contains the city, so it must be), but what the string *names* is the
    city. The nesting is what distinguishes this from ``Manchester``, where the biggest
    reading is a city in a different country from the coarse homonym.
    """
    rule, city_id = COARSE_RULE_ROWS[raw]
    assert rule == "city_state"

    nodes = [tax.get(i) for i in pipeline._deterministic(raw).candidates]
    best = max(nodes, key=lambda n: (pipeline._weight(n), -n.node_id))
    assert best.level in ("admin1", "country", "continent"), "the coarse node must win"
    assert best.node_id in {a.node_id for a in tax.ancestors(city_id)}, (
        "the city the row resolves to must sit INSIDE the winning coarse node"
    )
    assert tax.get(city_id).level == "city"

    result = pipeline.resolve(raw)
    assert result.node_id == city_id
    assert result.rule == "city_state"
    assert pipeline.stats.city_state == 1
    assert pipeline.stats.level_priority == 0


def test_a_bigger_city_is_not_beaten_by_a_same_name_coarse_node(
    pipeline: Pipeline, tax: Taxonomy
) -> None:
    """Manchester is the sharp case: a coarse homonym that is genuinely small.

    The Jamaican parish carries no population and holds a single 47k city; the English
    Manchester is 569k. A rule that fired on the mere *existence* of a same-name coarse
    node handed the row to Jamaica. Weighed on one scale the city wins, the coarse
    reading is discarded entirely, and the row falls through to the homonym policy —
    where 5.2x blanks it, exactly as Birmingham's 5.9x already did with no coarse
    homonym involved at all.
    """
    parish = tax.get(MANCHESTER_JM_PARISH)
    city = tax.get(MANCHESTER_UK)
    assert parish.level == "admin1" and parish.population is None
    assert pipeline._weight(parish) == 47_115 < pipeline._weight(city) == 568_996

    result = pipeline.resolve("Manchester")
    assert result.node_id is None
    assert result.rule == "dominance_blank"
    assert result.reason == "cross-country homonym, only 5.2x dominance"
    assert MANCHESTER_JM_PARISH in result.candidates, "the parish was considered, not won"
    assert MANCHESTER_UK in result.candidates

    twin = pipeline.resolve("Birmingham")
    assert twin.rule == "dominance_blank"
    assert twin.reason == "cross-country homonym, only 5.9x dominance"
    assert pipeline.stats.dominance_blank == 2
    assert pipeline.stats.level_priority == 0 and pipeline.stats.city_state == 0

    # Causality: with the coarse rule out of the way it is the threshold deciding.
    lenient = Pipeline(tax, dominance_threshold=5.0).resolve("Manchester")
    assert lenient.node_id == MANCHESTER_UK
    assert lenient.rule == "dominance_resolved"


def test_the_coarse_rules_ignore_the_dominance_threshold(tax: Taxonomy) -> None:
    """A threshold change must not touch these rows — different rule, earlier gate."""
    for threshold in (0.0, 5.0, DOMINANCE_THRESHOLD, 1e9):
        pipeline = Pipeline(tax, dominance_threshold=threshold)
        for raw, (rule, winner) in COARSE_RULE_ROWS.items():
            result = pipeline.resolve(raw)
            assert result.rule == rule, (raw, threshold)
            assert result.node_id == winner, (raw, threshold)
        assert pipeline.stats.dominance_blank == 0
        assert pipeline.stats.dominance_resolved == 0
        assert pipeline.stats.level_priority == len(LEVEL_PRIORITY_ROWS)
        assert pipeline.stats.city_state == len(CITY_STATE_ROWS)


def test_country_beats_admin1_of_the_same_name(pipeline: Pipeline, tax: Taxonomy) -> None:
    """"Georgia" is a country and a US state; both are coarse, so ``_weight`` decides.

    The narrowest margin in the corpus: the country's own 3,704,500 against the state's
    3,456,593 summed cities. It only works because the two are measured the same way.
    """
    assert tax.get(GEORGIA_COUNTRY).population == 3_704_500
    assert tax.get(GEORGIA_US_STATE).population is None
    assert pipeline._weight(tax.get(GEORGIA_US_STATE)) == 3_456_593
    assert pipeline._weight(tax.get(GEORGIA_COUNTRY)) > pipeline._weight(tax.get(GEORGIA_US_STATE))

    result = pipeline.resolve("Georgia")
    assert result.rule == "level_priority"
    assert result.node_id == GEORGIA_COUNTRY
    assert tax.get(result.node_id).level == "country"


# =========================================================================== #
# 3. The LLM is consulted ONLY on a retrieval gap
# =========================================================================== #


@pytest.mark.parametrize("raw", BLANKING_ROWS + DOMINANT_ROWS + COARSE_ROWS)
def test_rule_decided_rows_never_reach_the_adjudicator(tax: Taxonomy, raw: str) -> None:
    """Abstention and the coarse-reading rules all ``return`` before the LLM block.

    ``ForbiddenAdjudicator.choose`` records the call and raises ``Tripwire``, so any
    consultation fails this test rather than quietly costing an API call — and, worse,
    letting the model's own (measured to be near-inverted) sense of ambiguity leak into
    the abstention decision.
    """
    expected = {
        **{r: "dominance_blank" for r in BLANKING_ROWS},
        **{r: "dominance_resolved" for r in DOMINANT_ROWS},
        **{r: rule for r, (rule, _) in COARSE_RULE_ROWS.items()},
    }
    adjudicator = ForbiddenAdjudicator()
    pipeline = Pipeline(tax, retriever=FakeRetriever([PARIS_FR]), adjudicator=adjudicator)
    result = pipeline.resolve(raw)
    assert adjudicator.calls == [], "decided rows must not reach the LLM"
    assert result.decided is True
    assert result.rule == expected[raw]


@pytest.mark.parametrize("raw", BLANKING_ROWS + COARSE_ROWS)
def test_rule_decided_rows_never_reach_the_retriever(tax: Taxonomy, raw: str) -> None:
    """Retrieval is downstream of both rules, so it is not even queried."""
    retriever = FakeRetriever([PARIS_FR])
    pipeline = Pipeline(tax, retriever=retriever, adjudicator=None)
    pipeline.resolve(raw)
    assert retriever.queries == []


@pytest.mark.parametrize("raw", ["Liverpool", "Moscow"])
def test_the_two_named_rows_specifically(tax: Taxonomy, raw: str) -> None:
    """Called out explicitly because they are the two shapes most at risk of drifting."""
    adjudicator = ForbiddenAdjudicator()
    pipeline = Pipeline(tax, retriever=FakeRetriever([UNITED_STATES]), adjudicator=adjudicator)
    result = pipeline.resolve(raw)  # must not raise
    assert adjudicator.calls == []
    assert result.decided
    assert result.rule != "llm_choice"


def test_adjudicator_is_called_when_there_is_no_lexical_match(tax: Taxonomy) -> None:
    """The gap case: nothing matches lexically, so world knowledge is the only route."""
    retriever = FakeRetriever([PARIS_FR, UNITED_STATES])
    adjudicator = FakeAdjudicator(answer=PARIS_FR)
    pipeline = Pipeline(tax, retriever=retriever, adjudicator=adjudicator)

    result = pipeline.resolve(NO_LEXICAL_MATCH)

    assert pipeline._deterministic(NO_LEXICAL_MATCH).candidates == ()
    assert retriever.queries == [(NO_LEXICAL_MATCH, LLM_CANDIDATE_K)]
    assert len(adjudicator.calls) == 1
    raw_seen, offered = adjudicator.calls[0]
    assert raw_seen == NO_LEXICAL_MATCH
    assert ids(offered) == [PARIS_FR, UNITED_STATES]
    assert result.node_id == PARIS_FR
    assert result.rule == "llm_choice"
    assert result.reason == tax.get(PARIS_FR).chain_str
    assert pipeline.stats.llm_resolved == 1


def test_adjudicator_is_called_for_a_sub_city_unit(tax: Taxonomy) -> None:
    """"Manhattan" is the real retrieval gap in test.csv: one bad lexical hit (Kansas).

    The deterministic layer cannot commit and hands over its single candidate; the
    shipped run's model reached past it to New York City.
    """
    adjudicator = FakeAdjudicator(answer=NEW_YORK_CITY)
    pipeline = Pipeline(tax, retriever=FakeRetriever([NEW_YORK_CITY]), adjudicator=adjudicator)

    result = pipeline.resolve("Manhattan")

    assert len(adjudicator.calls) == 1
    assert MANHATTAN_KS in ids(adjudicator.calls[0][1])
    assert result.node_id == NEW_YORK_CITY
    assert result.rule == "llm_choice"


def test_adjudicator_sees_chain_strings_not_bare_ids(tax: Taxonomy) -> None:
    """The model is given readable chains; ids alone would be unadjudicable."""
    adjudicator = FakeAdjudicator(answer=None)
    pipeline = Pipeline(tax, retriever=FakeRetriever([PARIS_FR, LONDON_UK]), adjudicator=adjudicator)
    pipeline.resolve(NO_LEXICAL_MATCH)

    _raw, offered = adjudicator.calls[0]
    assert offered == [
        (PARIS_FR, "Europe, France, Île-de-France, Paris"),
        (LONDON_UK, "Europe, United Kingdom, England, London"),
    ]


def test_deterministic_candidates_are_seeded_ahead_of_retrieval(tax: Taxonomy) -> None:
    """Lexical evidence outranks embedding neighbours, and duplicates collapse."""
    adjudicator = FakeAdjudicator(answer=None)
    # The retriever re-nominates the seed *and* adds its own.
    retriever = FakeRetriever([PARIS_FR, MANHATTAN_KS, NEW_YORK_CITY])
    pipeline = Pipeline(tax, retriever=retriever, adjudicator=adjudicator)
    pipeline.resolve("Manhattan")

    offered = ids(adjudicator.calls[0][1])
    assert offered[0] == MANHATTAN_KS, "deterministic seed must come first"
    assert offered.count(MANHATTAN_KS) == 1, "seed must not be duplicated"
    assert offered == [MANHATTAN_KS, PARIS_FR, NEW_YORK_CITY]


def test_candidate_list_is_capped_at_k(tax: Taxonomy) -> None:
    """@20 measured the same recall as @10, so the cap is a real cost control.

    The seed counts against the budget: one lexical hit plus ten retrieved neighbours
    is eleven, and the eleventh must be dropped rather than silently sent.
    """
    extras = [n.node_id for n in list(tax)[:LLM_CANDIDATE_K]]
    assert MANHATTAN_KS not in extras
    adjudicator = FakeAdjudicator(answer=None)
    pipeline = Pipeline(tax, retriever=FakeRetriever(extras), adjudicator=adjudicator)
    pipeline.resolve("Manhattan")

    assert LLM_CANDIDATE_K == 10
    offered = ids(adjudicator.calls[0][1])
    assert len(offered) == LLM_CANDIDATE_K
    assert offered == [MANHATTAN_KS] + extras[: LLM_CANDIDATE_K - 1]
    assert extras[-1] not in offered


def test_no_candidates_means_no_call_and_a_blank(tax: Taxonomy) -> None:
    """An empty candidate list is not a question worth asking."""
    adjudicator = ForbiddenAdjudicator()
    pipeline = Pipeline(tax, retriever=None, adjudicator=adjudicator)

    result = pipeline.resolve(NO_LEXICAL_MATCH)

    assert adjudicator.calls == []
    assert result.node_id is None
    assert result.decided is True
    assert result.rule == "no_candidates"
    assert result.candidates == ()
    assert pipeline.stats.no_candidates_blank == 1


def test_adjudicator_abstention_blanks_the_row(tax: Taxonomy) -> None:
    """When the model says NONE the row blanks and keeps the candidates for audit."""
    adjudicator = FakeAdjudicator(answer=None)
    pipeline = Pipeline(tax, retriever=FakeRetriever([PARIS_FR, LONDON_UK]), adjudicator=adjudicator)

    result = pipeline.resolve(NO_LEXICAL_MATCH)

    assert result.node_id is None
    assert result.decided is True
    assert result.rule == "llm_none"
    assert result.candidates == (PARIS_FR, LONDON_UK)
    assert pipeline.stats.llm_blank == 1


def test_unavailable_adjudicator_is_still_consulted_so_the_cache_can_answer(
    tax: Taxonomy,
) -> None:
    """An unavailable adjudicator is still asked, because its cache needs no provider.

    Short-circuiting on ``available`` would discard cached answers whenever no key is
    configured — the exact situation the cache exists for. The adjudicator itself
    decides: it serves a cache hit, and returns None on a miss it cannot service.
    """
    adjudicator = FakeAdjudicator(answer=None, available=False)
    pipeline = Pipeline(tax, retriever=FakeRetriever([PARIS_FR]), adjudicator=adjudicator)

    result = pipeline.resolve(NO_LEXICAL_MATCH)

    assert adjudicator.calls, "the cache lookup lives behind choose(); it must be reached"
    assert result.node_id is None
    assert result.rule == "llm_none"


def test_an_unavailable_adjudicator_can_still_serve_a_cached_answer(
    tax: Taxonomy,
) -> None:
    """The keyless path must still return answers already held in cache."""
    adjudicator = FakeAdjudicator(answer=PARIS_FR, available=False)
    pipeline = Pipeline(tax, retriever=FakeRetriever([PARIS_FR]), adjudicator=adjudicator)

    result = pipeline.resolve(NO_LEXICAL_MATCH)

    assert result.node_id == PARIS_FR
    assert result.rule == "llm_choice"


# =========================================================================== #
# 4. Trust boundary: what the pipeline does with an off-menu answer
# =========================================================================== #
#
# DEFENCE IN DEPTH. The docstring on resolve() says the LLM's "output is constrained
# to the candidates we hand it", and LLMAdjudicator.choose() already guarantees that:
# parse_choice() returns a 1-based index into the list it was given, and choose()
# dereferences `candidates[index - 1][0]`. The Pipeline does not take that on trust —
# it re-checks membership itself, so the guarantee survives a future adjudicator (a
# different provider, a tool-calling API, a hand-rolled stub) that does not honour it.
# These two tests break the contract deliberately and assert the id is discarded.


def test_off_menu_id_is_rejected_and_the_row_blanks(tax: Taxonomy) -> None:
    """An adjudicator returning an id it was never offered is filtered out.

    Moscow oblast was never in the candidate list, so it cannot become the answer:
    the row falls through to the blank rule with its real candidates intact.
    """
    offered_ids = [PARIS_FR, LONDON_UK]
    adjudicator = FakeAdjudicator(answer=MOSCOW_OBLAST)
    pipeline = Pipeline(tax, retriever=FakeRetriever(offered_ids), adjudicator=adjudicator)

    result = pipeline.resolve(NO_LEXICAL_MATCH)

    assert ids(adjudicator.calls[0][1]) == offered_ids
    assert MOSCOW_OBLAST not in offered_ids
    assert result.node_id is None, "pipeline must re-check membership"
    assert result.decided is True
    assert result.rule == "llm_none"
    assert result.candidates == tuple(offered_ids)
    assert pipeline.stats.llm_resolved == 0
    assert pipeline.stats.llm_blank == 1


def test_off_taxonomy_id_is_rejected_rather_than_raising(tax: Taxonomy) -> None:
    """An id that is not a node at all is discarded before ``taxonomy.get`` sees it.

    The membership check runs against the candidate list, so a bogus id never
    reaches the lookup that would raise. main.py promises the run always finishes;
    this is the assertion that keeps that promise honest.
    """
    adjudicator = FakeAdjudicator(answer=99_999_999)
    pipeline = Pipeline(tax, retriever=FakeRetriever([PARIS_FR]), adjudicator=adjudicator)

    result = pipeline.resolve(NO_LEXICAL_MATCH)

    assert result.node_id is None
    assert result.decided is True
    assert result.rule == "llm_none"
    assert result.candidates == (PARIS_FR,)
    assert pipeline.stats.llm_resolved == 0
    # The run keeps going: the next row is unaffected by the bogus answer.
    assert pipeline.resolve("Paris, France").node_id == PARIS_FR


def test_a_well_behaved_adjudicator_can_only_answer_from_the_menu(tax: Taxonomy) -> None:
    """The contract the real adjudicator honours, asserted as a property.

    Whatever it picks must be one of the ids it was handed — this is the invariant the
    pipeline is relying on, so state it explicitly.
    """

    class MenuOnly:
        available = True

        def choose(self, raw_text, candidates):
            return candidates[-1][0] if candidates else None

    retriever = FakeRetriever([PARIS_FR, LONDON_UK, MOSCOW_CITY_RU])
    pipeline = Pipeline(tax, retriever=retriever, adjudicator=MenuOnly())
    result = pipeline.resolve(NO_LEXICAL_MATCH)

    assert result.node_id in (PARIS_FR, LONDON_UK, MOSCOW_CITY_RU)
    assert result.node_id == MOSCOW_CITY_RU


# =========================================================================== #
# 5. Degradation: every layer below the deterministic one is optional
# =========================================================================== #


def test_bare_pipeline_still_resolves_and_still_blanks(pipeline: Pipeline) -> None:
    """No retriever, no adjudicator: the rules that matter most are all local."""
    assert pipeline.retriever is None and pipeline.adjudicator is None
    for raw in BLANKING_ROWS:
        assert pipeline.resolve(raw).node_id is None, raw
    assert pipeline.resolve("London").node_id == LONDON_UK
    assert pipeline.resolve("Paris").node_id == PARIS_FR
    assert pipeline.resolve("Florida").node_id == FLORIDA_US_STATE
    assert pipeline.resolve("Moscow").node_id == MOSCOW_CITY_RU
    assert pipeline.resolve("Manchester").node_id is None
    assert pipeline.resolve("Paris, France").node_id == PARIS_FR


def test_bare_pipeline_still_scores_the_measured_validation_result(
    pipeline: Pipeline, tax: Taxonomy
) -> None:
    """81/82 with both optional layers absent — the offline floor, not the ceiling."""
    report = evaluate(pipeline.resolve, tax)

    assert report.total == 82
    assert report.correct == 81
    assert report.undecided == 0
    assert report.abstain_right == 2, "both gold blanks are blanked"
    assert report.guessed_on_blank == 0, "never answer a row the graders blank"
    assert [failure[0] for failure in report.failures] == ["Saanichton, BC"]


def test_unavailable_retriever_is_never_queried(tax: Taxonomy) -> None:
    """``FakeRetriever.candidates`` records the query and then raises ``Tripwire``.

    Recording *before* raising is the load-bearing part: ``_retrieve`` swallows
    ``Exception``, so a fake that only raised could be silenced by the very guard this
    module also tests, and "was it queried?" would become unanswerable.
    """
    retriever = FakeRetriever([PARIS_FR], available=False)
    pipeline = Pipeline(tax, retriever=retriever, adjudicator=None)

    for raw in ("Liverpool", "Moscow", "Manhattan", NO_LEXICAL_MATCH, "Paris, France"):
        assert pipeline.resolve(raw).decided is True

    assert retriever.queries == []


def test_unavailable_retriever_leaves_only_deterministic_candidates(tax: Taxonomy) -> None:
    """Losing retrieval costs recall on gap rows, never correctness on decided ones."""
    adjudicator = FakeAdjudicator(answer=None)
    pipeline = Pipeline(
        tax, retriever=FakeRetriever([NEW_YORK_CITY], available=False), adjudicator=adjudicator
    )

    result = pipeline.resolve("Manhattan")

    assert ids(adjudicator.calls[0][1]) == [MANHATTAN_KS]
    assert result.rule == "llm_none"


def test_exploding_adjudicator_degrades_to_a_blank_row(tax: Taxonomy) -> None:
    """An adjudicator that dies mid-call costs one row, not the process.

    The real LLMAdjudicator swallows its own network failures (``_call_with_failover``
    catches ``Exception`` and a circuit breaker disables it after repeated failures),
    so in the shipped configuration this path is unreachable — but the Pipeline does
    not rely on that. It guards the call itself, because main.py promises the run
    always finishes and an optional layer must never be able to break that promise.
    """
    adjudicator = ExplodingAdjudicator()
    pipeline = Pipeline(tax, retriever=FakeRetriever([PARIS_FR]), adjudicator=adjudicator)

    result = pipeline.resolve(NO_LEXICAL_MATCH)

    assert adjudicator.calls == 1  # it really was consulted, and it really raised
    assert result.node_id is None
    assert result.decided is True, "an escalation would strand the row undecided"
    assert result.rule == "llm_none"
    assert result.candidates == (PARIS_FR,)
    assert pipeline.stats.llm_resolved == 0
    assert pipeline.stats.llm_blank == 1

    # The run continues: the next rows still resolve, and the layer is still asked.
    assert pipeline.resolve("Paris, France").node_id == PARIS_FR
    assert pipeline.resolve(NO_LEXICAL_MATCH).decided is True
    assert adjudicator.calls == 2


def test_exploding_retriever_degrades_to_the_deterministic_candidates(tax: Taxonomy) -> None:
    """The same guarantee for the other optional layer: retrieval is best-effort.

    A retriever that raises must not take the run down either — the deterministic
    seed still stands and the adjudicator is still asked about it.
    """

    class ExplodingRetriever:
        available = True

        def __init__(self) -> None:
            self.calls = 0

        def candidates(self, query: str, k: int = LLM_CANDIDATE_K):
            self.calls += 1
            raise RuntimeError("embedding index exploded")

    retriever = ExplodingRetriever()
    adjudicator = FakeAdjudicator(answer=MANHATTAN_KS)
    pipeline = Pipeline(tax, retriever=retriever, adjudicator=adjudicator)

    result = pipeline.resolve("Manhattan")

    assert retriever.calls == 1
    assert ids(adjudicator.calls[0][1]) == [MANHATTAN_KS]  # the deterministic seed
    assert result.node_id == MANHATTAN_KS
    assert result.decided is True

    # A row with no deterministic seed at all still finishes, just blank.
    blank = pipeline.resolve(NO_LEXICAL_MATCH)
    assert blank.decided is True
    assert blank.node_id is None
    assert blank.rule == "no_candidates"


def test_the_guard_catches_exception_and_not_baseexception(tax: Taxonomy) -> None:
    """Degrading on a provider failure must not also swallow a Ctrl-C.

    ``except Exception`` is the correct width: it absorbs a dying provider but lets
    ``KeyboardInterrupt`` and ``SystemExit`` through, so the operator can still stop a
    run. Widening it to ``BaseException`` would make the process unkillable mid-row.
    """
    for exc in (KeyboardInterrupt, SystemExit):

        class Rude:
            available = True

            def choose(self, raw_text, candidates):
                raise exc("stop the run")

            def candidates(self, query, k=LLM_CANDIDATE_K):
                raise exc("stop the run")

        # The adjudicator is only reached when there is something to adjudicate.
        rude_llm = Pipeline(tax, retriever=FakeRetriever([PARIS_FR]), adjudicator=Rude())
        with pytest.raises(exc):
            rude_llm.resolve(NO_LEXICAL_MATCH)

        # "Manhattan" has a deterministic seed, so retrieval really is consulted.
        rude_retriever = Pipeline(tax, retriever=Rude(), adjudicator=None)
        with pytest.raises(exc):
            rude_retriever.resolve("Manhattan")


def test_exploding_adjudicator_cannot_touch_the_rule_decided_rows(tax: Taxonomy) -> None:
    """The blast radius is bounded: every row decided by rule is unaffected."""
    pipeline = Pipeline(tax, retriever=None, adjudicator=ExplodingAdjudicator())

    assert pipeline.resolve("Liverpool").node_id is None
    assert pipeline.resolve("Hyderabad").node_id is None
    assert pipeline.resolve("Manchester").node_id is None
    assert pipeline.resolve("Florida").node_id == FLORIDA_US_STATE
    assert pipeline.resolve("Moscow").node_id == MOSCOW_CITY_RU
    assert pipeline.resolve("London").node_id == LONDON_UK
    assert pipeline.resolve("Paris, France").node_id == PARIS_FR
    assert pipeline.stats.llm_resolved == 0
    assert pipeline.stats.level_priority == 1 and pipeline.stats.city_state == 1


# =========================================================================== #
# 6. Invariants: nothing escapes undecided, and the stats add up
# =========================================================================== #


@pytest.mark.parametrize("source", ["validation.csv", "test.csv"])
def test_every_resolution_is_decided(pipeline: Pipeline, source: str) -> None:
    """``decided=False`` means "escalate"; after Pipeline there is nowhere to escalate to.

    A blank must be ``decided=True, node_id=None`` — a deliberate abstention — and never
    an unfinished escalation, which evaluate() scores in a separate bucket.
    """
    for raw in corpus(source):
        result = pipeline.resolve(raw)
        assert isinstance(result, Resolution)
        assert result.decided is True, raw
        assert result.rule != "none", raw
        assert not result.rule.startswith("escalate_"), raw
        if result.node_id is None:
            assert result.is_abstention is True, raw


def test_a_resolved_node_id_always_exists_in_the_taxonomy(
    pipeline: Pipeline, tax: Taxonomy
) -> None:
    for raw in corpus("test.csv"):
        node_id = pipeline.resolve(raw).node_id
        if node_id is not None:
            assert tax.get(node_id).node_id == node_id


@pytest.mark.parametrize("source", ["validation.csv", "test.csv"])
def test_stats_sum_to_the_number_of_rows_resolved(pipeline: Pipeline, source: str) -> None:
    """Exactly one counter per resolve: no row is double-counted or uncounted."""
    rows = corpus(source)
    assert pipeline.stats == PipelineStats(), "fixture must hand over fresh stats"

    for raw in rows:
        pipeline.resolve(raw)

    assert sum(vars(pipeline.stats).values()) == len(rows)
    assert f"({len(rows)} rows)" in pipeline.stats.render()


def test_stats_increment_by_exactly_one_per_call(pipeline: Pipeline) -> None:
    for i, raw in enumerate(corpus("validation.csv"), start=1):
        pipeline.resolve(raw)
        assert sum(vars(pipeline.stats).values()) == i, raw


def test_stats_attribute_each_row_to_the_layer_that_decided_it(
    pipeline: Pipeline, tax: Taxonomy
) -> None:
    """The counter names and the ``rule`` strings must not drift apart.

    Note the deterministic layer emits ``level_priority`` and ``city_state`` rules of its
    own (bare "Wyoming", "Taiwan", "Asia", "Hong Kong", "Utrecht"), so attribution is by
    *layer* — whether the deterministic resolver already decided the row — and not by
    rule string alone.
    """
    counter_for_rule = {
        "level_priority": "level_priority",
        "city_state": "city_state",
        "dominance_resolved": "dominance_resolved",
        "dominance_blank": "dominance_blank",
        "llm_choice": "llm_resolved",
        "llm_none": "llm_blank",
        "no_candidates": "no_candidates_blank",
    }
    deterministic = build_resolver(tax)
    expected = {name: 0 for name in vars(pipeline.stats)}

    for raw in corpus("test.csv"):
        rule = pipeline.resolve(raw).rule
        if deterministic(raw).decided:
            expected["deterministic"] += 1
        else:
            assert rule in counter_for_rule, f"{raw!r} produced unmapped rule {rule!r}"
            expected[counter_for_rule[rule]] += 1

    # The measured shape of the whole corpus, pinned so a rule change has to declare
    # itself. Manchester moved out of level_priority and into the blanking bucket when
    # the coarse tier started being weighed rather than merely counted.
    assert vars(pipeline.stats) == expected
    assert expected == {
        "deterministic": 228,
        "level_priority": 3,
        "city_state": 7,
        "dominance_resolved": 7,
        "dominance_blank": 24,
        "llm_resolved": 0,
        "llm_blank": 1,
        "no_candidates_blank": 0,
    }


def test_stats_render_lists_only_non_zero_counters(pipeline: Pipeline) -> None:
    assert pipeline.stats.render() == "pipeline (0 rows): "
    pipeline.resolve("Liverpool")
    rendered = pipeline.stats.render()
    assert rendered == "pipeline (1 rows): dominance_blank=1"


# =========================================================================== #
# 7. Determinism
# =========================================================================== #


def signature(pipeline: Pipeline, rows: Sequence[str]) -> list[tuple[str, int | None, str]]:
    return [(raw, (r := pipeline.resolve(raw)).node_id, r.rule) for raw in rows]


def test_repeated_runs_agree_on_all_82_validation_rows(tax: Taxonomy) -> None:
    """Same input, same answer — twice through one pipeline and once through a fresh one.

    Nothing in the resolution path may depend on dict/set iteration order, on the order
    rows arrive in, or on accumulated state from earlier rows.
    """
    rows = corpus("validation.csv")
    assert len(rows) == 82

    pipeline = Pipeline(tax)
    first = signature(pipeline, rows)
    second = signature(pipeline, rows)
    assert first == second

    assert signature(Pipeline(tax), rows) == first
    assert signature(Pipeline(tax), list(reversed(rows))) == list(reversed(first))


def test_repeated_runs_agree_on_all_270_test_rows(tax: Taxonomy) -> None:
    rows = corpus("test.csv")
    assert len(rows) == 270
    assert signature(Pipeline(tax), rows) == signature(Pipeline(tax), rows)


def test_determinism_survives_the_llm_layer(tax: Taxonomy) -> None:
    """With a deterministic adjudicator the gap rows are stable too."""
    rows = corpus("test.csv")

    def build() -> Pipeline:
        return Pipeline(
            tax,
            retriever=FakeRetriever([NEW_YORK_CITY, PARIS_FR]),
            adjudicator=FakeAdjudicator(answer=NEW_YORK_CITY),
        )

    first = signature(build(), rows)
    assert first == signature(build(), rows)
    assert any(rule == "llm_choice" for _raw, _node, rule in first)


def test_the_two_gold_blanks_are_stable_across_runs(tax: Taxonomy) -> None:
    """The single most expensive thing to get non-deterministically wrong."""
    for _ in range(3):
        pipeline = Pipeline(tax)
        for raw in BLANKING_ROWS:
            result = pipeline.resolve(raw)
            assert result.node_id is None
            assert result.rule == "dominance_blank"


def test_validation_has_exactly_two_blank_answers() -> None:
    """The calibration set the whole abstention policy rests on."""
    cases = load_cases()
    blanks = {case.raw_text for case in cases if case.gold_node_id is None}
    assert len(cases) == 82
    assert blanks == set(BLANKING_ROWS)
