"""Tests for src.taxonomy against the real data/places.csv.

Fully offline: the only input is the CSV that ships with the repo. Node ids used
as fixtures below were read out of that file and are stable for this dataset.
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import pytest

from src.normalize import fold
from src.taxonomy import LEVELS, Node, Taxonomy

PLACES_CSV = Path(__file__).resolve().parents[1] / "data" / "places.csv"

# Fixtures pinned to the shipped data/places.csv.
NORTH_AMERICA = 4  # continent; its 42 country children have varied populations
US_COUNTRY = 241  # North America, United States
OHIO = 3906  # North America, United States, Ohio
CLEVELAND = 35682  # North America, United States, Ohio, Cleveland
HK_COUNTRY = 102  # Asia, Hong Kong                (country)
HK_CITY = 17221  # Asia, Hong Kong, Hong Kong      (city parented to a country)
SINGAPORE_COUNTRY = 207  # Asia, Singapore
SINGAPORE_CITY = 31209  # Asia, Singapore, Singapore
BONAIRE = 37  # country whose name has an internal comma AND a trailing space


@pytest.fixture(scope="module")
def tax() -> Taxonomy:
    return Taxonomy.load(PLACES_CSV)


def ids(nodes) -> list[int]:
    return [node.node_id for node in nodes]


def make_node(node_id: int, population: int | None, name: str = "X") -> Node:
    """A throwaway node for ordering tests; only id/population/level matter."""
    return Node(
        node_id=node_id,
        name=name,
        level="city",
        parent_id=None,
        population=population,
        external_id=None,
        chain_str=name,
    )


# --------------------------------------------------------------- loading


def test_levels_constant_is_coarse_to_fine() -> None:
    assert LEVELS == ("continent", "country", "admin1", "city")


def test_level_counts_match_the_shipped_file(tax: Taxonomy) -> None:
    counts = Counter(node.level for node in tax.nodes.values())
    assert counts == {"continent": 7, "country": 252, "admin1": 3865, "city": 33869}
    assert len(tax.nodes) == 37_993


def test_blank_numeric_cells_become_none_not_zero(tax: Taxonomy) -> None:
    # population is blank for all 7 continents and all 3,865 admin1s...
    missing_pop = [n for n in tax.nodes.values() if n.population is None]
    assert len(missing_pop) == 3872
    assert {n.level for n in missing_pop} == {"continent", "admin1"}
    # ...but a real population of 0 must survive as 0, not collapse into None.
    assert sum(1 for n in tax.nodes.values() if n.population == 0) == 7
    assert all(n.external_id is not None for n in tax.nodes.values())
    assert sum(1 for n in tax.nodes.values() if n.parent_id is None) == 7


def test_load_rejects_duplicate_node_ids(tmp_path: Path) -> None:
    csv_path = tmp_path / "dupes.csv"
    csv_path.write_text(
        "node_id,name,level,parent_id,population,external_id,chain_str\n"
        "1,Africa,continent,,,6255146,Africa\n"
        "1,Asia,continent,,,6255147,Asia\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="duplicate node_id"):
        Taxonomy.load(csv_path)


def test_load_rejects_an_unknown_level(tmp_path: Path) -> None:
    csv_path = tmp_path / "badlevel.csv"
    csv_path.write_text(
        "node_id,name,level,parent_id,population,external_id,chain_str\n"
        "1,Africa,region,,,6255146,Africa\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="unknown level"):
        Taxonomy.load(csv_path)


def test_get_raises_on_unknown_node(tax: Taxonomy) -> None:
    with pytest.raises(KeyError):
        tax.get(999_999)


# ---------------------------------------------------------- chain integrity


def test_every_chain_str_matches_the_parent_walk(tax: Taxonomy) -> None:
    assert tax.verify_chains() == []


# The assertion above is the single safety net for trap 3: a build_chain() that
# reconstructed the path by splitting chain_str on ", " is detected there and
# nowhere else. So verify_chains itself needs a negative test -- otherwise an
# implementation that just returned [] would keep the whole suite green.


def test_verify_chains_detects_a_wrong_chain_string() -> None:
    good = Node(1, "Africa", "continent", None, None, 1, "Africa")
    bad = Node(2, "Egypt", "country", 1, 100, 2, "Africa, Not Egypt")
    problems = Taxonomy({1: good, 2: bad}).verify_chains()
    assert len(problems) == 1
    assert "node 2" in problems[0] and "chain mismatch" in problems[0]


def test_verify_chains_detects_a_dangling_parent() -> None:
    orphan = Node(1, "Egypt", "country", 99, 100, 2, "Africa, Egypt")
    problems = Taxonomy({1: orphan}).verify_chains()
    assert problems == ["node 1 has unknown parent_id 99"]


def test_verify_chains_detects_a_level_nested_too_deep() -> None:
    # An admin1 under an admin1 is impossible; a city under a country is not
    # (trap 2), so the depth check must be an upper bound, never an equality.
    nodes = {
        1: Node(1, "A", "continent", None, None, 1, "A"),
        2: Node(2, "B", "country", 1, 1, 2, "A, B"),
        3: Node(3, "C", "admin1", 2, None, 3, "A, B, C"),
        4: Node(4, "D", "admin1", 3, None, 4, "A, B, C, D"),
    }
    problems = Taxonomy(nodes).verify_chains()
    assert any("node 4" in p and "ancestors" in p for p in problems)


def test_a_shallow_city_chain_is_not_reported_as_a_problem() -> None:
    # Trap 2 in miniature: a city hanging straight off a country is legal.
    nodes = {
        1: Node(1, "Asia", "continent", None, None, 1, "Asia"),
        2: Node(2, "Singapore", "country", 1, 5, 2, "Asia, Singapore"),
        3: Node(3, "Bedok", "city", 2, 3, 3, "Asia, Singapore, Bedok"),
    }
    assert Taxonomy(nodes).verify_chains() == []


def test_chain_str_cannot_be_parsed_by_splitting_on_the_separator(tax: Taxonomy) -> None:
    # Trap 3 stated without going through verify_chains: for these four nodes the
    # number of ", "-separated fragments is strictly greater than the real depth,
    # so any code that recovered ancestors by splitting chain_str would be wrong.
    for node_id in (BONAIRE, 11469, 14482, 24081):
        node = tax.get(node_id)
        real_depth = len(tax.ancestors(node_id)) + 1
        assert len(node.chain_str.split(", ")) > real_depth
        assert "," in node.name


def test_comma_and_trailing_space_in_a_name_round_trip(tax: Taxonomy) -> None:
    # Trap 3: node 37's name carries an internal ", " and a trailing space, both
    # of which are part of chain_str. Nothing may strip or re-split them.
    node = tax.get(BONAIRE)
    assert node.name == "Bonaire, Saint Eustatius and Saba "
    assert node.chain_str == "North America, Bonaire, Saint Eustatius and Saba "
    assert tax.build_chain(BONAIRE) == node.chain_str
    assert node.name.endswith(" ")


def test_chain_str_is_not_unique_so_identity_is_node_id(tax: Taxonomy) -> None:
    counts = Counter(node.chain_str for node in tax.nodes.values())
    shared = {chain: n for chain, n in counts.items() if n > 1}
    assert len(shared) == 119
    assert sum(shared.values()) == 242
    # The canonical example: same chain, two different nodes at different levels.
    macao = [n for n in tax.nodes.values() if n.chain_str == "Asia, Macao, Sé"]
    assert {n.level for n in macao} == {"admin1", "city"}


# ------------------------------------------------------------- traversal


def test_ancestors_run_from_nearest_parent_up_to_continent(tax: Taxonomy) -> None:
    chain = tax.ancestors(CLEVELAND)
    assert ids(chain) == [OHIO, US_COUNTRY, NORTH_AMERICA]
    assert [node.level for node in chain] == ["admin1", "country", "continent"]
    assert tax.ancestors(NORTH_AMERICA) == []  # a continent has no ancestors


def test_ancestors_terminate_on_a_cycle() -> None:
    # The shipped data is acyclic; this proves the walk cannot hang on bad input.
    a = Node(1, "A", "country", 2, None, None, "A")
    b = Node(2, "B", "continent", 1, None, None, "B")
    broken = Taxonomy({1: a, 2: b})
    assert ids(broken.ancestors(1)) == [2]
    assert ids(broken.ancestors(2)) == [1]


def test_city_parented_to_a_country_has_no_admin1(tax: Taxonomy) -> None:
    # Trap 2: 111 cities hang straight off a country. admin1_of must say None
    # rather than quietly handing back the country.
    for city_id, country_id in ((HK_CITY, HK_COUNTRY), (SINGAPORE_CITY, SINGAPORE_COUNTRY)):
        city = tax.get(city_id)
        assert city.level == "city"
        assert city.parent_id == country_id
        assert tax.get(country_id).level == "country"
        assert tax.admin1_of(city_id) is None
        assert tax.country_of(city_id).node_id == country_id

    country_parented = [
        n for n in tax.nodes.values() if n.level == "city" and tax.admin1_of(n.node_id) is None
    ]
    assert len(country_parented) == 111


def test_admin1_of_and_country_of_return_self_at_their_own_level(tax: Taxonomy) -> None:
    assert tax.admin1_of(OHIO).node_id == OHIO
    assert tax.country_of(US_COUNTRY).node_id == US_COUNTRY
    assert tax.admin1_of(CLEVELAND).node_id == OHIO
    assert tax.country_of(OHIO).node_id == US_COUNTRY
    # A continent is below neither tier.
    assert tax.country_of(NORTH_AMERICA) is None
    assert tax.admin1_of(NORTH_AMERICA) is None
    assert tax.admin1_of(US_COUNTRY) is None


def test_a_country_can_hold_both_admin1_and_city_children(tax: Taxonomy) -> None:
    mixed = [
        n
        for n in tax.nodes.values()
        if n.level == "country"
        and {child.level for child in tax.children(n.node_id)} == {"admin1", "city"}
    ]
    assert len(mixed) == 10


def test_cities_in_collects_descendants_at_any_depth(tax: Taxonomy) -> None:
    # Singapore's 65 cities are direct children (depth 1)...
    assert len(tax.cities_in(SINGAPORE_COUNTRY)) == 65
    # ...while US cities sit one level deeper, under admin1s.
    us_cities = tax.cities_in(US_COUNTRY)
    assert len(us_cities) == 3387
    assert all(node.level == "city" for node in us_cities)
    assert CLEVELAND in ids(us_cities)
    assert ids(us_cities) == ids(tax.rank(us_cities))
    # Descendants only: a city has none.
    assert tax.cities_in(HK_CITY) == []


# ------------------------------------------------------------- name index


def test_by_name_filters_by_level(tax: Taxonomy) -> None:
    # "Georgia" is both a country and a US state (trap 6).
    both = tax.by_name(fold("Georgia"))
    assert {node.level for node in both} == {"country", "admin1"}
    assert ids(tax.by_name(fold("Georgia"), "country")) == [86]
    assert ids(tax.by_name(fold("Georgia"), "admin1")) == [3882]
    assert tax.by_name(fold("Georgia"), "city") == []
    assert tax.by_name(fold("no such place at all")) == []


def test_by_name_is_case_and_diacritic_folded(tax: Taxonomy) -> None:
    assert ids(tax.by_name(fold("UNITED STATES"), "country")) == [US_COUNTRY]
    assert ids(tax.by_name(fold("Köln"), "city")) == ids(tax.by_name(fold("koln"), "city"))
    assert tax.by_name(fold("Köln"), "city")  # non-empty: the index folded it too


def test_every_node_is_reachable_through_its_own_folded_name(tax: Taxonomy) -> None:
    for node in tax.nodes.values():
        assert node.node_id in ids(tax.by_name(fold(node.name), node.level))


def test_by_name_returns_homonyms_in_population_order(tax: Taxonomy) -> None:
    victorias = tax.by_name(fold("victoria"), "city")
    assert len(victorias) == 9
    populations = [node.population for node in victorias]
    assert populations == sorted(populations, reverse=True)
    assert victorias[0].node_id == 17232  # Hong Kong's Victoria, the largest


# ------------------------------------------------------------ determinism


def test_rank_orders_by_population_desc_then_node_id_asc(tax: Taxonomy) -> None:
    unsorted = [
        make_node(5, 100),
        make_node(2, None),
        make_node(9, 900),
        make_node(1, 100),  # ties on population -> lower node_id first
        make_node(1_000, 0),  # 0 is a real population and outranks None
        make_node(1, None),
    ]
    assert ids(tax.rank(unsorted)) == [9, 1, 5, 1000, 1, 2]


def test_rank_puts_missing_population_last_on_real_nodes(tax: Taxonomy) -> None:
    # "Taiwan" is a country (23m people) and an admin1 (population blank).
    ranked = tax.by_name(fold("Taiwan"))
    assert [node.level for node in ranked] == ["country", "admin1"]
    assert ranked[-1].population is None


def test_children_come_back_in_house_order(tax: Taxonomy) -> None:
    kids = tax.children(US_COUNTRY)
    assert all(node.parent_id == US_COUNTRY for node in kids)
    assert OHIO in ids(kids)
    # The US is a deliberately weak probe: all 51 of its children are admin1s with
    # a blank population, so the house order collapses into node_id order and an
    # unranked children() would pass. These two parents have children with real,
    # varying populations, so only a genuinely ranked list satisfies them.
    for parent_id in (NORTH_AMERICA, SINGAPORE_COUNTRY):
        ranked = tax.children(parent_id)
        assert ranked, "probe must actually have children"
        populations = [node.population for node in ranked]
        assert populations == sorted(populations, reverse=True)
        assert ids(ranked) != sorted(ids(ranked)), (
            "probe must distinguish population order from node_id order"
        )


def test_two_loads_agree_node_for_node(tax: Taxonomy) -> None:
    other = Taxonomy.load(PLACES_CSV)
    assert tax.nodes == other.nodes
    for probe in (US_COUNTRY, SINGAPORE_COUNTRY, HK_COUNTRY):
        assert ids(tax.children(probe)) == ids(other.children(probe))
        assert ids(tax.cities_in(probe)) == ids(other.cities_in(probe))
    assert ids(tax.by_name(fold("victoria"))) == ids(other.by_name(fold("victoria")))
