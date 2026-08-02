"""Tests for src.normalize -- the fold/variants foundation layer.

Fully offline. The data-backed tests read data/places.csv once and skip if it is absent.
"""

from __future__ import annotations

import ast
import csv
import unicodedata
from collections import defaultdict
from pathlib import Path

import pytest

from src.normalize import fold, variants

REPO_ROOT = Path(__file__).resolve().parents[1]
PLACES_CSV = REPO_ROOT / "data" / "places.csv"


# --- fold: the contract ----------------------------------------------------------------


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("İstanbul", "istanbul"),
        ("Köln", "koln"),
        ("São Paulo", "sao paulo"),
        ("Timişoara", "timisoara"),
        ("Saint-Denis", "saint denis"),
    ],
)
def test_fold_matches_the_interface_contract(raw: str, expected: str) -> None:
    assert fold(raw) == expected


# --- fold: Turkish (trap 5) ------------------------------------------------------------


def test_turkish_dotted_capital_i_does_not_leave_a_combining_dot() -> None:
    """str.lower()/casefold() map İ to "i" + U+0307; the pre-map must beat them to it."""
    assert "̇" in "İ".casefold()  # the hazard this guards against, pinned
    assert fold("İstanbul") == "istanbul"
    assert "̇" not in fold("İstanbul")
    assert fold("İstanbul") == fold("Istanbul") == fold("istanbul")


def test_turkish_dotless_i_folds_to_plain_i() -> None:
    """NFKD leaves ı alone and casefold("ı") is still "ı", so it needs an explicit rule."""
    assert unicodedata.normalize("NFKD", "ı") == "ı"
    assert fold("Diyarbakır") == "diyarbakir"
    assert fold("İzmir Province") == "izmir province"


# --- fold: diacritics and letters NFKD cannot decompose --------------------------------


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("Zürich", "zurich"),
        ("Málaga", "malaga"),
        ("Córdoba", "cordoba"),
        ("Ålands skärgård", "alands skargard"),  # å DOES decompose under NFKD
        ("Bogotá", "bogota"),
    ],
)
def test_combining_marks_are_dropped(raw: str, expected: str) -> None:
    assert fold(raw) == expected


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("Tromsø", "tromso"),  # ø  U+00F8, atomic
        ("Østfold", "ostfold"),  # Ø  U+00D8
        ("Łódź", "lodz"),  # ł  U+0142
        ("Đà Lạt", "da lat"),  # Đ  U+0110
        ("Ðà Lạt", "da lat"),  # Ð  U+00D0, the other encoding of the same name
        ("Hafnarfjörður", "hafnarfjordur"),  # ð  U+00F0
        ("Ħal Għargħur", "hal gharghur"),  # ħ  U+0127
        ("Lənkəran", "lenkeran"),  # ə  U+0259
        ("Xankǝndi", "xankendi"),  # ǝ  U+01DD
        ("Næstved", "naestved"),  # æ  U+00E6
        ("Marcq-en-Barœul", "marcq en baroeul"),  # œ  U+0153
        ("Weißenfels", "weissenfels"),  # ß, handled by casefold
    ],
)
def test_atomic_latin_letters_are_transliterated(raw: str, expected: str) -> None:
    """NFKD returns these unchanged, so each needs an explicit rewrite."""
    assert fold(raw) == expected


def test_nfkd_really_does_not_decompose_the_atomic_letters() -> None:
    """Pin the assumption the rewrite table exists for, rather than trusting it."""
    for char in "øØłŁđĐðÐħĦəƏǝœŒæÆß":
        assert unicodedata.normalize("NFKD", char) == char, char
    assert unicodedata.normalize("NFKD", "å") != "å"  # the counter-example


# --- fold: punctuation -----------------------------------------------------------------


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("Saint-Denis", "saint denis"),  # hyphen
        ("Seongnam-si", "seongnam si"),
        ("St. Louis", "st louis"),  # period
        ("Bogota D.C.", "bogota d c"),
        ("Zürich (Kreis 11) / Seebach", "zurich kreis 11 seebach"),  # parens + slash
        ("Federation of B&H", "federation of b h"),  # ampersand
        ("Bangka–Belitung Islands", "bangka belitung islands"),  # en dash U+2013
        ("Mianzhu, Deyang, Sichuan", "mianzhu deyang sichuan"),  # comma (trap 3)
        ("Bonaire, Saint Eustatius and Saba ", "bonaire saint eustatius and saba"),
        ("  New   York\tCity \n", "new york city"),  # whitespace runs and ends
    ],
)
def test_punctuation_collapses_to_single_spaces(raw: str, expected: str) -> None:
    assert fold(raw) == expected


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("N’Djaména", "ndjamena"),  # U+2019
        ("Ta‘izz", "taizz"),  # U+2018, Arabic ayn
        ("ʻEwa Beach", "ewa beach"),  # U+02BB, Hawaiian okina
        ("Smithʼs", "smiths"),  # U+02BC
        ("Saint John's", "saint johns"),  # ASCII apostrophe
        ("Giv`at H̱ananya", "givat hananya"),  # backtick
    ],
)
def test_apostrophes_are_deleted_not_spaced(raw: str, expected: str) -> None:
    """Apostrophes sit inside a word: "Taizz", not "ta izz", is what people type."""
    assert fold(raw) == expected


def test_modifier_letter_apostrophes_would_otherwise_survive_isalnum() -> None:
    """U+02BB/U+02BC are category Lm, so the punctuation pass alone would keep them."""
    assert "ʻ".isalnum() and "ʼ".isalnum()
    assert fold("ʻEwa") == "ewa"


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("Zu­rich", "zurich"),  # SOFT HYPHEN
        ("New​York", "newyork"),  # ZERO WIDTH SPACE
        ("Ko‍ln", "koln"),  # ZERO WIDTH JOINER
        ("Tel‌Aviv", "telaviv"),  # ZERO WIDTH NON-JOINER
        ("﻿Paris", "paris"),  # BOM, from a mis-decoded file
        ("‎Beirut", "beirut"),  # LEFT-TO-RIGHT MARK
    ],
)
def test_zero_width_format_characters_are_deleted_not_spaced(
    raw: str, expected: str
) -> None:
    """Cf characters are invisible and word-internal, so spacing them matches nothing.

    Pasted free text carries these routinely. "Zu<SOFT HYPHEN>rich" has to reach
    fold("Zürich") == "zurich"; folding it to "zu rich" would reach no node at all.
    """
    assert fold(raw) == expected


def test_whitespace_controls_are_still_separators() -> None:
    """Tab and newline are category Cc, not Cf -- the Cf rule must not swallow them."""
    assert unicodedata.category("\t") == "Cc" and unicodedata.category("­") == "Cf"
    assert fold("New\tYork") == "new york"
    assert fold("New\nYork") == "new york"


def test_digits_and_non_latin_scripts_survive() -> None:
    """Postcodes and CJK aliases are resolved by later layers, so fold must keep them."""
    assert fold("75012 Paris") == "75012 paris"
    assert fold("Madison, WI 53713") == "madison wi 53713"
    assert fold("北京") == "北京"  # the CITY_ALIASES key for Beijing


def test_fold_of_only_punctuation_is_empty() -> None:
    assert fold(", , ") == ""
    assert fold("") == ""


# --- fold: idempotence -----------------------------------------------------------------


@pytest.mark.parametrize(
    "raw",
    [
        "İstanbul",
        "Diyarbakır",
        "Zürich (Kreis 11) / Seebach",
        "N’Djaména",
        "Ærøskøbing",
        "Ǿ",  # NFKD yields "Ø" + U+0301, so the rewrite must run again afterwards
        "ŉ",  # NFKD yields U+02BC + "n"
        "Ǝ",  # casefolds to "ǝ", which is itself a rewritten character
        "",
        ", , ",
    ],
)
def test_fold_is_idempotent(raw: str) -> None:
    once = fold(raw)
    assert fold(once) == once


def test_fold_is_idempotent_for_every_assigned_codepoint() -> None:
    """Exhaustive sweep -- fold is public API and must not leak an unfolded key."""
    unassigned = {"Cn", "Cs", "Co"}
    offenders = [
        hex(cp)
        for cp in range(0x110000)
        if unicodedata.category(chr(cp)) not in unassigned
        and fold(fold(chr(cp))) != fold(chr(cp))
    ]
    assert offenders == []


def test_fold_output_is_alnum_tokens_joined_by_single_spaces() -> None:
    for raw in ["  Zürich (Kreis 11) / Seebach  ", "St.-Petersburg", "N’Djaména"]:
        folded = fold(raw)
        assert folded == " ".join(folded.split())
        assert all(ch.isalnum() for ch in folded.replace(" ", ""))


# --- variants --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "raw",
    ["Paris", "Luebeck", "Seongnam-si", "Saint Louis", "St. Louis", "", ", , ", "北京"],
)
def test_variants_always_yields_fold_first(raw: str) -> None:
    assert variants(raw)[0] == fold(raw)


@pytest.mark.parametrize(
    "raw", ["Paris", "Luebeck", "Seongnam-si", "Muenchen", "St. Petersburg"]
)
def test_variants_are_deduped_and_deterministic(raw: str) -> None:
    first = variants(raw)
    assert first == variants(raw)  # no dict/set iteration order leaking through
    assert len(first) == len(set(first))
    assert "" not in first[1:]
    assert len(first) <= 4  # "capped at a handful"


def test_german_transliteration_variant_reaches_the_umlaut_spelling() -> None:
    assert fold("Lübeck") == "lubeck"
    assert "lubeck" in variants("Luebeck")
    assert "munchen" in variants("Muenchen")
    assert fold("München") == "munchen"
    assert "koln" in variants("Koeln")
    assert "gottingen" in variants("Goettingen")


def test_german_variant_leaves_romance_ue_after_q_alone() -> None:
    """"ue" after "q" is Albuquerque/Queens orthography, never a German umlaut."""
    assert all("albuqurqu" not in v for v in variants("Albuquerque"))


def test_korean_and_japanese_city_suffix_is_stripped() -> None:
    """The taxonomy carries "-si" on some Korean cities (Seongnam-si) but not others."""
    assert variants("Seongnam-si") == ["seongnam si", "seongnam"]
    assert variants("Nara-shi") == ["nara shi", "nara"]
    assert variants("Suwon-si")[-1] == "suwon"
    # fold() first is what keeps an exact "-shi" node winning over the bare form.
    assert variants("Nara-shi")[0] == "nara shi"


def test_admin1_do_suffix_is_not_stripped() -> None:
    """"-do" is the province marker and is carried by the taxonomy (Gyeonggi-do)."""
    assert variants("Gyeonggi-do") == ["gyeonggi do"]


def test_saint_abbreviation_is_swapped_both_ways() -> None:
    """Node 34137 is "St. Louis" but node 3142 is "Saint Louis"."""
    assert variants("Saint Louis") == ["saint louis", "st louis"]
    assert variants("St. Louis") == ["st louis", "saint louis"]
    assert variants("Sault Ste. Marie")[-1] == "sault sainte marie"


def test_saint_swap_does_not_fire_inside_a_word() -> None:
    """Token-level, so "East" and "Stuttgart" are untouched."""
    assert variants("East Stuttgart") == ["east stuttgart"]


# --- module hygiene --------------------------------------------------------------------


def test_normalize_imports_the_stdlib_and_nothing_else() -> None:
    """Every other module imports this one, so it must not import any of them back."""
    source = (REPO_ROOT / "src" / "normalize.py").read_text(encoding="utf-8")
    imported: list[str] = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            imported += [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            # A relative import is by definition a project import.
            imported.append("." * node.level + (node.module or ""))
    assert sorted(imported) == ["__future__", "re", "unicodedata"]


# --- data-backed checks against the real taxonomy --------------------------------------


@pytest.fixture(scope="module")
def place_names() -> list[str]:
    if not PLACES_CSV.exists():
        pytest.skip(f"{PLACES_CSV} not present")
    with PLACES_CSV.open(newline="", encoding="utf-8") as handle:
        return [row["name"] for row in csv.DictReader(handle)]


def test_every_real_node_name_folds_to_something_non_empty(
    place_names: list[str],
) -> None:
    """An empty key would collapse unrelated nodes onto one index entry."""
    assert [name for name in place_names if fold(name) == ""] == []


def test_fold_is_idempotent_over_the_whole_taxonomy(place_names: list[str]) -> None:
    assert [name for name in place_names if fold(fold(name)) != fold(name)] == []


def test_fold_merges_accent_only_spelling_differences(place_names: list[str]) -> None:
    """Trap 7: the same place is stored accented in one node and plain in another."""
    by_folded: dict[str, set[str]] = defaultdict(set)
    for name in place_names:
        by_folded[fold(name)].add(name)
    assert {"Alamo", "Álamo"} <= by_folded["alamo"]
    assert {"Aliaga", "Aliağa"} <= by_folded["aliaga"]


def test_folding_does_not_explode_the_name_space(place_names: list[str]) -> None:
    """A regression guard: fold should merge spellings, not flatten the taxonomy.

    Measured on the shipped places.csv: 37,993 names -> 34,956 distinct folded keys.
    """
    assert len(place_names) == 37993
    assert len(set(map(fold, place_names))) > 34000
