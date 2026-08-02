"""Canonical string folding, shared by every layer of the resolver.

``fold`` is the one normalization applied to *both* sides of a name comparison: to
every node name when the taxonomy index is built, and to every query segment before
lookup. Two strings match when their folds are equal, so whatever ``fold`` discards
(case, accents, punctuation) stops mattering everywhere at once -- and whatever it
keeps has to survive on both sides.

``variants`` sits on top of it: a short, capped list of query-side respellings to try
when the plain fold misses.

Standard library only, and no project imports -- every other module imports this one.
"""

from __future__ import annotations

import re
import unicodedata

__all__ = ["fold", "variants"]


# --- characters NFKD and casefold cannot handle on their own ---------------------------
#
# Entries land here for one of two reasons.
#
# 1. Turkish dotted/dotless i. "İ".casefold() is "i" + U+0307 COMBINING DOT ABOVE and
#    "ı".casefold() is still "ı", so without this pre-map fold("İstanbul") would not
#    equal fold("Istanbul"), and none of the 110 node names containing "ı" would be
#    reachable from an ASCII query.
#
# 2. Latin letters that NFKD does *not* decompose, because they are atomic codepoints
#    rather than base + combining mark. Verified directly: normalize("NFKD", c) returns
#    c unchanged for every character below. Each one is attested in data/places.csv
#    (counts are node names containing it), so without an explicit rule the plain-ASCII
#    spelling a user types could never reach the node.
#      å is deliberately NOT here: NFKD *does* split it into "a" + U+030A.
#      ß needs no entry either: casefold maps it to "ss" on its own ("Weißenfels").
_CHARACTER_REWRITES: dict[str, str] = {
    # Turkish (trap 5)
    "İ": "i",
    "ı": "i",
    # stroke letters -- Tønder (27), Østfold (1), Wołomin (64), Đà Lạt (33), Inđija (3)
    "ø": "o",
    "Ø": "o",
    "ł": "l",
    "Ł": "l",
    "đ": "d",
    "Đ": "d",
    # Maltese h-stroke -- Ħamrun (5 upper / 8 lower)
    "ħ": "h",
    "Ħ": "h",
    # Icelandic / Faroese eth -- Hafnarfjörður, Suðuroy (3 lower / 2 upper)
    "ð": "d",
    "Ð": "d",
    # Azerbaijani schwa, in both of its encodings -- Lənkəran (3), Xankǝndi (6)
    "ə": "e",
    "Ə": "e",
    "ǝ": "e",
    # ligatures -- Marcq-en-Barœul (3), Næstved (4)
    "œ": "oe",
    "Œ": "oe",
    "æ": "ae",
    "Æ": "ae",
    # Icelandic thorn: not attested in places.csv, kept as query-side insurance only.
    "þ": "th",
    "Þ": "th",
}

# Apostrophe-family marks are DELETED rather than turned into spaces, unlike every other
# punctuation character. They sit *inside* a word, not between two words: "Ta‘izz" ->
# "taizz" and "Saint John's" -> "saint johns" are the spellings people actually type,
# while "ta izz" and "saint john s" are not. Over 540 node names carry one: Arabic
# ayn/hamza transliterations (U+2018/U+2019), the Hawaiian ʻokina (U+02BB) and English
# possessives. U+02BB and U+02BC are Unicode category Lm, i.e. str.isalnum() is True for
# them, so they would survive the punctuation pass below if they were not dropped here.
_DELETED_MARKS = "'`‘’ʻʼ"

_REWRITE_TABLE = str.maketrans(
    {**_CHARACTER_REWRITES, **{mark: "" for mark in _DELETED_MARKS}}
)


def _rewrite(text: str) -> str:
    """Apply the character rewrites and drop the apostrophe family."""
    return text.translate(_REWRITE_TABLE)


def fold(s: str) -> str:
    """Return the canonical comparison key for a place name or query segment.

    Pipeline: rewrite the characters NFKD cannot handle (Turkish i, stroke letters,
    ligatures) and drop apostrophes; NFKD; drop combining marks; casefold; rewrite once
    more, because the previous two steps can emit a character the first pass never saw;
    drop zero-width format characters and replace every other remaining non-alphanumeric
    character with a space; collapse runs of whitespace and strip the ends.

    Digits and non-Latin scripts are preserved -- "75012 Paris" and "北京" keep their
    content, because postcodes and CJK aliases are resolved by later layers.

    ``fold`` is idempotent: ``fold(fold(x)) == fold(x)``.

        >>> fold("İstanbul"), fold("Köln"), fold("Saint-Denis")
        ('istanbul', 'koln', 'saint denis')
    """
    decomposed = unicodedata.normalize("NFKD", _rewrite(s))
    # Category "M*" is Mn/Mc/Me -- every combining mark NFKD just split off, plus the
    # handful of marks (U+0304, U+0307, U+0327 ...) that sit in places.csv already.
    unmarked = "".join(
        c for c in decomposed if not unicodedata.category(c).startswith("M")
    )
    # Second rewrite pass, and the reason fold is idempotent. Both NFKD and casefold can
    # *produce* a character the first pass never saw: "Ǿ" (U+01FE) decomposes to
    # "Ø" + U+0301, "ŉ" (U+0149) to U+02BC + "n", and "Ǝ" (U+018E) casefolds to "ǝ".
    # Running the rewrite last -- after casefold, so upper and lower forms are already
    # unified -- closes all three cases at once. None of those codepoints occur in
    # places.csv, but fold is public API and must never leak an unfolded key.
    lowered = _rewrite(unmarked.casefold())
    # Format characters (category Cf) are DELETED rather than spaced, for the same
    # reason as the apostrophe family: they sit *inside* a word. They are zero-width
    # and invisible -- soft hyphen, zero-width space/joiner/non-joiner, BOM, the
    # bidi marks -- and free-text location strings pasted out of a web page or a
    # mis-decoded file carry them routinely. Spacing them would split "Zu<U+00AD>rich"
    # into "zu rich", which matches nothing. Whitespace controls such as "\t" and "\n"
    # are category Cc, not Cf, so they still become spaces on the next line.
    chars: list[str] = []
    for char in lowered:
        if char.isalnum():
            chars.append(char)
        elif unicodedata.category(char) != "Cf":
            chars.append(" ")
    # str.split() with no argument collapses whitespace runs and strips both ends.
    return " ".join("".join(chars).split())


# --- query-side respellings ------------------------------------------------------------

# "ue" preceded by "q" is Romance orthography ("albuquerque", "queens"), never a German
# umlaut, so it is left alone.
_UE_NOT_AFTER_Q = re.compile(r"(?<!q)ue")

# Longest first, so "-shi" is not mistaken for a bare "-si".
_CITY_SUFFIX_TOKENS = (" shi", " si")

_SAINT_TOKEN_SWAPS = {"st": "saint", "saint": "st", "ste": "sainte", "sainte": "ste"}


def _german_umlaut_respelling(folded: str) -> str:
    """Contract an ASCII German transliteration: "luebeck" -> "lubeck".

    fold("Lübeck") is "lubeck" because NFKD strips the diaeresis, so a query spelled
    "Luebeck" only lines up once ue/oe/ae are contracted the same way.
    """
    contracted = _UE_NOT_AFTER_Q.sub("u", folded)
    return contracted.replace("oe", "o").replace("ae", "a")


def _city_suffix_stripped(folded: str) -> str:
    """Drop a trailing Korean "-si" or Japanese "-shi" city marker.

    fold has already turned the hyphen into a space, so the marker is a trailing token
    here. The taxonomy is inconsistent about carrying it -- Seongnam-si and Nara-shi
    keep the suffix while Suwon, Ulsan and Daegu do not -- so a query written "Suwon-si"
    needs the bare form. fold(s) is still tried first, which is what keeps "Nara-shi"
    resolving to the node actually named "Nara-shi" instead of a bare "Nara".
    """
    for suffix in _CITY_SUFFIX_TOKENS:
        if folded.endswith(suffix):
            return folded[: -len(suffix)]
    return folded


def _saint_respelling(folded: str) -> str:
    """Swap abbreviated and spelled-out saint tokens: "st louis" <-> "saint louis".

    The taxonomy uses both conventions, occasionally for the same real place: node
    34137 is "St. Louis" but node 3142 is "Saint Louis"; 33743 is "St. Petersburg" and
    29994 "Saint Petersburg". A query written the other way round would otherwise miss.
    """
    tokens = folded.split()
    return " ".join(_SAINT_TOKEN_SWAPS.get(token, token) for token in tokens)


def variants(s: str) -> list[str]:
    """Return the spelling variants of ``s`` to try, ``fold(s)`` always first.

    The list is deduplicated, capped at a handful, and in a fixed order that does not
    depend on any dict or set iteration: fold, German umlaut contraction, Korean/Japanese
    suffix strip, saint respelling. Callers should try them in order and stop at the
    first hit, so the exact fold always wins over an approximation.

    Element 0 is ``fold(s)`` even when that is the empty string; generated variants are
    dropped when empty or already present.

        >>> variants("Luebeck")
        ['luebeck', 'lubeck']
    """
    base = fold(s)
    generated = [
        _german_umlaut_respelling(base),
        _city_suffix_stripped(base),
        _saint_respelling(base),
    ]

    out = [base]
    for candidate in generated:
        if candidate and candidate not in out:
            out.append(candidate)
    return out
