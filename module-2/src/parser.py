"""Decompose one free-text location string into tagged :class:`Segment` s.

The parser **decides nothing**. It answers three questions and stops:

* what are the pieces of this string, left to right?
* what shape is the string (street address, US ZIP, French postcode, remote filler)?
* for each piece, what could it denote — as a ranked candidate list, with every
  reading kept, not just the winner?

Picking between the readings is :mod:`src.deterministic`'s job, because that is where
the answer-key rules live ("leftmost resolvable locality wins", "roll up rather than
blank", "prefer the US state on a two-letter collision"). Keeping the two apart means a
change to a tie-break never silently changes how a string is *split*.

Design notes that are load-bearing
----------------------------------

**Everything is lazy.** A piece is looked up whole first; only if that misses is it
taken apart. The taxonomy contains names that any eager splitter would destroy —
``Tharaka - Nithi`` (spaced hyphen), ``Zürich (Kreis 11) / Seebach`` (parens *and* a
slash), ``Bonaire, Saint Eustatius and Saba`` (a comma inside a name), ``Lyon 02`` and
``Sector 2`` (trailing digits), ``Metro`` in Indonesia. Lazy decomposition keeps all of
them reachable while still splitting ``TX - Other``, ``Bengaluru / Bangalore``,
``Remote (US)`` and ``Praha 9``.

**Codes are matched on the raw upper-case token only.** :func:`normalize.variants`
contracts German ``ue -> u``, which turns ``UAE`` into ``ua`` — and ``UA`` is Ukraine.
``Dubai, UAE`` is a real row, so a code never goes through ``variants``; see
:func:`_code_token`.

**Candidates are grouped by level, most specific first, ranked inside each group.**
``Segment.kind`` is therefore always the level of ``node_ids[0]`` for the four level
kinds (city/admin1/country/continent). A segment that is both a city and an admin1
("Zurich", "Hong Kong", "Florida") is tagged with the *more specific* kind and still
carries the coarser reading, so the deterministic layer can apply the bare-name level
priority (rule 6) without re-querying the taxonomy.

**Determinism.** Every multi-node list is routed through :meth:`Taxonomy.rank`, tables
are read by key, and nothing iterates a set or a dict to produce output.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from src import aliases as A
from src.normalize import fold, variants
from src.taxonomy import Node, Taxonomy
from src.types import (
    SIGNAL_FR_POSTAL,
    SIGNAL_REMOTE,
    SIGNAL_STREET,
    SIGNAL_US_ZIP,
    SIGNAL_WORKDAY_OTHER,
    Parsed,
    Segment,
)

__all__ = ["parse"]

#: Level kinds ordered most specific -> least. Drives both candidate order and the
#: choice of ``Segment.kind`` when one string matches several tiers.
_LEVEL_ORDER: tuple[str, ...] = ("city", "admin1", "country", "continent")

#: Recursion cap for :func:`_tag_piece`. Each decomposition strictly shortens its
#: parts, so real inputs bottom out in two or three levels; this only guards against a
#: pathological string.
_MAX_DEPTH = 6


# --------------------------------------------------------------------------------
# Shape patterns
# --------------------------------------------------------------------------------

#: Job-posting filler. These are stripped from the head and tail of a piece, not
#: matched whole, so "Hybrid - London or Remote" reduces to "London" in one pass.
#: None of them is a node name in places.csv (checked), except "metro" — which is a
#: city in Indonesia and therefore lives in the *lazy* rewrites further down instead.
_REMOTE_WORDS: tuple[str, ...] = (
    "work from home",
    "working from home",
    "work from anywhere",
    "home office",
    "remote",
    "hybrid",
    "onsite",
    "on site",
    "wfh",
    "virtual",
    "telecommute",
    "distributed",
    "anywhere",
    "hq",
)
#: Punctuation or conjunction gluing filler to the real place: "HQ: Austin",
#: "San Francisco/Remote", "London or Remote", "Remote - EU".
_JOINER = r"(?:[-–—:;/|,]|\bor\b|\band\b)"
_REMOTE_ALT = "|".join(w.replace(" ", r"[\s-]+") for w in _REMOTE_WORDS)
_REMOTE_LEAD = re.compile(rf"^\s*(?:{_REMOTE_ALT})\b\s*{_JOINER}?\s*", re.IGNORECASE)
_REMOTE_TRAIL = re.compile(
    rf"\s*{_JOINER}?\s*\b(?:{_REMOTE_ALT})\s*$", re.IGNORECASE
)

#: Street-type words. Only consulted when the piece *starts* with a house number, so
#: "St" cannot mistake Saint-anything and "Way"/"Place" cannot eat a town name.
_STREET_WORDS: tuple[str, ...] = (
    "street", "st", "avenue", "ave", "road", "rd", "boulevard", "blvd", "lane", "ln",
    "drive", "dr", "way", "suite", "ste", "floor", "fl", "broadway", "place", "pl",
    "court", "ct", "terrace", "highway", "hwy", "parkway", "pkwy", "square", "sq",
    "circle", "cir", "trail", "route", "rte", "unit", "apt",
)
#: ``^\d+\s`` (not ``^\d``) so "6th of October City" — a real node — is not an address.
_STREET_RE = re.compile(
    rf"^\d+\s+.*\b(?:{'|'.join(_STREET_WORDS)})\b", re.IGNORECASE
)

#: "Madison, WI 53713" / "Sun City, AZ 85351" -> state abbreviation + ZIP.
_US_STATE_ZIP = re.compile(r"^(?P<head>.*?)\b(?P<st>[A-Z]{2})\s+(?P<zip>\d{5}(?:-\d{4})?)\s*$")
#: A ZIP hanging off the end with no state in front of it.
_TRAILING_ZIP = re.compile(r"^(?P<head>.*?)[\s,]+(?P<zip>\d{5}(?:-\d{4})?)\s*$")
_BARE_ZIP = re.compile(r"^\d{5}(?:-\d{4})?$")
#: "75012 Paris", "69100 Villeurbanne". A *leading* five-digit block is French in this
#: corpus; a US ZIP always trails. (German postcodes lead too — none occur here, and
#: mis-reading one only costs a department number, never a segment.)
_LEADING_FR_POSTAL = re.compile(r"^(?P<zip>\d{5})\s+(?P<rest>\S.*)$")
#: "Paris (75)", "Wissous (91)" — a bare department number in parentheses.
_FR_DEPT_PAREN = re.compile(r"\(\s*(?P<dept>2[AB]|\d{2,3})\s*\)\s*$", re.IGNORECASE)

#: Lazy rewrites, tried only after a whole-piece lookup misses.
_DASH_SPLIT = re.compile(r"\s+[-–—]\s+")
_SLASH_SPLIT = re.compile(r"\s*/\s*")
_PAREN_SPLIT = re.compile(r"[()]")
_GREATER = re.compile(
    r"^\s*(?:greater|metro(?:politan)?)\s+(?P<core>.+?)"
    r"(?:\s+(?:metro(?:politan)?\s+)?(?:area|region|metro(?:politan)?))?\s*$",
    re.IGNORECASE,
)
_AREA_SUFFIX = re.compile(
    r"^\s*(?P<core>.+?)\s+(?:metro(?:politan)?\s+)?(?:area|region|metro(?:politan)?)\s*$",
    re.IGNORECASE,
)
#: "Paris 8e", "Praha 9", "Koraalrood 12" — an arrondissement/house number tail.
_TRAILING_NUM = re.compile(
    r"^(?P<core>.*\S)\s+\d{1,4}\s*(?:e|er|eme|ere|st|nd|rd|th)?\s*$", re.IGNORECASE
)
#: "HQ: Austin TX" -> "Austin" + "TX". Upper-case only, so a lower-case word ending is
#: never mistaken for a code.
_TRAILING_CODE = re.compile(r"^(?P<head>.*\S)\s+(?P<code>[A-Z]{2,3})\s*$")


# --------------------------------------------------------------------------------
# Lookup helpers
# --------------------------------------------------------------------------------


@dataclass(slots=True)
class _Ctx:
    """Mutable per-call state: the taxonomy plus the signals found so far."""

    taxonomy: Taxonomy
    signals: set[str] = field(default_factory=set)
    fr_department: str | None = None

    def snapshot(self) -> tuple[frozenset[str], str | None]:
        return frozenset(self.signals), self.fr_department

    def restore(self, snap: tuple[frozenset[str], str | None]) -> None:
        self.signals = set(snap[0])
        self.fr_department = snap[1]


def _code_token(text: str) -> str | None:
    """The raw upper-case token of ``text``, or None if it is not code-shaped.

    A code must already be upper case in the input: ``AUS`` is Australia but ``Aus``
    is not, and requiring the case stops a lower-case word ("or", "in", "la") from
    being read as an abbreviation. The token is never folded and never passed through
    :func:`normalize.variants` — that is the ``UAE -> ua -> Ukraine`` trap.
    """
    stripped = text.strip()
    if not stripped or len(stripped) > 3:
        return None
    if stripped != stripped.upper():
        return None
    return stripped


def _admin1_in(taxonomy: Taxonomy, name: str, country: str) -> list[Node]:
    """Admin1 nodes called ``name`` that sit inside ``country``, in house order.

    Needed because the abbreviation tables are not injective against the taxonomy:
    ``FL -> Florida`` matches admin1s in Puerto Rico, the United States *and* Uruguay,
    ``MT -> Montana`` matches Bulgaria's too, and ``VIC -> Victoria`` matches Malta's.
    """
    wanted = fold(country)
    out = []
    for node in taxonomy.by_name(fold(name), "admin1"):
        parent_country = taxonomy.country_of(node.node_id)
        if parent_country is not None and fold(parent_country.name) == wanted:
            out.append(node)
    return taxonomy.rank(out)


def _country_named(taxonomy: Taxonomy, name: str) -> list[Node]:
    return taxonomy.by_name(fold(name), "country")


def _dedup(node_ids: list[int]) -> tuple[int, ...]:
    """Order-preserving de-duplication (a node can be reached by several routes)."""
    seen: set[int] = set()
    out: list[int] = []
    for node_id in node_ids:
        if node_id not in seen:
            seen.add(node_id)
            out.append(node_id)
    return tuple(out)


def _by_level(taxonomy: Taxonomy, nodes: list[Node]) -> tuple[str | None, tuple[int, ...]]:
    """Group nodes by level, most specific first, ranking inside each group.

    Returns ``(kind, node_ids)`` where ``kind`` is the level of the first candidate —
    the invariant the docstring promises: ``taxonomy.get(ids[0]).level == kind``.
    """
    ordered: list[int] = []
    kind: str | None = None
    for level in _LEVEL_ORDER:
        group = taxonomy.rank([n for n in nodes if n.level == level])
        if group and kind is None:
            kind = level
        ordered.extend(n.node_id for n in group)
    return kind, _dedup(ordered)


def _is_code(token: str) -> bool:
    """True when the raw upper-case token appears in any abbreviation table."""
    return (
        token in A.NONSTANDARD_COUNTRY_CODES
        or token in A.ISO2_TO_COUNTRY
        or token in A.ISO3_TO_COUNTRY
        or token in A.US_STATE_ABBR
        or token in A.CA_PROVINCE_ABBR
        or token in A.AU_STATE_ABBR
    )


def _sub_national(taxonomy: Taxonomy, token: str) -> list[Node]:
    """Canadian then Australian readings of a two/three letter token, if any."""
    out: list[Node] = []
    if token in A.CA_PROVINCE_ABBR:
        out.extend(_admin1_in(taxonomy, A.CA_PROVINCE_ABBR[token], "Canada"))
    if token in A.AU_STATE_ABBR:
        out.extend(_admin1_in(taxonomy, A.AU_STATE_ABBR[token], "Australia"))
    return out


def _code_segment(text: str, token: str, taxonomy: Taxonomy) -> Segment | None:
    """Tag a raw upper-case token against the abbreviation tables.

    Unlike a name match, ``node_ids`` here is ordered by *reading priority*, not by
    level: rule 7 of the answer key says a two-letter string that is both a US state
    and an ISO2 country ("DE", "CA", "LA" — 26 of them) is read as the state first in
    this Workday-shaped, US-heavy corpus, with the country kept as the alternative.
    Both readings are attached; the caller tells them apart with ``Node.level``.

    The six Canadian/Australian abbreviations that collide with an ISO2 code
    (NL, NU, PE, SA, SK, YT) go the other way — the country leads, because outside a
    Canadian context "NL" is the Netherlands far more often than Newfoundland.
    """
    nodes: list[Node] = []
    kind: str | None = None

    if token in A.NONSTANDARD_COUNTRY_CODES:
        kind = "iso3" if len(token) == 3 else "iso2"
        nodes = _country_named(taxonomy, A.NONSTANDARD_COUNTRY_CODES[token])
    elif len(token) == 2 and token in A.US_STATE_ABBR:
        kind = "state_abbr"
        nodes = _admin1_in(taxonomy, A.US_STATE_ABBR[token], "United States")
        if token in A.ISO2_TO_COUNTRY:  # AMBIGUOUS_TWO_LETTER
            nodes.extend(_country_named(taxonomy, A.ISO2_TO_COUNTRY[token]))
        nodes.extend(_sub_national(taxonomy, token))
    elif len(token) == 2 and token in A.ISO2_TO_COUNTRY:
        kind = "iso2"
        nodes = _country_named(taxonomy, A.ISO2_TO_COUNTRY[token])
        nodes.extend(_sub_national(taxonomy, token))
    elif token in A.CA_PROVINCE_ABBR or token in A.AU_STATE_ABBR:
        kind = "state_abbr"
        nodes = _sub_national(taxonomy, token)
    elif token in A.ISO3_TO_COUNTRY:
        kind = "iso3"
        nodes = _country_named(taxonomy, A.ISO3_TO_COUNTRY[token])

    if kind is None or not nodes:
        return None
    return Segment(text, fold(text), kind, _dedup([n.node_id for n in nodes]))


def _name_segment(text: str, taxonomy: Taxonomy) -> Segment | None:
    """Tag a piece by name: region terms, alias tables, then the taxonomy index.

    Variants are tried in :func:`normalize.variants` order and the first spelling that
    hits anything wins, so an exact fold always beats a respelling. Within one
    spelling every table is consulted and the results merged, which is what makes
    "England" come out as ``admin1 England`` (a real node) with ``country United
    Kingdom`` (the alias target) kept behind it rather than one shadowing the other.
    """
    for spelling in variants(text):
        region = A.REGION_TERMS.get(spelling)
        if region is not None:
            level, target = region
            ids = tuple(n.node_id for n in taxonomy.by_name(fold(target), level))
            if ids:
                return Segment(text, fold(text), "region", ids)

        nodes: list[Node] = []
        city_alias = A.CITY_ALIASES.get(spelling)
        if city_alias is not None:
            nodes.extend(taxonomy.by_name(fold(city_alias), "city"))
        admin1_alias = A.ADMIN1_ALIASES.get(spelling)
        if admin1_alias is not None:
            nodes.extend(taxonomy.by_name(fold(admin1_alias), "admin1"))
        country_alias = A.COUNTRY_ALIASES.get(spelling)
        if country_alias is not None:
            nodes.extend(_country_named(taxonomy, country_alias))
        nodes.extend(taxonomy.by_name(spelling))

        kind, ids = _by_level(taxonomy, nodes)
        if kind is not None:
            return Segment(text, fold(text), kind, ids)
    return None


def _direct_tag(text: str, taxonomy: Taxonomy) -> Segment | None:
    """Tag ``text`` as a whole, codes first. None means "could not tag it"."""
    token = _code_token(text)
    code_seg = _code_segment(text, token, taxonomy) if token else None
    if code_seg is None:
        return _name_segment(text, taxonomy)

    # One curated exception to codes-win: "LA" is Louisiana and Laos, but it is also
    # the only CITY_ALIASES key that collides with a code table, and in this corpus a
    # bare "LA" is Los Angeles. The city leads; the code readings stay as fallbacks.
    folded = fold(text)
    city_alias = A.CITY_ALIASES.get(folded)
    if city_alias is not None:
        city_ids = [n.node_id for n in taxonomy.by_name(fold(city_alias), "city")]
        if city_ids:
            return Segment(
                text, folded, "city", _dedup(city_ids + list(code_seg.node_ids))
            )
    return code_seg


# --------------------------------------------------------------------------------
# Noise and shape stripping
# --------------------------------------------------------------------------------


def _strip_remote(text: str) -> tuple[str, bool]:
    """Remove job-posting filler from both ends. Returns (cleaned, anything_removed)."""
    removed = False
    for _ in range(4):
        candidate = _REMOTE_TRAIL.sub("", _REMOTE_LEAD.sub("", text))
        candidate = candidate.strip().strip("-–—:;/|,").strip()
        if candidate == text:
            break
        removed = True
        text = candidate
    return text, removed


def _zip_segment(code: str) -> Segment:
    return Segment(code, fold(code), "zip", ())


def _extract_postal(text: str, ctx: _Ctx, depth: int) -> list[Segment] | None:
    """Pull postal codes out of a piece, or return None if there are none.

    The four shapes, in the order they are tried:

    * ``Paris (75)`` / ``Wissous (91)`` — a bare French department in parentheses.
    * ``75012 Paris`` — a *leading* five-digit block, i.e. French.
    * ``NY 14150`` / ``Madison, WI 53713`` — a state abbreviation glued to a US ZIP.
      The state is re-emitted as its own segment, which is what turns "Tonawanda, NY
      14150" from a dead row into ``Tonawanda`` + ``NY``.
    * a trailing or bare ZIP with no state in front of it.
    """
    match = _FR_DEPT_PAREN.search(text)
    if match:
        ctx.signals.add(SIGNAL_FR_POSTAL)
        if ctx.fr_department is None:
            ctx.fr_department = match.group("dept")[:2]
        return _tag_piece(text[: match.start()], ctx, depth + 1)

    match = _LEADING_FR_POSTAL.match(text)
    if match:
        ctx.signals.add(SIGNAL_FR_POSTAL)
        if ctx.fr_department is None:
            ctx.fr_department = match.group("zip")[:2]
        return [_zip_segment(match.group("zip"))] + _tag_piece(
            match.group("rest"), ctx, depth + 1
        )

    match = _US_STATE_ZIP.match(text)
    if match and _is_code(match.group("st")):
        ctx.signals.add(SIGNAL_US_ZIP)
        out = _tag_piece(match.group("head"), ctx, depth + 1)
        out.extend(_tag_piece(match.group("st"), ctx, depth + 1))
        out.append(_zip_segment(match.group("zip")))
        return out

    match = _TRAILING_ZIP.match(text)
    if match:
        ctx.signals.add(SIGNAL_US_ZIP)
        out = _tag_piece(match.group("head"), ctx, depth + 1)
        out.append(_zip_segment(match.group("zip")))
        return out

    if _BARE_ZIP.match(text):
        ctx.signals.add(SIGNAL_US_ZIP)
        return [_zip_segment(text)]
    return None


def _decompositions(text: str):
    """Yield candidate re-splittings of a piece that failed a whole-string lookup.

    Order matters: separators first (they recover Workday's ``TX - Other`` and
    ``Bengaluru / Bangalore``), then the metro-area rewrites, then the trailing
    number, then a trailing bare code. Each is tried only because the whole piece
    already missed, which is what keeps ``Tharaka - Nithi``, ``Lyon 02`` and
    ``Zürich (Kreis 11) / Seebach`` intact.
    """
    for pattern in (_DASH_SPLIT, _SLASH_SPLIT):
        parts = [p.strip() for p in pattern.split(text)]
        parts = [p for p in parts if p]
        if len(parts) > 1:
            yield parts

    if "(" in text or ")" in text:
        parts = [p.strip() for p in _PAREN_SPLIT.split(text)]
        parts = [p for p in parts if p]
        if parts and parts != [text]:
            yield parts

    for pattern in (_GREATER, _AREA_SUFFIX, _TRAILING_NUM):
        match = pattern.match(text)
        if match:
            core = match.group("core").strip()
            if core and core != text:
                yield [core]

    match = _TRAILING_CODE.match(text)
    if match and _is_code(match.group("code")):
        yield [match.group("head").strip(), match.group("code")]


def _tag_piece(text: str, ctx: _Ctx, depth: int = 0) -> list[Segment]:
    """Turn one comma-delimited piece into zero or more segments."""
    text = text.strip().strip(",;").strip()
    if not text:
        return []

    text, was_remote = _strip_remote(text)
    if was_remote:
        ctx.signals.add(SIGNAL_REMOTE)
    if not text:
        return []

    # "- Other", "NA", "Regional": Workday filler, never Namibia. Dropped, but the
    # signal survives so the deterministic layer can see the string was truncated.
    # Matched case-insensitively (the filler is written "Other", not "OTHER"), which is
    # safe because none of the four is a node name at any casing.
    if text.strip().upper() in A.NOISE_CODES:
        ctx.signals.add(SIGNAL_WORKDAY_OTHER)
        return []

    if _STREET_RE.match(text):
        ctx.signals.add(SIGNAL_STREET)
        return []

    postal = _extract_postal(text, ctx, depth)
    if postal is not None:
        return postal

    segment = _direct_tag(text, ctx.taxonomy)
    if segment is not None:
        return [segment]

    if depth < _MAX_DEPTH:
        for parts in _decompositions(text):
            snapshot = ctx.snapshot()
            out: list[Segment] = []
            for part in parts:
                out.extend(_tag_piece(part, ctx, depth + 1))
            # Accept a decomposition only if it bought something: a tagged segment, or
            # a piece that turned out to be pure noise. Otherwise put the signals back
            # and try the next shape, so a rejected guess leaves no trace.
            if not out or any(s.kind != "unknown" for s in out):
                return out
            ctx.restore(snapshot)

    return [Segment(text, fold(text), "unknown", ())]


# --------------------------------------------------------------------------------
# Public entry point
# --------------------------------------------------------------------------------


def _merged_pair(left: Segment, right: Segment, taxonomy: Taxonomy) -> Segment | None:
    """Re-join two segments the comma split should not have separated.

    Two cases, both attested: a curated alias that spans the comma ("Manhattan, NY" ->
    New York City, "Montreal QC" -> Montreal), and the four taxonomy names that
    contain ", " themselves ("Bonaire, Saint Eustatius and Saba", "Misato, Saitama").
    Only an exact whole-name hit merges, so "Suzhou, Shanghai" stays two segments.
    """
    if left.kind == "zip" or right.kind == "zip":
        return None
    text = f"{left.text}, {right.text}"
    folded = fold(text)

    city_alias = A.CITY_ALIASES.get(folded)
    if city_alias is not None:
        ids = tuple(n.node_id for n in taxonomy.by_name(fold(city_alias), "city"))
        if ids:
            return Segment(text, folded, "city", ids)

    nodes = [n for n in taxonomy.by_name(folded) if "," in n.name]
    if nodes:
        kind, ids = _by_level(taxonomy, nodes)
        if kind is not None:
            return Segment(text, folded, kind, ids)
    return None


def _merge_alias_pairs(segments: list[Segment], taxonomy: Taxonomy) -> list[Segment]:
    out: list[Segment] = []
    index = 0
    while index < len(segments):
        if index + 1 < len(segments):
            merged = _merged_pair(segments[index], segments[index + 1], taxonomy)
            if merged is not None:
                out.append(merged)
                index += 2
                continue
        out.append(segments[index])
        index += 1
    return out


def parse(raw: str, taxonomy: Taxonomy) -> Parsed:
    """Decompose ``raw`` into ordered, tagged segments plus shape signals.

    Never raises on any input, including the empty string: an unrecognisable piece
    comes back as a ``kind="unknown"`` segment with no candidates, which is a normal
    outcome (below-cutoff towns and neighbourhoods land there and are handled by
    roll-up or by the LLM layer, not here).

        >>> parsed = parse("Tonawanda, NY 14150", taxonomy)   # doctest: +SKIP
        >>> [(s.text, s.kind) for s in parsed.segments]       # doctest: +SKIP
        [('Tonawanda', 'unknown'), ('NY', 'state_abbr'), ('14150', 'zip')]
    """
    ctx = _Ctx(taxonomy)
    segments: list[Segment] = []
    for piece in raw.split(","):
        segments.extend(_tag_piece(piece, ctx))
    segments = _merge_alias_pairs(segments, taxonomy)
    return Parsed(
        raw=raw,
        segments=tuple(segments),
        signals=frozenset(ctx.signals),
        fr_department=ctx.fr_department,
    )
