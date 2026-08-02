"""Rule cascade that turns a :class:`~src.types.Parsed` string into a decision.

The parser tags pieces and attaches every reading; this module chooses between them.
It implements the eight rules read off ``data/validation.csv`` as one ordered walk:

1. **Leftmost resolvable locality wins.** Segments are tried left to right and the
   first one that survives its context gate is the answer. Everything to its right is
   only ever a *filter*. This is why ``Iselin, Newark, USA`` is Iselin and
   ``Shanghai, VA - Other, USA`` is Virginia — Shanghai does not survive a US context,
   so the walk moves on to ``VA``.
2. **Roll up instead of blanking.** Roll-up is not a separate rule here: it falls out
   of rule 1, because ``Styria`` in ``Sankt Martin im Sulmtal, Styria`` and ``DNK`` in
   ``Vinding, DNK - Other, DNK`` are simply the next segments in the walk.
3. **Sub-city units with no lexical match are not guessed.** They are ``unknown``
   segments, contribute nothing, and the walk continues.
4. **Within-country homonyms resolve by population** (``Taxonomy.rank``).
5. **Bare cross-country homonyms escalate.** ``decided=False`` with ranked candidates.
6. **Level priority** via :meth:`_Resolver._collapse_levels`.
7. **Two-letter collisions** are already ordered by the parser; the context filter and
   the US-ZIP bias pick between the readings.
8. **Codes map by table**, never by similarity — the parser owns that.

This layer is deliberately cautious and **never abstains**. It either commits to a
node or hands the row on with ``decided=False``; deciding that a row is genuinely
blank needs a calibrated policy over the escalated set, which is a later layer's job.
The two blank rows in the validation set (``Hyderabad``, ``Liverpool``) therefore come
back as escalations, not as abstentions — that is the intended outcome, not a bug.
"""

from __future__ import annotations

from typing import Callable, Iterable

from src import aliases as A
from src.normalize import fold
from src.parser import parse
from src.taxonomy import LEVELS, Taxonomy
from src.types import (
    SIGNAL_FR_POSTAL,
    SIGNAL_US_ZIP,
    Parsed,
    Resolution,
    Segment,
)

__all__ = ["build_resolver", "FR_DEPARTMENTS"]

#: Segment kinds whose ``node_ids`` are ordered by *reading priority* (the curated
#: rule-7 order), not by level+population. They are never re-ranked.
CODE_KINDS: frozenset[str] = frozenset({"iso2", "iso3", "state_abbr", "region"})
#: Segment kinds whose ``node_ids`` are ordered most-specific-level first, ranked
#: inside each level.
NAME_KINDS: frozenset[str] = frozenset({"city", "admin1", "country", "continent"})
#: Every kind that can carry an answer.
LOCALITY_KINDS: frozenset[str] = CODE_KINDS | NAME_KINDS


# --------------------------------------------------------------------------------
# French departments
# --------------------------------------------------------------------------------

#: Metropolitan department number -> the ``admin1`` name that contains it, spelled as
#: ``data/places.csv`` spells it (which is a mix of the 2016 regions and their
#: predecessors: "Rhône-Alpes" not "Auvergne-Rhône-Alpes", "Bourgogne" not
#: "Bourgogne-Franche-Comté"). Needed because the taxonomy has no department tier, so
#: ``Wissous (91)`` — a town far below the population cutoff — can only be answered by
#: rolling 91 up to Île-de-France, which is what the answer key does.
#:
#: Written as region -> department list and inverted at import: 13 lines instead of 96,
#: and a typo shows up as a duplicate key rather than as a silent mis-mapping.
_FR_REGION_DEPTS: dict[str, str] = {
    "Île-de-France": "75 77 78 91 92 93 94 95",
    "Centre-Val de Loire": "18 28 36 37 41 45",
    "Bourgogne": "21 25 39 58 70 71 89 90",
    "Normandy": "14 27 50 61 76",
    "Hauts-de-France": "02 59 60 62 80",
    "Grand Est": "08 10 51 52 54 55 57 67 68 88",
    "Pays de la Loire": "44 49 53 72 85",
    "Brittany": "22 29 35 56",
    "New Aquitaine": "16 17 19 23 24 33 40 47 64 79 86 87",
    "Occitanie": "09 11 12 30 31 32 34 46 48 65 66 81 82",
    "Rhône-Alpes": "01 03 07 15 26 38 42 43 63 69 73 74",
    "Provence-Alpes-Côte d'Azur": "04 05 06 13 83 84",
    "Corsica": "20 2A 2B",
}


def _invert_departments(table: dict[str, str]) -> dict[str, str]:
    """department code -> region name, rejecting a code claimed by two regions."""
    out: dict[str, str] = {}
    for region, codes in table.items():
        for code in codes.split():
            if code in out:
                raise ValueError(f"department {code} claimed by {out[code]} and {region}")
            out[code] = region
    return out


#: department code -> admin1 name. Codes are upper-cased ("2A"), zero-padded ("09").
FR_DEPARTMENTS: dict[str, str] = _invert_departments(_FR_REGION_DEPTS)


def _department_key(raw: str | None) -> str | None:
    """Normalise a department number the parser found into a ``FR_DEPARTMENTS`` key."""
    if not raw:
        return None
    key = raw.strip().upper()
    return key.zfill(2) if key.isdigit() else key


# --------------------------------------------------------------------------------
# Alias-ambiguity detection
# --------------------------------------------------------------------------------


def _code_tokens() -> frozenset[str]:
    """Every abbreviation the alias tables know, folded."""
    tokens: set[str] = set()
    for table in (
        A.ISO2_TO_COUNTRY,
        A.ISO3_TO_COUNTRY,
        A.NONSTANDARD_COUNTRY_CODES,
        A.US_STATE_ABBR,
        A.CA_PROVINCE_ABBR,
        A.AU_STATE_ABBR,
    ):
        tokens.update(fold(key) for key in table)
    return frozenset(tokens)


def _qualified_alias_bases() -> frozenset[str]:
    """Folded names that the alias table only ever disambiguates *with a code*.

    ``CITY_ALIASES`` carries ``Manhattan, NY``, ``Washington DC`` and ``Montreal QC``
    but no bare ``Manhattan``/``Washington``/``Montreal`` entry. That is the table
    telling us those bare tokens are ambiguous: "Manhattan" alone matches only
    Manhattan, *Kansas* in this taxonomy while the intended referent is the New York
    borough. Such a bare token is escalated rather than committed.

    Derived from the tables, so adding an alias keeps this in step automatically.
    """
    codes = _code_tokens()
    bases: set[str] = set()
    for key in A.CITY_ALIASES:
        head, _, tail = key.rpartition(" ")
        if head and tail in codes and head not in A.CITY_ALIASES:
            bases.add(head)
    return frozenset(bases)


#: {"manhattan", "washington", "montreal"} for the shipped tables.
QUALIFIED_ALIAS_BASES: frozenset[str] = _qualified_alias_bases()


def _is_alias(folded: str) -> bool:
    """True when a curated table names this string outright.

    An alias is an editorial statement that one specific place is meant, so it is
    allowed to settle a cross-country homonym that a bare name may not: ``SF`` is San
    Francisco, California and ``Londres`` is London, England, while a bare
    ``Liverpool`` stays undecided.
    """
    return (
        folded in A.CITY_ALIASES
        or folded in A.COUNTRY_ALIASES
        or folded in A.ADMIN1_ALIASES
        or folded in A.REGION_TERMS
    )


# --------------------------------------------------------------------------------
# Context constraints
# --------------------------------------------------------------------------------

#: A constraint is a node the answer is expected to sit inside, plus how much it is
#: trusted. ``hard`` constraints come from segments that name a region outright
#: (a country, an admin1, a continent, a code) and can veto a candidate. ``soft``
#: constraints are inferred from a context *city* — "Boston" in
#: ``Lexington, Boston, USA`` means Massachusetts — and only ever narrow.


class _Constraints:
    """The hard and soft containment constraints implied by a run of segments."""

    __slots__ = ("hard", "soft", "soft_countries")

    def __init__(self, hard: list[int], soft: list[int], soft_countries: set[int]):
        self.hard = hard
        self.soft = soft
        self.soft_countries = soft_countries


class _Resolver:
    """Callable that resolves one raw string. Built once per taxonomy."""

    def __init__(self, taxonomy: Taxonomy) -> None:
        self.taxonomy = taxonomy
        self._closure: dict[int, frozenset[int]] = {}
        self._united_states = self._country_id("United States")
        self._france = self._country_id("France")
        self._fr_regions = self._french_regions()

    # ---------------------------------------------------------------- lookups

    def _country_id(self, name: str) -> int | None:
        found = self.taxonomy.by_name(fold(name), "country")
        return found[0].node_id if found else None

    def _french_regions(self) -> dict[str, int]:
        """department code -> the node_id of its French admin1.

        Resolved against the taxonomy at construction time and pinned to France, so a
        region name that stops matching becomes a missing key rather than a node in
        some other country that happens to share the name.
        """
        out: dict[str, int] = {}
        for code, region in FR_DEPARTMENTS.items():
            for node in self.taxonomy.by_name(fold(region), "admin1"):
                country = self.taxonomy.country_of(node.node_id)
                if country is not None and country.node_id == self._france:
                    out[code] = node.node_id
                    break
        return out

    def _closure_of(self, node_id: int) -> frozenset[int]:
        """``{node_id}`` plus every ancestor id — the set of things containing it."""
        cached = self._closure.get(node_id)
        if cached is None:
            cached = frozenset(
                [node_id] + [a.node_id for a in self.taxonomy.ancestors(node_id)]
            )
            self._closure[node_id] = cached
        return cached

    def _contains(self, container_id: int, node_id: int) -> bool:
        return container_id in self._closure_of(node_id)

    def _depth(self, node_id: int) -> int:
        return LEVELS.index(self.taxonomy.get(node_id).level)

    def _country_of_id(self, node_id: int) -> int | None:
        country = self.taxonomy.country_of(node_id)
        return country.node_id if country is not None else None

    # ------------------------------------------------------------ constraints

    def _constraints(
        self,
        segments: Iterable[Segment],
        signals: frozenset[str],
        own: Iterable[int] = (),
    ) -> _Constraints:
        """Turn the segments to the right of the candidate into containment tests.

        Only trailing segments are consulted. Rule 1 of the answer key says trailing
        segments *filter*; leading ones do not, which is the difference between
        ``Independencia, Lima`` (Independencia is a district of Lima, so ``Lima`` wins
        with no help from its left neighbour) and ``Lexington, Boston, USA``.

        ``own`` is the candidate list of the segment being resolved, and every node in
        it is excluded from the constraints. A trailing segment that merely repeats the
        current one is Workday's city/region duplication, not evidence: in
        ``Southampton, Southampton, United Kingdom, Europe`` the second Southampton
        offers the Bermudan *parish* as a container for itself, and without this
        exclusion that self-match outranks the country and wins.
        """
        excluded = frozenset(own)
        hard: list[int] = []
        soft: list[int] = []
        soft_countries: set[int] = set()
        for segment in segments:
            if segment.kind not in LOCALITY_KINDS:
                continue
            for node_id in segment.node_ids:
                if node_id in excluded:
                    continue
                node = self.taxonomy.get(node_id)
                if node.level != "city":
                    if node_id not in hard:
                        hard.append(node_id)
                    continue
                # A context city constrains its region, not itself: nothing is
                # inside a city in this taxonomy.
                region = self.taxonomy.admin1_of(node_id) or self.taxonomy.country_of(node_id)
                if region is not None and region.node_id not in soft:
                    soft.append(region.node_id)
                country = self._country_of_id(node_id)
                if country is not None:
                    soft_countries.add(country)
        # A French postcode pins the country even when no segment names France, which
        # is what makes "75008 Paris 8e" the Paris in Île-de-France, not the one in Texas.
        if SIGNAL_FR_POSTAL in signals and self._france is not None:
            if self._france not in hard and self._france not in excluded:
                hard.append(self._france)
        return _Constraints(hard, soft, soft_countries)

    # ------------------------------------------------------------- candidate gate

    def _apply_hard(self, ids: list[int], hard: list[int]) -> list[int]:
        """Keep candidates inside some hard constraint, most specific constraint first.

        A candidate reachable only through the country survives when nothing matches
        the named admin1 — ``Fredericton, Ontario, Canada`` is Fredericton in New
        Brunswick, because the province is wrong but the country is not. A candidate
        inside no constraint at all is dropped, which is what moves the walk past
        ``Shanghai`` in ``Shanghai, VA - Other, USA``.
        """
        scored: list[tuple[int, int]] = []
        for node_id in ids:
            depths = [self._depth(h) for h in hard if self._contains(h, node_id)]
            if depths:
                scored.append((node_id, max(depths)))
        if not scored:
            return []
        best = max(depth for _, depth in scored)
        return [node_id for node_id, depth in scored if depth == best]

    def _apply_soft(self, ids: list[int], constraints: _Constraints) -> list[int] | None:
        """Narrow by the regions the context *cities* imply. ``None`` means "give up".

        Soft narrowing is skipped rather than enforced when it would empty the set:
        ``Suzhou, Shanghai, CHN`` is the Jiangsu Suzhou even though Shanghai says
        otherwise, because the country still holds.

        The one case where a soft constraint is fatal is a string with no hard evidence
        at all whose candidates share no *country* with the context — that is the
        signature of a sub-city unit, so ``Independencia`` in ``Independencia, Lima``
        steps aside and lets ``Lima`` answer.
        """
        if not constraints.soft:
            return ids
        inside = [i for i in ids if any(self._contains(s, i) for s in constraints.soft)]
        if inside:
            return inside
        if constraints.hard:
            return ids
        coherent = [i for i in ids if self._country_of_id(i) in constraints.soft_countries]
        return coherent or None

    def _apply_us_zip(self, ids: list[int], kind: str, signals: frozenset[str]) -> list[int]:
        """A five-digit ZIP forces the US reading of an ambiguous abbreviation.

        Only code segments are touched: ``IL`` in ``Itasca, IL 60143`` is Illinois, not
        Israel. A name never needs this — the ZIP says which country, not which word.
        """
        if SIGNAL_US_ZIP not in signals or kind not in CODE_KINDS:
            return ids
        if self._united_states is None:
            return ids
        american = [i for i in ids if self._contains(self._united_states, i)]
        return american or ids

    # ------------------------------------------------------------- level priority

    def _collapse_levels(self, ids: list[int], folded: str) -> list[int]:
        """Choose one tier when a name matches at several.

        The deeper reading wins when the node's own chain corroborates the name — a
        city inside a same-named country or region. That is the city-state rule
        (``Hong Kong`` -> the city, ``Singapore`` -> the city) and the ``X, X`` rule
        (``Mexico City``, ``São Paulo``, ``Sofia`` inside Sofia-Capital).

        Otherwise the coarser reading is the referent: a city called ``Oregon`` sitting
        in *Ohio* is a coincidence, not the state, and a village called ``Asia`` in the
        Philippines is not the continent's more granular form. A continent ancestor
        never corroborates anything for this reason.
        """
        levels = {self.taxonomy.get(i).level for i in ids}
        if len(levels) < 2:
            return ids
        deepest = self.taxonomy.get(ids[0]).level
        deep = [i for i in ids if self.taxonomy.get(i).level == deepest]
        rest = [i for i in ids if self.taxonomy.get(i).level != deepest]
        if self._deeper_is_corroborated(deep, rest, folded):
            return deep
        return rest

    def _deeper_is_corroborated(self, deep: list[int], rest: list[int], folded: str) -> bool:
        # Only a *city* is corroborated by a same-named parent — rule 6 says the
        # city-state reading is "the deepest same-name node, i.e. the CITY". An admin1
        # that merely repeats its country's name is not the more granular reading of
        # that country: bare "Taiwan" is the country, not the province inside it.
        for node_id in deep:
            if self.taxonomy.get(node_id).level != "city":
                break
            for ancestor in self.taxonomy.ancestors(node_id):
                if ancestor.level == "continent":
                    continue
                name = fold(ancestor.name)
                if name == folded or name.startswith(folded + " "):
                    return True
        # No same-named parent, but the deeper node is the only one actually *called*
        # this: "England" is an admin1 node in its own right, while the country behind
        # it is only reachable through an alias.
        deep_exact = any(fold(self.taxonomy.get(i).name) == folded for i in deep)
        rest_exact = any(fold(self.taxonomy.get(i).name) == folded for i in rest)
        return deep_exact and not rest_exact

    # ---------------------------------------------------------------- decision

    def _pick(self, ids: list[int], kind: str) -> int:
        """The winner of a surviving candidate list.

        Code segments keep the parser's curated reading order (rule 7); names are
        re-ranked, which is rule 4 — the biggest of several same-country homonyms.
        """
        if kind in CODE_KINDS:
            return ids[0]
        return self.taxonomy.rank(self.taxonomy.get(i) for i in ids)[0].node_id

    def _countries(self, ids: list[int]) -> set[int]:
        """Distinct countries spanned, ignoring continents (they span everything)."""
        return {
            country
            for i in ids
            if self.taxonomy.get(i).level != "continent"
            for country in (self._country_of_id(i),)
            if country is not None
        }

    def _rule_name(self, node_id: int, skipped: bool, narrowed: bool) -> str:
        level = self.taxonomy.get(node_id).level
        if skipped and level != "city":
            return f"rollup_{level}"
        if narrowed:
            return "chain_align"
        return f"leftmost_{level}"

    def _resolve_segment(
        self,
        segment: Segment,
        constraints: _Constraints,
        signals: frozenset[str],
        bare: bool,
        skipped: bool,
    ) -> Resolution | None:
        """Decide, escalate, or return ``None`` to let the walk move one segment right."""
        ids = list(segment.node_ids)
        if not ids:
            return None
        started_with = len(ids)

        ids = self._apply_us_zip(ids, segment.kind, signals)
        if constraints.hard:
            ids = self._apply_hard(ids, constraints.hard)
            if not ids:
                return None
        softened = self._apply_soft(ids, constraints)
        if softened is None:
            return None
        ids = softened
        narrowed = len(ids) < started_with

        # A bare token the alias table only ever writes down *with* a qualifier is
        # ambiguous by construction, however unique its lexical match looks.
        if bare and segment.folded in QUALIFIED_ALIAS_BASES:
            return Resolution(
                decided=False,
                candidates=tuple(ids),
                rule="escalate_qualified_alias",
                reason=f"{segment.folded!r} is only disambiguated with a code in the alias table",
            )

        if len(ids) == 1:
            if narrowed and segment.kind in CODE_KINDS:
                return self._commit(ids[0], "two_letter")
            return self._commit(ids[0], self._rule_name(ids[0], skipped, narrowed))

        if segment.kind in CODE_KINDS:
            return self._commit(self._pick(ids, segment.kind), "two_letter")

        if len(self._countries(ids)) > 1:
            if _is_alias(segment.folded):
                # The parser's order is editorial here, not statistical: it puts the
                # aliased place first even when a code reading outweighs it. "LA" is
                # Los Angeles (3.9M) ahead of Laos (7.1M), so re-ranking would undo
                # exactly the judgement the alias table was written to record.
                return self._commit(ids[0], "alias_exact")
            if bare:
                return Resolution(
                    decided=False,
                    candidates=tuple(ids),
                    rule="escalate_homonym",
                    reason="bare name shared by several countries",
                )
            if skipped:
                # We are rolling up past a locality the taxonomy does not carry, so this
                # segment names a CONTAINER for it, not a peer — and a city cannot
                # contain a town. Prefer the container reading. Without this, rank()
                # decides on population, admin1 nodes have none, and every "Town, State"
                # row where the town is below the cutoff lands on a same-named foreign
                # city: "Eagle, Colorado" -> a 22k Brazilian Colorado over the US state,
                # "Warrenton, Virginia" -> Virginia, South Africa.
                containers = [
                    i
                    for i in ids
                    if self.taxonomy.get(i).level in ("admin1", "country", "continent")
                ]
                if containers:
                    winner = self._pick(containers, segment.kind)
                    level = self.taxonomy.get(winner).level
                    return self._commit(winner, f"rollup_{level}")
            return self._commit(self._pick(ids, segment.kind), "homonym_global")

        collapsed = self._collapse_levels(ids, segment.folded)
        if len(collapsed) < len(ids):
            winner = self._pick(collapsed, segment.kind)
            # "city_state" is the deeper reading winning (Hong Kong, Mexico City);
            # "level_priority" is the coarser one winning (Wyoming, Taiwan, Asia).
            deeper = self.taxonomy.get(winner).level == self.taxonomy.get(ids[0]).level
            return self._commit(winner, "city_state" if deeper else "level_priority")
        return self._commit(self._pick(collapsed, segment.kind), "homonym_population")

    def _commit(self, node_id: int, rule: str) -> Resolution:
        return Resolution(
            node_id=node_id,
            decided=True,
            candidates=(node_id,),
            rule=rule,
            reason=self.taxonomy.get(node_id).chain_str,
        )

    # ------------------------------------------------------------------- entry

    def __call__(self, raw: str) -> Resolution:
        parsed = parse(raw, self.taxonomy)
        return self.resolve_parsed(parsed)

    def resolve_parsed(self, parsed: Parsed) -> Resolution:
        segments = parsed.segments
        bare = len(segments) == 1 and segments[0].text.strip() == parsed.raw.strip()
        skipped = False
        for index, segment in enumerate(segments):
            if segment.kind not in LOCALITY_KINDS or not segment.node_ids:
                # An "unknown" piece to the left is a locality we could not name — a
                # below-cutoff town or a neighbourhood. Passing it makes whatever
                # answers next a roll-up, and the rule label should say so.
                skipped = skipped or segment.kind == "unknown"
                continue
            constraints = self._constraints(
                segments[index + 1 :], parsed.signals, segment.node_ids
            )
            outcome = self._resolve_segment(
                segment, constraints, parsed.signals, bare, skipped
            )
            if outcome is not None:
                return outcome
            skipped = True
        return self._fallback(parsed)

    def _fallback(self, parsed: Parsed) -> Resolution:
        """Nothing lexical survived. A postcode still pins a region; otherwise escalate.

        ``Wissous (91)`` has no node — the town is far below the population cutoff — but
        department 91 is Île-de-France, and the answer key rolls up rather than blanking.
        """
        key = _department_key(parsed.fr_department)
        if SIGNAL_FR_POSTAL in parsed.signals and key in self._fr_regions:
            return self._commit(self._fr_regions[key], "rollup_fr_dept")
        if SIGNAL_FR_POSTAL in parsed.signals and self._france is not None:
            return self._commit(self._france, "rollup_country")
        return Resolution(
            decided=False,
            rule="escalate_unmatched",
            reason="no segment resolved to a node",
        )


def build_resolver(taxonomy: Taxonomy) -> Callable[[str], Resolution]:
    """Return the deterministic resolver bound to ``taxonomy``.

    ``src.evaluate.main`` imports this name; keeping the taxonomy in a closure means the
    ancestor closures and the France/US pins are computed once per corpus, not per row.
    """
    return _Resolver(taxonomy)
