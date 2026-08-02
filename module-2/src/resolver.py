"""The full waterfall: deterministic rules, then retrieval, then LLM adjudication.

Layer responsibilities are deliberately narrow. Two boundaries are set by
measurement rather than intuition:

* **The embedding layer never decides.** Measured over validation, a *wrong* top-1 hit
  has a higher median cosine (0.539) than a *correct* one (0.518), and the two
  distributions overlap almost completely. Absolute similarity carries no usable
  confidence signal, so retrieval only nominates candidates.

* **The LLM never decides abstention.** On the labelled sample it resolved both
  rows marked unresolvable (``Liverpool``, ``Hyderabad``) while abstaining on six of
  middling ambiguity — close to inverted. Abstention is therefore decided by rule from
  population evidence, and the model is consulted only where retrieval lacks a lexical
  match: neighbourhoods, foreign administrative names, sub-city roll-ups.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, Sequence

from src.deterministic import build_resolver
from src.taxonomy import Node, Taxonomy
from src.types import Resolution

#: Population ratio at or below which a bare cross-country city homonym is left blank.
#:
#: The labelled sample contains exactly two such rows and both are unresolvable:
#: ``Hyderabad`` at 3.6x (India 6,993,262 / Pakistan 1,921,275) and ``Liverpool`` at
#: 18.0x (UK 496,770 / NSW 27,545). No bare cross-country homonym is resolved anywhere
#: in it, so 18.0x is a lower bound on the blanking region with no upper bound known.
#:
#: The 31 such rows in test.csv form a smooth continuum from 1.0x to 86.3x with no
#: natural gap, so any threshold is a judgement call rather than a discovered boundary.
#: 20.0 sits just above the proven-blank Liverpool case, which leaves the seven
#: overwhelming global referents (Paris 86x, Melbourne 63x, Sydney 52x, Santiago 45x,
#: Los Angeles 30x, Samara 23x, London 21x) resolvable and blanks the remaining 24.
#: This is the single weakest assumption in the pipeline.
DOMINANCE_THRESHOLD = 20.0

#: Candidates offered to the LLM. Measured recall over validation: @10 = 95.0%, and
#: @20 is *also* 95.0% — twenty candidates cost double and retrieve nothing extra.
LLM_CANDIDATE_K = 10


class _Retriever(Protocol):
    @property
    def available(self) -> bool: ...
    def candidates(self, query: str, k: int = ...) -> list[tuple[int, float]]: ...


class _Adjudicator(Protocol):
    @property
    def available(self) -> bool: ...
    def choose(self, raw_text: str, candidates: Sequence[tuple[int, str]]) -> int | None: ...


@dataclass
class PipelineStats:
    deterministic: int = 0
    level_priority: int = 0
    city_state: int = 0
    dominance_resolved: int = 0
    dominance_blank: int = 0
    llm_resolved: int = 0
    llm_blank: int = 0
    no_candidates_blank: int = 0

    def render(self) -> str:
        total = sum(vars(self).values())
        parts = [f"{k}={v}" for k, v in vars(self).items() if v]
        return f"pipeline ({total} rows): " + ", ".join(parts)


class Pipeline:
    """Resolve a raw location string to a node_id, or to a deliberate blank."""

    def __init__(
        self,
        taxonomy: Taxonomy,
        retriever: _Retriever | None = None,
        adjudicator: _Adjudicator | None = None,
        dominance_threshold: float = DOMINANCE_THRESHOLD,
    ) -> None:
        self.taxonomy = taxonomy
        self.retriever = retriever
        self.adjudicator = adjudicator
        self.dominance_threshold = dominance_threshold
        self._deterministic = build_resolver(taxonomy)
        self.stats = PipelineStats()

    # ------------------------------------------------------------- helpers

    def _countries(self, nodes: Sequence[Node]) -> set[int]:
        out = set()
        for node in nodes:
            country = self.taxonomy.country_of(node.node_id)
            if country is not None and node.level != "continent":
                out.add(country.node_id)
        return out

    def _weight(self, node: Node) -> int:
        """Comparable size for a node, including ones the data gives no population.

        ``admin1`` rows carry no population at all, so ordering them by it degrades to
        the node_id tie-break and picks whichever happens to have the lowest id — which
        made bare "Florida" resolve to a Puerto Rican admin1 with zero cities over the
        US state with 13.3M people in it. Summing descendant cities gives every level a
        comparable magnitude.
        """
        if node.population:
            return node.population
        return sum(c.population or 0 for c in self.taxonomy.cities_in(node.node_id))

    def _dominance(self, nodes: Sequence[Node]) -> float:
        """Population ratio of the top two candidates; inf when the runner-up is 0."""
        ranked = self.taxonomy.rank(nodes)
        pops = [n.population or 0 for n in ranked]
        if len(pops) < 2 or pops[1] == 0:
            return float("inf")
        return pops[0] / pops[1]

    def _ask_llm(self, raw: str, node_ids: Sequence[int]) -> int | None:
        """Ask the adjudicator to pick one of ``node_ids``, discarding any other answer.

        The membership check is what constrains the model to the candidate set. Without
        it an arbitrary id reaches the output, and an id outside the taxonomy raises
        from ``resolve()``.
        """
        if not (self.adjudicator and node_ids):
            return None
        try:
            # Deliberately not gated on ``available``: a cached answer is servable with
            # no provider configured at all, and short-circuiting here would discard
            # answers we already hold whenever a key is absent.
            pairs = [(i, self.taxonomy.get(i).chain_str) for i in node_ids]
            chosen = self.adjudicator.choose(raw, pairs)
        except Exception:
            # An optional layer failing costs one row, not the process.
            return None
        return chosen if chosen in set(node_ids) else None

    def _retrieve(self, raw: str, seed: Sequence[int] = ()) -> list[int]:
        """Merge deterministic candidates with embedding hits, preserving order."""
        merged = list(dict.fromkeys(seed))
        try:
            if self.retriever and self.retriever.available:
                for node_id, _score in self.retriever.candidates(raw, k=LLM_CANDIDATE_K):
                    if node_id not in merged:
                        merged.append(node_id)
        except Exception:
            pass  # retrieval is best-effort; the deterministic seed still stands
        return merged[:LLM_CANDIDATE_K]

    # ---------------------------------------------------------------- main

    def resolve(self, raw: str) -> Resolution:
        result = self._deterministic(raw)
        if result.decided:
            self.stats.deterministic += 1
            return result

        nodes = [self.taxonomy.get(i) for i in result.candidates]

        # A same-name coarser node makes this a level question rather than a
        # cross-country one: bare "Ontario" is the province, "Puerto Rico" the country.
        # Must precede the homonym policy, or "Moscow" blanks as if it were "Liverpool".
        # Rank every reading on one comparable scale before choosing a level. Sorting
        # coarse nodes among themselves by population cannot work — admin1 rows have
        # none — so a shared name alone must not win: bare "Manchester" is the English
        # city, not a Jamaican parish that happens to collide.
        best = max(nodes, key=lambda n: (self._weight(n), -n.node_id)) if nodes else None
        coarse = (
            [best] if best is not None and best.level in ("admin1", "country", "continent") else []
        )

        if coarse:
            # "X, X": a same-name city inside the winning region is the deeper reading
            # and takes it — Moscow, Madrid, San Juan, Utrecht, Praha, Wien.
            inside = [
                c
                for c in nodes
                if c.level == "city"
                and any(a.node_id == best.node_id for a in self.taxonomy.ancestors(c.node_id))
            ]
            if inside:
                winner = self.taxonomy.rank(inside)[0]
                self.stats.city_state += 1
                return Resolution(
                    node_id=winner.node_id,
                    decided=True,
                    candidates=(winner.node_id,),
                    rule="city_state",
                    reason=winner.chain_str,
                )
            winner = best
            self.stats.level_priority += 1
            return Resolution(
                node_id=winner.node_id,
                decided=True,
                candidates=(winner.node_id,),
                rule="level_priority",
                reason=winner.chain_str,
            )

        # Bare cross-country city homonym: the Liverpool/Hyderabad shape.
        if nodes and len(self._countries(nodes)) > 1:
            dominance = self._dominance(nodes)
            if dominance > self.dominance_threshold:
                winner = self.taxonomy.rank(nodes)[0]
                self.stats.dominance_resolved += 1
                return Resolution(
                    node_id=winner.node_id,
                    decided=True,
                    candidates=(winner.node_id,),
                    rule="dominance_resolved",
                    reason=f"{dominance:.1f}x population dominance",
                )
            self.stats.dominance_blank += 1
            return Resolution(
                node_id=None,
                decided=True,
                candidates=tuple(n.node_id for n in nodes),
                rule="dominance_blank",
                reason=f"cross-country homonym, only {dominance:.1f}x dominance",
            )

        # Everything else is a retrieval gap: no lexical match, or a sub-city unit the
        # taxonomy does not carry. This is where the LLM's world knowledge earns its
        # place, and its output is constrained to the candidates we hand it.
        candidates = self._retrieve(raw, seed=result.candidates)
        chosen = self._ask_llm(raw, candidates)
        if chosen is not None:
            self.stats.llm_resolved += 1
            return Resolution(
                node_id=chosen,
                decided=True,
                candidates=(chosen,),
                rule="llm_choice",
                reason=self.taxonomy.get(chosen).chain_str,
            )

        if candidates:
            self.stats.llm_blank += 1
            rule = "llm_none"
        else:
            self.stats.no_candidates_blank += 1
            rule = "no_candidates"
        return Resolution(
            node_id=None,
            decided=True,
            candidates=tuple(candidates),
            rule=rule,
            reason="no candidate the evidence supports",
        )

    __call__ = resolve
