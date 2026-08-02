"""Shared result types for the resolution pipeline.

Kept in their own module so ``parser``, ``deterministic``, the later embedding and
LLM layers, and ``evaluate`` all agree on one vocabulary without importing each
other.
"""

from __future__ import annotations

from dataclasses import dataclass, field

# Segment kinds, coarse -> fine. "unknown" means the parser could not tag it, which
# is not a failure: below-cutoff towns and neighbourhoods land here and are handled
# by roll-up or by the LLM layer.
SEGMENT_KINDS = (
    "continent",
    "country",
    "admin1",
    "city",
    "iso2",
    "iso3",
    "state_abbr",
    "zip",
    "region",
    "noise",
    "unknown",
)

# Signals the parser extracts from the shape of the string rather than its words.
SIGNAL_US_ZIP = "us_zip"          # a 5-digit ZIP -> the string is almost certainly US
SIGNAL_FR_POSTAL = "fr_postal"    # 75012 Paris / Paris (75) -> France, dept known
SIGNAL_REMOTE = "remote"          # "Remote", "Hybrid", "HQ:" noise was stripped
SIGNAL_WORKDAY_OTHER = "workday_other"  # "- Other" filler was stripped
SIGNAL_STREET = "street"          # a street address was stripped


@dataclass(frozen=True, slots=True)
class Segment:
    """One comma- or slash-delimited piece of the input, after noise removal."""

    text: str
    folded: str
    kind: str = "unknown"
    #: Candidate nodes this segment could denote, already ranked. Empty for
    #: noise/zip/unknown segments.
    node_ids: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        if self.kind not in SEGMENT_KINDS:
            raise ValueError(f"unknown segment kind {self.kind!r}")


@dataclass(frozen=True, slots=True)
class Parsed:
    """A raw input string decomposed into tagged segments plus shape signals."""

    raw: str
    segments: tuple[Segment, ...] = ()
    signals: frozenset[str] = field(default_factory=frozenset)
    #: French department number when SIGNAL_FR_POSTAL is present ("75" -> Paris).
    fr_department: str | None = None

    def of_kind(self, *kinds: str) -> tuple[Segment, ...]:
        return tuple(s for s in self.segments if s.kind in kinds)


@dataclass(frozen=True, slots=True)
class Resolution:
    """The outcome of trying to resolve one input string.

    ``node_id`` is the answer when ``decided`` is True. When ``decided`` is False the
    row is escalated to a later layer and ``candidates`` carries what we retrieved so
    far, ranked. A blank answer is ``decided=True`` with ``node_id=None`` — that is an
    explicit abstention, not a failure to run.
    """

    node_id: int | None = None
    decided: bool = False
    candidates: tuple[int, ...] = ()
    #: Which rule produced this, for per-rule accuracy attribution in evaluate.py.
    rule: str = "none"
    reason: str = ""

    @property
    def is_abstention(self) -> bool:
        return self.decided and self.node_id is None
