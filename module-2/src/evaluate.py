"""Score a resolver against data/validation.csv.

The 82 validation rows are the only ground truth available, so every threshold and
rule in the pipeline is tuned here and then frozen. Run directly for a report:

    uv run python -m src.evaluate

Two of the 82 rows have a blank answer, so blanking is scored explicitly rather than
folded into overall accuracy: a resolver that never abstains gets those two wrong,
and one that abstains constantly wrecks its recall. Both failure modes are visible.
"""

from __future__ import annotations

import csv
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable

from src.taxonomy import Taxonomy
from src.types import Resolution

VALIDATION = Path("data/validation.csv")
PLACES = Path("data/places.csv")

#: A resolver takes the raw string and returns a Resolution.
Resolver = Callable[[str], Resolution]


@dataclass(frozen=True, slots=True)
class Case:
    raw_text: str
    gold_node_id: int | None
    gold_chain: str


def load_cases(path: Path | str = VALIDATION) -> list[Case]:
    with open(path, newline="", encoding="utf-8") as fh:
        return [
            Case(
                raw_text=row["raw_text"],
                gold_node_id=int(row["node_id"]) if row["node_id"] else None,
                gold_chain=row["chain_str"],
            )
            for row in csv.DictReader(fh)
        ]


@dataclass
class Report:
    total: int = 0
    correct: int = 0
    wrong: int = 0
    #: Resolver said blank and gold was blank.
    abstain_right: int = 0
    #: Resolver said blank but gold had an answer (over-cautious).
    abstain_wrong: int = 0
    #: Resolver answered but gold was blank (over-confident — the costly one).
    guessed_on_blank: int = 0
    #: Escalated: no decision made, left for a later layer.
    undecided: int = 0
    by_rule: Counter = None  # type: ignore[assignment]
    rule_correct: Counter = None  # type: ignore[assignment]
    failures: list[tuple[str, str, str, str]] = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        self.by_rule = Counter()
        self.rule_correct = Counter()
        self.failures = []

    @property
    def accuracy(self) -> float:
        return self.correct / self.total if self.total else 0.0

    def render(self, limit: int = 30) -> str:
        pct = f"{self.accuracy:.1%}"
        lines = [
            f"validation: {self.correct}/{self.total} exact  ({pct})",
            f"  wrong answer      {self.wrong}",
            f"  undecided         {self.undecided}   (escalated to a later layer)",
            f"  abstained, right  {self.abstain_right}",
            f"  abstained, wrong  {self.abstain_wrong}   (gold had an answer)",
            f"  guessed on blank  {self.guessed_on_blank}   (gold was blank)",
            "",
            "per-rule accuracy (correct / fired):",
        ]
        for rule, fired in self.by_rule.most_common():
            ok = self.rule_correct[rule]
            lines.append(f"  {rule:<28} {ok:>3}/{fired:<3} {ok / fired:>6.1%}")
        if self.failures:
            lines += ["", f"failures (showing {min(limit, len(self.failures))} of {len(self.failures)}):"]
            for raw, got, want, rule in self.failures[:limit]:
                lines.append(f"  {raw!r}")
                lines.append(f"      got  {got}")
                lines.append(f"      want {want}   [{rule}]")
        return "\n".join(lines)


def evaluate(
    resolver: Resolver,
    taxonomy: Taxonomy,
    cases: Iterable[Case] | None = None,
) -> Report:
    """Run ``resolver`` over the validation set and tabulate outcomes."""
    cases = list(cases) if cases is not None else load_cases()
    report = Report()

    for case in cases:
        report.total += 1
        result = resolver(case.raw_text)
        report.by_rule[result.rule] += 1

        def chain(node_id: int | None) -> str:
            return taxonomy.get(node_id).chain_str if node_id is not None else "(blank)"

        if not result.decided:
            report.undecided += 1
            report.failures.append(
                (case.raw_text, "(undecided)", chain(case.gold_node_id), result.rule)
            )
            continue

        if result.node_id == case.gold_node_id:
            report.correct += 1
            report.rule_correct[result.rule] += 1
            if case.gold_node_id is None:
                report.abstain_right += 1
            continue

        if result.node_id is None:
            report.abstain_wrong += 1
        elif case.gold_node_id is None:
            report.guessed_on_blank += 1
        else:
            report.wrong += 1
        report.failures.append(
            (case.raw_text, chain(result.node_id), chain(case.gold_node_id), result.rule)
        )

    return report


def main() -> None:  # pragma: no cover - manual entry point
    from src.deterministic import build_resolver

    taxonomy = Taxonomy.load(PLACES)
    report = evaluate(build_resolver(taxonomy), taxonomy)
    print(report.render())


if __name__ == "__main__":  # pragma: no cover
    main()
