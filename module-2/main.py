"""Map every location string in data/test.csv to a node in data/places.csv.

    uv run python main.py

Reads data/places.csv and data/test.csv, writes output.csv to the repo root, and
prints a self-evaluation against data/validation.csv.

The run always finishes. Every layer below the deterministic one degrades to "no
answer for this row" rather than raising: no network, an expired API key, a missing
or corrupt cache, and a rate-limited provider all cost accuracy, never completion.
With the committed caches present the whole run is offline and takes seconds.
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

from src import writer
from src.embedder import Embedder
from src.evaluate import evaluate
from src.llm import LLMAdjudicator
from src.resolver import Pipeline
from src.taxonomy import Taxonomy

ROOT = Path(__file__).parent
PLACES = ROOT / "data/places.csv"
TEST = ROOT / "data/test.csv"
VALIDATION = ROOT / "data/validation.csv"
OUTPUT = ROOT / "output.csv"
CACHE = ROOT / "cache"


def read_inputs(path: Path) -> list[str]:
    with open(path, newline="", encoding="utf-8") as fh:
        return [row["raw_text"] for row in csv.DictReader(fh)]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offline", action="store_true",
                        help="skip all network use; rely on the committed caches")
    parser.add_argument("--no-eval", action="store_true",
                        help="skip the validation self-check")
    args = parser.parse_args(argv)

    started = time.monotonic()
    for required in (PLACES, TEST):
        if not required.exists():
            print(f"error: {required} is missing", file=sys.stderr)
            return 1

    print(f"loading taxonomy from {PLACES.name} ...", flush=True)
    taxonomy = Taxonomy.load(PLACES)
    print(f"  {len(taxonomy.nodes):,} nodes")

    # Both of these construct cheaply and only fail lazily, so a missing model or a
    # dead provider cannot stop us getting to the deterministic answers.
    embedder = Embedder(taxonomy, cache_dir=CACHE, places_csv=PLACES)
    adjudicator = LLMAdjudicator(cache_path=CACHE / "llm_cache.jsonl", offline=args.offline)

    print("checking retrieval layer (may download the model on first run) ...", flush=True)
    if embedder.available:
        print("  embeddings ready")
    else:
        print(f"  embeddings unavailable, continuing without them: {embedder.reason}")

    if not adjudicator.providers and not args.offline:
        # Not fatal: cached responses cover every prompt in the shipped input set, so
        # the run still reproduces output.csv. Only an uncached prompt needs a key.
        print("  no API key set (copy .env.example to .env, or export NVIDIA_API_KEY);")
        print("    cached responses will be replayed, uncached prompts resolve to blank")

    inputs = read_inputs(TEST)
    print(f"resolving {len(inputs)} rows ...", flush=True)
    pipeline = Pipeline(taxonomy, retriever=embedder, adjudicator=adjudicator)
    answers = [pipeline.resolve(raw).node_id for raw in inputs]

    adjudicator.flush()
    rows = writer.rows_for(inputs, answers, taxonomy)
    written = writer.write(OUTPUT, rows, expected_count=len(inputs))

    resolved = sum(1 for a in answers if a is not None)
    print(f"\nwrote {OUTPUT.name}: {written} rows, "
          f"{resolved} resolved, {written - resolved} blank")
    print(f"  {pipeline.stats.render()}")
    print(f"  {adjudicator.stats.render()}")

    if not args.no_eval and VALIDATION.exists():
        report = evaluate(pipeline.resolve, taxonomy)
        print(f"\nself-check on {VALIDATION.name}:")
        print("  " + report.render(limit=5).replace("\n", "\n  "))

    print(f"\ndone in {time.monotonic() - started:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
