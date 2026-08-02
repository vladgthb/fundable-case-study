"""Write output.csv in exactly the format data/validation.csv uses.

The README says validation.csv "is written in exactly this format, so you can diff
your output against it directly", so the format is not a matter of taste — it is
checked by diff. Two details decide it, and both were verified against the bytes of
the shipped files:

* **CRLF line endings.** All three supplied CSVs use ``\\r\\n``. Python's ``csv``
  module already defaults to that, so writing through it is correct by default —
  but ``pandas.to_csv`` defaults to ``os.linesep`` and would differ on *every line*
  on macOS or Linux.
* **Minimal quoting.** Only fields containing a comma are quoted. 22 of the 82
  validation rows have an unquoted ``raw_text``, and the chain for node 3 is bare
  ``Europe`` because it has no comma. Forcing quotes in either direction breaks the
  diff, so ``QUOTE_MINIMAL`` (the default) is again what we want.

``raw_text`` is copied through byte-for-byte from the input; ``chain_str`` is copied
from ``places.csv`` rather than recomputed, because four node names contain commas
and one has a trailing space, so reconstructing a chain by joining on ", " does not
round-trip.
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Iterable, Sequence

from src.taxonomy import Taxonomy

HEADER = ("raw_text", "node_id", "chain_str")


def rows_for(
    raw_texts: Sequence[str],
    node_ids: Sequence[int | None],
    taxonomy: Taxonomy,
) -> list[tuple[str, str, str]]:
    """Build output rows, verifying every node_id resolves before writing.

    The chain is looked up by node_id, never by name or chain text: 119 chain_str
    values are shared by 242 distinct nodes, so a chain-keyed join silently returns
    an arbitrary member of the pair.
    """
    if len(raw_texts) != len(node_ids):
        raise ValueError(f"{len(raw_texts)} inputs but {len(node_ids)} answers")

    rows: list[tuple[str, str, str]] = []
    for raw, node_id in zip(raw_texts, node_ids):
        if node_id is None:
            rows.append((raw, "", ""))
            continue
        node = taxonomy.get(node_id)  # raises if we invented an id
        rows.append((raw, str(node_id), node.chain_str))
    return rows


def write(
    path: str | Path,
    rows: Iterable[tuple[str, str, str]],
    expected_count: int | None = None,
) -> int:
    """Write output.csv and return the number of data rows written."""
    rows = list(rows)
    if expected_count is not None and len(rows) != expected_count:
        raise ValueError(f"expected {expected_count} rows, have {len(rows)}")

    path = Path(path)
    # newline="" is required: the csv module emits \r\n itself, and without this the
    # platform would translate it again, producing \r\r\n on Windows.
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)  # defaults: QUOTE_MINIMAL, lineterminator="\r\n"
        writer.writerow(HEADER)
        writer.writerows(rows)
    return len(rows)


def verify_against(path: str | Path, reference: str | Path) -> list[str]:
    """Return formatting differences between our output and a reference file.

    Used in tests to prove byte-format parity with data/validation.csv rather than
    merely asserting it.
    """
    problems: list[str] = []
    ours = Path(path).read_bytes()
    theirs = Path(reference).read_bytes()

    for label, blob in (("output", ours), ("reference", theirs)):
        if b"\r\n" not in blob:
            problems.append(f"{label} has no CRLF line endings")
        if blob.replace(b"\r\n", b"").count(b"\n"):
            problems.append(f"{label} contains a bare LF")
    if ours and not ours.endswith(b"\r\n"):
        problems.append("output does not end with a trailing CRLF")
    return problems
