"""Tests for src.writer — the module that produces the graded artifact.

These tests pin the *bytes*, not just the values. The README says validation.csv
"is written in exactly this format, so you can diff your output against it
directly", so a value-level test would pass while a diff-level submission fails.
Three things are therefore asserted on raw bytes throughout:

* CRLF line endings, with no bare LF anywhere and a trailing CRLF at EOF;
* minimal quoting — a field is quoted if and only if it contains ``,`` or ``"``;
* UTF-8, byte-for-byte pass-through of raw_text (trailing spaces included).

The headline test is `test_write_reproduces_validation_csv_byte_for_byte`: the
82 rows of data/validation.csv are read back out and re-written through
src.writer, and the resulting file must be identical to the shipped one down to
the last byte. Everything else is a narrower probe of the same contract.

Fully offline: the only inputs are the CSVs that ship with the repo.
"""

from __future__ import annotations

import csv
from pathlib import Path

import pytest

from src import writer
from src.taxonomy import Taxonomy
from src.writer import HEADER, rows_for, verify_against, write

ROOT = Path(__file__).resolve().parents[1]
PLACES_CSV = ROOT / "data" / "places.csv"
VALIDATION_CSV = ROOT / "data" / "validation.csv"
TEST_CSV = ROOT / "data" / "test.csv"
OUTPUT_CSV = ROOT / "output.csv"

HEADER_LINE = b"raw_text,node_id,chain_str\r\n"

# Node ids pinned to the shipped data/places.csv.
EUROPE = 3  # continent; chain_str is the bare word "Europe" — no comma, no quotes
BONAIRE = 37  # country whose name has an internal comma AND a trailing space
CORDOBA = 394  # admin1, "South America, Argentina, Cordoba"
DONDO_A = 4335  # these two cities share one chain_str, so a chain-keyed
DONDO_B = 4336  # lookup cannot tell them apart: "Africa, Angola, Cuanza Norte, Dondo"
MIANZHU = 11469  # city whose *name* contains two commas
SAO_PAULO = 6576  # non-ASCII name, appears twice in the chain
COLUMBUS = 34265  # ordinary city, "North America, United States, Ohio, Columbus"
BEIJING = 10653
MISSING_ID = 999999  # larger than the largest real node_id (38013)


@pytest.fixture(scope="module")
def tax() -> Taxonomy:
    return Taxonomy.load(PLACES_CSV)


# --------------------------------------------------------------- helpers


def emit(tmp_path: Path, rows, **kwargs) -> bytes:
    """Write `rows` through src.writer and hand back the file's raw bytes."""
    out = tmp_path / "out.csv"
    write(out, rows, **kwargs)
    return out.read_bytes()


def body(blob: bytes) -> bytes:
    """The bytes after the header line."""
    assert blob.startswith(HEADER_LINE), f"unexpected header: {blob[:40]!r}"
    return blob[len(HEADER_LINE) :]


def read_csv(path: Path) -> tuple[list[str], list[list[str]]]:
    """(header, data rows) parsed with the stdlib csv reader."""
    with Path(path).open(newline="", encoding="utf-8") as handle:
        parsed = list(csv.reader(handle))
    return parsed[0], parsed[1:]


def first_difference(ours: bytes, theirs: bytes) -> str:
    """A human-readable description of the first differing byte."""
    for index, (mine, yours) in enumerate(zip(ours, theirs)):
        if mine != yours:
            window = slice(max(0, index - 45), index + 45)
            return (
                f"first difference at byte {index}: wrote {bytes([mine])!r} "
                f"where reference has {bytes([yours])!r}\n"
                f"  ours ...{ours[window]!r}\n"
                f"  ref  ...{theirs[window]!r}"
            )
    return f"identical prefix; lengths differ: {len(ours)} vs {len(theirs)}"


def raw_fields(line: bytes) -> list[bytes]:
    """Split one CSV line into fields *without* unquoting them.

    csv.reader strips the quotes, which is exactly the information these tests
    exist to check, so the quoting policy is verified on the bytes instead.
    """
    fields: list[bytes] = []
    current = bytearray()
    in_quotes = False
    index = 0
    while index < len(line):
        char = line[index : index + 1]
        if in_quotes:
            if char == b'"':
                if line[index + 1 : index + 2] == b'"':
                    current += b'""'
                    index += 2
                    continue
                in_quotes = False
            current += char
        elif char == b'"':
            in_quotes = True
            current += char
        elif char == b",":
            fields.append(bytes(current))
            current = bytearray()
        else:
            current += char
        index += 1
    fields.append(bytes(current))
    return fields


def is_quoted(field: bytes) -> bool:
    return len(field) >= 2 and field.startswith(b'"') and field.endswith(b'"')


def needs_quotes(value: str) -> bool:
    """QUOTE_MINIMAL's rule for this dialect: comma, quote, CR or LF."""
    return any(char in value for char in ',"\r\n')


# ------------------------------------------------------- header constant


def test_header_constant_is_the_three_expected_columns() -> None:
    assert HEADER == ("raw_text", "node_id", "chain_str")


def test_header_line_matches_the_shipped_validation_file() -> None:
    assert VALIDATION_CSV.read_bytes().startswith(HEADER_LINE)


def test_write_emits_the_header_even_with_no_rows(tmp_path: Path) -> None:
    assert emit(tmp_path, []) == HEADER_LINE


# ------------------------------------------- 1. byte parity with validation.csv


def test_write_reproduces_validation_csv_byte_for_byte(tmp_path: Path) -> None:
    """The strongest assertion available: re-writing the shipped rows is a no-op.

    validation.csv's own 82 rows are parsed back out and pushed through
    src.writer. If a single byte moves — a quote added, an LF instead of a CRLF,
    a stripped trailing space — this fails and prints the offending offset.
    """
    header, rows = read_csv(VALIDATION_CSV)
    assert header == list(HEADER)
    assert len(rows) == 82

    ours = emit(tmp_path, [tuple(row) for row in rows], expected_count=82)
    theirs = VALIDATION_CSV.read_bytes()
    assert ours == theirs, first_difference(ours, theirs)


def test_rows_for_reproduces_validation_csv_byte_for_byte(
    tmp_path: Path, tax: Taxonomy
) -> None:
    """Same parity check, but with the chain column rebuilt from the taxonomy.

    This proves the answer key's chains and places.csv agree by node_id, so the
    writer never has to reconstruct a chain by joining names.
    """
    _, rows = read_csv(VALIDATION_CSV)
    raw_texts = [row[0] for row in rows]
    node_ids = [int(row[1]) if row[1] else None for row in rows]

    built = rows_for(raw_texts, node_ids, tax)
    assert built == [tuple(row) for row in rows]

    ours = emit(tmp_path, built, expected_count=82)
    theirs = VALIDATION_CSV.read_bytes()
    assert ours == theirs, first_difference(ours, theirs)


def test_validation_has_exactly_two_blank_answers() -> None:
    _, rows = read_csv(VALIDATION_CSV)
    blanks = [row[0] for row in rows if row[1] == ""]
    assert blanks == ["Hyderabad", "Liverpool"]
    # A blank answer blanks *both* columns, never just the id.
    assert all(row[2] == "" for row in rows if row[1] == "")


def test_verify_against_finds_no_problems_for_a_faithful_copy(
    tmp_path: Path,
) -> None:
    _, rows = read_csv(VALIDATION_CSV)
    out = tmp_path / "out.csv"
    write(out, [tuple(row) for row in rows])
    assert verify_against(out, VALIDATION_CSV) == []


# ------------------------------------------------------------ 2. CRLF


def test_written_file_uses_crlf_line_endings(tmp_path: Path, tax: Taxonomy) -> None:
    blob = emit(tmp_path, rows_for(["Cordoba", "Peking"], [CORDOBA, BEIJING], tax))
    assert b"\r\n" in blob
    assert blob.count(b"\r\n") == 3  # header + two rows


def test_written_file_contains_no_bare_lf(tmp_path: Path, tax: Taxonomy) -> None:
    blob = emit(tmp_path, rows_for(["Cordoba", "Peking"], [CORDOBA, BEIJING], tax))
    assert blob.replace(b"\r\n", b"").count(b"\n") == 0
    assert blob.replace(b"\r\n", b"").count(b"\r") == 0


def test_written_file_ends_with_a_trailing_crlf(tmp_path: Path, tax: Taxonomy) -> None:
    blob = emit(tmp_path, rows_for(["Cordoba"], [CORDOBA], tax))
    assert blob.endswith(b"\r\n")
    # ...and exactly one: no blank line at EOF.
    assert not blob.endswith(b"\r\n\r\n")


def test_write_never_emits_cr_cr_lf(tmp_path: Path, tax: Taxonomy) -> None:
    """newline="" is what stops the platform translating the csv module's CRLF."""
    blob = emit(tmp_path, rows_for(["Cordoba"], [CORDOBA], tax))
    assert b"\r\r\n" not in blob


def test_every_line_of_a_full_write_ends_in_crlf(tmp_path: Path) -> None:
    _, rows = read_csv(VALIDATION_CSV)
    blob = emit(tmp_path, [tuple(row) for row in rows])
    assert blob.count(b"\r\n") == 83  # header + 82 rows
    for line in blob.split(b"\r\n")[:-1]:
        assert b"\n" not in line and b"\r" not in line


def test_verify_against_flags_lf_only_output(tmp_path: Path) -> None:
    """The guard has to be able to fire, or it proves nothing about our output."""
    lf_only = tmp_path / "lf.csv"
    lf_only.write_bytes(b"raw_text,node_id,chain_str\nCordoba,394,x\n")
    problems = verify_against(lf_only, VALIDATION_CSV)
    assert any("CRLF" in problem for problem in problems)
    assert any("bare LF" in problem for problem in problems)


def test_verify_against_flags_a_missing_trailing_crlf(tmp_path: Path) -> None:
    truncated = tmp_path / "truncated.csv"
    truncated.write_bytes(VALIDATION_CSV.read_bytes().rstrip(b"\r\n"))
    problems = verify_against(truncated, VALIDATION_CSV)
    assert any("trailing CRLF" in problem for problem in problems)


# ------------------------------------------------------- 3. minimal quoting


def test_chain_containing_a_comma_is_quoted(tmp_path: Path, tax: Taxonomy) -> None:
    blob = emit(tmp_path, rows_for(["Cordoba"], [CORDOBA], tax))
    assert body(blob) == b'Cordoba,394,"South America, Argentina, Cordoba"\r\n'


def test_bare_europe_chain_is_not_quoted(tmp_path: Path, tax: Taxonomy) -> None:
    """Node 3's chain is the single word Europe; quoting it would break the diff."""
    assert tax.get(EUROPE).chain_str == "Europe"
    blob = emit(tmp_path, rows_for(["Europe"], [EUROPE], tax))
    assert body(blob) == b"Europe,3,Europe\r\n"
    assert b'"' not in blob


def test_raw_text_without_a_comma_is_not_quoted(tmp_path: Path, tax: Taxonomy) -> None:
    blob = emit(tmp_path, rows_for(["Peking"], [BEIJING], tax))
    assert body(blob).startswith(b"Peking,10653,")
    assert not body(blob).startswith(b'"')


def test_raw_text_with_a_comma_is_quoted(tmp_path: Path, tax: Taxonomy) -> None:
    blob = emit(tmp_path, rows_for(["Guangzhou, CHN"], [COLUMBUS], tax))
    assert body(blob).startswith(b'"Guangzhou, CHN",34265,')


def test_embedded_quotes_are_doubled_and_the_field_is_quoted(tmp_path: Path) -> None:
    blob = emit(tmp_path, [('He said "hi"', "", "")])
    assert body(blob) == b'"He said ""hi""",,\r\n'


def test_a_field_with_a_trailing_space_is_not_quoted(tmp_path: Path) -> None:
    """Whitespace is not a quoting trigger; the space must survive naked."""
    blob = emit(tmp_path, [("Berlin ", "", "")])
    assert body(blob) == b"Berlin ,,\r\n"


def test_bonaire_chain_keeps_its_trailing_space_inside_the_quotes(
    tmp_path: Path, tax: Taxonomy
) -> None:
    """Node 37 has both traps at once: an internal comma and a trailing space."""
    blob = emit(tmp_path, rows_for(["Bonaire"], [BONAIRE], tax))
    assert body(blob) == (
        b'Bonaire,37,"North America, Bonaire, Saint Eustatius and Saba "\r\n'
    )


def test_a_name_that_itself_contains_commas_is_copied_not_rejoined(
    tmp_path: Path, tax: Taxonomy
) -> None:
    """Splitting node 11469's chain on ", " and rejoining it would still work, but
    it proves the chain is copied whole rather than reconstructed from parts."""
    assert tax.get(MIANZHU).name == "Mianzhu, Deyang, Sichuan"
    blob = emit(tmp_path, rows_for(["Mianzhu"], [MIANZHU], tax))
    assert body(blob) == (
        b'Mianzhu,11469,"Asia, China, Sichuan, Mianzhu, Deyang, Sichuan"\r\n'
    )


def test_every_field_is_quoted_if_and_only_if_it_has_to_be(tmp_path: Path) -> None:
    """Whole-file quoting policy, checked on the bytes rather than per example."""
    _, rows = read_csv(VALIDATION_CSV)
    blob = emit(tmp_path, [tuple(row) for row in rows])

    lines = blob.split(b"\r\n")[:-1]
    assert len(lines) == 83
    quoted_count = 0
    for line, row in zip(lines[1:], rows):
        fields = raw_fields(line)
        assert len(fields) == 3, f"{line!r} did not split into 3 fields"
        for field, value in zip(fields, row):
            assert is_quoted(field) == needs_quotes(value), (
                f"{value!r} written as {field!r}"
            )
            quoted_count += is_quoted(field)
    # Sanity: the file really does exercise both branches.
    assert quoted_count > 0
    assert sum(1 for row in rows if not needs_quotes(row[0])) == 22


# ------------------------------------------------------------ 4. blank rows


def test_blank_answer_renders_as_raw_text_comma_comma(
    tmp_path: Path, tax: Taxonomy
) -> None:
    rows = rows_for(["Hyderabad", "Liverpool"], [None, None], tax)
    assert rows == [("Hyderabad", "", ""), ("Liverpool", "", "")]
    assert body(emit(tmp_path, rows)) == b"Hyderabad,,\r\nLiverpool,,\r\n"


def test_blank_answer_still_quotes_a_comma_bearing_raw_text(
    tmp_path: Path, tax: Taxonomy
) -> None:
    rows = rows_for(["Springfield, USA"], [None], tax)
    assert body(emit(tmp_path, rows)) == b'"Springfield, USA",,\r\n'


def test_blank_rows_survive_a_csv_round_trip(tmp_path: Path, tax: Taxonomy) -> None:
    out = tmp_path / "out.csv"
    write(out, rows_for(["Hyderabad", "Cordoba"], [None, CORDOBA], tax))
    _, rows = read_csv(out)
    assert rows[0] == ["Hyderabad", "", ""]
    assert rows[1][1] == "394"


# --------------------------------------------------- 5. raw_text pass-through


RAW_TEXT_CASES = [
    ("plain", "Cuenca"),
    ("trailing space", "Toronto "),
    ("leading space", " Toronto"),
    ("comma", "Quito, Pichincha"),
    ("comma no space", "Quito,Pichincha"),
    ("non-ascii latin", "São Paulo"),
    ("dotted capital I", "İstanbul"),
    ("cjk", "北京"),
    ("cjk with comma", "北京, 中国"),
    ("embedded quotes", 'The "Big Apple"'),
    ("quotes and comma", 'The "Big Apple", NY'),
    ("apostrophe", "L'Aquila"),
    ("semicolon", "Berlin; Germany"),
    ("tab", "Berlin\tDE"),
    ("double space", "New  York"),
    ("empty", ""),
]


@pytest.mark.parametrize(
    "raw", [case for _, case in RAW_TEXT_CASES], ids=[name for name, _ in RAW_TEXT_CASES]
)
def test_raw_text_round_trips_unchanged(tmp_path: Path, raw: str) -> None:
    out = tmp_path / "out.csv"
    write(out, [(raw, "", "")])
    _, rows = read_csv(out)
    assert rows == [[raw, "", ""]]


def test_raw_text_bytes_are_utf8_and_untouched(tmp_path: Path, tax: Taxonomy) -> None:
    rows = rows_for(
        ["São Paulo, Brazil", "İstanbul", "北京"],
        [SAO_PAULO, None, BEIJING],
        tax,
    )
    blob = emit(tmp_path, rows)
    assert b"S\xc3\xa3o Paulo, Brazil" in blob  # U+00E3 as two UTF-8 bytes
    assert b"\xc4\xb0stanbul,,\r\n" in blob  # U+0130 İ, unquoted, blank answer
    assert b"\xe5\x8c\x97\xe4\xba\xac,10653," in blob  # U+5317 U+4EAC
    assert b"?" not in blob  # no lossy encode
    assert blob.decode("utf-8")  # round-trips as UTF-8, not latin-1


def test_a_trailing_space_in_raw_text_is_not_stripped(tmp_path: Path) -> None:
    blob = emit(tmp_path, [("Toronto ", "394", "South America, Argentina, Cordoba")])
    assert body(blob).startswith(b"Toronto ,394,")


def test_raw_text_is_never_reordered_or_deduplicated(
    tmp_path: Path, tax: Taxonomy
) -> None:
    raws = ["Cordoba", "Cordoba", "Europe", "Cordoba"]
    blob = emit(tmp_path, rows_for(raws, [CORDOBA, None, EUROPE, CORDOBA], tax))
    _, rows = read_csv(tmp_path / "out.csv")
    assert [row[0] for row in rows] == raws
    assert [row[1] for row in rows] == ["394", "", "3", "394"]
    assert blob.count(b"Cordoba,394,") == 2


# --------------------------------------------------------------- 6. rows_for


def test_rows_for_raises_when_there_are_more_inputs_than_answers(
    tax: Taxonomy,
) -> None:
    with pytest.raises(ValueError, match="2 inputs but 1 answers"):
        rows_for(["Cordoba", "Europe"], [CORDOBA], tax)


def test_rows_for_raises_when_there_are_more_answers_than_inputs(
    tax: Taxonomy,
) -> None:
    with pytest.raises(ValueError, match="1 inputs but 2 answers"):
        rows_for(["Cordoba"], [CORDOBA, EUROPE], tax)


def test_rows_for_does_not_silently_zip_to_the_shorter_list(tax: Taxonomy) -> None:
    """zip() would truncate and quietly drop a row; the length check must win."""
    with pytest.raises(ValueError):
        rows_for(["a", "b", "c"], [CORDOBA, CORDOBA], tax)


def test_rows_for_raises_on_a_node_id_that_does_not_exist(tax: Taxonomy) -> None:
    assert MISSING_ID not in tax.nodes
    with pytest.raises(KeyError, match=f"no such node_id: {MISSING_ID}"):
        rows_for(["Atlantis"], [MISSING_ID], tax)


def test_rows_for_rejects_a_bad_id_even_among_good_ones(tax: Taxonomy) -> None:
    with pytest.raises(KeyError):
        rows_for(["Cordoba", "Atlantis"], [CORDOBA, MISSING_ID], tax)


def test_rows_for_looks_the_chain_up_by_node_id_not_by_chain_text(
    tmp_path: Path, tax: Taxonomy
) -> None:
    """Two distinct cities share one chain_str, so only the id can disambiguate.

    119 chain strings are shared by 242 nodes; a chain-keyed join returns an
    arbitrary member of the pair and would write the wrong id half the time.
    """
    shared = tax.get(DONDO_A).chain_str
    assert tax.get(DONDO_B).chain_str == shared
    assert DONDO_A != DONDO_B
    siblings = [n.node_id for n in tax if n.chain_str == shared]
    assert siblings == [DONDO_A, DONDO_B]

    rows = rows_for(["Dondo", "Dondo"], [DONDO_A, DONDO_B], tax)
    assert rows == [
        ("Dondo", str(DONDO_A), shared),
        ("Dondo", str(DONDO_B), shared),
    ]
    blob = emit(tmp_path, rows)
    assert body(blob) == (
        b'Dondo,4335,"Africa, Angola, Cuanza Norte, Dondo"\r\n'
        b'Dondo,4336,"Africa, Angola, Cuanza Norte, Dondo"\r\n'
    )
    # Each id is written exactly once — no collapsing onto the shared chain.
    assert blob.count(b",4335,") == 1
    assert blob.count(b",4336,") == 1


def test_rows_for_writes_the_chain_stored_on_the_chosen_node(tax: Taxonomy) -> None:
    """Every id in the taxonomy maps to its own stored chain, not a rebuilt one."""
    for node_id in (EUROPE, BONAIRE, CORDOBA, MIANZHU, SAO_PAULO, COLUMBUS):
        (row,) = rows_for(["x"], [node_id], tax)
        assert row == ("x", str(node_id), tax.get(node_id).chain_str)


def test_rows_for_stringifies_node_ids(tax: Taxonomy) -> None:
    (row,) = rows_for(["Cordoba"], [CORDOBA], tax)
    assert row[1] == "394"
    assert isinstance(row[1], str)


def test_rows_for_on_empty_input_returns_no_rows(tax: Taxonomy) -> None:
    assert rows_for([], [], tax) == []


def test_rows_for_preserves_input_order(tax: Taxonomy) -> None:
    ids = [COLUMBUS, None, EUROPE, BONAIRE, CORDOBA, None, MIANZHU]
    raws = [f"row-{index}" for index in range(len(ids))]
    rows = rows_for(raws, ids, tax)
    assert [row[0] for row in rows] == raws
    assert [row[1] for row in rows] == [
        "" if node_id is None else str(node_id) for node_id in ids
    ]


# ------------------------------------------------------------------ 7. write


def test_write_returns_the_number_of_data_rows(tmp_path: Path, tax: Taxonomy) -> None:
    rows = rows_for(["a", "b", "c"], [CORDOBA, None, EUROPE], tax)
    assert write(tmp_path / "out.csv", rows) == 3
    assert write(tmp_path / "empty.csv", []) == 0


def test_write_raises_when_the_row_count_is_short(tmp_path: Path) -> None:
    out = tmp_path / "out.csv"
    with pytest.raises(ValueError, match="expected 270 rows, have 2"):
        write(out, [("a", "", ""), ("b", "", "")], expected_count=270)
    assert not out.exists(), "a mis-counted run must not leave a partial artifact"


def test_write_raises_when_there_are_too_many_rows(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="expected 1 rows, have 2"):
        write(tmp_path / "out.csv", [("a", "", ""), ("b", "", "")], expected_count=1)


def test_write_accepts_a_matching_expected_count(tmp_path: Path) -> None:
    assert write(tmp_path / "out.csv", [("a", "", "")], expected_count=1) == 1


def test_write_expected_count_zero_is_enforced_not_ignored(tmp_path: Path) -> None:
    """0 must not be treated as "no expectation" by a falsy check."""
    with pytest.raises(ValueError, match="expected 0 rows, have 1"):
        write(tmp_path / "out.csv", [("a", "", "")], expected_count=0)


def test_write_consumes_a_generator_exactly_once(tmp_path: Path) -> None:
    rows = ((f"row-{index}", "", "") for index in range(4))
    out = tmp_path / "out.csv"
    assert write(out, rows, expected_count=4) == 4
    _, written = read_csv(out)
    assert [row[0] for row in written] == ["row-0", "row-1", "row-2", "row-3"]


def test_write_round_trips_through_the_csv_reader(
    tmp_path: Path, tax: Taxonomy
) -> None:
    rows = rows_for(
        ["Quito, Pichincha", "Hyderabad", "São Paulo", 'a "quoted" one', "Bonaire"],
        [None, None, SAO_PAULO, COLUMBUS, BONAIRE],
        tax,
    )
    out = tmp_path / "out.csv"
    write(out, rows)
    header, parsed = read_csv(out)
    assert header == list(HEADER)
    assert [tuple(row) for row in parsed] == rows


def test_write_accepts_a_string_path(tmp_path: Path) -> None:
    out = tmp_path / "out.csv"
    assert write(str(out), [("a", "", "")]) == 1
    assert out.read_bytes() == HEADER_LINE + b"a,,\r\n"


def test_write_overwrites_rather_than_appends(tmp_path: Path) -> None:
    out = tmp_path / "out.csv"
    write(out, [("first", "", ""), ("second", "", "")])
    write(out, [("only", "", "")])
    assert out.read_bytes() == HEADER_LINE + b"only,,\r\n"


# ------------------------------------------------------------- 8. row order


def test_row_order_is_preserved_exactly_as_given(tmp_path: Path) -> None:
    """Reversing the input must reverse the output lines and nothing else."""
    _, rows = read_csv(VALIDATION_CSV)
    forward = body(emit(tmp_path, [tuple(row) for row in rows]))
    backward = body(emit(tmp_path, [tuple(row) for row in reversed(rows)]))

    forward_lines = forward.split(b"\r\n")[:-1]
    backward_lines = backward.split(b"\r\n")[:-1]
    assert backward_lines == forward_lines[::-1]
    assert forward_lines[0].startswith(b"Hyderabad,,")
    assert backward_lines[0].startswith(b'"Haidian, Beijing, China, Asia",')


def test_duplicate_rows_are_all_written(tmp_path: Path, tax: Taxonomy) -> None:
    rows = rows_for(["Europe"] * 3, [EUROPE] * 3, tax)
    assert body(emit(tmp_path, rows)) == b"Europe,3,Europe\r\n" * 3


# ------------------------------------------------- 9. the shipped output.csv

needs_output = pytest.mark.skipif(
    not OUTPUT_CSV.exists(), reason="output.csv not generated yet (run main.py)"
)


@needs_output
def test_output_csv_has_the_right_header_and_270_data_rows() -> None:
    header, rows = read_csv(OUTPUT_CSV)
    assert header == list(HEADER)
    assert len(rows) == 270
    assert all(len(row) == 3 for row in rows)


@needs_output
def test_output_csv_raw_text_column_matches_test_csv_in_order() -> None:
    _, ours = read_csv(OUTPUT_CSV)
    test_header, cases = read_csv(TEST_CSV)
    assert test_header == ["raw_text"]
    assert [row[0] for row in ours] == [row[0] for row in cases]


@needs_output
def test_output_csv_is_byte_formatted_like_validation_csv() -> None:
    blob = OUTPUT_CSV.read_bytes()
    assert blob.startswith(HEADER_LINE)
    assert b"\r\n" in blob
    assert blob.replace(b"\r\n", b"").count(b"\n") == 0
    assert b"\r\r\n" not in blob
    assert blob.endswith(b"\r\n")
    assert blob.count(b"\r\n") == 271  # header + 270 rows
    assert verify_against(OUTPUT_CSV, VALIDATION_CSV) == []


@needs_output
def test_output_csv_is_bit_identical_when_re_written(tmp_path: Path) -> None:
    """Round-tripping the artifact through src.writer must be a no-op too."""
    _, rows = read_csv(OUTPUT_CSV)
    ours = emit(tmp_path, [tuple(row) for row in rows], expected_count=270)
    theirs = OUTPUT_CSV.read_bytes()
    assert ours == theirs, first_difference(ours, theirs)


@needs_output
def test_output_csv_chains_agree_with_the_taxonomy_by_node_id(tax: Taxonomy) -> None:
    _, rows = read_csv(OUTPUT_CSV)
    for raw, node_id, chain in rows:
        if node_id == "":
            assert chain == "", f"{raw!r} has a blank id but a chain"
            continue
        assert chain == tax.get(int(node_id)).chain_str, raw


@needs_output
def test_output_csv_uses_minimal_quoting() -> None:
    blob = OUTPUT_CSV.read_bytes()
    _, rows = read_csv(OUTPUT_CSV)
    for line, row in zip(blob.split(b"\r\n")[1:-1], rows):
        fields = raw_fields(line)
        assert len(fields) == 3
        for field, value in zip(fields, row):
            assert is_quoted(field) == needs_quotes(value), (
                f"{value!r} written as {field!r}"
            )


@needs_output
def test_output_csv_module_is_the_one_that_wrote_it() -> None:
    """Guards against a hand-edited artifact: HEADER is the literal first line."""
    assert OUTPUT_CSV.read_bytes().split(b"\r\n")[0].decode("utf-8").split(",") == list(
        writer.HEADER
    )
