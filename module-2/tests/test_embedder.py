"""Tests for src.embedder.

Offline by construction: every test but the last one drives a fake encoder
injected through the ``_load_model`` seam, over a nine-row taxonomy written to
tmp_path. Nothing here downloads weights, and nothing depends on the real
37,993-row cache existing. The two tests that do read the shipped files skip
themselves when those files are absent.

The fake encoder maps each distinct chain string to its own basis vector, so
expected cosines are exact and hand-checkable rather than "whatever the model
said".
"""

from __future__ import annotations

import csv
import hashlib
import inspect
import io
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

from src import embedder as embedder_module
from src.embedder import (
    DEFAULT_K,
    DEFAULT_MODEL_ID,
    EMBEDDINGS_FILENAME,
    ENCODE_BATCH_SIZE,
    META_FILENAME,
    Embedder,
    EmbedderUnavailable,
    chains_digest,
    margin,
    read_rows,
)
from src.taxonomy import Taxonomy

REPO = Path(__file__).resolve().parents[1]
PLACES_CSV = REPO / "data" / "places.csv"
REPO_CACHE = REPO / "cache"

# node_id, name, level, parent_id, population, external_id, chain_str
MINI_ROWS: tuple[tuple, ...] = (
    (1, "Europe", "continent", "", "", "", "Europe"),
    (2, "North America", "continent", "", "", "", "North America"),
    (10, "France", "country", 1, 67000000, "", "Europe, France"),
    (11, "United States", "country", 2, 330000000, "", "North America, United States"),
    (20, "Ile-de-France", "admin1", 10, 12000000, "", "Europe, France, Ile-de-France"),
    (21, "Ohio", "admin1", 11, 11000000, "", "North America, United States, Ohio"),
    (22, "Tennessee", "admin1", 11, 6900000, "", "North America, United States, Tennessee"),
    (30, "Paris", "city", 20, 2100000, "", "Europe, France, Ile-de-France, Paris"),
    (31, "Cleveland", "city", 21, 380000, "", "North America, United States, Ohio, Cleveland"),
    (32, "Cleveland", "city", 22, 41000, "", "North America, United States, Tennessee, Cleveland"),
    # Two distinct nodes sharing one chain_str — the shipped file has 242 of
    # these. Row index, never chain text, has to be the identity.
    (33, "Springfield", "city", 21, 58000, "", "North America, United States, Ohio, Springfield"),
    (34, "Springfield", "city", 21, "", "", "North America, United States, Ohio, Springfield"),
)

MINI_CHAINS: list[str] = [row[6] for row in MINI_ROWS]
#: Distinct chain texts, in first-appearance order -> basis index.
BASIS: dict[str, int] = {}
for _chain in MINI_CHAINS:
    BASIS.setdefault(_chain, len(BASIS))
DIM = len(BASIS)

OHIO_CLEVELAND = 31
TENNESSEE_CLEVELAND = 32
SPRINGFIELD_A = 33
SPRINGFIELD_B = 34


def write_places(path: Path, rows: tuple[tuple, ...] = MINI_ROWS) -> Path:
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(
        ["node_id", "name", "level", "parent_id", "population", "external_id", "chain_str"]
    )
    writer.writerows(rows)
    path.write_text(buffer.getvalue(), encoding="utf-8")
    return path


def basis_vector(*weights: tuple[str, float]) -> np.ndarray:
    """A vector built from chain basis directions, e.g. ('…, Cleveland', 1.0)."""
    vector = np.zeros(DIM, dtype=np.float64)
    for chain, weight in weights:
        vector[BASIS[chain]] = weight
    return vector


class FakeModel:
    """Deterministic stand-in for SentenceTransformer.

    Records every ``encode`` call so tests can assert on the prompt names and
    batch size the layer used, which is the whole point of the doc/query
    asymmetry.
    """

    def __init__(self, vectors: dict[str, np.ndarray] | None = None, dim: int = DIM) -> None:
        self.dim = dim
        self.vectors = vectors or {}
        self.calls: list[dict] = []
        self.fail_on: str | None = None
        #: Raise once this many query calls have already succeeded.
        self.fail_query_after: int | None = None

    def encode(
        self,
        sentences,
        prompt_name=None,
        normalize_embeddings=False,
        batch_size=None,
        convert_to_numpy=True,
        show_progress_bar=None,
        **kwargs,
    ):
        sentences = list(sentences)
        self.calls.append(
            {
                "prompt_name": prompt_name,
                "normalize_embeddings": normalize_embeddings,
                "batch_size": batch_size,
                "n": len(sentences),
                "sentences": sentences,
            }
        )
        if self.fail_on is not None and self.fail_on == prompt_name:
            raise RuntimeError(f"encoder exploded on {prompt_name}")
        if (
            self.fail_query_after is not None
            and prompt_name == "query"
            and len([c for c in self.calls if c["prompt_name"] == "query"]) > self.fail_query_after
        ):
            raise RuntimeError("encoder exploded partway through the batch")
        rows = [self._vector(text, prompt_name) for text in sentences]
        matrix = np.asarray(rows, dtype=np.float32)
        if normalize_embeddings:
            norms = np.linalg.norm(matrix, axis=1, keepdims=True)
            matrix = matrix / np.where(norms == 0.0, 1.0, norms)
        return matrix

    def _vector(self, text: str, prompt_name: str | None) -> np.ndarray:
        if text in self.vectors:
            return self.vectors[text]
        # Stable pseudo-random fallback; the prompt is part of the seed so the
        # two prompts genuinely differ, as they do in the real model.
        digest = hashlib.sha1(f"{prompt_name}|{text}".encode("utf-8")).digest()
        seed = int.from_bytes(digest[:8], "big")
        return np.random.default_rng(seed).normal(size=self.dim)


def doc_vectors() -> dict[str, np.ndarray]:
    """One orthonormal direction per distinct chain string."""
    return {chain: basis_vector((chain, 1.0)) for chain in BASIS}


@pytest.fixture
def places(tmp_path: Path) -> Path:
    return write_places(tmp_path / "places.csv")


@pytest.fixture
def tax(places: Path) -> Taxonomy:
    return Taxonomy.load(places)


@pytest.fixture
def model() -> FakeModel:
    return FakeModel(doc_vectors())


@pytest.fixture
def install(monkeypatch):
    """Install a loader for ``_load_model`` and count how often it is called."""

    def _install(result):
        calls: list[str] = []

        def loader(model_id: str):
            calls.append(model_id)
            if isinstance(result, Exception):
                raise result
            return result

        monkeypatch.setattr(embedder_module, "_load_model", loader)
        return calls

    return _install


@pytest.fixture
def ready(tmp_path: Path, tax: Taxonomy, places: Path, model: FakeModel, install):
    """An Embedder with a fake encoder installed and an empty cache dir."""
    install(model)
    return Embedder(
        tax, cache_dir=tmp_path / "cache", places_csv=places, model_id="fake-model"
    )


def ids(candidates) -> list[int]:
    return [node_id for node_id, _ in candidates]


def doc_calls(model: FakeModel) -> list[dict]:
    return [call for call in model.calls if call["prompt_name"] == "document"]


def query_calls(model: FakeModel) -> list[dict]:
    return [call for call in model.calls if call["prompt_name"] == "query"]


# ------------------------------------------------------- construction is free


def test_construction_loads_nothing(tmp_path: Path, tax: Taxonomy, places: Path, install):
    calls = install(RuntimeError("must not be called during __init__"))
    emb = Embedder(tax, cache_dir=tmp_path / "cache", places_csv=places)
    assert calls == []
    assert emb._matrix is None
    assert emb._ready is None


def test_construction_survives_paths_that_do_not_exist(tax: Taxonomy, tmp_path: Path, install):
    install(RuntimeError("offline"))
    emb = Embedder(tax, cache_dir=tmp_path / "nope", places_csv=tmp_path / "missing.csv")
    assert emb.available is False
    assert emb.candidates("Paris") == []


def test_default_k_is_ten_not_twenty():
    # Recall is 95.0% at both @10 and @20, so a wider default is pure token waste.
    assert DEFAULT_K == 10
    assert inspect.signature(Embedder.candidates).parameters["k"].default == 10


# ------------------------------------------------------------- happy retrieval


def test_first_use_builds_the_cache_and_reports_available(ready: Embedder, model: FakeModel):
    assert ready.available is True
    assert ready.embeddings_path.exists()
    assert ready.meta_path.exists()
    assert len(doc_calls(model)) == 1


def test_documents_are_encoded_with_the_document_prompt(ready: Embedder, model: FakeModel):
    ready.build_cache()
    (call,) = doc_calls(model)
    assert call["prompt_name"] == "document"
    assert call["normalize_embeddings"] is True
    assert call["batch_size"] == ENCODE_BATCH_SIZE == 256
    assert call["sentences"] == MINI_CHAINS  # file order, duplicates included


def test_queries_are_encoded_with_the_query_prompt(ready: Embedder, model: FakeModel):
    ready.candidates("Cleveland, OH")
    (call,) = query_calls(model)
    assert call["prompt_name"] == "query"
    assert call["normalize_embeddings"] is True
    assert call["sentences"] == ["Cleveland, OH"]


def test_candidates_are_ranked_by_cosine(ready: Embedder, model: FakeModel):
    ohio = "North America, United States, Ohio, Cleveland"
    tennessee = "North America, United States, Tennessee, Cleveland"
    model.vectors["Cleveland, OH"] = basis_vector((ohio, 1.0), (tennessee, 0.5))

    got = ready.candidates("Cleveland, OH", k=3)

    assert ids(got)[:2] == [OHIO_CLEVELAND, TENNESSEE_CLEVELAND]
    expected = 1.0 / np.sqrt(1.25)
    assert got[0][1] == pytest.approx(expected, abs=1e-6)
    assert got[1][1] == pytest.approx(0.5 * expected, abs=1e-6)
    assert got[0][1] > got[1][1] > got[2][1]


def test_candidates_respects_k_and_never_exceeds_the_corpus(ready: Embedder):
    assert len(ready.candidates("Paris", k=3)) == 3
    assert len(ready.candidates("Paris")) == min(DEFAULT_K, len(MINI_ROWS))
    assert len(ready.candidates("Paris", k=500)) == len(MINI_ROWS)


@pytest.mark.parametrize("k", [0, -1])
def test_non_positive_k_returns_empty_without_encoding(ready: Embedder, model: FakeModel, k: int):
    assert ready.candidates("Paris", k=k) == []
    assert query_calls(model) == []


@pytest.mark.parametrize("query", ["", "   ", "\n"])
def test_blank_query_returns_empty_without_encoding(ready: Embedder, model: FakeModel, query: str):
    assert ready.candidates(query) == []
    assert query_calls(model) == []


def test_scores_are_rounded_to_six_decimals(ready: Embedder, model: FakeModel):
    model.vectors["odd"] = basis_vector(
        ("Europe, France, Ile-de-France, Paris", 1.0), ("Europe, France", 0.3333333333)
    )
    for _, score in ready.candidates("odd"):
        assert score == round(score, 6)


def test_batch_and_single_query_agree(ready: Embedder):
    queries = ["Cleveland, OH", "Paris", "Springfield"]
    assert ready.candidates_batch(queries, k=5) == [ready.candidates(q, k=5) for q in queries]


def test_batch_results_are_independent_lists(ready: Embedder):
    got = ready.candidates_batch(["", "Paris"], k=2)
    assert got[0] == []
    assert len(got[1]) == 2
    assert got[0] is not got[1]


def test_a_failure_in_a_later_block_returns_no_partial_results(
    ready: Embedder, model: FakeModel
):
    assert ready.available is True
    model.fail_query_after = 1  # first block encodes, the second explodes
    queries = [f"query {i}" for i in range(70)]  # more than one encode block

    got = ready.candidates_batch(queries, k=3)

    assert got == [[] for _ in queries]  # not "the first 64, then nothing"
    assert ready.available is False


def test_candidates_batch_on_no_queries_is_empty(ready: Embedder, model: FakeModel):
    assert ready.candidates_batch([]) == []
    assert query_calls(model) == []


def test_repeated_queries_are_identical(ready: Embedder):
    assert ready.candidates("Cleveland, OH") == ready.candidates("Cleveland, OH")


# ------------------------------------------- row identity and the tie-break


def test_rows_sharing_a_chain_string_stay_distinct_candidates(
    ready: Embedder, model: FakeModel
):
    """33 and 34 have identical chain_str; both must be nominated, lowest id first."""
    springfield = "North America, United States, Ohio, Springfield"
    model.vectors["Springfield"] = basis_vector((springfield, 1.0))

    got = ready.candidates("Springfield", k=2)

    assert ids(got) == [SPRINGFIELD_A, SPRINGFIELD_B]
    assert got[0][1] == got[1][1]  # exact tie, broken by node_id ascending


def test_ties_are_broken_by_node_id_ascending(ready: Embedder, model: FakeModel):
    # A query orthogonal to every document scores 0.0 everywhere, so the whole
    # ordering is the tie-break and nothing else.
    model.vectors["orthogonal"] = np.zeros(DIM)
    got = ready.candidates("orthogonal", k=len(MINI_ROWS))
    assert ids(got) == sorted(row[0] for row in MINI_ROWS)
    assert {score for _, score in got} == {0.0}


def test_rows_missing_from_the_taxonomy_are_never_nominated(
    tmp_path: Path, places: Path, model: FakeModel, install
):
    install(model)
    full = Taxonomy.load(places)
    trimmed = Taxonomy({nid: node for nid, node in full.nodes.items() if nid != OHIO_CLEVELAND})
    emb = Embedder(trimmed, cache_dir=tmp_path / "cache", places_csv=places, model_id="fake")

    got = emb.candidates("Cleveland, OH", k=len(MINI_ROWS))

    assert emb.available is True
    assert OHIO_CLEVELAND not in ids(got)
    assert len(got) == len(MINI_ROWS) - 1
    assert all(node_id in trimmed.nodes for node_id in ids(got))


def test_read_rows_preserves_file_order(places: Path):
    node_ids, chains = read_rows(places)
    assert node_ids == [row[0] for row in MINI_ROWS]
    assert chains == MINI_CHAINS
    assert len(set(chains)) < len(chains)  # the duplicate is still there


def test_read_rows_rejects_a_file_without_the_columns(tmp_path: Path):
    bad = tmp_path / "bad.csv"
    bad.write_text("a,b\n1,2\n", encoding="utf-8")
    with pytest.raises(ValueError, match="missing column"):
        read_rows(bad)


# ------------------------------------------------ cache reuse and rebuilding


def test_a_valid_cache_is_reused_without_re_encoding(
    ready: Embedder, tmp_path: Path, tax: Taxonomy, places: Path, model: FakeModel
):
    ready.build_cache()
    assert len(doc_calls(model)) == 1

    second = Embedder(
        tax, cache_dir=tmp_path / "cache", places_csv=places, model_id="fake-model"
    )
    assert second.available is True
    assert len(doc_calls(model)) == 1  # still one: the cache was trusted


def test_cache_metadata_records_model_digest_and_shape(ready: Embedder):
    ready.build_cache()
    meta = json.loads(ready.meta_path.read_text(encoding="utf-8"))
    assert meta["model_id"] == "fake-model"
    assert meta["chains_sha1"] == chains_digest(MINI_CHAINS)
    assert meta["shape"] == [len(MINI_ROWS), DIM]
    assert np.load(ready.embeddings_path).shape == (len(MINI_ROWS), DIM)


def test_changed_chains_invalidate_the_cache(
    ready: Embedder, tmp_path: Path, places: Path, model: FakeModel
):
    ready.build_cache()
    changed = list(MINI_ROWS)
    changed[-1] = (*changed[-1][:6], "North America, United States, Ohio, Springfield II")
    write_places(places, tuple(changed))

    rebuilt = Embedder(
        Taxonomy.load(places),
        cache_dir=tmp_path / "cache",
        places_csv=places,
        model_id="fake-model",
    )
    assert rebuilt.available is True
    assert len(doc_calls(model)) == 2
    meta = json.loads(rebuilt.meta_path.read_text(encoding="utf-8"))
    assert meta["chains_sha1"] == chains_digest([row[6] for row in changed])


def test_a_different_model_id_invalidates_the_cache(
    ready: Embedder, tmp_path: Path, tax: Taxonomy, places: Path, model: FakeModel
):
    ready.build_cache()
    other = Embedder(
        tax, cache_dir=tmp_path / "cache", places_csv=places, model_id="other-model"
    )
    assert other.available is True
    assert len(doc_calls(model)) == 2
    assert json.loads(other.meta_path.read_text(encoding="utf-8"))["model_id"] == "other-model"


@pytest.mark.parametrize(
    "meta",
    [
        None,  # file missing
        "{ not json",  # unparseable
        "[]",  # right JSON, wrong type
        '{"model_id": "fake-model", "chains_sha1": "deadbeef", "shape": [12, 11]}',
        '{"model_id": "fake-model", "shape": [12, 11]}',  # no digest at all
    ],
    ids=["missing", "unparseable", "not-an-object", "wrong-digest", "no-digest"],
)
def test_unusable_metadata_triggers_a_rebuild(ready: Embedder, model: FakeModel, meta):
    ready.build_cache()
    if meta is None:
        ready.meta_path.unlink()
    else:
        ready.meta_path.write_text(meta, encoding="utf-8")

    assert ready.available is True
    assert ready.candidates("Paris", k=1) != []
    assert len(doc_calls(model)) == 2


def test_row_count_mismatch_triggers_a_rebuild(ready: Embedder, model: FakeModel):
    ready.build_cache()
    meta = json.loads(ready.meta_path.read_text(encoding="utf-8"))
    meta["shape"] = [len(MINI_ROWS) - 1, DIM]  # as if a node had been deleted
    ready.meta_path.write_text(json.dumps(meta), encoding="utf-8")

    assert ready.available is True
    assert len(doc_calls(model)) == 2


def test_truncated_array_triggers_a_rebuild(ready: Embedder, model: FakeModel):
    ready.build_cache()
    raw = ready.embeddings_path.read_bytes()
    ready.embeddings_path.write_bytes(raw[: len(raw) // 2])  # killed mid-write

    assert ready.available is True
    assert ids(ready.candidates("Paris", k=1)) != []
    assert len(doc_calls(model)) == 2
    assert np.load(ready.embeddings_path).shape == (len(MINI_ROWS), DIM)


def test_garbage_array_with_believable_header_triggers_a_rebuild(
    ready: Embedder, model: FakeModel
):
    ready.build_cache()
    np.save(ready.embeddings_path, np.zeros((len(MINI_ROWS), DIM), dtype=np.float32))

    assert ready.available is True
    assert len(doc_calls(model)) == 2


def test_missing_array_triggers_a_rebuild(ready: Embedder, model: FakeModel):
    ready.build_cache()
    ready.embeddings_path.unlink()

    assert ready.available is True
    assert len(doc_calls(model)) == 2


# ------------------------------------------------------------- degradation


def test_unloadable_model_degrades_instead_of_raising(
    tmp_path: Path, tax: Taxonomy, places: Path, install
):
    install(OSError("We couldn't connect to huggingface.co"))
    emb = Embedder(tax, cache_dir=tmp_path / "cache", places_csv=places)

    assert emb.available is False
    assert emb.candidates("Cleveland, OH") == []
    assert emb.candidates_batch(["Cleveland, OH", "Paris"]) == [[], []]
    assert "huggingface" in emb.reason


def test_a_loader_returning_none_is_treated_as_unavailable(
    tmp_path: Path, tax: Taxonomy, places: Path, install
):
    install(None)
    emb = Embedder(tax, cache_dir=tmp_path / "cache", places_csv=places)
    assert emb.available is False
    assert emb.candidates("Paris") == []


def test_a_failed_load_is_attempted_exactly_once(
    tmp_path: Path, tax: Taxonomy, places: Path, install
):
    calls = install(RuntimeError("offline"))
    emb = Embedder(tax, cache_dir=tmp_path / "cache", places_csv=places)

    for _ in range(3):
        assert emb.available is False
        assert emb.candidates("Paris") == []

    assert len(calls) == 1  # no retry storm, no hang


def test_valid_cache_but_no_model_is_still_unavailable(
    ready: Embedder, tmp_path: Path, tax: Taxonomy, places: Path, monkeypatch
):
    ready.build_cache()  # cache on disk is perfectly good

    def dead_loader(model_id: str):
        raise RuntimeError("offline")

    monkeypatch.setattr(embedder_module, "_load_model", dead_loader)
    offline = Embedder(
        tax, cache_dir=tmp_path / "cache", places_csv=places, model_id="fake-model"
    )
    # Queries still need an encoder, so a warm document cache does not save us.
    assert offline.available is False
    assert offline.candidates("Paris") == []


def test_corrupt_cache_and_no_model_degrades_quietly(
    ready: Embedder, tmp_path: Path, tax: Taxonomy, places: Path, monkeypatch
):
    ready.build_cache()
    ready.embeddings_path.write_bytes(b"\x93NUMPY garbage")

    monkeypatch.setattr(
        embedder_module, "_load_model", lambda model_id: (_ for _ in ()).throw(OSError("offline"))
    )
    emb = Embedder(tax, cache_dir=tmp_path / "cache", places_csv=places, model_id="fake-model")

    assert emb.available is False
    assert emb.candidates("Cleveland, OH") == []


def test_encoder_failing_mid_run_degrades_instead_of_raising(
    ready: Embedder, model: FakeModel
):
    assert ready.available is True
    model.fail_on = "query"

    assert ready.candidates("Cleveland, OH") == []
    assert ready.available is False
    assert ready.candidates_batch(["Paris"]) == [[]]


# --------------------------------------------------------------- build_cache


def test_build_cache_raises_when_the_model_cannot_be_loaded(
    tmp_path: Path, tax: Taxonomy, places: Path, install
):
    install(RuntimeError("no weights"))
    cache_dir = tmp_path / "cache"
    emb = Embedder(tax, cache_dir=cache_dir, places_csv=places)

    with pytest.raises(EmbedderUnavailable, match="no weights"):
        emb.build_cache()
    assert not emb.embeddings_path.exists()
    assert not emb.meta_path.exists()


def test_build_cache_leaves_no_temporary_files(ready: Embedder):
    ready.build_cache()
    written = sorted(p.name for p in ready.cache_dir.iterdir())
    assert written == sorted([EMBEDDINGS_FILENAME, META_FILENAME])


def test_build_cache_revives_a_previously_unavailable_embedder(
    tmp_path: Path, tax: Taxonomy, places: Path, model: FakeModel, monkeypatch
):
    outcomes = [RuntimeError("offline"), model]

    def loader(model_id: str):
        result = outcomes.pop(0)
        if isinstance(result, Exception):
            raise result
        return result

    monkeypatch.setattr(embedder_module, "_load_model", loader)
    emb = Embedder(tax, cache_dir=tmp_path / "cache", places_csv=places, model_id="fake-model")
    assert emb.available is False

    emb.build_cache()  # the model is loadable now

    assert emb.available is True
    assert ids(emb.candidates("Paris", k=1)) != []


# -------------------------------------------------------------- margin helper


def test_margin_is_the_gap_between_the_first_two_scores():
    assert margin([(1, 0.7), (2, 0.4), (3, 0.1)]) == pytest.approx(0.3)


@pytest.mark.parametrize("candidates", [[], [(1, 0.7)]])
def test_margin_without_a_runner_up_is_zero(candidates):
    assert margin(candidates) == 0.0


# ------------------------------------------------- the shipped data and model


@pytest.mark.skipif(not PLACES_CSV.exists(), reason="data/places.csv not present")
def test_shipped_csv_has_chain_strings_shared_by_several_nodes():
    """Keying anything by chain_str would silently merge 242 nodes into 119."""
    node_ids, chains = read_rows(PLACES_CSV)
    assert len(node_ids) == 37993
    assert len(set(node_ids)) == len(node_ids)
    counts = Counter(chains)
    duplicated = {chain: n for chain, n in counts.items() if n > 1}
    assert len(duplicated) == 119
    assert sum(duplicated.values()) == 242


@pytest.mark.skipif(
    not (REPO_CACHE / META_FILENAME).exists() or not PLACES_CSV.exists(),
    reason="shipped embedding cache not present",
)
def test_shipped_cache_metadata_matches_the_shipped_csv():
    meta = json.loads((REPO_CACHE / META_FILENAME).read_text(encoding="utf-8"))
    _, chains = read_rows(PLACES_CSV)
    assert meta["model_id"] == DEFAULT_MODEL_ID
    assert meta["chains_sha1"] == chains_digest(chains)
    assert meta["shape"][0] == len(chains)


def _shipped_cache_is_valid() -> bool:
    """True when the real cache is present and current, so no rebuild can start."""
    meta_path = REPO_CACHE / META_FILENAME
    if not (meta_path.exists() and (REPO_CACHE / EMBEDDINGS_FILENAME).exists()):
        return False
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        _, chains = read_rows(PLACES_CSV)
    except Exception:  # noqa: BLE001
        return False
    return meta.get("chains_sha1") == chains_digest(chains) and meta.get(
        "model_id"
    ) == DEFAULT_MODEL_ID


@pytest.mark.skipif(
    not PLACES_CSV.exists() or not _shipped_cache_is_valid(),
    reason="real model/cache unavailable; the rest of the suite covers the logic",
)
def test_real_model_end_to_end():
    """The one test that touches the real encoder. Skips when it is not loadable."""
    emb = Embedder(Taxonomy.load(PLACES_CSV), cache_dir=REPO_CACHE, places_csv=PLACES_CSV)
    if not emb.available:  # no weights on this machine and no network to get them
        pytest.skip("SentenceTransformer could not be loaded offline")

    got = emb.candidates("Cleveland, OH")

    assert len(got) == 10
    assert got[0][0] == 35682  # North America, United States, Ohio, Cleveland
    assert [score for _, score in got] == sorted((s for _, s in got), reverse=True)
    assert 0.0 < got[0][1] < 1.0
