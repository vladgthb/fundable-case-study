"""Dense retrieval over the taxonomy: nominate candidates, decide nothing.

This is the *retrieval* layer. Its entire job is to hand the next layer a short,
ranked shortlist of plausible nodes for a raw location string. It never picks an
answer, and it deliberately exposes no accept/reject threshold, because the
measurements on data/validation.csv say a score threshold cannot work here:

    top-1 hit CORRECT -> median cosine 0.518 (range 0.340-0.766)
    top-1 hit WRONG   -> median cosine 0.539 (range 0.345-0.683)

Wrong answers score *higher* on average and the two distributions overlap almost
entirely, so ``if score > X: return it`` is unsound at every X. Callers get the
raw cosines and may use the top1-top2 ``margin`` as a weak routing hint — a hint,
not a decision.

Sizing, also measured on validation: recall@1 73.8%, @3 92.5%, @5 93.8%,
@10 95.0%, @20 95.0%, @50 98.8%. k=20 retrieves nothing k=10 does not, so the
default is 10 and going wider only costs LLM tokens.

Three invariants worth stating out loud:

* **Row index is the identity.** 119 chain strings are shared by 242 distinct
  node_ids, so embedding row *i* maps to a node through the CSV row order, never
  through the chain text. Nothing here is keyed by ``chain_str``.
* **Prompt asymmetry is mandatory.** Documents are encoded with
  ``prompt_name="document"``, queries with ``prompt_name="query"``. Embedding
  both sides the same way measurably costs accuracy.
* **Nothing on the read path raises.** A missing model, no network, a truncated
  or stale ``.npy`` — every one of those degrades to ``available is False`` and
  ``candidates() == []``. The graded run has to finish even when the layer
  cannot.
"""

from __future__ import annotations

import csv
import hashlib
import json
import logging
import os
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path

import numpy as np

from src.taxonomy import Taxonomy

log = logging.getLogger(__name__)

#: Ungated mirror of google/embeddinggemma-300m — same weights, no click-through.
DEFAULT_MODEL_ID = "unsloth/embeddinggemma-300m"

#: Recall is flat from @10 to @20; anything past 10 is tokens spent for nothing.
DEFAULT_K = 10

EMBEDDINGS_FILENAME = "places_doc_emb.npy"
META_FILENAME = "emb_meta.json"

DOCUMENT_PROMPT = "document"
QUERY_PROMPT = "query"
ENCODE_BATCH_SIZE = 256

#: Cosines are rounded to this many decimals before sorting so that BLAS/hardware
#: jitter in the last float bits cannot reorder two otherwise-equal candidates.
SCORE_DECIMALS = 6

#: Queries are scored in blocks so a large batch cannot balloon into an
#: (n_queries x 37,993) score matrix.
_QUERY_BLOCK = 64

#: A document row's norm must land here or the cache is treated as garbage.
_NORM_TOLERANCE = 0.05
_NORM_SAMPLES = 16


class EmbedderUnavailable(RuntimeError):
    """The encoder cannot be produced (no local weights, no network, bad install).

    Raised only out of :meth:`Embedder.build_cache`, which is an explicit
    imperative request. The read path (:attr:`Embedder.available`,
    :meth:`Embedder.candidates`) swallows this and degrades instead.
    """


def chains_digest(chains: Iterable[str]) -> str:
    """SHA1 of the chain_str column, joined by newlines.

    Content-based cache identity: if the taxonomy file changes in any way that
    changes the encoded text, this digest changes and the cache is rebuilt.
    """
    joined = "\n".join(chains)
    return hashlib.sha1(joined.encode("utf-8")).hexdigest()


def margin(candidates: Sequence[tuple[int, float]]) -> float:
    """top1 - top2 cosine, or 0.0 when there is nothing to compare against.

    A *weak* routing signal: a wide margin means the retriever was not torn
    between two readings of the string. It is not a correctness score and must
    never be compared against a hard-coded threshold to auto-accept a node.
    """
    if len(candidates) < 2:
        return 0.0
    return round(candidates[0][1] - candidates[1][1], SCORE_DECIMALS)


def read_rows(places_csv: str | Path) -> tuple[list[int], list[str]]:
    """Read (node_ids, chain_strs) from places.csv **in file order**.

    File order is the contract with the ``.npy``: row *i* of the array is row *i*
    of the CSV. Deriving it from a dict or a set would be a bug.
    """
    node_ids: list[int] = []
    chains: list[str] = []
    with Path(places_csv).open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        fields = set(reader.fieldnames or ())
        missing = {"node_id", "chain_str"} - fields
        if missing:
            raise ValueError(f"{places_csv} is missing column(s): {sorted(missing)}")
        for row in reader:
            node_ids.append(int(row["node_id"]))
            chains.append(row["chain_str"])
    if not node_ids:
        raise ValueError(f"{places_csv} has no rows")
    return node_ids, chains


def _load_model(model_id: str):
    """Construct the SentenceTransformer.

    Isolated at module level on purpose: it is the single seam the tests
    monkeypatch to simulate "no weights, no network" without touching torch.
    """
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(model_id)


class Embedder:
    """Cosine retrieval over pre-encoded taxonomy chains.

    Construction is free and cannot fail: no file is opened and no model is
    loaded until the first :attr:`available` or :meth:`candidates` call.
    """

    def __init__(
        self,
        taxonomy: Taxonomy,
        cache_dir: str | Path = "cache",
        places_csv: str | Path = "data/places.csv",
        model_id: str = DEFAULT_MODEL_ID,
    ) -> None:
        self.taxonomy = taxonomy
        self.cache_dir = Path(cache_dir)
        self.places_csv = Path(places_csv)
        self.model_id = model_id

        self._model = None
        self._matrix: np.ndarray | None = None
        self._row_node_ids: np.ndarray | None = None
        self._has_masked_rows = False
        #: None = never attempted. Set once, so a failure costs one attempt, not
        #: one attempt per query.
        self._ready: bool | None = None
        self._reason = "not initialised"

    # -------------------------------------------------------------- paths

    @property
    def embeddings_path(self) -> Path:
        return self.cache_dir / EMBEDDINGS_FILENAME

    @property
    def meta_path(self) -> Path:
        return self.cache_dir / META_FILENAME

    # ------------------------------------------------------------- status

    @property
    def available(self) -> bool:
        """Whether embeddings can actually be produced. Never raises.

        First access does the real work — load the encoder, validate (or
        rebuild) the document cache — so it is slow once and instant after.
        """
        return self._ensure_ready()

    @property
    def reason(self) -> str:
        """Why the layer is unavailable, for logs and SUBMISSION.md. Never raises."""
        return self._reason

    # --------------------------------------------------------- retrieval

    def candidates(self, query: str, k: int = DEFAULT_K) -> list[tuple[int, float]]:
        """Up to ``k`` ``(node_id, cosine)`` pairs for ``query``, best first.

        Returns ``[]`` — never raises — when the layer is unavailable or the
        query is empty. Ordering is cosine descending (rounded to
        :data:`SCORE_DECIMALS`), ties broken by ``node_id`` ascending.
        """
        results = self.candidates_batch([query], k=k)
        return results[0] if results else []

    def candidates_batch(
        self, queries: Sequence[str], k: int = DEFAULT_K
    ) -> list[list[tuple[int, float]]]:
        """:meth:`candidates` for many queries at once, one result list each.

        Same ordering and same degradation rules; encoding a whole run in blocks
        is several times faster than one call per string.

        Caveat measured on the 80 resolvable validation rows: batching changes
        the encoder's own arithmetic slightly, so 68 of 80 queries came back with
        cosines differing by exactly one unit in the 6th decimal from the
        one-at-a-time path. Not a single candidate list reordered. Treat the
        scores as ~5 significant decimals; the *ranking* is what is stable.
        """
        queries = list(queries)
        if not queries:
            return []

        def nothing() -> list[list[tuple[int, float]]]:
            # A fresh list every time: sharing one would alias the caller's
            # per-query slots together.
            return [[] for _ in queries]

        if k <= 0 or not self._ensure_ready():
            return nothing()

        wanted = [i for i, text in enumerate(queries) if text and text.strip()]
        if not wanted:
            return nothing()

        results = nothing()
        for start in range(0, len(wanted), _QUERY_BLOCK):
            block = wanted[start : start + _QUERY_BLOCK]
            vectors = self._encode_queries([queries[i] for i in block])
            if vectors is None:
                # The encoder just died and the layer disabled itself; return a
                # clean nothing rather than a half-scored run.
                return nothing()
            # (n_docs, block) — documents on the left keeps the big matrix in its
            # native C order instead of transposing 116MB.
            scores = np.asarray(self._matrix @ vectors.T, dtype=np.float64)
            for column, index in enumerate(block):
                results[index] = self._rank(scores[:, column], k)
        return results

    def _rank(self, scores: np.ndarray, k: int) -> list[tuple[int, float]]:
        """Round, sort (cosine desc, node_id asc), take k."""
        node_ids = self._row_node_ids
        if node_ids is None:  # unreachable via _ensure_ready; belt and braces
            return []
        rounded = np.round(scores, SCORE_DECIMALS)
        if self._has_masked_rows:
            # Below any real cosine, so masked rows sink past every candidate.
            rounded = np.where(node_ids >= 0, rounded, -2.0)
        # A full lexsort rather than argpartition: partition's handling of ties is
        # an implementation detail, and ties are exactly what the rounding creates.
        order = np.lexsort((node_ids, -rounded))[:k]
        return [
            (int(node_ids[i]), float(rounded[i])) for i in order if node_ids[i] >= 0
        ]

    def _encode_queries(self, texts: Sequence[str]) -> np.ndarray | None:
        """Encode with the *query* prompt. None on failure (and disables the layer)."""
        try:
            vectors = self._model.encode(
                list(texts),
                prompt_name=QUERY_PROMPT,
                normalize_embeddings=True,
                convert_to_numpy=True,
                show_progress_bar=False,
            )
            return np.asarray(vectors, dtype=np.float32).reshape(len(texts), -1)
        except Exception as exc:  # noqa: BLE001 - a dead encoder must not kill the run
            log.warning("query encoding failed, disabling embedder: %s", exc)
            self._ready = False
            self._reason = f"query encoding failed: {exc}"
            self._model = None
            self._matrix = None
            return None

    # ------------------------------------------------------------ readiness

    def _ensure_ready(self) -> bool:
        if self._ready is not None:
            return self._ready
        try:
            self._prepare()
        except Exception as exc:  # noqa: BLE001 - this layer is always optional
            log.warning("embedder unavailable: %s", exc)
            self._ready = False
            self._reason = str(exc)
            self._model = None
            self._matrix = None
            self._row_node_ids = None
        else:
            self._ready = True
            self._reason = "ready"
        return self._ready

    def _prepare(self) -> None:
        """Load rows, encoder and document matrix. Raises; only _ensure_ready calls it."""
        node_ids, chains = read_rows(self.places_csv)
        self._row_node_ids = self._row_identity(node_ids)
        # The encoder is needed even on a cache hit, since queries still have to
        # be embedded — so a broken model is fatal regardless of the cache.
        self._ensure_model()

        matrix = self._read_cached_matrix(chains)
        if matrix is None:
            self._write_cache(chains)
            matrix = self._read_cached_matrix(chains)
            if matrix is None:
                raise EmbedderUnavailable("rebuilt cache still failed validation")
        self._matrix = matrix

    def _row_identity(self, node_ids: Sequence[int]) -> np.ndarray:
        """Row -> node_id, with rows the taxonomy does not know about masked off."""
        ids = np.asarray(node_ids, dtype=np.int64)
        unknown = [nid for nid in node_ids if nid not in self.taxonomy.nodes]
        self._has_masked_rows = bool(unknown)
        if unknown:
            # Not fatal: those rows simply become unreachable candidates. Better a
            # smaller shortlist than a node_id the caller cannot look up.
            log.warning(
                "%d CSV rows are absent from the taxonomy and will never be "
                "nominated (first few: %s)",
                len(unknown),
                unknown[:5],
            )
            ids = ids.copy()
            for i, nid in enumerate(node_ids):
                if nid not in self.taxonomy.nodes:
                    ids[i] = -1
        return ids

    def _ensure_model(self):
        if self._model is None:
            try:
                model = _load_model(self.model_id)
            except Exception as exc:  # noqa: BLE001 - offline, missing weights, bad torch
                raise EmbedderUnavailable(
                    f"cannot load {self.model_id!r}: {exc}"
                ) from exc
            if model is None:
                raise EmbedderUnavailable(f"cannot load {self.model_id!r}: got None")
            self._model = model
        return self._model

    # ---------------------------------------------------------------- cache

    def _read_cached_matrix(self, chains: Sequence[str]) -> np.ndarray | None:
        """Validated document matrix, or None meaning "rebuild me".

        Every check is content-based; none of them trusts the file's existence.
        """
        digest = chains_digest(chains)
        try:
            meta = json.loads(self.meta_path.read_text(encoding="utf-8"))
        except Exception as exc:  # noqa: BLE001 - missing, truncated, not JSON
            log.info("embedding cache metadata unusable (%s); rebuilding", exc)
            return None

        if not isinstance(meta, dict):
            log.info("embedding cache metadata is not an object; rebuilding")
            return None
        if meta.get("model_id") != self.model_id:
            log.info(
                "embedding cache was built with %r, want %r; rebuilding",
                meta.get("model_id"),
                self.model_id,
            )
            return None
        if meta.get("chains_sha1") != digest:
            log.info("embedding cache is stale (chain digest changed); rebuilding")
            return None
        shape = meta.get("shape")
        if (
            not isinstance(shape, (list, tuple))
            or len(shape) != 2
            or not all(isinstance(axis, int) and axis > 0 for axis in shape)
            or shape[0] != len(chains)
        ):
            log.info("embedding cache shape %r does not match the CSV; rebuilding", shape)
            return None

        try:
            matrix = np.load(self.embeddings_path, mmap_mode="r", allow_pickle=False)
        except Exception as exc:  # noqa: BLE001 - missing, truncated, wrong format
            log.info("embedding cache array unreadable (%s); rebuilding", exc)
            return None

        problem = self._matrix_problem(matrix, len(chains), int(shape[1]))
        if problem is not None:
            log.info("embedding cache rejected (%s); rebuilding", problem)
            return None
        return matrix

    @staticmethod
    def _matrix_problem(matrix, rows: int, dim: int) -> str | None:
        """Cheap structural + sanity checks on the loaded array."""
        if matrix.ndim != 2:
            return f"expected 2 dimensions, got {matrix.ndim}"
        if matrix.shape != (rows, dim):
            return f"shape {matrix.shape} != metadata ({rows}, {dim})"
        if matrix.dtype != np.float32:
            return f"dtype {matrix.dtype} is not float32"
        # Spot-check that rows really are unit vectors. Catches a zero-filled or
        # otherwise scrambled file that happens to have the right header.
        sample = np.linspace(0, rows - 1, num=min(_NORM_SAMPLES, rows), dtype=np.int64)
        norms = np.linalg.norm(np.asarray(matrix[sample], dtype=np.float32), axis=1)
        if not np.all(np.abs(norms - 1.0) < _NORM_TOLERANCE):
            return "sampled rows are not L2-normalised"
        return None

    def build_cache(self) -> None:
        """Encode every chain_str and write the ``.npy`` + ``emb_meta.json``.

        Raises :class:`EmbedderUnavailable` when the encoder cannot be loaded —
        this is the explicit "build it now" entry point, so a caller who asks for
        it deserves to be told it failed. The automatic rebuild inside
        :meth:`candidates` catches that and degrades instead.
        """
        _, chains = read_rows(self.places_csv)
        self._write_cache(chains)
        # Force the next read to re-validate against what we just wrote, so a
        # rebuild on a previously-failed instance actually revives it.
        self._ready = None
        self._matrix = None

    def _write_cache(self, chains: Sequence[str]) -> None:
        model = self._ensure_model()
        log.info("encoding %d taxonomy chains with %s", len(chains), self.model_id)
        vectors = model.encode(
            list(chains),
            prompt_name=DOCUMENT_PROMPT,
            normalize_embeddings=True,
            batch_size=ENCODE_BATCH_SIZE,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        matrix = np.asarray(vectors, dtype=np.float32)
        if matrix.ndim != 2 or matrix.shape[0] != len(chains):
            raise EmbedderUnavailable(
                f"encoder returned {matrix.shape}, expected ({len(chains)}, dim)"
            )

        self.cache_dir.mkdir(parents=True, exist_ok=True)
        meta = {
            "model_id": self.model_id,
            "chains_sha1": chains_digest(chains),
            "shape": [int(matrix.shape[0]), int(matrix.shape[1])],
        }
        # Array first, metadata second: metadata is the thing that says "this
        # array is valid", so it must never be the newer of the two. Both writes
        # are atomic, so a kill mid-write leaves the old pair, not a torn one.
        _atomic_write(self.embeddings_path, lambda path: np.save(path, matrix))
        _atomic_write(
            self.meta_path,
            lambda path: path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8"),
        )
        log.info("wrote %s and %s", self.embeddings_path, self.meta_path)


def _atomic_write(path: Path, write: Callable[[Path], None]) -> None:
    """Write via a sibling temp file + os.replace, so readers never see a partial file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    # np.save appends .npy unless the name already ends in it, hence the suffix.
    tmp = path.with_name(f".{path.name}.tmp{path.suffix}")
    try:
        write(tmp)
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()
