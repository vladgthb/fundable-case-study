# Case study — free-text location mapping

Map every location string in `data/test.csv` to a node in `data/places.csv`.

We recommend experimenting with solutions that use embeddings and an LLM.

## Setup

Python 3.12, dependencies pinned in `pyproject.toml` and locked in `uv.lock`.
[Install uv](https://docs.astral.sh/uv/getting-started/installation/), then:

```sh
uv sync                # creates .venv with the exact locked versions
```

`uv sync` reads `.python-version` and downloads CPython 3.12 itself if you don't have
it — you do not need to install a Python first.

## Files

| file | what it is |
|---|---|
| `data/places.csv` | the location taxonomy — 37,993 nodes. Columns: `node_id, name, level, parent_id, population, external_id, chain_str` |
| `data/test.csv` | 270 location strings to map. One column: `raw_text` |
| `data/validation.csv` | 82 further strings *with* our answers, in the exact format your `output.csv` must match. Not graded — use it to check yourself |
| `main.py` | you write this — the single entry point that produces `output.csv` |
| `output.csv` | you produce this — your answers, written to the repo root and committed |
| `SUBMISSION.md` | you write this too — your methodology and reasoning |

## The taxonomy

Four levels, linked by `parent_id`:

```
continent (7)  ->  country (252)  ->  admin1 (3,865)  ->  city (33,869)
```

`admin1` is the state / province / canton / prefecture tier. `chain_str` is the node's
full path, pre-computed — e.g. `North America, United States, Ohio, Cleveland`.

Two properties of the data that matter:

- **Cities are filtered by population.** Places below roughly 15,000 people are not in
  the taxonomy at all.
- **There are no tiers other than these four.** No sub-city units — boroughs,
  neighborhoods, districts, arrondissements — and nothing between state and city, so no
  US counties, French départements, or UK ceremonial counties.

## Rules

**1. Map to the most granular node the text supports.**

Go as deep as the text identifies *and* the taxonomy carries. Some examples:

- `USA` -> `North America, United States` // Nothing here identifies a state or a city
- `Brooklyn, NYC` -> `North America, United States, New York, New York City` // Brooklyn itself is not a node, so New York City is as granular as we can go
- `Kent, CT` -> `North America, United States, Connecticut` // Kent is below the population cutoff, so the state is as deep as the taxonomy goes

**2. Leave `node_id` blank when the string cannot be resolved.**

If the text does not contain enough information to pick a single node, leave it blank
rather than guessing.

`data/validation.csv` contains at least one input we consider unresolvable, shown with a
blank answer. It is not the only one in the exercise.

## Output

Write `output.csv` in the repo root — one row per input, in the same order as
`data/test.csv`. `data/validation.csv` is written in exactly this format, so you can
diff your output against it directly.

```csv
raw_text,node_id,chain_str
"Hong Kong, HKG",17221,"Asia, Hong Kong, Hong Kong"
"Vienna, AUT",4695,"Europe, Austria, State of Vienna, Vienna"
United States,241,"North America, United States"
Hyderabad,,
```

- `raw_text` — copied verbatim from `data/test.csv`
- `node_id` — the matching `node_id` from `data/places.csv`, or blank
- `chain_str` — that node's `chain_str`, copied from `data/places.csv`. Leave blank when
  `node_id` is blank.

`chain_str` is redundant with `node_id` on purpose: it makes your answers readable and
lets you catch your own off-by-one joins.

## Running it

One entry point, one command:

```
uv run python main.py
```

That command must read `data/places.csv` and `data/test.csv` and write `output.csv` to
the repo root in exactly the format above — same columns, same row order, one row per
input. No manual steps, no notebook cells to execute in sequence, no intermediate files
we have to generate ourselves. If you cache anything, such as embeddings, `main.py`
should build the cache when it is missing.

We will clone your submission and run `uv sync && uv run python main.py`, then compare
the `output.csv` it produces against our answer key. A few consequences of that:

- If you need a package that isn't already installed, add it with `uv add <package>` and
  commit the updated `pyproject.toml` and `uv.lock`. `uv sync` on our end then installs
  it too. Don't `pip install` into your venv without recording it — it works for you and
  breaks for us.
- If you call an external API, it has to be free, and the key has to be hardcoded in the
  repo so that command works without us signing up for anything. Use a throwaway key you
  are willing to expose and rotate afterwards.
- Nothing paid, and nothing that needs an account we don't have.
- The run has to finish. If `uv run python main.py` crashes or hangs on our machine, that
  is a point reduction, so treat the failure paths as part of the work rather than
  assuming a clean path.

## Embeddings

Use the packages already installed. `uv sync` gives you `sentence-transformers` and
torch — no API key, no quota, no signup. Stay inside that environment: models needing
`trust_remote_code` or extra packages can't be run on our end. Anything that loads with
a stock `sentence-transformers` install is fair game; tell us which one you used.

We found `unsloth/embeddinggemma-300m` (768 dimensions) fast and accurate enough — a full
pass over the taxonomy takes about a minute on a GPU, a few minutes on CPU.

It is an ungated mirror of `google/embeddinggemma-300m` — same weights, without the
license click-through.

```python
from sentence_transformers import SentenceTransformer

# chains: the chain_str column of places.csv; raw_texts: the raw_text column of test.csv
m = SentenceTransformer("unsloth/embeddinggemma-300m")
D = m.encode(chains, prompt_name="document", normalize_embeddings=True)
Q = m.encode(raw_texts, prompt_name="query", normalize_embeddings=True)
scores = Q @ D.T          # normalized, so a dot product is cosine similarity
```

The model uses a different prompt template for queries than for documents, and
embedding both sides the same way costs you accuracy. Encoding the taxonomy is a
one-time cost — `np.save` the result.

## LLM

We recommend a free account with one of:

- [NVIDIA Build](https://build.nvidia.com/) — the best free rate limits we found
- [Google AI Studio](https://aistudio.google.com/)
- [OpenRouter](https://openrouter.ai/)

All three have free tiers that comfortably cover a few hundred inputs, and all three can be called
through an OpenAI-compatible endpoint. Hardcode the key as described above so
`uv run python main.py` works on our end.

Free tiers rate-limit and occasionally just fail, so wrap your calls in retries with
backoff and catch errors around them. A 429 or a dropped connection partway through
should not take the whole run down — retry, and if a call is still failing, fall back to
a blank `node_id` for that row and keep going. Remember that a run that does not finish
is a point reduction.

## Submission

Three deliverables.

**`main.py`** — the runnable entry point. `uv run python main.py` reads `data/places.csv`
and `data/test.csv` and writes `output.csv` in the format above, with no manual steps.

**`output.csv`** — commit the file your own run produced, in the repo root. We rerun
`main.py` ourselves, so this is what we compare our run against; if the two disagree,
we will want to know why.

**`SUBMISSION.md`** — your approach and your reasoning, not just the numbers. Max 1 page.

- **How the pipeline works**, end to end. Enough that we can follow `main.py` without
  reverse-engineering it.
- **The cases that were genuinely hard**, and how you handled them. Homonyms, missing
  tiers, non-English names, strings carrying more than one place.
- **Where you decided a string was unresolvable**, and what made you draw the line there.
- **What you would do with more time**, and where you think your current answers are
  weakest.

We would rather read a clear account of a method with known limits than a confident one
that hides them.
