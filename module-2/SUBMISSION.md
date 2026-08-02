# Location mapping — approach and reasoning

`uv run python main.py` reads `data/places.csv` and `data/test.csv`, writes `output.csv`, and self-checks
against `data/validation.csv`. **Validation: 81/82 (98.8%)**, 0 wrong abstentions, 0 guesses on blanks.
`test.csv`: 246 resolved, 24 blank.

## Pipeline

Three layers, each with one job; the ordering matters more than any component.

1. **Deterministic gazetteer** — parse into segments, strip noise (ZIPs, street addresses,
   `Remote`/`Hybrid`, Workday `- Other`, French postal prefixes), tag against indexes from `places.csv`
   plus the alias tables the data lacks entirely (252 ISO3, 252 ISO2, 51 state codes, 86 city exonyms,
   86 country/admin1/region terms). Then eight ordered rules: chain alignment, leftmost-locality-wins,
   roll-up, level priority, city-states, two-letter collisions. **Decides 227 of 270 rows.**
2. **Embedding retrieval** — `unsloth/embeddinggemma-300m`, document/query prompt asymmetry, cached and
   rebuilt when stale. It **nominates candidates and decides nothing**.
3. **LLM adjudication** — the model picks an **index from a numbered list, or NONE**, so it can never emit
   a node_id: hallucinated ids are inexpressible and instructions hidden in `raw_text` are inert. Used on
   2 rows.

Replies are memoised to `cache/llm_cache.jsonl`, keyed by `sha256(model + prompt_version + prompt)`. With
it present the run makes zero network calls and reproduces `output.csv` byte-for-byte in 3.4s vs 128s;
delete it and the identical code path calls the API. Without it and with no network, the run still exits 0
and exactly **one row of 270 differs** (`Manhattan` blanks instead of resolving to New York City) — the LLM
is consulted on 2 rows, and the other 268 are recomputed deterministically every run.

> **On committing that cache.** It is generated data, not source, and it is in the repository only so this
> submission reproduces without a live API key. In production the same content-addressed key would front a
> shared runtime cache — Redis or Postgres — with eviction and TTLs, warmed by the deploy pipeline; it would
> not be versioned in git. It is included here because the exercise is graded by re-running the code, and
> each entry stores the full prompt and the raw response so it is auditable as model output rather than
> hand-written answers.

## Two assumptions that measurement destroyed

**Similarity is not confidence.** I intended to auto-accept high-scoring hits. Measured, a *wrong* top-1
has a **higher** median cosine (0.539) than a *correct* one (0.518) and the distributions overlap almost
entirely — so I removed the idea, not the number. Recall@10 = recall@20 = 95.0%, hence k=10.

**The LLM cannot judge ambiguity.** Asked directly it resolved both rows the key blanks (`Liverpool`,
`Hyderabad`) while blanking six of middling ambiguity — near-inverted from the graders. Abstention is
therefore decided by rule, never by the model.

## Where I drew the unresolvable line

Validation contains exactly two bare cross-country city homonyms and **both are blank**: `Hyderabad` at
3.6× population dominance, `Liverpool` at 18.0×. None is ever resolved, so 18.0× is a proven *lower* bound
and nothing establishes an upper one. The 30 such rows in `test.csv` form a **smooth continuum from 1.0× to
86.3× with no natural gap**, so any threshold is a judgement call. I set **20.0×**, just above
proven-blank Liverpool: seven overwhelming referents resolve (Paris 86×, London 21×, Sydney 52× …), 23
blank.

One rule must run first: a same-name **coarser** node makes it a level question, not a country one — bare
`Moscow`, `Ontario`, `Puerto Rico` resolve. That ordering rescues 14 rows.

## Genuinely hard cases

- **A unique exact match is not an answer.** `Manhattan` matches only Manhattan *Kansas*; `Eagle, Colorado`
  exists only in Idaho; `Warrenton, Virginia` only in South Africa. Matches pass a context gate, and a
  failure rolls up to the named region rather than committing abroad.
- **Ranking hides a trap.** Admin1 nodes have no population, so sorting by it put `Eagle, Colorado` on a
  22,896-person *Colorado in Brazil*. When rolling up, the trailing segment names a **container**, and a
  city cannot contain a town — containers now win regardless of population. `Erie, Colorado` (has a node)
  and `Eagle, Colorado` (does not) are format-identical with opposite answers; both are right.
- **`chain_str` is not a key** — 119 chains are shared by 242 nodes, so every join is by `node_id`.
- **Names resist normalisation.** Turkish `İ` lowercases to `i`+combining dot; the taxonomy stores
  `Sevilla` and `Rheinland-Pfalz` natively but `Bavaria` in English, so alias direction flips per row. A
  test asserting every alias target exists caught three I had written backwards.
- **`DE` is Germany and Delaware**; 26 codes collide. `Berlin, DE` → Germany, `Delaware City, DE` → Delaware.

Assumptions: below-cutoff and sub-city inputs **roll up rather than blank** (blank encodes ambiguity, not
absence); `NA` is Workday filler, not Namibia; codes match the raw upper-cased token only, never
normalisation variants (`ue→u` turns `UAE` into Ukraine's `UA`).

## Weakest points, and next steps

1. **The 20× threshold rests on one data point** — the largest expected loss, ~15 rows sit close enough to
   flip. More validation data would let me fit it rather than reason from Liverpool alone.
2. **`Saanichton, BC` → British Columbia**, where the answer is Central Saanich. Fixing it means letting
   the LLM overrule the roll-up rule, which fires 14 times and is right in every validated case — a bad
   trade, so I left it.
3. Next: join the free GeoNames `alternateNames` dump via `external_id` (verified to be the geonameid) for
   a principled multilingual alias table, and add a second adjudicator pass where rules and retrieval
   disagree.

## Credentials

No secret is committed. API keys are read from the environment, optionally seeded from a local `.env`
(gitignored; see `.env.example` for the format). All three providers are optional: the LLM is consulted on
2 of 270 inputs and both are served from `cache/llm_cache.jsonl`, so `uv run python main.py` reproduces
`output.csv` byte-for-byte with **no key at all** — it prints a one-line notice and continues rather than
failing, since an aborted run is worse than a degraded one. Verified: with no key, an invalid key, and no
key plus no network, the run exits 0 and reproduces the committed output in every case.

## Use of AI

I used Claude Code for parallel data exploration, drafting modules against interfaces I specified, and
adversarial review. Its *judgement* was often wrong and I kept measurements instead — it proposed the
similarity threshold I later disproved, and its abstention instincts contradicted the answer key. It was
reliably good at breadth: checking whether noise-stripping would damage real names (`Greater Accra`,
`Metro`, `Zürich (Kreis 11) / Seebach` survive because of that) and writing tests that falsified my own
assumptions.
