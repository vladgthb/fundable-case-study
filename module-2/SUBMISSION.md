# Location mapping — approach and reasoning

`uv run python main.py` reads `data/places.csv` and `data/test.csv`, writes `output.csv`, and self-checks
against `data/validation.csv`. **Validation: 81/82 (98.8%)**, 0 wrong abstentions, 0 guesses on blanks.
`test.csv`: 246 resolved, 24 blank. 651 tests, no network.

## Pipeline

Three layers; the ordering matters more than any component.

1. **Deterministic gazetteer** — parse into segments, strip noise (ZIPs, street addresses, `Remote`,
   Workday `- Other`, French postal prefixes), tag against indexes from `places.csv` plus the alias tables
   the data lacks entirely (252 ISO3, 252 ISO2, 51 state codes, 86 city exonyms, 88 country/admin1/region
   terms). Then ordered rules: chain alignment, leftmost-locality-wins, roll-up, level priority,
   city-states, two-letter collisions. **Decides 228 of 270.**
2. **Embedding retrieval** — `unsloth/embeddinggemma-300m`, document/query prompt asymmetry, cached and
   rebuilt when stale. It **nominates candidates and decides nothing.**
3. **LLM adjudication** — the model picks an **index from a numbered list, or NONE**, so it can never emit
   a node_id: hallucinated ids are inexpressible and instructions inside `raw_text` cannot mint one.
   Consulted on **1 row**.

Layer attribution over 270: deterministic 228, city-state 7, dominance-resolved 7, dominance-blank 24,
level-priority 3, LLM 1.

## Two assumptions that measurement destroyed

**Similarity is not confidence.** I intended to auto-accept high-scoring hits. Measured, a *wrong* top-1
has a **higher** median cosine (0.539) than a *correct* one (0.518) and the distributions overlap almost
entirely — so I removed the idea, not the number. Recall@10 = recall@20 = 95.0%, hence k=10.

**The LLM cannot judge ambiguity.** Asked directly it resolved both rows the key blanks (`Liverpool`,
`Hyderabad`) while abstaining on six of middling ambiguity — near-inverted. Abstention is decided by rule.

## Where I drew the unresolvable line

Validation contains exactly two bare cross-country city homonyms and **both are blank**: `Hyderabad` at
3.6× population dominance, `Liverpool` at 18.0×. None is ever resolved, so 18.0× is a lower bound with no
upper bound known. The 31 such rows in `test.csv` form a **smooth continuum from 1.0× to 86.3× with no
natural gap**, so any threshold is a judgement call. I set **20.0×**, just above proven-blank Liverpool:
seven overwhelming referents resolve (Paris 86×, London 21×, Sydney 52× …) and 24 blank. All 24 blanks are
this shape.

A coarse reading is checked first, but only wins if it is genuinely the bigger place — measured by
descendant population, since `admin1` rows carry none. Bare `Florida` is the US state (13.3M in
descendants), `Moscow` and `San Juan` are the cities nested inside their same-name regions, and
`Manchester` blanks at 5.2× rather than resolving to a Jamaican parish.

## Genuinely hard cases

- **A unique exact match is not an answer.** `Manhattan` matches only Manhattan *Kansas*. Matches pass a
  context gate; a failure rolls up to the named region rather than committing abroad.
- **Ranking hides a trap, twice.** `admin1` rows have no population, so any population sort silently
  degrades to node_id order. It put `Eagle, Colorado` on a Brazilian *Colorado*, and later put bare
  `Florida` on a Puerto Rican region with zero cities. Both are now decided by comparable magnitude.
- **`chain_str` is not a key** — 119 chains are shared by 242 nodes, so every join is by `node_id`.
- **Names resist normalisation.** Turkish `İ` lowercases to `i`+combining dot; the taxonomy stores
  `Sevilla` and `Rheinland-Pfalz` natively but `Bavaria` in English, so alias direction flips per row. A
  test asserting every alias target exists caught three I had written backwards.
- **`DE` is Germany and Delaware**; 26 codes collide. `Berlin, DE` → Berlin, Germany;
  `Delaware City, DE - Other, USA` → Delaware.

Assumptions: below-cutoff and sub-city inputs **roll up rather than blank**; a wrong region is tolerated
when the city is unique in-country (validated by `Zonhoven, Limburg` → the city Zonhoven, which sits
under Flanders, not the stated Limburg); `NA` is Workday
filler, not Namibia; codes match the raw upper-cased token only, never normalisation variants (`ue→u` turns
`UAE` into Ukraine's `UA`).

## Weakest points, and next steps

1. **The 20× threshold rests on one data point** — the largest expected loss; `San Antonio` (17.4×) and
   `Dublin` (17.7×) blank just below the line, `Samara` (23.3×) resolves just above.
2. **`Saanichton, BC` → British Columbia**, where the answer is Central Saanich. Fixing it means letting
   the LLM overrule the roll-up rule, which is right in the other validated roll-ups — a bad trade.
3. **Reproducibility has one seam**: the `Manhattan` cache key hashes a prompt containing embedding
   candidates, so different BLAS could reorder them, miss the cache, and blank that row.
4. Next: join the GeoNames `alternateNames` dump via `external_id` for a principled alias table.

## Credentials

No secret is committed; keys are read from the environment or a gitignored `.env` (see `.env.example`).
All providers are optional — the one LLM row is served from `cache/llm_cache.jsonl`, so the run reproduces
`output.csv` byte-for-byte with **no key at all**, printing a notice and continuing rather than failing.
Verified with no key, an invalid key, and no key plus no network. An earlier commit did inline a
24-hour throwaway key while the layer was being built; it has been removed and revoked.

## Use of AI

I used Claude Code for parallel exploration, drafting modules against interfaces I specified, and
adversarial review. Its *judgement* was often wrong and I kept measurements instead — it proposed the
similarity threshold I later disproved, and its abstention instincts contradicted the answer key. It was
reliably good at breadth: checking whether noise-stripping would damage real names (`Greater Accra`,
`Zürich (Kreis 11) / Seebach` survive because of that) and writing tests that falsified my assumptions —
including an adversarial audit that caught the `Florida` ranking bug above.
