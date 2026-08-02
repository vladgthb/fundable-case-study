# Module 1 — Company Search

**`POST /api/v1/companies/search`** · Bearer auth · `{success, data, meta}` envelope · snake_case, ISO-8601, USD, permalinks.

**Why a new route.** Two of the brief's four conditions cannot be expressed on `POST /companies` today. `industries[]` is OR-only, so "AI *and* biotech" is unrequestable. The only round-date filter, `latest_deal.date_start/date_end`, constrains the most recent round: a company whose 2024 Series B was followed by a 2025 Series C is invisible to "raised in 2024". Not missing parameters — a missing shape: named sections carry no boolean structure and no "some related record matches". One schema addition follows: a `funding_rounds` relation, the per-round history today's payload summarises as `num_funding_rounds` + `latest_deal`. New path, not a `filter` key on the live route.

## Filter grammar

One field, `filter`, holding a tree of five node shapes:

```
leaf    {"field": <path>, "op": <op>, "value": <v>}
and/or  {"and": [node, …]}   {"or": [node, …]}
not     {"not": node}
exists  {"any": {"relation": <rel>, "where": node, "min_count": 1}}
```

Dotted paths address to-one objects (`location.country.permalink`, `latest_deal.type`). To-many relations — `industries`, `funding_rounds`, `investors` — are reachable **only** through `any`: exactly one way to filter a collection. Predicates inside one `any` bind to the **same** related row (`EXISTS`); separate `any` blocks bind independently. `min_count` (default 1) counts matching rows; `{"not": {"any": …}}` is `NOT EXISTS`.

Ops are typed per field: `eq`/`in` for enums, ids, permalinks; `eq`/`gte`/`lte`/`between` for numbers and dates; `is_null` for all. `between` is inclusive, UTC. Comparisons are false for NULL; `not` does not promote it — use `is_null`. `GET /companies/filter_fields` (0 credits, like the taxonomy resolvers) returns the registry — path, type, ops, relation — which generates the JSON Schema, the frontend's filter rows and the MCP tool input, paths as an enum so a model cannot invent one. A new column or relation is a registry row and **zero new request fields**.

```jsonc
// same row: a 2024 round this investor joined. `any` nests one level.
{"any": {"relation": "funding_rounds", "where": {"and": [
  {"field": "date", "op": "between", "value": ["2024-01-01", "2024-12-31"]},
  {"any": {"relation": "investors", "where": {"field": "id", "op": "eq", "value": "<uuid>"}}}]}}}
// OR across two different fields
{"or": [{"field": "ipo_status", "op": "eq", "value": "public"},
        {"field": "total_raised", "op": "gte", "value": 100000000}]}
```

Crunchbase's flat-AND `query` array needs `includes` vs `includes_all` and still cannot OR two fields; People Data Labs exposes raw Elasticsearch `bool` — unbounded and reliably malformed by LLMs. A closed grammar fits one schema. Guardrails: depth ≤ 6, ≤ 64 leaves, ≤ 8 `any`, ≤ 100 values per `in`, statement timeout. Unknown permalinks return 400 naming the field and pointing at the free `/location/search` and `/industry/search`, not today's silent zero-result — the worst failure mode for an agent.

## Example request

```json
{
  "filter": {"and": [
    {"field": "location.country.permalink", "op": "in", "value": ["united-states", "canada"]},
    {"any": {"relation": "industries", "where": {"field": "permalink", "op": "eq", "value": "artificial-intelligence"}}},
    {"any": {"relation": "industries", "where": {"field": "permalink", "op": "eq", "value": "biotechnology"}}},
    {"field": "total_raised", "op": "gte", "value": 5000000},
    {"any": {"relation": "funding_rounds", "where": {"field": "date", "op": "between", "value": ["2024-01-01", "2024-12-31"]}}}
  ]},
  "fields": ["name", "domain", "total_raised", "location.country.name", "industries.permalink", "funding_rounds.date", "funding_rounds.type"],
  "sort": [{"field": "total_raised", "direction": "desc"}],
  "page_size": 2
}
```

Two industry blocks, not one `in`: `in` is OR, two blocks are AND.

## Example response

```json
{
  "success": true,
  "data": {"companies": [
    {"id": "1c9f4a02-6d31-4b77-9e0a-4f21c8b5de10", "name": "Helix Compute", "domain": "helixcompute.com",
     "total_raised": 120000000,
     "location": {"country": {"name": "United States"}},
     "industries": [{"permalink": "artificial-intelligence"}, {"permalink": "biotechnology"}, {"permalink": "drug-discovery"}],
     "funding_rounds": [{"date": "2025-02-11", "type": "SERIES_C"}, {"date": "2024-05-30", "type": "SERIES_B"}]},
    {"id": "8a41d0b7-2e55-4c19-b7a3-6d0f9e34c930", "name": "Northwind Bio", "domain": "northwindbio.ca",
     "total_raised": 120000000,
     "location": {"country": {"name": "Canada"}},
     "industries": [{"permalink": "artificial-intelligence"}, {"permalink": "biotechnology"}],
     "funding_rounds": [{"date": "2024-11-02", "type": "SERIES_B"}]}
  ]},
  "meta": {"total_count": 218, "page": 0, "page_size": 2,
    "sort": [{"field": "total_raised", "direction": "desc"}, {"field": "id", "direction": "asc"}],
    "next_cursor": "eyJ0b3RhbF9yYWlzZWQiOjEyMDAwMDAwMCwiaWQiOiI4YTQxZDBiNy0yZTU1LTRjMTktYjdhMy02ZDBmOWUzNGM5MzAifQ",
    "credits_used": 2, "credit_source": "monthly",
    "monthly_credits_remaining": 4988, "purchased_credits_remaining": 500}
}
```

Row 1 is what today's route cannot answer: it matched a 2024 round while its *latest* deal is 2025 — `latest_deal.date_start` misses it. Companies are synthetic.

## Fields, sorting, pagination

**Fields.** `fields[]` takes registry paths, including into relations; `id` always returns; omit for today's `CompanyListItem`. Filters choose companies, `fields` chooses data — a relation filter never truncates the array it returns, so row 1 keeps its 2025 round and a third industry. Relation arrays are newest-first, capped at 50. It also opts into columns the list endpoint nulls today (`long_description`). Unknown path → 422.

**Stable sorting.** `sort` is ordered; the server appends `{"field": "id", "direction": "asc"}` and echoes the effective sort in `meta.sort`, so the tie above is deterministic and pages are reproducible. Nulls last. Semantic `search` stays top-level — it ranks, it does not filter — and exposes `similarity` as a sortable field, so relevance is explicit rather than silently overriding `sort` as `sort_by` does today.

**Pagination.** `page`/`page_size` (1–500, default 10) for the numbered UI; `cursor` for API and MCP clients, a keyset over the echoed sort tuple — `next_cursor` decodes to the last row's. `cursor` and `page` are mutually exclusive (400). `total_count` is exact to 10,000, estimated above — the count is what deep pagination actually pays for. Keyset is insert-stable, but `total_raised` mutates under ingestion, so a full walk should sort on immutable `created_at`.

## Assumptions and tradeoffs

- `funding_rounds` is one row per deal — `type`, `date`, `total_round_raised`, `created_at` (ingestion date, keeping today's `created_start`/`created_end` for incremental sync) — with nested `investors` (uuid `id`) and `financings` (where `size_usd` lives). Otherwise today's schema and auth. Credits stay row-metered (rows returned), so filter complexity never changes price; guardrails bound cost.
- `POST /companies` is untouched: additive, not a migration. The MCP server gains a second tool, not a swap.
- Verbose for trivial queries — "is an AI company" costs 100 characters. Bought deliberately: sugar means two spellings per predicate in the docs and the tool schema, and a query builder maps onto the tree 1:1.
- Deferred: `having` on `any` for aggregates over matched rows (">= $10M raised during 2024") and sorting by them — the one predicate compiling to a lateral aggregate rather than an `EXISTS`, hence the line. `min_count` already covers "at least two rounds in 2024".