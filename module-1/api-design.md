# Module 1 — Company Search

**`POST /api/v2/companies`** · Bearer auth · `{success, data, meta}` envelope · snake_case, ISO-8601, USD, permalinks.

**Why v2 of the same endpoint.** Two of the brief's four conditions cannot be expressed on `POST /companies` today. Array filters combine as OR (assumed — see below), so `industries: [ai, biotech]` cannot mean "both". The only round-date filter, `latest_deal.date_start/date_end`, constrains the most recent round: a company whose 2024 Series B was followed by a 2025 Series C is invisible to "raised in 2024". Not missing parameters — a missing shape: named sections carry no boolean structure and no "some related record matches". One schema addition follows: a `funding_rounds` relation, the per-round history today's payload summarises as `num_funding_rounds` + `latest_deal`. So: a version, not new keys on v1, and not a sibling `/companies/search` — flipping `industries[]` to AND breaks live queries, the non-breaking patch (`industries_all[]`, an `any_deal` section) costs one new field per future filter, and a second search route beside an endpoint already titled "search and filter companies" leaves two routes doing one job with no end state. v1 freezes and keeps serving; v2 rolls out per resource.

## Filter grammar

One field, `filter`, holding a tree of five node shapes:

```
leaf    {"field": <path>, "op": <op>, "value": <v>}
and/or  {"and": [node, …]}   {"or": [node, …]}
not     {"not": node}
exists  {"any": {"relation": <rel>, "where": node, "min_count": 1}}
```

Dotted paths address to-one objects (`location.country.permalink`, `latest_deal.type`). To-many relations — `industries`, `funding_rounds`, `investors` — are reachable **only** through `any`: exactly one way to filter a collection. Predicates inside one `any` bind to the **same** related row (`EXISTS`); separate `any` blocks bind independently. `min_count` (default 1) counts matching rows; `{"not": {"any": …}}` is `NOT EXISTS`.

Ops are typed per field: `eq`/`in` for enums, ids, permalinks; `eq`/`gte`/`lte`/`between` for numbers and dates; `is_null` for all. `between` is inclusive, UTC. `GET /v2/companies/filter_fields` (0 credits) returns the registry — path, type, ops, relation — which generates the JSON Schema, the frontend's filter rows and the MCP tool input, paths as an enum so a model cannot invent one. A new column is a registry row and **zero new request fields**.

```jsonc
// same row: a 2024 round this investor joined. `any` nests one level.
{"any": {"relation": "funding_rounds", "where": {"and": [
  {"field": "date", "op": "between", "value": ["2024-01-01", "2024-12-31"]},
  {"any": {"relation": "investors", "where": {"field": "id", "op": "eq", "value": "<uuid>"}}}]}}}
// OR across two different fields
{"or": [{"field": "ipo_status", "op": "eq", "value": "public"},
        {"field": "total_raised", "op": "gte", "value": 100000000}]}
```

Crunchbase's flat-AND `query` cannot OR two fields; People Data Labs exposes raw Elasticsearch `bool` — unbounded and malformed by LLMs. A closed grammar fits one schema. Guardrails: depth ≤ 6, ≤ 64 leaves, ≤ 8 `any`, ≤ 100 values per `in`, statement timeout. Unknown paths 422, unknown permalinks 400 naming the field — not today's silent zero-result, the worst failure mode for an agent.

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

Two industry blocks, not one `in`: `in` is OR, two blocks are AND. Every `any` compiles to one indexed semi-join — the request above, verbatim:

```sql
SELECT c.id, c.name, c.domain, c.total_raised FROM companies c
WHERE c.country_permalink = ANY($1) AND c.total_raised >= $2
  AND EXISTS (SELECT 1 FROM company_industries i WHERE i.company_id=c.id AND i.permalink=$3)
  AND EXISTS (SELECT 1 FROM company_industries i WHERE i.company_id=c.id AND i.permalink=$4)
  AND EXISTS (SELECT 1 FROM funding_rounds  r WHERE r.company_id=c.id AND r.date BETWEEN $5 AND $6)
  AND (c.total_raised < $7 OR (c.total_raised = $7 AND c.id > $8))   -- cursor
ORDER BY c.total_raised DESC, c.id ASC LIMIT $9;
```

The cursor is an expanded disjunction, not a row-value `(a,b) < (x,y)`: that form is only correct when every sort key runs the same direction, and ours are mixed.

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
    "credits_used": 2, "credit_source": "monthly", "monthly_credits_remaining": 4988}
}
```

Row 1 is what today's route cannot answer: a 2024 round behind a 2025 latest deal, which `latest_deal.date_start` misses. Companies are synthetic.

## Fields, sorting, pagination

**Fields.** `fields[]` takes registry paths, including into relations; `id` always returns; omit for today's `CompanyListItem`. Filters choose companies, `fields` chooses data — a relation filter never truncates the array it returns (row 1 keeps its 2025 round). Relation arrays are newest-first, capped at 50.

**Stable sorting.** `sort` is ordered; the server appends `{"field": "id", "direction": "asc"}` and echoes the effective sort in `meta.sort`, so the tie above is deterministic and pages are reproducible. Nulls last. Semantic `search` stays top-level — it ranks, it does not filter — and exposes `similarity` as a sortable field, so relevance never silently overrides `sort` as `sort_by` does today.

**Pagination.** `page`/`page_size` (1–500, default 10) for the numbered UI; `cursor` for API and MCP clients, a keyset over the echoed sort tuple. `cursor` and `page` are mutually exclusive (400). `total_count` is exact to 10,000, estimated above — the count is what deep pagination actually pays for. Keyset is insert-stable, but `total_raised` mutates under ingestion, so a full walk should sort on immutable `created_at`.

## Assumptions and tradeoffs

- **Assumed: array filters are OR.** Undocumented for `industries`/`locations`, but forced for `ipo_status` and `employee_count`, where a company holds exactly one value and AND would match nothing. One call settles it — compare `total_count` for one industry against two. If `industries` is already AND, that half of the gap closes and the round-history half still carries v2.
- `funding_rounds` is one row per deal — `type`, `date`, `total_round_raised`, `created_at` (ingestion date, for incremental sync) — with nested `investors` and `financings` (where `size_usd` lives). Otherwise today's schema and auth. Credits stay row-metered (rows returned), so filter complexity never changes price; guardrails bound cost.
- v1 freezes rather than breaks: its four sections compile into the tree, so `/v1/companies` can run as a facade over the v2 engine until sunset, and MCP repoints instead of carrying two tools. Other resources join v2 as they are revised, so the docs need a version-per-resource line.
- Verbose for trivial queries — "is an AI company" costs 100 characters. Bought deliberately: sugar means two spellings per predicate across docs, tool schema and compiler.
- Deferred: `having` on `any` for aggregates over matched rows (">= $10M raised during 2024") and sorting by them — the one predicate compiling to a lateral aggregate rather than an `EXISTS`. `min_count` already covers "at least two rounds in 2024".