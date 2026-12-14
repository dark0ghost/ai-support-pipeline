# AI Support Pipeline

A support-automation service: given the text of a customer request, it finds a
matching question-answer pair in the client's knowledge base, adapts the stored
answer to the concrete question (first LLM call) and restyles the result to the
style the client has chosen (second LLM call). The pipelines are orchestrated
with LangGraph, the models and the embedder are called over the
OpenAI-compatible protocol, vectors live in Qdrant and everything else in
PostgreSQL.

## Components

- **Application** — FastAPI (`app/`), Python 3.13, Poetry.
- **PostgreSQL** — clients, users, sessions, API keys, styles, QA pairs
  (the source of truth).
- **Qdrant** — a single shared vector collection of pairs, always filtered by
  client on search.
- **LLM and embedder** — any OpenAI-compatible APIs; endpoints and models are
  set by configuration.

## Three API surfaces

| Surface | Prefix | Auth | Purpose |
|---|---|---|---|
| Integration | `/api/v1` | API key (`X-API-Key`) | upload pairs (`POST /qa-pairs`), answers (`POST /answers`) |
| Cabinet | `/cabinet/v1` | JWT session (`Authorization: Bearer`) | login/logout, API keys, style selection, pairs |
| Admin | `/admin/v1` | JWT session, `admin` role | clients, users, style catalog |

OpenAPI schema: `/openapi.json`, interactive docs: `/docs`.
Probes: `GET /health` (process is alive), `GET /health/ready` (PostgreSQL and
Qdrant are reachable). Every error is returned in a single envelope:
`{"error": {"code", "message", "details"}}`; upstream model/store failures come
back as `502 upstream_unavailable` with the failing `stage` in `details`
(`adapt`, `embed`, `retrieve`, `draft`, `style`, `store`).

## Local run

### Option 1: everything in Docker

```bash
docker compose up -d --build
```

The `api` container applies migrations before starting. Verify:

```bash
docker compose ps                 # three services: postgres, qdrant, api
curl http://localhost:8000/health # {"status":"ok"}
```

### Option 2: service locally, stores in Docker

```bash
poetry install --extras dev
cp .env.example .env              # fill in secrets (JWT_SECRET, LLM keys)
docker compose up -d postgres qdrant
poetry run alembic upgrade head   # migrations
poetry run uvicorn app.main:app --reload
curl http://localhost:8000/health/ready
```

## First-run sequence

1. Bring up PostgreSQL and Qdrant (`docker compose up`).
2. Apply migrations (`alembic upgrade head`); in the container they run
   automatically.
3. Start the service: it creates the Qdrant collection with a client index and,
   if the users table is empty and `ADMIN_EMAIL`/`ADMIN_PASSWORD` are set, the
   primary admin.
4. Log in to the admin surface (`POST /cabinet/v1/auth/login` with
   `ADMIN_EMAIL`), create a client (`POST /admin/v1/clients`) and a user
   (`POST /admin/v1/users`).
5. Create the style catalog (`POST /admin/v1/styles`).
6. Log in to the cabinet as the client's user, issue an API key
   (`POST /cabinet/v1/api-keys`) and select a style (`PATCH /cabinet/v1/client`).
7. Upload pairs with the integration key (`POST /api/v1/qa-pairs`) and get
   answers (`POST /api/v1/answers`).

## Configuration

All settings are environment variables (`.env` file, template in
`.env.example`):

- `ENVIRONMENT`, `LOG_LEVEL` — mode and JSON log level (every record carries a
  `request_id`; API keys, tokens, passwords and request texts never reach the
  log).
- `DB_*` — PostgreSQL connection.
- `QDRANT_*` — address, collection name, timeout.
- `LLM_ANSWER_*`, `LLM_STYLE_*` — two independent LLM blocks (`base_url`,
  `api_key`, `model`, `timeout`, generation parameters).
- `EMBEDDING_*` — embedding model and its dimension (`EMBEDDING_DIMENSION`).
- `RETRIEVAL_TOP_K`, `RETRIEVAL_SCORE_THRESHOLD` — search parameters.
- `JWT_*` — secret and access/refresh token lifetimes.
- `ADMIN_EMAIL`, `ADMIN_PASSWORD` — the primary admin (created only on an
  empty users table).

Changing the embedding model requires a rebuild: clear the Qdrant collection
and re-upload the pairs (a dimension mismatch makes the service "not ready" —
`/health/ready` answers 503).

## Testing

Three tiers, from fastest to most realistic:

```bash
poetry run pytest                    # tier 1+2: unit, API and mock integration tests
poetry run pytest -m mock_integration  # tier 2 explicitly
poetry run pytest -m integration     # tier 3: real PostgreSQL and Qdrant from docker compose
poetry run ruff check app tests benchmarks  # linter
```

- **Unit / API tests** use fakes for the LLM, embedder and vector store — no
  network, no database.
- **Mock integration tests** (`tests/test_mock_integration.py`) run the real
  FastAPI app, real repositories and the real LangGraph pipelines against a
  fully mocked stack: PostgreSQL is replaced by SQLite on disk (`aiosqlite`,
  `tests/mock_db.py`), and the LLM, embedder and Qdrant by scripted fakes
  (`tests/fakes.py`). No Docker or network is required, so this tier runs in
  any CI. Covered: the full lifecycle (primary admin → client → user → key →
  style → upload → answer → styled answer → delete → no-match), refresh-token
  rotation, tenant isolation, the error envelope contract, upstream failure
  handling per stage, mock interaction assertions (which stage receives which
  arguments) and concurrent request handling.
- **Integration tests** run the same scenarios on real PostgreSQL and Qdrant
  (`docker compose up -d postgres qdrant` first).

## Benchmarks

The harness (`benchmarks/run.py`) measures request rate and latency on the
fully mocked stack above: real app + SQLite + fakes, in-process ASGI transport,
a 20-pair corpus per client and a 1536-dimension fake embedding (mirrors
`text-embedding-3-small`).

Scenarios:

- `health` — `GET /health`, the framework baseline;
- `answer_zero_latency` — `POST /api/v1/answers` with zero-latency fakes: the
  upper bound of pure application overhead (middleware, API-key auth + DB,
  LangGraph pipeline, background key write);
- `answer_pipeline_direct` — the LangGraph answer graph invoked directly,
  without HTTP: orchestration cost alone;
- `upload_zero_latency` — `POST /api/v1/qa-pairs` with zero-latency fakes
  (adapt → embed → store + DB row);
- `answer_simulated_llm` — the full styled answer path with simulated provider
  latency: 250 ms per chat stage (draft + style) and 25 ms per embedding call
  (+20% jitter).

Results (200 requests per scenario, measured 2026-12-14):

| Scenario | Concurrency | Requests | RPS | p50, ms | p95, ms | p99, ms | Errors |
|---|---:|---:|---:|---:|---:|---:|---:|
| `health` | 1 | 200 | 1752.1 | 0.56 | 0.63 | 0.81 | 0 |
| `answer_zero_latency` | 1 | 200 | 76.6 | 12.52 | 16.55 | 21.03 | 0 |
| `answer_zero_latency` | 16 | 200 | 84.5 | 173.73 | 267.23 | 357.25 | 0 |
| `answer_pipeline_direct` | 1 | 200 | 168.3 | 5.88 | 6.33 | 6.48 | 0 |
| `upload_zero_latency` | 1 | 200 | 111.3 | 8.41 | 9.70 | 11.95 | 0 |
| `upload_zero_latency` | 16 | 200 | 118.5 | 58.22 | 520.32 | 710.54 | 0 |
| `answer_simulated_llm` | 1 | 200 | 1.6 | 616.48 | 658.84 | 668.56 | 0 |
| `answer_simulated_llm` | 8 | 200 | 12.7 | 622.43 | 695.57 | 746.83 | 0 |
| `answer_simulated_llm` | 32 | 200 | 42.0 | 667.33 | 982.36 | 1164.85 | 0 |

Environment: Python 3.13.5, Intel Core i5-9400F (6 cores, 2.90 GHz), Linux,
single process, no network I/O. Full raw data: `benchmarks/results.json`.

### How to read the numbers

- **Application overhead is small.** A full answer request through HTTP costs
  ~12.5 ms with zero-latency dependencies: ~6 ms of HTTP/auth/DB plumbing and
  ~6 ms of LangGraph orchestration (the direct-pipeline scenario). Against a
  realistic 500-700 ms of provider latency this is under 2% — the service will
  never be the bottleneck; the LLM calls will be.
- **RPS estimate for production-like latency.** One styled answer serializes
  two chat calls (~250 ms each) plus one embedding call (~25 ms) ≈ 625 ms, so
  a single in-flight request yields ~1.6 RPS — exactly what the c=1 scenario
  shows. Throughput then scales with concurrency until CPU saturates: ~12.7
  RPS at c=8, ~42 RPS at c=32 in one process (asyncio is single-threaded, so
  scaling flattens after c=8-16 and multiple uvicorn workers/replicas are the
  intended way to grow further).
- **Uploads are cheap**: ~9 ms each at c=1 (adapt + embed + DB row + vector
  upsert); the 16-way case is capped by SQLite's single-writer lock on this
  mock stack, not by the application.
- **Caveats.** The mock stack replaces PostgreSQL with SQLite (slower under
  write concurrency), Qdrant with an in-process cosine scan in pure Python and
  the network hop with nothing (in-process ASGI, no TLS). Treat the
  zero-latency rows as an upper bound of per-request overhead and the
  simulated-LLM rows as a model of provider-latency-limited throughput; real
  provider latency (and its tail) will dominate any production deployment.

### Reproducing

```bash
poetry run python -m benchmarks.run                 # full run, writes benchmarks/results.json
poetry run python -m benchmarks.run --quick         # smoke run (50 requests)
poetry run python -m benchmarks.run --llm-latency-ms 500 --requests 100
poetry run python -m benchmarks.run --overhead-concurrency 1,4,16 --realistic-concurrency 1,16,64
```

## Known limits

- The cabinet and admin web UIs, the request audit log and usage statistics
  are out of scope (the REST API is frontend-ready).
- Rate limiting belongs at the gateway.
- No background reconciliation between PostgreSQL and Qdrant: the upload/delete
  operation order rules out ghosts except for an orphaned vector on a commit
  failure (visible only to the owning client).
