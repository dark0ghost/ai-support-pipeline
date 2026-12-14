"""Offline benchmarks for the AI support pipeline.

Everything external is mocked, so the benchmark runs on a laptop with no
Docker and no network:

- PostgreSQL -> SQLite on disk (aiosqlite), real schema and repositories;
- LLM, embedder and Qdrant -> scripted fakes (optionally with simulated
  latency to estimate realistic request throughput);
- HTTP -> the real FastAPI app over in-process ASGI transport.

Run:

    poetry run python -m benchmarks.run                # full run
    poetry run python -m benchmarks.run --quick        # fewer requests
    poetry run python -m benchmarks.run --json out.json

Results are printed as a markdown table and saved to JSON for the README.
"""

import argparse
import asyncio
import itertools
import json
import platform
import tempfile
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter

from httpx import ASGITransport, AsyncClient
from sqlalchemy import update
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker

from app.core.security import generate_api_key, hash_api_key
from app.db.engine import get_session
from app.main import create_app
from app.models import AnswerStyle, Client
from app.pipelines import Pipelines, get_pipelines
from app.pipelines.graphs import build_answer_graph, build_upload_graph
from app.repositories import ApiKeyRepository, ClientRepository
from app.vector import get_vector_store
from tests.fakes import FakeChatModel, FakeEmbedder, FakeVectorStore
from tests.mock_db import create_mock_db

# Mirror the production embedding size (text-embedding-3-small).
DIMENSION = 1536
CORPUS_PAIRS = 20


@dataclass
class ScenarioResult:
    name: str
    requests: int
    concurrency: int
    wall_seconds: float
    rps: float
    p50_ms: float
    p95_ms: float
    p99_ms: float
    errors: int = 0


@dataclass
class BenchmarkEnv:
    """App + fakes with configurable latency, seeded knowledge corpus."""

    app: object
    http: AsyncClient
    factory: async_sessionmaker[AsyncSession]
    engine: AsyncEngine
    upload_graph: object
    answer_graph: object
    client_id: object
    raw_key: str
    styled_raw_key: str
    answer_question: str
    tmp: tempfile.TemporaryDirectory = field(repr=False)


def cpu_model() -> str:
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or "unknown"


async def build_env(llm_latency_ms: float, embed_latency_ms: float) -> BenchmarkEnv:
    tmp = tempfile.TemporaryDirectory(prefix="ai-support-bench-")
    engine, factory = await create_mock_db(Path(tmp.name) / "bench.db")

    seed_session = factory()
    client_plain = await ClientRepository(seed_session).create(name="bench-plain")
    client_styled = await ClientRepository(seed_session).create(name="bench-styled")
    raw_key = generate_api_key()
    await ApiKeyRepository(seed_session).create(
        client_id=client_plain.id, key_hash=hash_api_key(raw_key)
    )
    styled_raw_key = generate_api_key()
    await ApiKeyRepository(seed_session).create(
        client_id=client_styled.id, key_hash=hash_api_key(styled_raw_key)
    )

    # Fakes with simulated latency (plus 20% jitter) and endless scripted replies.
    llm_s = llm_latency_ms / 1000
    embed_s = embed_latency_ms / 1000
    adapt = FakeChatModel(latency=llm_s, jitter=llm_s * 0.2)
    adapt.replies = [f"нормализованный вопрос {i}" for i in range(1_000_000)]
    draft = FakeChatModel(latency=llm_s, jitter=llm_s * 0.2)
    draft.replies = ["Готовый ответ из базы знаний."] * 1_000_000
    style = FakeChatModel(latency=llm_s, jitter=llm_s * 0.2)
    style.replies = ["Готовый ответ из базы знаний, в заданном стиле."] * 1_000_000
    embedder = FakeEmbedder(dimension=DIMENSION, latency=embed_s, jitter=embed_s * 0.2)
    store = FakeVectorStore(score_threshold=0.5, top_k=5)

    upload_graph = build_upload_graph(adapt, embedder, store)
    answer_graph = build_answer_graph(embedder, store, draft, style)

    # Seed the corpus through the real upload pipeline for BOTH clients.
    # The adapt fake pops replies from the front, so each client's loop starts
    # from a fresh scripted list to keep question->vector pairing intact.
    answer_question = "нормализованный вопрос 0"
    for client_id in (client_plain.id, client_styled.id):
        adapt.replies = [f"нормализованный вопрос {i}" for i in range(CORPUS_PAIRS)]
        for i in range(CORPUS_PAIRS):
            await upload_graph.ainvoke(
                {"question": f"Исходный вопрос {i}?", "answer": f"Эталонный ответ {i}."},
                config={"configurable": {"client_id": client_id, "session": seed_session}},
            )
        await seed_session.commit()

    # The styled client answers through the same pipeline plus the style stage.
    style_row = AnswerStyle(name="bench-style", instruction="Отвечай официально.")
    seed_session.add(style_row)
    await seed_session.commit()
    await seed_session.execute(
        update(Client).where(Client.id == client_styled.id).values(answer_style_id=style_row.id)
    )
    await seed_session.commit()
    await seed_session.close()

    app = create_app()

    async def override_session():
        async with factory() as session:
            yield session

    app.dependency_overrides[get_session] = override_session
    app.dependency_overrides[get_pipelines] = lambda: Pipelines(
        upload_graph=upload_graph,
        answer_graph=answer_graph,
        store=store,
    )
    app.dependency_overrides[get_vector_store] = lambda: store

    # The background last_used_at task must stay on the benchmark engine.
    from app.api.routes import integration as integration_routes

    integration_routes.session_factory = factory

    return BenchmarkEnv(
        app=app,
        http=AsyncClient(transport=ASGITransport(app=app), base_url="http://test"),
        factory=factory,
        engine=engine,
        upload_graph=upload_graph,
        answer_graph=answer_graph,
        client_id=client_plain.id,
        raw_key=raw_key,
        styled_raw_key=styled_raw_key,
        answer_question=answer_question,
        tmp=tmp,
    )


async def run_scenario(
    name: str,
    make_call,
    *,
    total: int,
    concurrency: int,
    warmup: int,
) -> ScenarioResult:
    """Fire `total` calls from `concurrency` workers; measure wall time and latency."""
    for _ in range(warmup):
        await make_call()

    counter = itertools.count()
    latencies: list[float] = []
    errors = 0

    async def worker():
        nonlocal errors
        while next(counter) < total:
            started = perf_counter()
            try:
                ok = await make_call()
            except Exception:
                ok = False
            latencies.append(perf_counter() - started)
            if not ok:
                errors += 1

    started = perf_counter()
    await asyncio.gather(*(worker() for _ in range(concurrency)))
    wall = perf_counter() - started

    data = sorted(latencies)

    def pct(q: float) -> float:
        return data[min(len(data) - 1, int(q * (len(data) - 1)))] * 1000

    return ScenarioResult(
        name=name,
        requests=total,
        concurrency=concurrency,
        wall_seconds=round(wall, 3),
        rps=round(total / wall, 1),
        p50_ms=round(pct(0.50), 2),
        p95_ms=round(pct(0.95), 2),
        p99_ms=round(pct(0.99), 2),
        errors=errors,
    )


def render_markdown(results: list[ScenarioResult]) -> str:
    lines = [
        "| Scenario | Concurrency | Requests | RPS | p50, ms | p95, ms | p99, ms | Errors |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in results:
        lines.append(
            f"| `{r.name}` | {r.concurrency} | {r.requests} | {r.rps} | "
            f"{r.p50_ms} | {r.p95_ms} | {r.p99_ms} | {r.errors} |"
        )
    return "\n".join(lines)


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--requests", type=int, default=None, help="measured requests per scenario (default 200)"
    )
    parser.add_argument(
        "--overhead-concurrency", type=str, default="1,16", help="levels for zero-latency scenarios"
    )
    parser.add_argument(
        "--realistic-concurrency",
        type=str,
        default="1,8,32",
        help="levels for the simulated-LLM scenario",
    )
    parser.add_argument(
        "--llm-latency-ms", type=float, default=250.0, help="simulated chat model latency"
    )
    parser.add_argument(
        "--embed-latency-ms", type=float, default=25.0, help="simulated embedder latency"
    )
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument(
        "--json",
        type=Path,
        default=None,
        help="output file (default: results.json, or results-quick.json with --quick)",
    )
    parser.add_argument("--quick", action="store_true", help="small request counts for a smoke run")
    args = parser.parse_args()

    if args.quick:
        args.warmup = 3
    args.requests = args.requests if args.requests is not None else (50 if args.quick else 200)
    args.json = args.json or Path(__file__).parent / (
        "results-quick.json" if args.quick else "results.json"
    )

    overhead_levels = [int(x) for x in args.overhead_concurrency.split(",")]
    realistic_levels = [int(x) for x in args.realistic_concurrency.split(",")]
    results: list[ScenarioResult] = []

    print(f"Benchmark env: python {platform.python_version()}, cpu: {cpu_model()}")
    print("Zero-latency scenarios first (app overhead ceiling)...")
    env = await build_env(llm_latency_ms=0.0, embed_latency_ms=0.0)

    upload_counter = itertools.count()

    async def health_call() -> bool:
        response = await env.http.get("/health")
        return response.status_code == 200

    async def answer_call() -> bool:
        response = await env.http.post(
            "/api/v1/answers",
            headers={"X-API-Key": env.raw_key},
            json={"question": env.answer_question},
        )
        return response.status_code == 200 and response.json()["status"] == "ok"

    async def upload_call() -> bool:
        i = next(upload_counter)
        response = await env.http.post(
            "/api/v1/qa-pairs",
            headers={"X-API-Key": env.raw_key},
            json={"question": f"Новый вопрос {i}?", "answer": f"Новый ответ {i}."},
        )
        return response.status_code == 201

    async def pipeline_call() -> bool:
        state = await env.answer_graph.ainvoke(
            {"question": env.answer_question, "style_instruction": ""},
            config={"configurable": {"client_id": env.client_id}},
        )
        return bool(state["matches"])

    try:
        results.append(
            await run_scenario(
                "health", health_call, total=args.requests, concurrency=1, warmup=args.warmup
            )
        )
        # Answer scenarios run BEFORE uploads so every answer measurement sees
        # the same corpus size (the fake store's cosine search is O(points)).
        for c in overhead_levels:
            results.append(
                await run_scenario(
                    "answer_zero_latency",
                    answer_call,
                    total=args.requests,
                    concurrency=c,
                    warmup=args.warmup,
                )
            )
        results.append(
            await run_scenario(
                "answer_pipeline_direct",
                pipeline_call,
                total=args.requests,
                concurrency=1,
                warmup=args.warmup,
            )
        )
        for c in overhead_levels:
            results.append(
                await run_scenario(
                    "upload_zero_latency",
                    upload_call,
                    total=args.requests,
                    concurrency=c,
                    warmup=args.warmup,
                )
            )
    finally:
        await env.http.aclose()
        await env.engine.dispose()
        env.tmp.cleanup()

    print(
        f"Simulated-LLM scenarios (llm={args.llm_latency_ms} ms x2 stages, "
        f"embed={args.embed_latency_ms} ms)..."
    )
    realistic = await build_env(
        llm_latency_ms=args.llm_latency_ms, embed_latency_ms=args.embed_latency_ms
    )

    async def styled_answer_call() -> bool:
        response = await realistic.http.post(
            "/api/v1/answers",
            headers={"X-API-Key": realistic.styled_raw_key},
            json={"question": realistic.answer_question},
        )
        return response.status_code == 200 and response.json()["status"] == "ok"

    try:
        for c in realistic_levels:
            results.append(
                await run_scenario(
                    "answer_simulated_llm",
                    styled_answer_call,
                    total=args.requests,
                    concurrency=c,
                    warmup=args.warmup,
                )
            )
    finally:
        await realistic.http.aclose()
        await realistic.engine.dispose()
        realistic.tmp.cleanup()

    env_info = {
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "cpu": cpu_model(),
        "embedding_dimension": DIMENSION,
        "corpus_pairs": CORPUS_PAIRS,
        "llm_latency_ms": args.llm_latency_ms,
        "embed_latency_ms": args.embed_latency_ms,
        "requests_per_scenario": args.requests,
    }

    print()
    print(render_markdown(results))
    args.json.write_text(
        json.dumps({"env": env_info, "results": [asdict(r) for r in results]}, indent=2)
    )
    print(f"\nSaved: {args.json}")


if __name__ == "__main__":
    asyncio.run(main())
