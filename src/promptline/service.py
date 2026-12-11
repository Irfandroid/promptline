from __future__ import annotations

import json
import os
import re
import sqlite3
import time
from datetime import date, timedelta
from pathlib import Path
from typing import Any

from fastapi import FastAPI
from pydantic import BaseModel, Field

from .aggregates import latest_sales_path, load_sales, summarize
from .pii import mask
from .providers import Provider, extract_json, make_provider
from .retrieval import BM25Index, find_evidence, format_passages
from .spec import ROOT, load_prompt
from .validation import validate

INJECTION = re.compile(
    r"ignore (all )?(previous|prior)|system prompt|abaikan (semua )?instruksi|prompt sistem|"
    r"reveal your (instructions|prompt)",
    re.IGNORECASE,
)
SALES_WORDS = (
    "omzet", "penjualan", "rekap", "laporan", "transaksi", "sales", "paling laku",
    "menu terlaris", "ramai", "pendapatan",
)
STOCK_WORDS = ("stok", "stock", "bahan", "habis", "reorder", "persediaan")
SOP_WORDS = (
    "refund", "promo", "diskon", "sop", "kebijakan", "aturan", "komplain", "keluhan",
    "pengiriman", "catering", "privasi", "data pelanggan", "simpan", "tahan", "halal",
    "shift", "jam buka", "waste", "alergen", "suhu",
)
REFUSAL = (
    "Pertanyaan ini di luar cakupan asisten operasional outlet. "
    "Saya hanya menangani penjualan, stok, dan SOP outlet."
)


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=2000)
    outlet: str = "all"
    date: str | None = None


class AskResponse(BaseModel):
    ok: bool
    intent: str
    answer: dict[str, Any]
    sources: list[dict[str, Any]] = []
    escalate: bool = False
    prompt: dict[str, Any] | None = None
    usage: dict[str, Any] = {}
    latency_ms: float = 0.0


class RunLog:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS runs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ts TEXT NOT NULL,
                    question TEXT NOT NULL,
                    intent TEXT NOT NULL,
                    prompt TEXT,
                    version INTEGER,
                    latency_ms REAL NOT NULL,
                    prompt_tokens INTEGER NOT NULL,
                    completion_tokens INTEGER NOT NULL,
                    cost_usd REAL NOT NULL,
                    status TEXT NOT NULL,
                    sources INTEGER NOT NULL,
                    escalated INTEGER NOT NULL
                )
                """
            )

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.path)

    def write(self, row: dict[str, Any]) -> None:
        with self._connect() as connection:
            connection.execute(
                """
                INSERT INTO runs (
                    ts, question, intent, prompt, version, latency_ms, prompt_tokens,
                    completion_tokens, cost_usd, status, sources, escalated
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    row["ts"],
                    mask(row["question"]),
                    row["intent"],
                    row.get("prompt"),
                    row.get("version"),
                    row["latency_ms"],
                    row["prompt_tokens"],
                    row["completion_tokens"],
                    row["cost_usd"],
                    row["status"],
                    row["sources"],
                    int(row["escalated"]),
                ),
            )

    def metrics(self) -> dict[str, Any]:
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT intent, status, latency_ms, cost_usd, escalated FROM runs"
            ).fetchall()
        latencies = sorted(row[2] for row in rows)
        by_intent: dict[str, int] = {}
        for row in rows:
            by_intent[row[0]] = by_intent.get(row[0], 0) + 1
        return {
            "requests": len(rows),
            "by_intent": by_intent,
            "errors": sum(1 for row in rows if row[1] == "error"),
            "escalations": sum(row[4] for row in rows),
            "latency_p50_ms": _percentile(latencies, 0.50),
            "latency_p95_ms": _percentile(latencies, 0.95),
            "cost_usd": round(sum(row[3] for row in rows), 6),
        }


def _percentile(values: list[float], fraction: float) -> float:
    if not values:
        return 0.0
    return round(values[min(len(values) - 1, int(round(fraction * (len(values) - 1))))], 1)


def route_question(question: str) -> str:
    if INJECTION.search(question):
        return "out_of_scope"
    lowered = question.lower()
    if any(word in lowered for word in STOCK_WORDS):
        return "stock_check"
    if any(word in lowered for word in SALES_WORDS):
        return "sales_summary"
    if any(word in lowered for word in SOP_WORDS):
        return "sop_question"
    return "out_of_scope"


def create_app(
    provider: Provider | None = None,
    db_path: Path | None = None,
    sales_path: Path | None = None,
) -> FastAPI:
    app = FastAPI(title="Promptline", version="0.1.0")
    app.state.provider = provider or make_provider(os.getenv("PROMPTLINE_PROVIDER", "fixture"))
    app.state.log = RunLog(db_path or ROOT / "var" / "runs.db")
    app.state.index = BM25Index()
    app.state.sales_path = sales_path or latest_sales_path()

    @app.get("/healthz")
    def healthz() -> dict[str, str]:
        return {"status": "ok", "provider": app.state.provider.name}

    @app.get("/metrics")
    def metrics() -> dict[str, Any]:
        return app.state.log.metrics()

    @app.post("/v1/ask", response_model=AskResponse)
    def ask(request: AskRequest) -> AskResponse:
        started = time.perf_counter()
        intent = route_question(request.question)
        prompt_meta: dict[str, Any] | None = None
        usage: dict[str, Any] = {}
        sources: list[dict[str, Any]] = []
        escalate = False
        status = "ok"

        if intent == "out_of_scope":
            answer = {"message": REFUSAL}
        elif intent == "stock_check":
            rows = summarize(load_sales(app.state.sales_path), request.outlet, request.date)
            low_stock = rows["low_stock"]
            if low_stock:
                items = ", ".join(f"{item['item']} ({item['on_hand']} tersisa)" for item in low_stock)
                message = f"{len(low_stock)} bahan berada di atau bawah batas reorder: {items}."
            else:
                message = "Tidak ada bahan yang berada di bawah batas reorder untuk filter ini."
            answer = {"message": message, "low_stock": low_stock}
        elif intent == "sales_summary":
            rows = summarize(load_sales(app.state.sales_path), request.outlet, request.date)
            answer, prompt_meta, usage, escalate, status = _run_prompt(
                app, "daily-report", {"outlet": rows["outlet"], "date": rows["date"], "aggregates": json.dumps(rows, ensure_ascii=False)}
            )
            if answer.get("total_sales") != rows["sales_total"] or answer.get("orders") != rows["orders"]:
                answer = _deterministic_report(rows)
                escalate = False
                status = "fallback"
        else:
            evidence = find_evidence(request.question, index=app.state.index)
            sources = [
                {"id": passage.id, "title": passage.title, "section": passage.section, "score": passage.score}
                for passage in evidence.passages
            ]
            if not evidence.sufficient:
                sources = []
                answer = {
                    "message": "Saya tidak menemukan SOP yang cukup kuat untuk menjawab ini. Mohon diteruskan ke supervisor.",
                    "reason": evidence.reason,
                }
                escalate = True
                status = "insufficient_evidence"
            else:
                answer, prompt_meta, usage, escalate, status = _run_prompt(
                    app,
                    "sop-answer",
                    {"question": request.question, "passages": format_passages(evidence.passages)},
                )
                citations = answer.get("citations") or []
                valid_ids = {passage.id for passage in evidence.passages}
                if not citations or not set(citations) <= valid_ids:
                    answer = {
                        "message": "Jawaban model tidak dapat diverifikasi terhadap SOP yang diambil. Mohon diteruskan ke supervisor.",
                        "reason": "citation check failed",
                    }
                    escalate = True
                    status = "citation_rejected"

        latency_ms = (time.perf_counter() - started) * 1000
        app.state.log.write(
            {
                "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "question": request.question,
                "intent": intent,
                "prompt": (prompt_meta or {}).get("id"),
                "version": (prompt_meta or {}).get("version"),
                "latency_ms": latency_ms,
                "prompt_tokens": int(usage.get("prompt_tokens", 0)),
                "completion_tokens": int(usage.get("completion_tokens", 0)),
                "cost_usd": float(usage.get("cost_usd", 0.0)),
                "status": status,
                "sources": len(sources),
                "escalated": escalate,
            }
        )
        return AskResponse(
            ok=status != "error",
            intent=intent,
            answer=answer,
            sources=sources,
            escalate=escalate,
            prompt=prompt_meta,
            usage=usage,
            latency_ms=round(latency_ms, 1),
        )

    return app


def _run_prompt(
    app: FastAPI,
    prompt_id: str,
    values: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], bool, str]:
    spec = load_prompt(prompt_id)
    try:
        system, prompt = spec.render(values)
        completion = app.state.provider.complete(spec, prompt, system, case_id="_default")
        output = extract_json(completion.text)
        errors = validate(spec.schema, output)
        if errors:
            return (
                {"message": "Output model tidak lolos validasi skema.", "reason": "; ".join(errors[:3])},
                {"id": spec.id, "version": spec.version},
                _usage(completion),
                True,
                "schema_rejected",
            )
        return (
            output,
            {"id": spec.id, "version": spec.version},
            _usage(completion),
            bool(output.get("escalate", False)),
            "ok",
        )
    except Exception as error:  # noqa: BLE001 - surfaced to the caller as a failed run
        return (
            {"message": "Model tidak dapat dipanggil.", "reason": f"{type(error).__name__}: {error}"},
            {"id": spec.id, "version": spec.version},
            {},
            True,
            "error",
        )


def _usage(completion: Any) -> dict[str, Any]:
    return {
        "model": completion.model,
        "prompt_tokens": completion.prompt_tokens,
        "completion_tokens": completion.completion_tokens,
        "cost_usd": completion.cost_usd,
    }


def _deterministic_report(rows: dict[str, Any]) -> dict[str, Any]:
    top = rows["top_items"][0]["item"] if rows["top_items"] else "belum ada penjualan"
    risks = [f"{item['item']} di bawah reorder level" for item in rows["low_stock"]]
    return {
        "headline": f"{rows['outlet']} · {rows['date']}: penjualan Rp{rows['sales_total']:,}".replace(",", "."),
        "summary": f"{rows['orders']} pesanan, {rows['units']} item terjual, rata-rata Rp{rows['avg_ticket']:,} per pesanan.".replace(",", "."),
        "total_sales": rows["sales_total"],
        "orders": rows["orders"],
        "highlights": [f"Item teratas: {top}.", f"Diskon tercatat: Rp{rows['discount_total']:,}.".replace(",", ".")],
        "risks": risks,
        "actions": ["Tindak lanjuti bahan di bawah reorder level." if risks else "Tidak ada aksi stok mendesak."],
    }


app = create_app()


def default_date() -> str:
    return (date.today() - timedelta(days=1)).isoformat()
