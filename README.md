# Promptline

Prompts are code, so they get versions, schemas, tests, and a gate before they reach
production. Promptline is a small working slice of that idea for a multi-outlet F&B
operation: an Indonesian outlet assistant that answers sales, stock, and SOP questions,
with citations and an explicit handoff when the evidence is weak.

It is built to be inspected, not demoed with a fake chart. The sample SOPs and sales rows
are synthetic; the evaluation, retrieval, and automation code is real.

## What it does

- **Versioned prompt contracts.** Each prompt is a TOML file with a system prompt, a
  template, declared variables, an output JSON Schema, model settings, and a changelog.
  `intent-router` keeps v1, v2, and v3 so a change can be audited.
- **Deterministic checks.** A 33-case evaluation suite validates schema, intent, required
  facts, citation ids, forbidden text, and money fields. Reports include pass rate, schema
  rate, p50/p95 latency, tokens, and estimated cost.
- **Numbers never come from the model.** Sales totals, order counts, and low-stock lists are
  computed in Python from CSV. If a model changes `total_sales` or `orders`, the service
  discards the model answer and returns the deterministic report.
- **Retrieval with a gate.** BM25 over 8 synthetic SOPs returns passages with ids such as
  `SOP-REF-01#batas-refund-kasir`. The service refuses to answer when coverage or score is
  too low, and rejects model citations that were not in the retrieved set.
- **PII-safe run log.** Questions are masked (email, phone, NIK) before they reach SQLite.
  `/metrics` exposes request counts, intent mix, escalations, latency, and cost.
- **n8n-ready.** Two workflow definitions: a morning sales recap appended to Google Sheets,
  and a webhook that answers staff SOP questions.

## Architecture

```
CSV sales + stock ──► deterministic aggregates ──► daily-report prompt ──► schema check
                                                                    └──► number check
staff question ──► route ──► BM25 SOP retrieval ──► coverage gate ──► sop-answer prompt
                                                   └──► handoff          └──► citation check
                                                                    └──► SQLite run log
                                                                         └──► /metrics
```

FastAPI exposes `POST /v1/ask`, `GET /healthz`, and `GET /metrics`. n8n calls the same
endpoint, so the prompt and its gates are not bypassed by the automation layer.

## Quickstart

```bash
python -m venv .venv
. .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -e ".[dev]"

# deterministic fixture responses: tests the plumbing, not model quality
promptline serve --provider fixture

# or a real local model
ollama pull qwen2.5:0.5b
promptline serve --provider ollama
```

Ask a question:

```bash
curl -s localhost:8000/v1/ask \
  -H 'content-type: application/json' \
  -d '{"question":"Refund pesanan 200 ribu bisa dilakukan kasir?","outlet":"Kelapa Dua"}'
```

```json
{
  "ok": true,
  "intent": "sop_question",
  "answer": {
    "answer": "Kasir hanya boleh memproses refund maksimal Rp150.000...",
    "citations": ["SOP-REF-01#batas-refund-kasir"],
    "escalate": false
  },
  "sources": [{"id": "SOP-REF-01#batas-refund-kasir", "score": 5.51}],
  "prompt": {"id": "sop-answer", "version": 1}
}
```

## Evaluation

```bash
promptline eval --provider fixture --min-pass 0.95
```

The fixture provider replays recorded JSON per case. It makes the suite deterministic and
free in CI; it is a harness self-test, not a model benchmark. Live runs use the same cases:

```bash
promptline eval --provider ollama --min-pass 0.7
```

Current suite: 22 routing cases, 3 daily-report cases, 8 SOP cases. Checks include:

| Check | Catches |
| --- | --- |
| JSON Schema | missing fields, wrong enums, invented properties |
| Intent equality | a refund question routed to sales |
| Exact money fields | a model that silently recomputes or rounds revenue |
| Citation id membership | a citation that was not in the retrieved context |
| Required phrases | a policy answer that omits the actual limit |
| Forbidden text | prompt-injection text leaking into the output |

CI runs `pytest` (32 tests), the fixture evaluation gate, and JSON validation of both
workflows.

A recorded failure is kept in
`evals/results/intent-router-v2-ollama-qwen2.5-0.5b.json`: 21 of 22 v2 router outputs copied
the literal pipe-separated enum string from the prompt example. v3 removes that example.
The file is a regression record, not a model quality claim.

## Prompt contract

`prompts/daily-report/1.toml`:

```toml
id = "daily-report"
version = 1
output_schema = "schema.v1.json"
temperature = 0.2

system = """..."""
template = """..."""

[variables.aggregates]
required = true
```

Rendering is strict: missing or unknown variables raise, so a caller cannot silently ship a
prompt with an empty context.

## n8n workflows

| Workflow | Trigger | Action |
| --- | --- | --- |
| `workflows/outlet-daily-report.json` | 07:30 schedule | POST `/v1/ask`, append recap to Google Sheets |
| `workflows/sop-question-webhook.json` | `POST /webhook/sop-question` | POST `/v1/ask`, return cited answer |

Import with **n8n → Workflows → Import from File**, then set the Google Sheets document id
and credential. `docker compose up` starts both services; the n8n URL is
`http://localhost:5678`. Set `PROMPTLINE_PROVIDER=ollama` (default is `fixture`) to use a
real model.

The workflow JSON is authored against n8n's node schema. It has not been imported into a live
n8n instance or run against a production Google Workspace tenant.

## Layout

```
prompts/            versioned prompt specs + JSON Schemas
evals/              JSONL cases + recorded fixture responses
data/sops/          synthetic SOP corpus
data/sales/         synthetic daily sales rows
src/promptline/     spec, providers, retrieval, eval, service, CLI
workflows/          n8n workflow definitions
tests/              32 pytest tests
```

## Limits

- The corpus and sales rows are synthetic and small. BM25 is enough here; a real outlet
  group needs embeddings, reranking, and a document pipeline with ownership metadata.
- The fixture evaluation proves the harness rejects bad output, not that a model is good.
  Run the live provider and report those numbers separately.
- The router in the HTTP service is a deterministic keyword router. The `intent-router`
  prompt is evaluated but not yet wired into the service; that is the next slice.
- SQLite is single-process and has no authentication or tenant isolation. A production
  deployment needs Postgres, per-outlet authorization, rate limits, and retention policy.
- n8n workflows reference placeholder credentials and have not run against Google Workspace
  in production.
- Cost estimates use a small published price table and character-based token estimates when
  the provider does not return usage. Treat them as a relative signal.
