from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .providers import Provider, extract_json
from .retrieval import BM25Index, find_evidence, format_passages
from .spec import ROOT, PromptSpec, load_prompt
from .validation import get_path, validate

EVALS_DIR = ROOT / "evals"
REPORTS_DIR = ROOT / "reports"


@dataclass
class CaseResult:
    id: str
    passed: bool
    checks: dict[str, bool | str] = field(default_factory=dict)
    output: dict[str, Any] | None = None
    error: str | None = None
    latency_ms: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cost_usd: float = 0.0


@dataclass
class EvalReport:
    prompt: str
    version: int
    provider: str
    model: str
    cases: list[CaseResult]
    started_at: str
    duration_ms: float

    @property
    def pass_rate(self) -> float:
        return sum(case.passed for case in self.cases) / max(len(self.cases), 1)

    @property
    def schema_rate(self) -> float:
        return sum(case.checks.get("schema") is True for case in self.cases) / max(len(self.cases), 1)

    @property
    def latency_p50(self) -> float:
        values = sorted(case.latency_ms for case in self.cases)
        return _percentile(values, 0.50)

    @property
    def latency_p95(self) -> float:
        values = sorted(case.latency_ms for case in self.cases)
        return _percentile(values, 0.95)

    @property
    def cost_usd(self) -> float:
        return sum(case.cost_usd for case in self.cases)

    def as_dict(self) -> dict:
        return {
            "prompt": self.prompt,
            "version": self.version,
            "provider": self.provider,
            "model": self.model,
            "started_at": self.started_at,
            "duration_ms": round(self.duration_ms, 1),
            "summary": {
                "cases": len(self.cases),
                "passed": sum(case.passed for case in self.cases),
                "pass_rate": round(self.pass_rate, 4),
                "schema_rate": round(self.schema_rate, 4),
                "latency_p50_ms": round(self.latency_p50, 1),
                "latency_p95_ms": round(self.latency_p95, 1),
                "cost_usd": round(self.cost_usd, 6),
            },
            "cases": [asdict(case) for case in self.cases],
        }


def _percentile(values: list[float], fraction: float) -> float:
    if not values:
        return 0.0
    index = min(len(values) - 1, int(round(fraction * (len(values) - 1))))
    return values[index]


def load_cases(prompt_id: str, directory: Path = EVALS_DIR) -> list[dict]:
    path = directory / f"{prompt_id}.jsonl"
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _check_expectations(
    output: dict,
    expect: dict,
    spec: PromptSpec,
    passage_ids: set[str],
) -> dict[str, bool | str]:
    checks: dict[str, bool | str] = {}
    schema_errors = validate(spec.schema, output)
    checks["schema"] = not schema_errors
    if schema_errors:
        checks["schema_errors"] = "; ".join(schema_errors[:4])

    for path, expected in expect.get("equals", {}).items():
        actual = get_path(output, path)
        checks[f"equals:{path}"] = actual == expected
    for path in expect.get("present", []):
        checks[f"present:{path}"] = get_path(output, path) not in (None, "", [])
    for phrase in expect.get("contains", []):
        haystack = json.dumps(output, ensure_ascii=False).lower()
        checks[f"contains:{phrase}"] = phrase.lower() in haystack
    for phrase in expect.get("not_contains", []):
        haystack = json.dumps(output, ensure_ascii=False).lower()
        checks[f"not_contains:{phrase}"] = phrase.lower() not in haystack
    if "min_citations" in expect:
        checks["min_citations"] = len(output.get("citations") or []) >= expect["min_citations"]
    if expect.get("citation_ids_valid"):
        citations = output.get("citations") or []
        checks["citation_ids_valid"] = bool(citations) and set(citations) <= passage_ids
    if "max_words" in expect:
        answer = str(output.get("answer", ""))
        checks["max_words"] = len(answer.split()) <= expect["max_words"]
    return checks


def run_eval(
    prompt_id: str,
    version: int | None = None,
    provider: Provider | None = None,
    cases: list[dict] | None = None,
) -> EvalReport:
    from .providers import FixtureProvider

    spec = load_prompt(prompt_id, version)
    provider = provider or FixtureProvider()
    cases = cases if cases is not None else load_cases(prompt_id)
    index = BM25Index()
    started = time.perf_counter()
    results: list[CaseResult] = []

    for case in cases:
        values = dict(case.get("input", {}))
        passage_ids: set[str] = set()
        if values.pop("retrieve", False):
            evidence = find_evidence(str(values["question"]), index=index)
            values["passages"] = format_passages(evidence.passages)
            passage_ids = {passage.id for passage in evidence.passages}

        result = CaseResult(id=case["id"], passed=False)
        try:
            system, prompt = spec.render(values)
            call_started = time.perf_counter()
            completion = provider.complete(spec, prompt, system, case_id=case["id"])
            result.latency_ms = (time.perf_counter() - call_started) * 1000
            result.prompt_tokens = completion.prompt_tokens
            result.completion_tokens = completion.completion_tokens
            result.cost_usd = completion.cost_usd
            output = extract_json(completion.text)
            result.output = output
            result.checks = _check_expectations(output, case.get("expect", {}), spec, passage_ids)
            result.passed = all(value is True for value in result.checks.values())
        except Exception as error:  # noqa: BLE001 - a failed case must not stop the suite
            result.error = f"{type(error).__name__}: {error}"
            result.checks = {"runtime": False}
        results.append(result)

    return EvalReport(
        prompt=prompt_id,
        version=spec.version,
        provider=provider.name,
        model=getattr(provider, "model", provider.name),
        cases=results,
        started_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        duration_ms=(time.perf_counter() - started) * 1000,
    )


def write_report(report: EvalReport, directory: Path = REPORTS_DIR) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    path = directory / f"{report.prompt}-v{report.version}-{report.provider}-{stamp}.json"
    path.write_text(json.dumps(report.as_dict(), indent=2, ensure_ascii=False), encoding="utf-8")
    return path


def markdown_report(reports: list[EvalReport]) -> str:
    lines = [
        "| Prompt | Version | Provider | Cases | Pass | Schema | p50 | p95 | Cost |",
        "| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for report in reports:
        lines.append(
            f"| {report.prompt} | v{report.version} | {report.provider} | {len(report.cases)} | "
            f"{report.pass_rate:.0%} | {report.schema_rate:.0%} | "
            f"{report.latency_p50:.0f} ms | {report.latency_p95:.0f} ms | ${report.cost_usd:.4f} |"
        )
    return "\n".join(lines)
