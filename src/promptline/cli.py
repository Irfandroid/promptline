from __future__ import annotations

import argparse
import json
import os
import sys

from .aggregates import latest_sales_path, load_sales, summarize
from .eval import markdown_report, run_eval, write_report
from .providers import make_provider
from .service import create_app
from .spec import list_prompts, load_prompt


def _variables(pairs: list[str]) -> dict[str, str]:
    values = {}
    for pair in pairs:
        if "=" not in pair:
            raise SystemExit(f"expected KEY=VALUE, got {pair!r}")
        key, value = pair.split("=", 1)
        values[key] = value
    return values


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="promptline")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("list", help="list prompt versions and the active one")

    render = sub.add_parser("render", help="render a prompt")
    render.add_argument("prompt")
    render.add_argument("--version", type=int)
    render.add_argument("--var", action="append", default=[])

    evaluate = sub.add_parser("eval", help="run the evaluation suite")
    evaluate.add_argument("--prompt", action="append", default=[])
    evaluate.add_argument("--version", type=int)
    evaluate.add_argument("--provider", default="fixture")
    evaluate.add_argument("--min-pass", type=float, default=0.9)
    evaluate.add_argument("--no-write", action="store_true")

    report = sub.add_parser("report", help="print deterministic sales aggregates")
    report.add_argument("--outlet", default="all")
    report.add_argument("--date")

    serve = sub.add_parser("serve", help="run the HTTP service")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    serve.add_argument("--provider", default=os.getenv("PROMPTLINE_PROVIDER", "fixture"))

    args = parser.parse_args(argv)

    if args.command == "list":
        from .spec import active_versions

        active = active_versions()
        for spec in list_prompts():
            marker = "active" if active.get(spec.id) == spec.version else ""
            print(f"{spec.id:16} v{spec.version}  {marker:6} {spec.description}")
        return 0

    if args.command == "render":
        spec = load_prompt(args.prompt, args.version)
        system, prompt = spec.render(_variables(args.var))
        print("SYSTEM\n" + system + "\n\nPROMPT\n" + prompt)
        return 0

    if args.command == "eval":
        provider = make_provider(args.provider)
        prompt_ids = args.prompt or ["intent-router", "daily-report", "sop-answer"]
        reports = []
        failed = False
        for prompt_id in prompt_ids:
            result = run_eval(prompt_id, args.version, provider)
            reports.append(result)
            if not args.no_write:
                path = write_report(result)
                print(f"wrote {path}")
            if result.pass_rate < args.min_pass:
                failed = True
            for case in result.cases:
                if not case.passed:
                    print(f"FAIL {case.id}: {case.checks} {case.error or ''}")
        print(markdown_report(reports))
        return 1 if failed else 0

    if args.command == "report":
        rows = summarize(load_sales(latest_sales_path()), args.outlet, args.date)
        print(json.dumps(rows, indent=2, ensure_ascii=False))
        return 0

    if args.command == "serve":
        import uvicorn

        app = create_app(make_provider(args.provider))
        uvicorn.run(app, host=args.host, port=args.port)
        return 0

    return 2


if __name__ == "__main__":
    sys.exit(main())
