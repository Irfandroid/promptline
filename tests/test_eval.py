import json

from promptline.eval import run_eval
from promptline.providers import Completion, extract_json
from promptline.spec import PromptSpec


def test_fixture_suite_passes():
    for prompt in ("intent-router", "daily-report", "sop-answer"):
        report = run_eval(prompt)
        assert report.pass_rate == 1.0, [(case.id, case.checks) for case in report.cases if not case.passed]


def test_broken_output_fails_the_schema_check():
    class Broken:
        name = "broken"
        model = "broken"

        def complete(self, spec: PromptSpec, prompt: str, system: str, case_id: str | None = None) -> Completion:
            return Completion('{"intent": "sales_summary"}', 1, 1, 0.0, "broken")

    report = run_eval("intent-router", cases=[
        {"id": "one", "input": {"question": "omzet?"}, "expect": {"equals": {"intent": "sales_summary"}}}
    ], provider=Broken())
    assert report.pass_rate == 0.0
    assert report.cases[0].checks["schema"] is False


def test_extract_json_handles_fences_and_prose():
    assert extract_json('```json\n{"a": 1}\n```') == {"a": 1}
    assert extract_json('Here: {"a": 2} done') == {"a": 2}
    assert extract_json(json.dumps({"a": 3})) == {"a": 3}
