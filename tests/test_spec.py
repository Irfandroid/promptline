import pytest

from promptline.spec import PromptError, active_versions, list_prompts, load_prompt


def test_render_substitutes_declared_variables():
    spec = load_prompt("intent-router")
    system, prompt = spec.render({"question": "Stok keju berapa?"})
    assert "Stok keju berapa?" in prompt
    assert "tidak disebutkan" in prompt
    assert "{{" not in prompt


def test_missing_variable_is_rejected():
    spec = load_prompt("intent-router")
    with pytest.raises(PromptError, match="missing variables"):
        spec.render({})


def test_unknown_variable_is_rejected():
    spec = load_prompt("intent-router")
    with pytest.raises(PromptError, match="unknown variables"):
        spec.render({"question": "x", "outlet": "BSD", "tanggal": "hari ini"})


def test_registry_and_versions_load():
    assert active_versions() == {"intent-router": 3, "daily-report": 1, "sop-answer": 1}
    specs = list_prompts()
    assert {spec.id for spec in specs} == {"intent-router", "daily-report", "sop-answer"}
    assert {spec.version for spec in specs if spec.id == "intent-router"} == {1, 2, 3}


def test_schema_is_valid_json():
    for spec in list_prompts():
        assert isinstance(spec.schema, dict)
        assert spec.schema.get("type") == "object"
