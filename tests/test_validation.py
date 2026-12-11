from promptline.validation import get_path, validate

SCHEMA = {
    "type": "object",
    "required": ["intent", "confidence"],
    "additionalProperties": False,
    "properties": {
        "intent": {"type": "string", "enum": ["sales", "stock"]},
        "confidence": {"type": "number", "minimum": 0, "maximum": 1},
        "items": {"type": "array", "maxItems": 2, "items": {"type": "string"}},
    },
}


def test_valid_object_passes():
    assert validate(SCHEMA, {"intent": "sales", "confidence": 0.8}) == []


def test_missing_required_and_extra_property_fail():
    errors = validate(SCHEMA, {"intent": "sales", "extra": True})
    assert any("missing required property 'confidence'" in error for error in errors)
    assert any("unexpected property 'extra'" in error for error in errors)


def test_enum_range_and_item_limits_fail():
    errors = validate(SCHEMA, {"intent": "refund", "confidence": 2, "items": ["a", "b", "c"]})
    assert any("not in" in error for error in errors)
    assert any("maximum" in error for error in errors)
    assert any("more than 2 items" in error for error in errors)


def test_get_path_reads_nested_fields():
    assert get_path({"entities": {"outlet": "BSD"}}, "entities.outlet") == "BSD"
    assert get_path({"entities": {}}, "entities.outlet") is None
