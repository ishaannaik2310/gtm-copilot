"""Unit tests for JSON extraction utilities."""

import pytest
from gtm_copilot.llm.json_utils import extract_json


def test_extract_json_pure():
    text = '{"company_name": "Acme Corp", "industry": "SaaS"}'
    data = extract_json(text)
    assert data["company_name"] == "Acme Corp"
    assert data["industry"] == "SaaS"


def test_extract_json_markdown_fence():
    text = """Here is the extracted information:
```json
{
  "company_name": "CloudScale Inc",
  "products_or_services": ["Analytics", "Observability"]
}
```
Hope this helps!"""
    data = extract_json(text)
    assert data["company_name"] == "CloudScale Inc"
    assert len(data["products_or_services"]) == 2


def test_extract_json_generic_fence():
    text = """```
{
  "company_name": "DataFlow",
  "industry": "Data Infrastructure"
}
```"""
    data = extract_json(text)
    assert data["company_name"] == "DataFlow"


def test_extract_json_trailing_comma():
    text = """{
  "company_name": "Acme",
  "products": ["P1", "P2",],
}"""
    data = extract_json(text)
    assert data["company_name"] == "Acme"


def test_extract_json_invalid_empty():
    with pytest.raises(ValueError, match="Cannot extract JSON from empty text"):
        extract_json("")
    with pytest.raises(ValueError, match="Cannot extract JSON from empty text"):
        extract_json("   ")


def test_extract_json_unparseable():
    with pytest.raises(ValueError, match="Failed to extract valid JSON"):
        extract_json("Sorry, I could not find any information about that company.")


def test_extract_json_control_characters_in_string():
    """Control characters (literal newline/tab) inside JSON strings should parse cleanly."""
    raw = (
        '```json\n'
        '{\n'
        '  "fit_score": 0.40,\n'
        '  "fit_label": "poor_fit",\n'
        '  "rationale": "While Notion operates in the targeted enterprise\n\tsegment, size exceeds limits."\n'
        '}\n'
        '```'
    )
    data = extract_json(raw)
    assert data["fit_score"] == 0.40
    assert data["fit_label"] == "poor_fit"
    assert "targeted enterprise" in data["rationale"]


def test_extract_json_trailing_text_with_braces():
    """Trailing commentary containing curly braces must not corrupt valid fenced JSON."""
    raw = (
        'Here is the ICP assessment:\n'
        '```json\n'
        '{\n'
        '  "fit_score": 0.40,\n'
        '  "fit_label": "possible_fit",\n'
        '  "rationale": "Vertical matches Enterprise Software."\n'
        '}\n'
        '```\n'
        'Note: Let me know if you want another format like {summary: brief} or extra fields.'
    )
    data = extract_json(raw)
    assert data["fit_score"] == 0.40
    assert data["fit_label"] == "possible_fit"


def test_extract_json_unclosed_fence():
    """Unclosed opening markdown fence should still parse complete JSON dictionary."""
    raw = (
        '```json\n'
        '{\n'
        '  "fit_score": 0.40,\n'
        '  "fit_label": "poor_fit",\n'
        '  "rationale": "Enterprise scale."\n'
        '}'
    )
    data = extract_json(raw)
    assert data["fit_score"] == 0.40
    assert data["fit_label"] == "poor_fit"


def test_extract_json_logs_full_raw_and_finish_reason_on_failure(caplog):
    """On parse failure, full raw response (>300 chars) and finishReason go to server log; exception preview is truncated."""
    import logging
    from gtm_copilot.llm.base import LLMResponse

    long_tail = "x" * 400 + "_END_MARKER"
    truncated_fenced_shape = (
        '```json\n'
        '{\n'
        '  "fit_score": 0.40,\n'
        '  "fit_label": "poor_fit",\n'
        f'  "rationale": "While Notion operates in the targeted {long_tail}'
    )
    llm_resp = LLMResponse(truncated_fenced_shape, finish_reason="MAX_TOKENS")

    with caplog.at_level(logging.ERROR):
        caplog.clear()
        with pytest.raises(ValueError) as exc_info:
            extract_json(llm_resp)

    # User-facing exception text stays truncated
    assert len(str(exc_info.value)) < 400
    assert "_END_MARKER" not in str(exc_info.value)

    # Server log contains full raw response and finishReason
    assert any(
        "finishReason=MAX_TOKENS" in rec.message and "_END_MARKER" in rec.message
        for rec in caplog.records
    )
