"""Unit tests for scripts/audit_replay.py using mocked LLM calls."""

import json
from typing import Any, List, Optional
import pytest

from gtm_copilot.llm.base import LLMProvider
from gtm_copilot.models import AccountBrief, ICPClassification
from scripts.audit_replay import render_markdown_report, replay_audit, run_for_slug, summarize_replay


class ScriptedReplayLLMProvider(LLMProvider):
    """Mock LLMProvider returning predetermined per-run verification labels."""

    def __init__(self, payloads: List[dict[str, Any]]):
        self.payloads = payloads
        self.calls = 0
        self.temperatures: List[Any] = []

    async def complete(self, prompt: str, system: Optional[str] = None, **kwargs: Any) -> str:
        self.temperatures.append(kwargs.get("temperature"))
        idx = self.calls
        self.calls += 1
        return json.dumps(self.payloads[idx])


def _make_sample_brief() -> AccountBrief:
    return AccountBrief(
        company_name="ReplayCorp",
        industry="Enterprise Software",
        icp_classification=ICPClassification(
            fit_score=0.5,
            fit_label="possible_fit",
            rationale="Aligned industry, unknown headcount.",
            matched_criteria=["Industry: Enterprise Software"],
            mismatched_criteria=["Headcount unknown"],
        ),
        executive_summary=(
            "ReplayCorp builds workflow software for modern teams. "
            "They target global enterprise sales orgs."
        ),
        key_products_or_services=[],
        likely_pain_points=[],
        suggested_talk_tracks=["Ask about workflow volume"],
        objection_handling_notes=["Pricing flexibility"],
        source_urls=["https://replaycorp.example.com"],
    )


@pytest.mark.asyncio
async def test_audit_replay_detects_flips_and_stats(tmp_path):
    claim1 = "ReplayCorp builds workflow software for modern teams."
    claim2 = "They target global enterprise sales orgs."

    # 5 scripted runs: claim1 always directly_supported; claim2 flips across all 3 labels
    statuses_c2 = [
        ("directly_supported", True),
        ("reasonable_inference", True),
        ("unsupported", False),
        ("reasonable_inference", True),
        ("unsupported", False),
    ]
    payloads = [
        {
            "verifications": [
                {
                    "claim": claim1,
                    "status": "directly_supported",
                    "supported": True,
                    "supporting_evidence": "Quoted in source.",
                    "confidence": 0.99,
                },
                {
                    "claim": claim2,
                    "status": c2_status,
                    "supported": c2_sup,
                    "supporting_evidence": "Evidence.",
                    "confidence": 0.85,
                },
            ]
        }
        for c2_status, c2_sup in statuses_c2
    ]

    brief = _make_sample_brief()
    example_path = tmp_path / "replaycorp.json"
    example_path.write_text(
        json.dumps(
            {
                "_metadata": {
                    "company_name": "ReplayCorp",
                    "model": "gemini-3.5-flash-lite",
                    "modelVersion": "gemini-3.5-flash-lite",
                    "generated_at": "2026-12-02T00:00:00+00:00",
                },
                "brief": brief.model_dump(mode="json"),
                "source_context": ["[Web Content]: ReplayCorp builds workflow software."],
            }
        ),
        encoding="utf-8",
    )

    out_dir = tmp_path / "eval"
    mock_llm = ScriptedReplayLLMProvider(payloads=payloads)

    report_path, summary = await run_for_slug(
        slug="replaycorp",
        runs=5,
        examples_dir=tmp_path,
        output_dir=out_dir,
        llm_provider=mock_llm,
    )

    assert mock_llm.calls == 5
    assert all(t == 0.0 for t in mock_llm.temperatures)
    assert summary["min_faithfulness"] == 0.5
    assert summary["max_faithfulness"] == 1.0
    assert summary["mean_faithfulness"] == 0.8

    assert len(summary["flipped_claims"]) == 1
    flipped = summary["flipped_claims"][0]
    assert flipped["claim"] == claim2
    assert flipped["directly_supported"] == 1
    assert flipped["reasonable_inference"] == 2
    assert flipped["unsupported"] == 2

    md = report_path.read_text(encoding="utf-8")
    assert "Claims Whose Label Flipped Across Runs" in md
    assert "0.8000" in md
    assert "**YES**" in md
    assert claim2 in md


@pytest.mark.asyncio
async def test_audit_replay_requires_stored_source_context(tmp_path):
    brief = _make_sample_brief()
    (tmp_path / "missing_src.json").write_text(
        json.dumps({"brief": brief.model_dump(mode="json")}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="source_context"):
        await run_for_slug(
            slug="missing_src",
            runs=2,
            examples_dir=tmp_path,
            output_dir=tmp_path / "out",
            llm_provider=ScriptedReplayLLMProvider([]),
        )


@pytest.mark.asyncio
async def test_audit_replay_stops_immediately_on_429(tmp_path):
    class Quota429LLMProvider(LLMProvider):
        async def complete(self, prompt: str, system: Optional[str] = None, **kwargs: Any) -> str:
            raise RuntimeError("Gemini API request failed (429): daily quota exceeded")

    brief = _make_sample_brief()
    (tmp_path / "quota.json").write_text(
        json.dumps(
            {
                "brief": brief.model_dump(mode="json"),
                "source_context": ["[Web Content]: Text"],
            }
        ),
        encoding="utf-8",
    )
    out_dir = tmp_path / "out"
    with pytest.raises(RuntimeError, match="429"):
        await run_for_slug(
            slug="quota",
            runs=5,
            examples_dir=tmp_path,
            output_dir=out_dir,
            llm_provider=Quota429LLMProvider(),
        )
    assert not (out_dir / "audit_replay_quota.md").exists()
