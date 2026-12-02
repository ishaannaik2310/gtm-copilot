"""Unit tests for FactCheckAgent."""

import json
from typing import Any, Optional
import pytest

from gtm_copilot.agents.fact_check_agent import FactCheckAgent
from gtm_copilot.llm.base import LLMProvider
from gtm_copilot.models import AccountBrief, FactCheckedBrief, ICPClassification


class MockLLMProvider(LLMProvider):
    """Mock LLMProvider returning structured verification checks."""

    def __init__(self, response_text: str):
        self.response_text = response_text
        self.last_kwargs: dict[str, Any] = {}
        self.last_prompt: str = ""

    async def complete(self, prompt: str, system: Optional[str] = None, **kwargs: Any) -> str:
        self.last_kwargs = dict(kwargs)
        self.last_prompt = prompt
        return self.response_text


class MockFailingLLMProvider(LLMProvider):
    """Mock LLMProvider that raises an error."""

    async def complete(self, prompt: str, system: Optional[str] = None, **kwargs: Any) -> str:
        raise RuntimeError("Verification error")


@pytest.fixture
def sample_brief():
    return AccountBrief(
        company_name="CloudScale Data Inc",
        industry="DevOps",
        icp_classification=ICPClassification(
            fit_score=0.9,
            fit_label="strong_fit",
            rationale="Good fit.",
            matched_criteria=["Series B"],
            mismatched_criteria=[],
        ),
        executive_summary="CloudScale Data provides automated Kubernetes observability. They raised $42M in Series B.",
        key_products_or_services=["Kubernetes Monitor", "Quantum Telemetry Engine"],
        likely_pain_points=["High cardinality metrics"],
        suggested_talk_tracks=["Talk track 1"],
        objection_handling_notes=["Note 1"],
        source_urls=["https://cloudscaledata.io"],
    )


def test_fact_check_extract_claims(sample_brief):
    agent = FactCheckAgent(llm_provider=MockLLMProvider("{}"))
    claims = agent.extract_claims(sample_brief)

    assert len(claims) >= 3
    assert any("Kubernetes observability" in c for c in claims)
    assert any("Quantum Telemetry Engine" in c for c in claims)


@pytest.mark.asyncio
async def test_fact_check_all_supported(sample_brief):
    llm_payload = {
        "fact_checks": [
            {
                "claim": "CloudScale Data provides automated Kubernetes observability.",
                "status": "directly_supported",
                "supported": True,
                "supporting_evidence": "Found in website homepage text.",
                "confidence": 0.98,
            },
            {
                "claim": "They raised $42M in Series B.",
                "status": "directly_supported",
                "supported": True,
                "supporting_evidence": "Confirmed in news signals.",
                "confidence": 0.95,
            },
        ]
    }
    mock_llm = MockLLMProvider(response_text=f"```json\n{json.dumps(llm_payload)}\n```")
    agent = FactCheckAgent(llm_provider=mock_llm)

    source_context = [
        "CloudScale Data offers automated Kubernetes observability and raised $42M Series B."
    ]
    result = await agent.run(brief=sample_brief, source_context=source_context)

    assert isinstance(result, FactCheckedBrief)
    assert result.overall_faithfulness_score >= 0.9
    assert len(result.flagged_claims) == 0


@pytest.mark.asyncio
async def test_fact_check_reasonable_inference_treated_as_supported(sample_brief):
    llm_payload = {
        "fact_checks": [
            {
                "claim": "CloudScale Data provides automated Kubernetes observability.",
                "status": "directly_supported",
                "supported": True,
                "supporting_evidence": "Found in website homepage text.",
                "confidence": 0.98,
            },
            {
                "claim": "Pain point or challenge: High cardinality metrics",
                "status": "reasonable_inference",
                "supported": True,
                "supporting_evidence": "Inferred from Series B Kubernetes observability telemetry complexity.",
                "confidence": 0.90,
            },
        ]
    }
    mock_llm = MockLLMProvider(response_text=json.dumps(llm_payload))
    agent = FactCheckAgent(llm_provider=mock_llm)

    source_context = ["CloudScale Data offers automated Kubernetes observability at Series B stage."]
    result = await agent.run(brief=sample_brief, source_context=source_context)

    assert result.overall_faithfulness_score == 1.0
    assert len(result.flagged_claims) == 0
    assert any(fc.status == "reasonable_inference" for fc in result.fact_checks)


@pytest.mark.asyncio
async def test_fact_check_with_unsupported_flagged_claim(sample_brief):
    llm_payload = {
        "fact_checks": [
            {
                "claim": "CloudScale Data provides automated Kubernetes observability.",
                "status": "directly_supported",
                "supported": True,
                "supporting_evidence": "Found on site.",
                "confidence": 0.95,
            },
            {
                "claim": "CloudScale Data Inc offers or provides: Quantum Telemetry Engine",
                "status": "unsupported",
                "supported": False,
                "supporting_evidence": "No mention of Quantum Telemetry anywhere in provided sources.",
                "confidence": 0.99,
            },
        ]
    }
    mock_llm = MockLLMProvider(response_text=json.dumps(llm_payload))
    agent = FactCheckAgent(llm_provider=mock_llm)

    source_context = ["CloudScale Data offers automated Kubernetes observability."]
    result = await agent.run(brief=sample_brief, source_context=source_context)

    assert result.overall_faithfulness_score < 1.0
    assert len(result.flagged_claims) == 1
    assert "Quantum Telemetry Engine" in result.flagged_claims[0]


@pytest.mark.asyncio
async def test_fact_check_empty_claims():
    empty_brief = AccountBrief(
        company_name="Acme",
        icp_classification=ICPClassification(
            fit_score=0.5,
            fit_label="possible_fit",
            rationale="Rationale",
            matched_criteria=[],
            mismatched_criteria=[],
        ),
        executive_summary="",
        key_products_or_services=[],
        likely_pain_points=[],
        suggested_talk_tracks=[],
        objection_handling_notes=[],
        source_urls=[],
    )
    agent = FactCheckAgent(llm_provider=MockLLMProvider("{}"))
    result = await agent.run(brief=empty_brief, source_context=[])

    assert result.overall_faithfulness_score == 1.0
    assert len(result.fact_checks) == 0
    assert len(result.flagged_claims) == 0


@pytest.mark.asyncio
async def test_fact_check_llm_exception_fallback(sample_brief):
    mock_llm = MockFailingLLMProvider()
    agent = FactCheckAgent(llm_provider=mock_llm)

    result = await agent.run(brief=sample_brief, source_context=["Some context"])

    assert isinstance(result, FactCheckedBrief)
    assert result.brief == sample_brief


def test_fact_check_extract_outreach_claims():
    from gtm_copilot.models import EmailVariant, FollowUpVariant, OutreachOutput

    outreach = OutreachOutput(
        contact_name="Alex",
        email_variants=[
            EmailVariant(
                subject="Accelerating Kubernetes monitoring",
                body="Alex,\n\nCloudScale Data provides automated Kubernetes observability for containerized environments.\n\nIs there a good time to connect next Tuesday?\n\nBest,\n[Sender Name]",
                tone_label="direct",
            )
        ],
        follow_up_sequence=[
            FollowUpVariant(
                subject="Re: Accelerating Kubernetes monitoring",
                body="Alex,\n\nOur platform automates telemetry synthesis and incident triage in under 60 seconds.\n\nWorth a brief 10-minute chat?",
                send_after_days=3,
                sequence_position=1,
            )
        ],
        personalization_notes=["Targeted Kubernetes Monitor product."],
        source_grounding=["Source 1"],
    )

    agent = FactCheckAgent(llm_provider=MockLLMProvider("{}"))
    claims = agent.extract_outreach_claims(outreach)

    assert len(claims) == 2
    assert any("Kubernetes observability" in c for c in claims)
    assert any("telemetry synthesis" in c for c in claims)
    # Ensure greetings, questions, sign-offs, and personalization notes are all excluded
    assert not any(c.startswith("Alex,") for c in claims)
    assert not any("connect next Tuesday" in c for c in claims)
    assert not any("Worth a brief" in c for c in claims)
    assert not any("Personalization Signal" in c for c in claims)
    assert not any("Sender Name" in c for c in claims)


@pytest.mark.asyncio
async def test_fact_check_outreach_supported():
    from gtm_copilot.models import EmailVariant, FollowUpVariant, OutreachOutput, FactCheckedOutreach

    outreach = OutreachOutput(
        contact_name="Alex",
        email_variants=[
            EmailVariant(
                subject="Cut incident prep time",
                body="CloudScale Data delivers automated Kubernetes observability to Series B high-growth teams.",
                tone_label="direct",
            )
        ],
        follow_up_sequence=[
            FollowUpVariant(
                subject="Re: Cut incident prep time",
                body="Following up regarding our telemetry integration.",
                send_after_days=3,
                sequence_position=1,
            )
        ],
        personalization_notes=["CloudScale Series B data stack"],
        source_grounding=["CloudScale Data delivers automated Kubernetes observability."],
    )

    llm_payload = {
        "verifications": [
            {
                "claim": "CloudScale Data delivers automated Kubernetes observability to Series B high-growth teams.",
                "status": "directly_supported",
                "supported": True,
                "supporting_evidence": "Found in source text.",
                "confidence": 0.99,
            }
        ]
    }

    mock_llm = MockLLMProvider(response_text=json.dumps(llm_payload))
    agent = FactCheckAgent(llm_provider=mock_llm)

    result = await agent.run_outreach(
        outreach=outreach,
        source_context=["CloudScale Data delivers automated Kubernetes observability to Series B high-growth teams."],
    )

    assert isinstance(result, FactCheckedOutreach)
    assert result.overall_faithfulness_score == 1.0
    assert len(result.flagged_claims) == 0
    assert mock_llm.last_kwargs.get("temperature") == 0.0
    assert mock_llm.last_kwargs.get("max_output_tokens") == 4096


@pytest.mark.asyncio
async def test_fact_check_claim_restating_icp_label_supported_by_icp_source():
    icp_claim = "Notion Labs is classified as a possible fit due to unverified ARR and headcount."
    brief = AccountBrief(
        company_name="Notion Labs",
        industry="Enterprise Software",
        icp_classification=ICPClassification(
            fit_score=0.5,
            fit_label="possible_fit",
            rationale="Aligned industry, missing ARR and headcount.",
            matched_criteria=["Industry: Enterprise Software"],
            mismatched_criteria=["ARR: unverified"],
        ),
        executive_summary=icp_claim,
        key_products_or_services=[],
        likely_pain_points=[],
        suggested_talk_tracks=["Ask about team size"],
        objection_handling_notes=["Pricing flexibility"],
        source_urls=["https://www.notion.so"],
    )

    icp_source = (
        "[Pipeline ICP classification result — model-generated by this pipeline, not external evidence]\n"
        "- fit_label: possible_fit\n"
        "- fit_score: 0.5\n"
        "- rationale: Aligned industry, missing ARR and headcount.\n"
        "- matched_criteria: Industry: Enterprise Software\n"
        "- mismatched_criteria: ARR: unverified"
    )

    class ICPAwareMockLLMProvider(LLMProvider):
        def __init__(self):
            self.last_prompt = ""

        async def complete(self, prompt: str, system: Optional[str] = None, **kwargs: Any) -> str:
            self.last_prompt = prompt
            has_icp_source = (
                "[Pipeline ICP classification result — model-generated by this pipeline, not external evidence]" in prompt
                and "fit_label: possible_fit" in prompt
            )
            payload = {
                "verifications": [
                    {
                        "claim": icp_claim,
                        "status": "directly_supported" if has_icp_source else "unsupported",
                        "supported": has_icp_source,
                        "supporting_evidence": (
                            "Supported by Pipeline ICP classification result (fit_label: possible_fit)."
                            if has_icp_source
                            else "Not found."
                        ),
                        "confidence": 0.98 if has_icp_source else 0.9,
                    }
                ]
            }
            return json.dumps(payload)

    llm = ICPAwareMockLLMProvider()
    agent = FactCheckAgent(llm_provider=llm)

    extracted = agent.extract_claims(brief)
    assert icp_claim in extracted

    result = await agent.run(brief=brief, source_context=[icp_source])

    assert isinstance(result, FactCheckedBrief)
    assert "[Pipeline ICP classification result — model-generated by this pipeline, not external evidence]" in llm.last_prompt
    assert "fit_label: possible_fit" in llm.last_prompt
    assert result.overall_faithfulness_score == 1.0
    assert result.flagged_claims == []
    assert len(result.fact_checks) == 1
    assert result.fact_checks[0].status == "directly_supported"
    assert result.fact_checks[0].supported is True


@pytest.mark.asyncio
async def test_fact_check_partial_skipped_batch_exposes_count_and_partial_score():
    products = [f"Product {i}" for i in range(1, 13)]
    brief = AccountBrief(
        company_name="BatchCo",
        industry="SaaS",
        icp_classification=ICPClassification(
            fit_score=0.8,
            fit_label="strong_fit",
            rationale="Good.",
            matched_criteria=[],
            mismatched_criteria=[],
        ),
        executive_summary="",
        key_products_or_services=products,
        likely_pain_points=[],
        suggested_talk_tracks=[],
        objection_handling_notes=[],
        source_urls=[],
    )

    class PartialFailureLLMProvider(LLMProvider):
        def __init__(self):
            self.calls = 0

        async def complete(self, prompt: str, system: Optional[str] = None, **kwargs: Any) -> str:
            self.calls += 1
            if self.calls == 1:
                verifications = []
                for idx in range(1, 11):
                    claim = f"BatchCo offers or provides: Product {idx}"
                    supported = idx <= 8
                    verifications.append(
                        {
                            "claim": claim,
                            "status": "directly_supported" if supported else "unsupported",
                            "supported": supported,
                            "supporting_evidence": "Source evidence." if supported else "Missing.",
                            "confidence": 0.95,
                        }
                    )
                return json.dumps({"verifications": verifications})
            raise RuntimeError("ReadError('')")

    agent = FactCheckAgent(llm_provider=PartialFailureLLMProvider())
    result = await agent.run(brief=brief, source_context=["BatchCo offers Products 1-8."])

    assert result.skipped_batches == 1
    assert len(result.fact_checks) == 12
    assert result.overall_faithfulness_score == 0.8
    assert len(result.flagged_claims) == 2
    assert any("Automated verification skipped" in (fc.supporting_evidence or "") for fc in result.fact_checks)


@pytest.mark.asyncio
async def test_fact_check_all_batches_skipped_gives_zero_score(sample_brief):
    agent = FactCheckAgent(llm_provider=MockFailingLLMProvider())
    result = await agent.run(brief=sample_brief, source_context=["Context"])

    assert result.skipped_batches == 1
    assert result.overall_faithfulness_score == 0.0
    assert result.flagged_claims == []


@pytest.mark.asyncio
async def test_fact_check_429_propagates_without_skipping(sample_brief):
    class QuotaErrorLLMProvider(LLMProvider):
        async def complete(self, prompt: str, system: Optional[str] = None, **kwargs: Any) -> str:
            raise RuntimeError("Gemini API request failed (429): daily quota exceeded")

    agent = FactCheckAgent(llm_provider=QuotaErrorLLMProvider())
    with pytest.raises(RuntimeError, match="429"):
        await agent.run(brief=sample_brief, source_context=["Context"])



