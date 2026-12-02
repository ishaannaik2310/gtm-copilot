"""Unit tests for AccountBriefOrchestrator."""

from typing import List, Optional
import pytest

from gtm_copilot.agents.base import BaseAgent
from gtm_copilot.models import (
    AccountBrief,
    FactCheckedBrief,
    FactCheckResult,
    ICPClassification,
    ResearchInput,
    ResearchOutput,
)
from gtm_copilot.orchestrator import AccountBriefOrchestrator, generate_account_brief


class MockResearchAgent(BaseAgent):
    """Mock ResearchAgent."""

    def __init__(self, research_output: Optional[ResearchOutput] = None):
        super().__init__(name="mock_research_agent")
        self.output = research_output or ResearchOutput(
            company_name="CloudScale Data Inc",
            industry="DevOps",
            products_or_services=["Kubernetes Observability"],
            apparent_company_size_signals="Series B stage, 220 employees",
            recent_news_or_signals=["Raised $42M"],
            notable_tech_or_tools_mentioned=["Kubernetes"],
            source_urls=["https://cloudscaledata.io"],
            raw_context_used=["[Web Content]: Observability platform."],
        )

    async def run(self, input: ResearchInput) -> ResearchOutput:
        return self.output


class MockICPClassifierAgent(BaseAgent):
    """Mock ICPClassifierAgent."""

    def __init__(self, icp_output: Optional[ICPClassification] = None):
        super().__init__(name="mock_icp_agent")
        self.output = icp_output or ICPClassification(
            fit_score=0.95,
            fit_label="strong_fit",
            rationale="Matches target Series B profile.",
            matched_criteria=["Series B", "DevOps"],
            mismatched_criteria=[],
        )

    async def run(self, input: ResearchOutput) -> ICPClassification:
        return self.output


class MockSynthesisAgent(BaseAgent):
    """Mock SynthesisAgent."""

    def __init__(self, should_fail: bool = False, playbook_chunks: Optional[List[str]] = None):
        super().__init__(name="mock_synthesis_agent")
        self.should_fail = should_fail
        self.playbook_chunks = list(playbook_chunks) if playbook_chunks is not None else []

    def retrieve_playbook_context(self) -> List[str]:
        return list(self.playbook_chunks)

    async def run(self, research_output: ResearchOutput, icp_classification: Optional[ICPClassification] = None) -> AccountBrief:
        if self.should_fail:
            raise RuntimeError("Synthesis failed: LLM output could not be generated.")

        return AccountBrief(
            company_name=research_output.company_name or "CloudScale Data Inc",
            industry=research_output.industry,
            icp_classification=icp_classification or ICPClassification(fit_score=None, fit_label="unknown", rationale="N/A"),
            executive_summary="Synthesized executive summary for CloudScale Data Inc.",
            key_products_or_services=research_output.products_or_services,
            likely_pain_points=["Observability scale bottlenecks"],
            suggested_talk_tracks=["Talk track 1"],
            objection_handling_notes=["Objection 1"],
            source_urls=research_output.source_urls,
        )


class MockFactCheckAgent(BaseAgent):
    """Mock FactCheckAgent."""

    def __init__(self):
        super().__init__(name="mock_fact_check_agent")
        self.last_source_context: Optional[List[str]] = None

    async def run(self, brief: AccountBrief, source_context: Optional[List[str]] = None) -> FactCheckedBrief:
        self.last_source_context = list(source_context) if source_context is not None else None
        return FactCheckedBrief(
            brief=brief,
            fact_checks=[
                FactCheckResult(
                    claim="Synthesized executive summary for CloudScale Data Inc.",
                    supported=True,
                    supporting_evidence="Source context confirms business overview.",
                    confidence=0.95,
                )
            ],
            overall_faithfulness_score=1.0,
            flagged_claims=[],
        )

    async def run_outreach(self, outreach, source_context: Optional[List[str]] = None):
        from gtm_copilot.models import FactCheckedOutreach
        return FactCheckedOutreach(
            outreach=outreach,
            fact_checks=[
                FactCheckResult(
                    claim="Sample outreach assertion.",
                    supported=True,
                    supporting_evidence="Source context confirms.",
                    confidence=0.95,
                )
            ],
            overall_faithfulness_score=1.0,
            flagged_claims=[],
        )


@pytest.mark.asyncio
async def test_orchestrator_full_chain_success():
    orchestrator = AccountBriefOrchestrator(
        research_agent=MockResearchAgent(),
        icp_agent=MockICPClassifierAgent(),
        synthesis_agent=MockSynthesisAgent(),
        fact_check_agent=MockFactCheckAgent(),
    )

    inp = ResearchInput(company_name="CloudScale", url="https://cloudscaledata.io")
    result = await orchestrator.run(inp)

    assert isinstance(result, FactCheckedBrief)
    assert result.brief.company_name == "CloudScale Data Inc"
    assert result.brief.icp_classification.fit_label == "strong_fit"
    assert result.overall_faithfulness_score == 1.0
    assert len(result.flagged_claims) == 0


@pytest.mark.asyncio
async def test_orchestrator_continues_when_icp_fails():
    # If ICP classifier fails, it returns fit_label='unknown', fit_score=None
    failed_icp = ICPClassification(
        fit_score=None,
        fit_label="unknown",
        rationale="ICP classification failed: API rate limit exceeded.",
        matched_criteria=[],
        mismatched_criteria=[],
    )

    orchestrator = AccountBriefOrchestrator(
        research_agent=MockResearchAgent(),
        icp_agent=MockICPClassifierAgent(icp_output=failed_icp),
        synthesis_agent=MockSynthesisAgent(),
        fact_check_agent=MockFactCheckAgent(),
    )

    inp = ResearchInput(company_name="CloudScale")
    result = await orchestrator.run(inp)

    # Pipeline should complete and brief should have unknown ICP
    assert isinstance(result, FactCheckedBrief)
    assert result.brief.icp_classification.fit_label == "unknown"
    assert result.brief.icp_classification.fit_score is None
    assert "rate limit" in result.brief.icp_classification.rationale


@pytest.mark.asyncio
async def test_orchestrator_halts_when_synthesis_fails():
    # If synthesis fails, pipeline must raise RuntimeError rather than creating fake brief
    orchestrator = AccountBriefOrchestrator(
        research_agent=MockResearchAgent(),
        icp_agent=MockICPClassifierAgent(),
        synthesis_agent=MockSynthesisAgent(should_fail=True),
        fact_check_agent=MockFactCheckAgent(),
    )

    inp = ResearchInput(company_name="CloudScale")
    with pytest.raises(RuntimeError, match="Synthesis failed"):
        await orchestrator.run(inp)


@pytest.mark.asyncio
async def test_orchestrator_halts_on_web_fetch_error():
    # When a URL is provided but web retrieval fails, orchestrator surfaces the exact error
    failing_research_output = ResearchOutput(
        company_name=None,
        source_urls=["https://spa-app.io"],
        raw_context_used=[],
        errors=["This site returned too little readable content (likely JavaScript-rendered or blocking automated requests)."],
    )
    orchestrator = AccountBriefOrchestrator(
        research_agent=MockResearchAgent(research_output=failing_research_output),
        icp_agent=MockICPClassifierAgent(),
        synthesis_agent=MockSynthesisAgent(),
        fact_check_agent=MockFactCheckAgent(),
    )

    inp = ResearchInput(url="https://spa-app.io")
    with pytest.raises(RuntimeError, match="too little readable content"):
        await orchestrator.run(inp)


class MockOutreachAgent(BaseAgent):
    """Mock OutreachAgent."""

    def __init__(self, should_fail: bool = False):
        super().__init__(name="mock_outreach_agent")
        self.should_fail = should_fail

    async def run(self, input):
        from gtm_copilot.models import EmailVariant, FollowUpVariant, OutreachOutput
        if self.should_fail:
            raise RuntimeError("Outreach generation failed: model error.")
        return OutreachOutput(
            contact_name=input.contact_name,
            email_variants=[
                EmailVariant(
                    subject="Quick question on Kubernetes Observability",
                    body="Hi, saw your work at CloudScale Data.",
                    tone_label="direct",
                )
            ],
            follow_up_sequence=[
                FollowUpVariant(
                    subject="Following up on Kubernetes Observability",
                    body="Just following up on my previous note.",
                    send_after_days=3,
                    sequence_position=1,
                )
            ],
            personalization_notes=["CloudScale focus"],
            source_grounding=["Grounding snippet"],
        )


@pytest.mark.asyncio
async def test_orchestrator_generate_outreach_success():
    from gtm_copilot.models import OutreachInput, FactCheckedOutreach

    brief = AccountBrief(
        company_name="CloudScale Data Inc",
        industry="DevOps",
        icp_classification=ICPClassification(fit_score=0.9, fit_label="strong_fit", rationale="Good"),
        executive_summary="Executive summary",
        key_products_or_services=["Kubernetes Observability"],
        likely_pain_points=["Scale"],
        suggested_talk_tracks=["Track 1"],
        objection_handling_notes=["Note 1"],
        source_urls=["https://cloudscaledata.io"],
    )

    orchestrator = AccountBriefOrchestrator(
        outreach_agent=MockOutreachAgent(should_fail=False),
        fact_check_agent=MockFactCheckAgent(),
    )

    inp = OutreachInput(account_brief=brief, contact_name="Jordan Lee")
    result = await orchestrator.generate_outreach(inp)

    assert isinstance(result, FactCheckedOutreach)
    assert result.outreach.contact_name == "Jordan Lee"
    assert len(result.outreach.email_variants) == 1
    assert result.overall_faithfulness_score == 1.0


@pytest.mark.asyncio
async def test_orchestrator_generate_outreach_failure():
    from gtm_copilot.models import OutreachInput

    brief = AccountBrief(
        company_name="CloudScale Data Inc",
        industry="DevOps",
        icp_classification=ICPClassification(fit_score=0.9, fit_label="strong_fit", rationale="Good"),
        executive_summary="Executive summary",
        key_products_or_services=["Kubernetes Observability"],
        likely_pain_points=["Scale"],
        suggested_talk_tracks=["Track 1"],
        objection_handling_notes=["Note 1"],
        source_urls=[],
    )

    orchestrator = AccountBriefOrchestrator(
        outreach_agent=MockOutreachAgent(should_fail=True),
    )

    inp = OutreachInput(account_brief=brief)
    with pytest.raises(RuntimeError, match="Outreach generation failed"):
        await orchestrator.generate_outreach(inp)


@pytest.mark.asyncio
async def test_orchestrator_passes_icp_classification_to_fact_check():
    research_agent = MockResearchAgent()
    icp_agent = MockICPClassifierAgent(
        icp_output=ICPClassification(
            fit_score=0.5,
            fit_label="possible_fit",
            rationale="Strong industry match, unknown headcount.",
            matched_criteria=["Enterprise Software"],
            mismatched_criteria=["Missing headcount"],
        )
    )
    synthesis_agent = MockSynthesisAgent()
    fact_check_agent = MockFactCheckAgent()

    orchestrator = AccountBriefOrchestrator(
        research_agent=research_agent,
        icp_agent=icp_agent,
        synthesis_agent=synthesis_agent,
        fact_check_agent=fact_check_agent,
    )

    await orchestrator.run(ResearchInput(company_name="Notion", website_url="https://www.notion.so"))

    assert fact_check_agent.last_source_context is not None
    icp_sources = [
        s
        for s in fact_check_agent.last_source_context
        if s.startswith("[Pipeline ICP classification result — model-generated by this pipeline, not external evidence]")
    ]
    assert len(icp_sources) == 1
    icp_source = icp_sources[0]
    assert "fit_label: possible_fit" in icp_source
    assert "fit_score: 0.5" in icp_source
    assert "Strong industry match, unknown headcount." in icp_source
    assert "Enterprise Software" in icp_source
    assert "Missing headcount" in icp_source


@pytest.mark.asyncio
async def test_orchestrator_deduplicates_playbook_chunks_in_fact_check_sources():
    research_agent = MockResearchAgent(
        research_output=ResearchOutput(
            company_name="Acme Corp",
            industry="B2B SaaS",
            products_or_services=["Platform"],
            source_urls=["https://acme.example.com"],
            raw_context_used=[
                "[Web Content from https://acme.example.com]:\nAcme home page.",
                "[Internal Knowledge Base]:\nTarget ICP: Series B B2B SaaS.\n",
            ],
        )
    )
    icp_agent = MockICPClassifierAgent()
    synthesis_agent = MockSynthesisAgent(
        playbook_chunks=[
            "Target ICP: Series B B2B SaaS.",
            "Unique synthesis playbook guidance.",
        ]
    )
    fact_check_agent = MockFactCheckAgent()

    orchestrator = AccountBriefOrchestrator(
        research_agent=research_agent,
        icp_agent=icp_agent,
        synthesis_agent=synthesis_agent,
        fact_check_agent=fact_check_agent,
    )

    await orchestrator.run(ResearchInput(company_name="Acme Corp", website_url="https://acme.example.com"))

    sources = fact_check_agent.last_source_context
    assert sources is not None
    assert len(sources) == 4
    assert "[Web Content from https://acme.example.com]:\nAcme home page." in sources
    assert "[Internal Knowledge Base]:\nTarget ICP: Series B B2B SaaS.\n" in sources
    assert "[Internal Playbook Guidance]:\nTarget ICP: Series B B2B SaaS." not in sources
    assert "[Internal Playbook Guidance]:\nUnique synthesis playbook guidance." in sources
    assert any(
        s.startswith("[Pipeline ICP classification result — model-generated by this pipeline, not external evidence]")
        for s in sources
    )


@pytest.mark.asyncio
async def test_orchestrator_raises_pipeline_stage_error_with_code():
    from gtm_copilot.orchestrator import PipelineStageError

    failing_research_output = ResearchOutput(
        company_name="WAFCorp",
        source_urls=["https://waf.example.com"],
        raw_context_used=[],
        errors=["403 Forbidden: site blocks automated requests."],
        error_code="http_403_blocked",
    )
    orchestrator = AccountBriefOrchestrator(
        research_agent=MockResearchAgent(research_output=failing_research_output),
        icp_agent=MockICPClassifierAgent(),
        synthesis_agent=MockSynthesisAgent(),
        fact_check_agent=MockFactCheckAgent(),
    )

    with pytest.raises(PipelineStageError) as exc_info:
        await orchestrator.run(ResearchInput(company_name="WAFCorp", url="https://waf.example.com"))

    assert exc_info.value.error_code == "http_403_blocked"
    assert "403 Forbidden" in exc_info.value.user_message


@pytest.mark.asyncio
async def test_orchestrator_runs_pipeline_and_fact_checks_against_pasted_text():
    pasted = "PasteCorp helps B2B SaaS teams automate enterprise compliance workflows."
    pasted_output = ResearchOutput(
        company_name="PasteCorp",
        industry="Compliance SaaS",
        products_or_services=["Compliance Engine"],
        source_urls=[],
        raw_context_used=[f"[User-provided text]:\n{pasted}"],
    )
    fact_check_agent = MockFactCheckAgent()
    orchestrator = AccountBriefOrchestrator(
        research_agent=MockResearchAgent(research_output=pasted_output),
        icp_agent=MockICPClassifierAgent(),
        synthesis_agent=MockSynthesisAgent(),
        fact_check_agent=fact_check_agent,
    )

    result = await orchestrator.run(
        ResearchInput(
            company_name="PasteCorp",
            url="https://blocked.example.com",
            pasted_text=pasted,
        )
    )

    assert result.brief.company_name == "PasteCorp"
    assert fact_check_agent.last_source_context is not None
    assert any(src.startswith("[User-provided text]:") for src in fact_check_agent.last_source_context)



