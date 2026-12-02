"""Unit tests for FastAPI REST API endpoints."""

from typing import List, Optional
import pytest
from fastapi.testclient import TestClient

from gtm_copilot.agents.base import BaseAgent
from gtm_copilot.api.main import create_app
from gtm_copilot.models import (
    AccountBrief,
    EmailVariant,
    FactCheckedBrief,
    FactCheckedOutreach,
    FactCheckResult,
    FollowUpVariant,
    ICPClassification,
    OutreachInput,
    OutreachOutput,
    ResearchInput,
)
from gtm_copilot.orchestrator import AccountBriefOrchestrator


class MockOrchestrator(AccountBriefOrchestrator):
    """Mock orchestrator returning predefined FactCheckedBrief and FactCheckedOutreach."""

    def __init__(self, should_fail: bool = False):
        self.should_fail = should_fail
        self.last_input: Optional[ResearchInput] = None
        self.last_outreach_input: Optional[OutreachInput] = None

    async def run(self, input: ResearchInput) -> FactCheckedBrief:
        self.last_input = input
        if self.should_fail:
            raise RuntimeError("Orchestrator synthesis failed.")

        brief = AccountBrief(
            company_name=input.company_name or "MockCompany",
            industry="Enterprise Software",
            icp_classification=ICPClassification(
                fit_score=0.9,
                fit_label="strong_fit",
                rationale="Good alignment.",
                matched_criteria=["Enterprise"],
                mismatched_criteria=[],
            ),
            executive_summary="Mock executive summary.",
            key_products_or_services=["Product A", "Product B"],
            likely_pain_points=["Scaling sales operations"],
            suggested_talk_tracks=["Talk track 1"],
            objection_handling_notes=["Objection 1"],
            source_urls=[input.url] if input.url else [],
        )

        return FactCheckedBrief(
            brief=brief,
            fact_checks=[
                FactCheckResult(
                    claim="Mock executive summary.",
                    status="directly_supported",
                    supported=True,
                    supporting_evidence="Supported by mock data.",
                    confidence=1.0,
                )
            ],
            overall_faithfulness_score=1.0,
            flagged_claims=[],
        )

    async def generate_outreach(self, input: OutreachInput) -> FactCheckedOutreach:
        self.last_outreach_input = input
        if self.should_fail:
            raise RuntimeError("Outreach orchestrator generation failed.")

        outreach = OutreachOutput(
            contact_name=input.contact_name,
            email_variants=[
                EmailVariant(
                    subject="Scale enterprise deal velocity for MockCompany",
                    body="Hi, noticed MockCompany scaling. We automate research into 2-minute dossiers.",
                    tone_label="direct",
                )
            ],
            follow_up_sequence=[
                FollowUpVariant(
                    subject="Re: Scale enterprise deal velocity",
                    body="Following up on our pre-call research platform note.",
                    send_after_days=3,
                    sequence_position=1,
                )
            ],
            personalization_notes=["MockCompany growth signals."],
            source_grounding=["Grounding context."],
        )

        return FactCheckedOutreach(
            outreach=outreach,
            fact_checks=[
                FactCheckResult(
                    claim="We automate research into 2-minute dossiers.",
                    status="directly_supported",
                    supported=True,
                    supporting_evidence="Playbook value props.",
                    confidence=0.95,
                )
            ],
            overall_faithfulness_score=1.0,
            flagged_claims=[],
        )


@pytest.fixture
def client():
    app = create_app()
    app.state.orchestrator = MockOrchestrator(should_fail=False)
    return TestClient(app)


def test_health_check(client):
    response = client.get("/api/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"
    assert data["ready"] is True
    assert data["models_loaded"] is True
    assert "reranker_enabled" in data
    assert data["reranker_enabled"] is False


def test_health_check_not_ready():
    app = create_app()
    app.state.orchestrator = None
    unready_client = TestClient(app)
    response = unready_client.get("/api/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"
    assert data["ready"] is False
    assert data["models_loaded"] is False
    assert "reranker_enabled" in data
    assert data["reranker_enabled"] is False


def test_generate_brief_success(client):
    payload = {
        "company_name": "Notion",
        "url": "https://www.notion.so",
    }
    response = client.post("/api/brief", json=payload)
    assert response.status_code == 200
    data = response.json()

    assert "brief" in data
    assert data["brief"]["company_name"] == "Notion"
    assert data["brief"]["icp_classification"]["fit_label"] == "strong_fit"
    assert data["overall_faithfulness_score"] == 1.0
    assert len(data["fact_checks"]) == 1
    assert data["fact_checks"][0]["status"] == "directly_supported"


def test_generate_brief_invalid_input_empty_body(client):
    response = client.post("/api/brief", json={})
    assert response.status_code == 400
    assert "At least one of 'company_name' or 'url'" in response.json()["detail"]


def test_generate_brief_invalid_input_whitespace(client):
    response = client.post("/api/brief", json={"company_name": "   ", "url": "  "})
    assert response.status_code == 400
    assert "At least one of 'company_name' or 'url'" in response.json()["detail"]


def test_generate_brief_orchestrator_failure():
    app = create_app()
    app.state.orchestrator = MockOrchestrator(should_fail=True)
    failing_client = TestClient(app)

    response = failing_client.post("/api/brief", json={"company_name": "Notion"})
    assert response.status_code == 500
    assert "Account brief generation failed" in response.json()["detail"]
    assert "Orchestrator synthesis failed" in response.json()["detail"]


def test_generate_outreach_success(client):
    sample_brief = {
        "company_name": "Notion Labs",
        "industry": "Enterprise Software",
        "icp_classification": {
            "fit_score": 0.9,
            "fit_label": "strong_fit",
            "rationale": "Good fit",
            "matched_criteria": ["Enterprise"],
            "mismatched_criteria": [],
        },
        "executive_summary": "Notion is an AI workspace.",
        "key_products_or_services": ["Notion AI", "Docs"],
        "likely_pain_points": ["Sales research time"],
        "suggested_talk_tracks": ["Accelerate pre-call prep"],
        "objection_handling_notes": ["Security objection"],
        "source_urls": ["https://www.notion.so"],
    }

    payload = {
        "account_brief": sample_brief,
        "contact_name": "Sarah Connor",
        "contact_role": "VP Sales",
        "contact_linkedin_or_notes": "Scaling enterprise AEs.",
    }

    response = client.post("/api/outreach", json=payload)
    assert response.status_code == 200
    data = response.json()

    assert "outreach" in data
    assert data["outreach"]["contact_name"] == "Sarah Connor"
    assert len(data["outreach"]["email_variants"]) == 1
    assert data["overall_faithfulness_score"] == 1.0


def test_generate_outreach_invalid_empty_company_name(client):
    payload = {
        "account_brief": {
            "company_name": "   ",
            "industry": "Software",
            "icp_classification": {
                "fit_score": 0.5,
                "fit_label": "possible_fit",
                "rationale": "R",
                "matched_criteria": [],
                "mismatched_criteria": [],
            },
            "executive_summary": "Summary",
            "key_products_or_services": [],
            "likely_pain_points": [],
            "suggested_talk_tracks": [],
            "objection_handling_notes": [],
            "source_urls": [],
        }
    }

    response = client.post("/api/outreach", json=payload)
    assert response.status_code == 400
    assert "Invalid AccountBrief" in response.json()["detail"]


def test_generate_outreach_orchestrator_failure():
    app = create_app()
    app.state.orchestrator = MockOrchestrator(should_fail=True)
    failing_client = TestClient(app)

    sample_brief = {
        "company_name": "Notion Labs",
        "industry": "Enterprise Software",
        "icp_classification": {
            "fit_score": 0.9,
            "fit_label": "strong_fit",
            "rationale": "Good fit",
            "matched_criteria": [],
            "mismatched_criteria": [],
        },
        "executive_summary": "Notion is an AI workspace.",
        "key_products_or_services": [],
        "likely_pain_points": [],
        "suggested_talk_tracks": [],
        "objection_handling_notes": [],
        "source_urls": [],
    }

    response = failing_client.post("/api/outreach", json={"account_brief": sample_brief})
    assert response.status_code == 500
    assert "Outreach generation failed" in response.json()["detail"]


def test_api_exposes_skipped_batches_when_fact_check_partial():
    app = create_app()
    mock_orch = MockOrchestrator()

    async def partial_run(input: ResearchInput) -> FactCheckedBrief:
        base = await MockOrchestrator.run(mock_orch, input)
        base.skipped_batches = 2
        base.overall_faithfulness_score = 0.75
        return base

    async def partial_outreach(input: OutreachInput) -> FactCheckedOutreach:
        base = await MockOrchestrator.generate_outreach(mock_orch, input)
        base.skipped_batches = 1
        base.overall_faithfulness_score = 0.5
        return base

    mock_orch.run = partial_run  # type: ignore[method-assign]
    mock_orch.generate_outreach = partial_outreach  # type: ignore[method-assign]
    app.state.orchestrator = mock_orch
    test_client = TestClient(app)

    brief_resp = test_client.post("/api/brief", json={"company_name": "Notion"})
    assert brief_resp.status_code == 200
    brief_data = brief_resp.json()
    assert brief_data["skipped_batches"] == 2
    assert brief_data["overall_faithfulness_score"] == 0.75

    outreach_resp = test_client.post("/api/outreach", json={"account_brief": brief_data["brief"]})
    assert outreach_resp.status_code == 200
    outreach_data = outreach_resp.json()
    assert outreach_data["skipped_batches"] == 1
    assert outreach_data["overall_faithfulness_score"] == 0.5


@pytest.mark.parametrize(
    "error_code,message",
    [
        ("blocked_url", "Access to private, loopback, or metadata IP '127.0.0.1' is blocked."),
        ("http_403_blocked", "403 Forbidden: access denied when fetching https://example.com."),
        ("timeout", "Connection to https://example.com timed out after 10.0s."),
        ("too_little_content", "This site returned too little readable content."),
        ("not_html", "Expected HTML or text content, but returned 'application/pdf'."),
        ("robots_disallowed", "Crawling additional pages is disallowed by robots.txt."),
        ("dns_failure", "Could not resolve domain 'bad.invalid' (DNS lookup failed)."),
    ],
)
def test_api_brief_returns_specific_error_code_and_message_without_generic_wrapper(error_code, message):
    from gtm_copilot.orchestrator import PipelineStageError

    app = create_app()
    mock_orch = MockOrchestrator()

    async def diagnosed_fail(input: ResearchInput) -> FactCheckedBrief:
        raise PipelineStageError(error_code=error_code, message=message)

    mock_orch.run = diagnosed_fail  # type: ignore[method-assign]
    app.state.orchestrator = mock_orch
    test_client = TestClient(app)

    resp = test_client.post("/api/brief", json={"url": "https://example.com"})
    assert resp.status_code == 422
    body = resp.json()
    assert body["error_code"] == error_code
    assert body["detail"] == message
    assert "Account brief generation failed" not in body["detail"]
    assert "synthesis failed" not in body["detail"].lower()


def test_api_brief_accepts_pasted_text_fallback(client):
    payload = {
        "company_name": "PasteCo",
        "url": "https://blocked.example.com",
        "pasted_text": "PasteCo provides collaborative security compliance tools.",
    }
    response = client.post("/api/brief", json=payload)
    assert response.status_code == 200
    mock_orch = client.app.state.orchestrator
    assert mock_orch.last_input is not None
    assert mock_orch.last_input.pasted_text == "PasteCo provides collaborative security compliance tools."


