"""Pydantic v2 domain models for GTM Ops Copilot."""

import re
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, Field


class AgentCallMetrics(BaseModel):
    """Observability metrics for a single LLM call made by an agent."""

    agent_name: str = Field(..., description="Name of the agent that made the call.")
    latency_seconds: float = Field(..., description="Wall-clock time in seconds for the LLM API call.")
    prompt_tokens: Optional[int] = Field(default=None, description="Number of prompt/input tokens consumed.")
    completion_tokens: Optional[int] = Field(
        default=None,
        description="Number of completion/output tokens generated (includes thoughts_tokens when present).",
    )
    thoughts_tokens: Optional[int] = Field(
        default=None,
        description="Number of reasoning/thoughts tokens consumed (included in completion_tokens).",
    )
    total_tokens: Optional[int] = Field(default=None, description="Total tokens consumed (prompt + completion + thoughts).")
    estimated_cost_usd: Optional[float] = Field(default=None, description="Estimated USD cost for this call.")
    model: Optional[str] = Field(default=None, description="Model identifier used for this call.")
    model_version: Optional[str] = Field(default=None, description="Resolved modelVersion returned by Gemini API.")


class PipelineMetrics(BaseModel):
    """Aggregated observability metrics for an entire pipeline run."""

    agent_calls: List[AgentCallMetrics] = Field(
        default_factory=list,
        description="Per-call metrics for each LLM call in the pipeline.",
    )
    per_agent_breakdown: List[AgentCallMetrics] = Field(
        default_factory=list,
        description="Per-agent metrics breakdown (populated alongside agent_calls).",
    )
    total_latency_seconds: float = Field(
        default=0.0,
        description="Sum of all individual LLM call latencies (does not include non-LLM work).",
    )
    total_prompt_tokens: int = Field(default=0, description="Total prompt tokens across all calls.")
    total_completion_tokens: int = Field(default=0, description="Total completion tokens across all calls.")
    total_thoughts_tokens: int = Field(default=0, description="Total reasoning/thoughts tokens across all calls.")
    total_tokens: int = Field(default=0, description="Total tokens across all calls.")
    total_estimated_cost_usd: Optional[float] = Field(
        default=None,
        description="Total estimated USD cost across all calls (None if any call lacks pricing data).",
    )
    call_count: int = Field(default=0, description="Total number of LLM API calls made.")

    def model_post_init(self, __context: Any) -> None:
        """Keep agent_calls and per_agent_breakdown in sync."""
        if self.agent_calls and not self.per_agent_breakdown:
            self.per_agent_breakdown = list(self.agent_calls)
        elif self.per_agent_breakdown and not self.agent_calls:
            self.agent_calls = list(self.per_agent_breakdown)


class Document(BaseModel):
    """Raw document ingested from file, web, or account data source."""

    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    source_type: Literal["playbook", "account_data", "web"] = Field(
        ...,
        description="Category of the source document: playbook, account_data, or web.",
    )
    content: str = Field(..., description="Full text content of the document.")
    metadata: Dict[str, Any] = Field(
        default_factory=dict,
        description="Arbitrary metadata such as file name, path, author, tags.",
    )
    created_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc),
        description="Timestamp when the document was created or ingested.",
    )


class Chunk(BaseModel):
    """Text chunk derived from a Document with embedding and metadata."""

    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    document_id: str = Field(..., description="ID of the parent Document.")
    text: str = Field(..., description="Chunk text content.")
    embedding: Optional[List[float]] = Field(
        default=None,
        description="Vector embedding of the chunk text.",
    )
    metadata: Dict[str, Any] = Field(
        default_factory=dict,
        description="Chunk-level metadata including source_type and chunk index.",
    )


class Account(BaseModel):
    """Target account data model representing a company profile."""

    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    company_name: str = Field(..., description="Name of the company.")
    domain: str = Field(..., description="Primary domain or website URL.")
    industry: Optional[str] = Field(
        default=None,
        description="Primary industry classification.",
    )
    metadata: Dict[str, Any] = Field(
        default_factory=dict,
        description="Additional structured account data (e.g. employee count, tech stack).",
    )


def normalize_url(url: Optional[str]) -> Optional[str]:
    """Normalize website URL by stripping whitespace, trailing slashes,

    and prepending https:// if no scheme is present (preserving non-http schemes
    such as file:// or ftp:// so safe_fetch can explicitly reject them).
    """
    if not url:
        return None
    cleaned = url.strip()
    if not cleaned:
        return None
    lower = cleaned.lower()
    if "://" in cleaned or re.match(r"^(javascript|data|mailto|tel|vbscript|about|blob):", lower):
        if lower.startswith("http://"):
            cleaned = f"http://{cleaned[7:]}"
        elif lower.startswith("https://"):
            cleaned = f"https://{cleaned[8:]}"
    else:
        cleaned = f"https://{cleaned}"
    return cleaned.rstrip("/")


class ResearchInput(BaseModel):
    """Input parameters for the Research Agent."""

    company_name: Optional[str] = Field(
        default=None,
        description="Name of the target company to research.",
    )
    url: Optional[str] = Field(
        default=None,
        description="Website or homepage URL of the target company.",
    )
    pasted_text: Optional[str] = Field(
        default=None,
        description="Optional user-provided company text fallback (used when fetching is unavailable or blocked).",
    )

    def model_post_init(self, __context: Any) -> None:
        """Validate and normalize company_name, url, and pasted_text."""
        if self.company_name:
            self.company_name = self.company_name.strip() or None
        if self.url:
            self.url = normalize_url(self.url)
        if self.pasted_text:
            self.pasted_text = self.pasted_text.strip() or None

        has_name = bool(self.company_name)
        has_url = bool(self.url)
        has_pasted = bool(self.pasted_text)
        if not has_name and not has_url and not has_pasted:
            raise ValueError("At least one of 'company_name' or 'url' must be provided.")


class ResearchOutput(BaseModel):
    """Structured research findings and grounded facts extracted by the Research Agent."""

    company_name: Optional[str] = Field(
        default=None,
        description="Extracted official company name.",
    )
    industry: Optional[str] = Field(
        default=None,
        description="Primary industry or business sector.",
    )
    products_or_services: List[str] = Field(
        default_factory=list,
        description="Core products, platform offerings, or services provided.",
    )
    apparent_company_size_signals: Optional[str] = Field(
        default=None,
        description="Signals regarding company size, stage, employee count, or ARR tier.",
    )
    recent_news_or_signals: List[str] = Field(
        default_factory=list,
        description="Recent announcements, product launches, partnerships, or leadership changes.",
    )
    notable_tech_or_tools_mentioned: List[str] = Field(
        default_factory=list,
        description="Technology stack signals, tools, integrations, or platforms referenced.",
    )
    source_urls: List[str] = Field(
        default_factory=list,
        description="URLs visited and used during research.",
    )
    raw_context_used: List[str] = Field(
        default_factory=list,
        description="Snippets of internal playbook or external web context utilized.",
    )
    errors: List[str] = Field(
        default_factory=list,
        description="Any non-fatal error messages encountered during web retrieval or extraction.",
    )
    error_code: Optional[str] = Field(
        default=None,
        description="Machine-readable error code when web retrieval fails.",
    )


class ICPClassification(BaseModel):
    """Evaluation of how well a target company aligns with internal ICP criteria."""

    fit_score: Optional[float] = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Fit score between 0.0 (poor) and 1.0 (perfect), or None if unknown/failed.",
    )
    fit_label: Literal["strong_fit", "possible_fit", "poor_fit", "unknown"] = Field(
        ...,
        description="Discrete classification label based on playbook criteria.",
    )
    rationale: str = Field(
        ...,
        description="Detailed explanation of the ICP fit evaluation and evidence mapping.",
    )
    matched_criteria: List[str] = Field(
        default_factory=list,
        description="List of specific ICP criteria explicitly satisfied by company signals.",
    )
    mismatched_criteria: List[str] = Field(
        default_factory=list,
        description="List of specific ICP criteria that company signals fail or contradict.",
    )


class AccountBrief(BaseModel):
    """Actionable account intelligence brief synthesized for sales and GTM teams."""

    company_name: str = Field(..., description="Target company name.")
    industry: Optional[str] = Field(default=None, description="Primary industry sector.")
    icp_classification: ICPClassification = Field(
        ...,
        description="ICP fit classification and criteria breakdown.",
    )
    executive_summary: str = Field(
        ...,
        description="High-level narrative summary of company business and fit.",
    )
    key_products_or_services: List[str] = Field(
        default_factory=list,
        description="Core products and offerings identified.",
    )
    likely_pain_points: List[str] = Field(
        default_factory=list,
        description="Anticipated business or technical challenges mapped to our solution.",
    )
    suggested_talk_tracks: List[str] = Field(
        default_factory=list,
        description="Targeted conversation starters and value propositions from sales playbooks.",
    )
    objection_handling_notes: List[str] = Field(
        default_factory=list,
        description="Anticipated buyer objections and recommended response guidance.",
    )
    source_urls: List[str] = Field(
        default_factory=list,
        description="Reference URLs and source materials used to compile the brief.",
    )


class FactCheckResult(BaseModel):
    """Verification assessment for a specific factual claim in an AccountBrief."""

    claim: str = Field(..., description="The factual statement or assertion being verified.")
    status: Literal["directly_supported", "reasonable_inference", "unsupported"] = Field(
        default="directly_supported",
        description="Verification category: directly_supported (explicit quote), reasonable_inference (logically follows from grounded facts), or unsupported (genuine fabrication).",
    )
    supported: bool = Field(
        default=True,
        description="True if directly_supported or reasonable_inference, False if unsupported.",
    )
    supporting_evidence: Optional[str] = Field(
        default=None,
        description="Direct snippet or quote from the source context supporting or refuting the claim.",
    )
    confidence: float = Field(
        default=1.0,
        ge=0.0,
        le=1.0,
        description="Confidence score in the verification judgment.",
    )


class FactCheckedBrief(BaseModel):
    """Final verified AccountBrief package with per-claim audit results and faithfulness score."""

    brief: AccountBrief = Field(..., description="The synthesized account brief.")
    fact_checks: List[FactCheckResult] = Field(
        default_factory=list,
        description="Detailed verification results for all audited claims.",
    )
    overall_faithfulness_score: float = Field(
        default=1.0,
        ge=0.0,
        le=1.0,
        description="Proportion of verified claims supported by source evidence (0.0 to 1.0).",
    )
    flagged_claims: List[str] = Field(
        default_factory=list,
        description="List of claims that failed fact-checking (unsupported or hallucinated).",
    )
    skipped_batches: int = Field(
        default=0,
        ge=0,
        description="Number of fact-check verification batches that failed and were skipped.",
    )
    metrics: Optional[PipelineMetrics] = Field(
        default=None,
        description="Pipeline performance observability metrics (latency, tokens, cost).",
    )



# ---------------------------------------------------------------------------
# Phase 6 / v2 Models: Outreach Generation
# ---------------------------------------------------------------------------


class OutreachInput(BaseModel):
    """Input payload for generating personalized sales outreach sequences."""

    account_brief: AccountBrief = Field(
        ...,
        description="Synthesized AccountBrief containing company overview, pain points, and talk tracks.",
    )
    contact_name: Optional[str] = Field(
        default=None,
        description="Name of the specific prospect or buyer contact (if known).",
    )
    contact_role: Optional[str] = Field(
        default=None,
        description="Title or role of the contact (e.g., VP of Sales Operations).",
    )
    contact_linkedin_or_notes: Optional[str] = Field(
        default=None,
        description="Optional unstructured notes, recent LinkedIn posts, or context about the contact.",
    )


class EmailVariant(BaseModel):
    """A personalized cold outreach email variant with a distinct strategic tone."""

    subject: str = Field(..., description="Subject line for the outreach email.")
    body: str = Field(..., description="Email body copy.")
    tone_label: str = Field(
        ...,
        description="Strategic tone label (e.g. 'direct', 'consultative', 'curiosity-driven').",
    )


class FollowUpVariant(BaseModel):
    """A follow-up touchpoint in a multi-step outbound sales cadence."""

    subject: str = Field(..., description="Follow-up email subject line.")
    body: str = Field(..., description="Follow-up email body copy.")
    send_after_days: int = Field(
        ...,
        description="Suggested waiting period in days before sending this follow-up touch.",
    )
    sequence_position: int = Field(
        ...,
        description="Order index in the follow-up sequence (e.g. 1 for Touch 2, 2 for Touch 3).",
    )


class OutreachOutput(BaseModel):
    """Structured personalized outreach package generated by OutreachAgent."""

    contact_name: Optional[str] = Field(
        default=None,
        description="Contact name addressed, or None if company-level generic.",
    )
    email_variants: List[EmailVariant] = Field(
        ...,
        min_length=1,
        description="List of 3-5 initial cold email variants across distinct tones.",
    )
    follow_up_sequence: List[FollowUpVariant] = Field(
        ...,
        min_length=1,
        description="List of 2-3 progressive follow-up emails.",
    )
    personalization_notes: List[str] = Field(
        default_factory=list,
        description="List of specific signals, triggers, or pain points used to tailor the outreach.",
    )
    source_grounding: List[str] = Field(
        default_factory=list,
        description="Traceability snippets from the AccountBrief and playbooks used as grounding.",
    )


class FactCheckedOutreach(BaseModel):
    """Final verified Outreach package with per-claim audit results and faithfulness score."""

    outreach: OutreachOutput = Field(..., description="The synthesized outreach package.")
    fact_checks: List[FactCheckResult] = Field(
        default_factory=list,
        description="Detailed verification results for all audited statements in the outreach.",
    )
    overall_faithfulness_score: float = Field(
        default=1.0,
        ge=0.0,
        le=1.0,
        description="Proportion of claims supported by source evidence (0.0 to 1.0).",
    )
    flagged_claims: List[str] = Field(
        default_factory=list,
        description="List of claims in the outreach that failed fact-checking (unsupported/hallucinated).",
    )
    skipped_batches: int = Field(
        default=0,
        ge=0,
        description="Number of fact-check verification batches that failed and were skipped.",
    )
    metrics: Optional[PipelineMetrics] = Field(
        default=None,
        description="Pipeline performance observability metrics (latency, tokens, cost).",
    )


