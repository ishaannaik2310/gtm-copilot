export type ICPFitLabel = "strong_fit" | "possible_fit" | "poor_fit" | "unknown";

export interface ICPClassification {
  fit_score: number | null;
  fit_label: ICPFitLabel;
  rationale: string;
  matched_criteria: string[];
  mismatched_criteria: string[];
}

export interface AccountBrief {
  company_name: string;
  industry: string | null;
  icp_classification: ICPClassification;
  executive_summary: string;
  key_products_or_services: string[];
  likely_pain_points: string[];
  suggested_talk_tracks: string[];
  objection_handling_notes: string[];
  source_urls: string[];
}

export type FactCheckStatus = "directly_supported" | "reasonable_inference" | "unsupported";

export interface FactCheckResult {
  claim: string;
  status: FactCheckStatus;
  supported: boolean;
  supporting_evidence: string | null;
  confidence: number;
}

// ---------------------------------------------------------------------------
// Pipeline Observability
// ---------------------------------------------------------------------------

export interface AgentCallMetrics {
  agent_name: string;
  latency_seconds: number;
  prompt_tokens: number | null;
  completion_tokens: number | null;
  thoughts_tokens?: number | null;
  total_tokens: number | null;
  estimated_cost_usd: number | null;
  model: string | null;
  model_version?: string | null;
}

export interface PipelineMetrics {
  agent_calls?: AgentCallMetrics[];
  per_agent_breakdown?: AgentCallMetrics[];
  total_latency_seconds: number;
  total_prompt_tokens?: number;
  total_completion_tokens?: number;
  total_thoughts_tokens?: number;
  total_tokens: number;
  total_estimated_cost_usd: number | null;
  call_count?: number;
}

// ---------------------------------------------------------------------------

export interface FactCheckedBrief {
  brief: AccountBrief;
  fact_checks: FactCheckResult[];
  overall_faithfulness_score: number;
  flagged_claims: string[];
  skipped_batches?: number;
  metrics?: PipelineMetrics | null;
}

export interface EmailVariant {
  subject: string;
  body: string;
  tone_label: string;
}

export interface FollowUpVariant {
  subject: string;
  body: string;
  send_after_days: number;
  sequence_position: number;
}

export interface OutreachOutput {
  contact_name: string | null;
  email_variants: EmailVariant[];
  follow_up_sequence: FollowUpVariant[];
  personalization_notes: string[];
  source_grounding: string[];
}

export interface FactCheckedOutreach {
  outreach: OutreachOutput;
  fact_checks: FactCheckResult[];
  overall_faithfulness_score: number;
  flagged_claims: string[];
  skipped_batches?: number;
  metrics?: PipelineMetrics | null;
}

export interface OutreachInputPayload {
  account_brief: AccountBrief;
  contact_name?: string;
  contact_role?: string;
  contact_linkedin_or_notes?: string;
}
