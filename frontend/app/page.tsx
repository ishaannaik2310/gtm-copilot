"use client";

import React, { useState, useEffect } from "react";
import {
  Building2,
  Globe,
  CheckCircle2,
  AlertTriangle,
  XCircle,
  Sparkles,
  ShieldCheck,
  Copy,
  Check,
  ExternalLink,
  Target,
  FileText,
  Boxes,
  Flame,
  MessageSquare,
  RefreshCw,
  Zap,
  Activity,
  ArrowRight,
  Send,
  User,
  Compass,
  ChevronDown,
  Lock,
  Eye,
  Timer,
} from "lucide-react";
import type {
  AccountBrief,
  FactCheckedBrief,
  FactCheckedOutreach,
  FactCheckResult,
  ICPFitLabel,
  PipelineMetrics,
} from "../types/brief";
import { STATIC_EXAMPLES, type ExampleMetadata } from "./examples";

/* ============================================================
   API Helpers (preserved from prior implementation)
   ============================================================ */

function sanitizeApiBaseUrl(rawUrl?: string): string {
  if (!rawUrl || !rawUrl.trim()) return "http://127.0.0.1:8000";
  let cleaned = rawUrl.trim();
  if (!cleaned.startsWith("http://") && !cleaned.startsWith("https://")) {
    cleaned = `https://${cleaned}`;
  }
  return cleaned.replace(/\/+$/, "");
}

const API_BASE_URL = sanitizeApiBaseUrl(process.env.NEXT_PUBLIC_API_URL);
const FETCH_TIMEOUT_MS = 120_000;

async function fetchWithTimeout(
  url: string,
  options: RequestInit,
  timeoutMs: number = FETCH_TIMEOUT_MS
): Promise<Response> {
  const controller = new AbortController();
  const timeoutId = setTimeout(() => controller.abort(), timeoutMs);
  try {
    const response = await fetch(url, { ...options, signal: controller.signal });
    return response;
  } finally {
    clearTimeout(timeoutId);
  }
}

function formatApiErrorMessage(err: any, endpoint: string): string {
  const isHttps = typeof window !== "undefined" && window.location.protocol === "https:";
  const isTargetHttp = API_BASE_URL.startsWith("http://");

  if (err.name === "AbortError" || err.message?.includes("aborted")) {
    return `Request to ${endpoint} timed out after 120s. The backend may be waking from cold sleep (Render free tier). Wait 15 seconds and retry.`;
  }
  if (isHttps && isTargetHttp) {
    return `Mixed Content Block: Frontend is HTTPS but API URL is HTTP (${API_BASE_URL}). Update NEXT_PUBLIC_API_URL to use https://.`;
  }
  if (
    err.message?.includes("Failed to fetch") ||
    err.message?.includes("NetworkError") ||
    err.message?.includes("Load failed")
  ) {
    const origin = typeof window !== "undefined" ? window.location.origin : "unknown";
    return `Cannot connect to ${API_BASE_URL}${endpoint}.\n\n• CORS: Verify ALLOWED_ORIGINS on Render includes '${origin}'\n• Cold Start: Visit ${API_BASE_URL}/api/health in a new tab to wake the backend\n• Config: Verify NEXT_PUBLIC_API_URL on Vercel matches your Render URL`;
  }
  return err.message || `Unexpected error calling ${endpoint}.`;
}

/* ============================================================
   Pipeline Stages
   ============================================================ */

interface StageInfo {
  step: string;
  agent: string;
  desc: string;
}

const STAGES: StageInfo[] = [
  { step: "01", agent: "ResearchAgent", desc: "Web scraping & context retrieval" },
  { step: "02", agent: "ICPClassifier", desc: "ICP qualification scoring" },
  { step: "03", agent: "SynthesisAgent", desc: "Brief compilation & grounding" },
  { step: "04", agent: "FactCheckAgent", desc: "LLM-based claim audit" },
];

/* ============================================================
   Pipeline Metrics Widget
   ============================================================ */

function PipelineMetricsWidget({ metrics }: { metrics: PipelineMetrics | null | undefined }) {
  const [expanded, setExpanded] = useState(false);

  if (!metrics) return null;

  const latency = metrics.total_latency_seconds.toFixed(1);
  const cost = metrics.total_estimated_cost_usd != null
    ? `$${metrics.total_estimated_cost_usd < 0.0001 ? metrics.total_estimated_cost_usd.toExponential(2) : metrics.total_estimated_cost_usd.toFixed(4)}`
    : null;
  const tokens = metrics.total_tokens > 0
    ? metrics.total_tokens >= 1000
      ? `${(metrics.total_tokens / 1000).toFixed(1)}k tok`
      : `${metrics.total_tokens} tok`
    : null;

  const calls = metrics.per_agent_breakdown || metrics.agent_calls || [];

  return (
    <div className="mt-4 pt-4 border-t border-fn-border">
      {/* Collapsed pill row */}
      <button
        type="button"
        onClick={() => setExpanded((v) => !v)}
        className="flex items-center gap-2 group cursor-pointer w-full text-left"
        aria-expanded={expanded}
      >
        <Timer className="w-3 h-3 text-fn-text-tertiary shrink-0" />
        <span className="text-[10px] font-mono uppercase tracking-wider text-fn-text-tertiary group-hover:text-fn-text-secondary transition-colors">
          Pipeline
        </span>
        {/* Summary pills */}
        <div className="flex items-center gap-1.5 ml-1">
          <span className="px-1.5 py-0.5 rounded bg-fn-elevated border border-fn-border text-[10px] font-mono text-fn-text-secondary tabular-nums">
            {latency}s
          </span>
          {tokens && (
            <span className="px-1.5 py-0.5 rounded bg-fn-elevated border border-fn-border text-[10px] font-mono text-fn-text-tertiary tabular-nums">
              {tokens}
            </span>
          )}
          {cost && (
            <span
              className="px-1.5 py-0.5 rounded bg-fn-elevated border border-fn-border text-[10px] font-mono text-fn-text-tertiary tabular-nums"
              title="Estimated cost based on published Gemini paid-tier rates"
            >
              est. {cost}
            </span>
          )}
        </div>
        <ChevronDown
          className={`w-3 h-3 text-fn-text-tertiary ml-auto shrink-0 transition-transform ${expanded ? "rotate-180" : ""}`}
        />
      </button>

      {/* Expanded per-agent breakdown */}
      {expanded && calls.length > 0 && (
        <div className="mt-3 rounded-lg border border-fn-border overflow-hidden">
          {/* Header */}
          <div className="grid grid-cols-[1fr_auto_auto_auto] gap-x-3 px-3 py-1.5 bg-fn-elevated border-b border-fn-border">
            {["Agent", "Latency", "Tokens", "Est. Cost"].map((h) => (
              <span key={h} className="text-[9px] font-mono uppercase tracking-wider text-fn-text-tertiary">
                {h}
              </span>
            ))}
          </div>
          {/* Rows */}
          {calls.map((call, i) => (
            <div
              key={i}
              className={`grid grid-cols-[1fr_auto_auto_auto] gap-x-3 px-3 py-2 items-center ${
                i < calls.length - 1 ? "border-b border-fn-border" : ""
              } hover:bg-fn-elevated/50 transition-colors`}
            >
              <span className="text-[11px] font-mono text-fn-text-secondary truncate">{call.agent_name}</span>
              <span className="text-[11px] font-mono text-fn-text-tertiary tabular-nums text-right">
                {call.latency_seconds.toFixed(2)}s
              </span>
              <span className="text-[11px] font-mono text-fn-text-tertiary tabular-nums text-right">
                {call.total_tokens != null
                  ? call.total_tokens >= 1000
                    ? `${(call.total_tokens / 1000).toFixed(1)}k`
                    : call.total_tokens
                  : "—"}
              </span>
              <span className="text-[11px] font-mono text-fn-text-tertiary tabular-nums text-right">
                {call.estimated_cost_usd != null
                  ? call.estimated_cost_usd < 0.0001
                    ? call.estimated_cost_usd.toExponential(1)
                    : `$${call.estimated_cost_usd.toFixed(4)}`
                  : "—"}
              </span>
            </div>
          ))}
          {/* Totals footer */}
          <div className="grid grid-cols-[1fr_auto_auto_auto] gap-x-3 px-3 py-2 bg-fn-elevated/60 border-t border-fn-border">
            <span className="text-[10px] font-mono font-semibold text-fn-text-tertiary uppercase tracking-wider">
              Total · {metrics.call_count ?? calls.length} calls
            </span>
            <span className="text-[10px] font-mono font-semibold text-fn-text-secondary tabular-nums text-right">
              {metrics.total_latency_seconds.toFixed(2)}s
            </span>
            <span className="text-[10px] font-mono font-semibold text-fn-text-secondary tabular-nums text-right">
              {metrics.total_tokens >= 1000
                ? `${(metrics.total_tokens / 1000).toFixed(1)}k`
                : metrics.total_tokens}
            </span>
            <span className="text-[10px] font-mono font-semibold text-fn-text-secondary tabular-nums text-right">
              {cost ?? "—"}
            </span>
          </div>
        </div>
      )}
    </div>
  );
}

/* ============================================================
   Main Page Component
   ============================================================ */

export default function Home() {
  const [activeTab, setActiveTab] = useState<"brief" | "outreach">("brief");

  // Brief inputs
  const [companyName, setCompanyName] = useState("Notion");
  const [url, setUrl] = useState("https://www.notion.so");
  const [pastedText, setPastedText] = useState("");
  const [showPasteFallback, setShowPasteFallback] = useState(false);
  const [isLoadingBrief, setIsLoadingBrief] = useState(false);
  const [activeStageIndex, setActiveStageIndex] = useState(0);
  const [elapsedSeconds, setElapsedSeconds] = useState(0);
  const [error, setError] = useState<string | null>(null);
  const [errorCode, setErrorCode] = useState<string | null>(null);

  // Outreach inputs (empty by default; placeholder shown until typed)
  const [contactName, setContactName] = useState("");
  const [contactRole, setContactRole] = useState("");
  const [contactNotes, setContactNotes] = useState("");
  const [isLoadingOutreach, setIsLoadingOutreach] = useState(false);
  const [selectedEmailToneIndex, setSelectedEmailToneIndex] = useState(0);
  const [showDossierCheatSheet, setShowDossierCheatSheet] = useState(false);

  // Observability & Pre-warm states
  const [isServerWarming, setIsServerWarming] = useState(true);
  const [showHeaderMetrics, setShowHeaderMetrics] = useState(false);
  const [selectedExampleMetadata, setSelectedExampleMetadata] = useState<ExampleMetadata | null>(null);

  // Results
  const [briefResult, setBriefResult] = useState<FactCheckedBrief | null>(null);
  const [outreachResult, setOutreachResult] = useState<FactCheckedOutreach | null>(null);

  // Evidence Inspector
  const [selectedClaim, setSelectedClaim] = useState<FactCheckResult | null>(null);
  const [copiedKey, setCopiedKey] = useState<string | null>(null);

  // Derived
  const currentMetrics: PipelineMetrics | null | undefined =
    activeTab === "outreach" && outreachResult
      ? outreachResult.metrics
      : briefResult
      ? briefResult.metrics
      : null;

  const currentFactChecks: FactCheckResult[] =
    activeTab === "outreach" && outreachResult
      ? outreachResult.fact_checks
      : briefResult
      ? briefResult.fact_checks
      : [];

  const currentFaithfulness: number =
    activeTab === "outreach" && outreachResult
      ? outreachResult.overall_faithfulness_score
      : briefResult
      ? briefResult.overall_faithfulness_score
      : 1.0;

  const currentFlaggedClaims: string[] =
    activeTab === "outreach" && outreachResult
      ? outreachResult.flagged_claims
      : briefResult
      ? briefResult.flagged_claims
      : [];

  const currentSkippedBatches: number =
    activeTab === "outreach" && outreachResult
      ? outreachResult.skipped_batches ?? 0
      : briefResult
      ? briefResult.skipped_batches ?? 0
      : 0;

  const isSkippedClaim = (fc: FactCheckResult) =>
    fc.supporting_evidence === "Automated verification skipped due to LLM error.";

  const auditedFactChecks = currentFactChecks.filter((fc) => !isSkippedClaim(fc));
  const directlyCount = auditedFactChecks.filter((f) => f.status === "directly_supported").length;
  const inferenceCount = auditedFactChecks.filter((f) => f.status === "reasonable_inference").length;
  const flaggedCount = currentFlaggedClaims.length;

  // Pre-warm ping on page load to wake Render backend and monitor readiness
  useEffect(() => {
    let isMounted = true;
    let pollInterval: NodeJS.Timeout | null = null;

    const checkServerHealth = async () => {
      try {
        const response = await fetch(`${API_BASE_URL}/api/health`);
        if (response.ok) {
          const data = await response.json();
          if (isMounted && data.ready !== false) {
            setIsServerWarming(false);
            if (pollInterval) clearInterval(pollInterval);
          }
        }
      } catch {
        // Silently catch and retry until awake
      }
    };

    checkServerHealth();
    pollInterval = setInterval(checkServerHealth, 4000);

    return () => {
      isMounted = false;
      if (pollInterval) clearInterval(pollInterval);
    };
  }, []);

  // Stage timer
  useEffect(() => {
    let interval: NodeJS.Timeout;
    if (isLoadingBrief || isLoadingOutreach) {
      setElapsedSeconds(0);
      setActiveStageIndex(0);
      interval = setInterval(() => {
        setElapsedSeconds((prev) => {
          const next = prev + 1;
          if (next > 6 && next <= 14) setActiveStageIndex(1);
          else if (next > 14 && next <= 22) setActiveStageIndex(2);
          else if (next > 22) setActiveStageIndex(3);
          return next;
        });
      }, 1000);
    }
    return () => clearInterval(interval);
  }, [isLoadingBrief, isLoadingOutreach]);

  // Sync selectedClaim to active audit log when switching tabs or loading results
  useEffect(() => {
    if (currentFactChecks.length > 0) {
      const exists = selectedClaim && currentFactChecks.some((c) => c.claim === selectedClaim.claim);
      if (!exists) {
        setSelectedClaim(currentFactChecks[0]);
      }
    } else {
      setSelectedClaim(null);
    }
  }, [activeTab, briefResult, outreachResult]);

  /* ---- Handlers ---- */

  const FETCH_FALLBACK_ERROR_CODES = new Set([
    "blocked_url",
    "http_403_blocked",
    "http_404_not_found",
    "http_error",
    "timeout",
    "too_little_content",
    "not_html",
    "robots_disallowed",
    "dns_failure",
    "response_too_large",
    "fetch_error",
  ]);

  const shouldOfferPasteFallback = (code: string | null, msg: string | null): boolean => {
    if (code && FETCH_FALLBACK_ERROR_CODES.has(code)) return true;
    if (!msg) return false;
    const lower = msg.toLowerCase();
    return (
      lower.includes("too little readable content") ||
      lower.includes("403 forbidden") ||
      lower.includes("blocking") ||
      lower.includes("timed out") ||
      lower.includes("robots.txt") ||
      lower.includes("resolve domain") ||
      lower.includes("expected html") ||
      lower.includes("blocked")
    );
  };

  const handleLoadExample = (exampleId: string) => {
    const example = STATIC_EXAMPLES.find((e) => e.id === exampleId);
    if (!example) return;
    setError(null);
    setErrorCode(null);
    setShowPasteFallback(false);
    setPastedText("");
    setIsLoadingBrief(false);
    setIsLoadingOutreach(false);
    setCompanyName(example.name);
    setUrl(example.url);
    setBriefResult(example.data);
    setOutreachResult(null);
    setSelectedExampleMetadata(example.metadata);
    setActiveTab("brief");
    if (example.data.fact_checks.length > 0) {
      setSelectedClaim(example.data.fact_checks[0]);
    }
  };

  const submitBriefRequest = async (explicitPastedText?: string) => {
    const trimmedName = companyName.trim();
    const trimmedUrl = url.trim();
    const trimmedPasted = (explicitPastedText ?? "").trim();

    if (!trimmedName && !trimmedUrl && !trimmedPasted) {
      setError("Provide a company name, URL, or pasted text to begin.");
      setErrorCode("invalid_input");
      return;
    }

    setError(null);
    setErrorCode(null);
    setSelectedExampleMetadata(null);
    setBriefResult(null);
    setOutreachResult(null);
    setContactName("");
    setContactRole("");
    setContactNotes("");
    setSelectedEmailToneIndex(0);
    setShowDossierCheatSheet(false);
    setSelectedClaim(null);
    setIsLoadingBrief(true);
    setActiveTab("brief");

    try {
      const response = await fetchWithTimeout(`${API_BASE_URL}/api/brief`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          company_name: trimmedName || undefined,
          url: trimmedUrl || undefined,
          pasted_text: trimmedPasted || undefined,
        }),
      });
      if (!response.ok) {
        const errorData = await response.json().catch(() => ({}));
        const code = typeof errorData.error_code === "string" ? errorData.error_code : null;
        let message = `HTTP ${response.status}: ${response.statusText}`;
        if (typeof errorData.detail === "string" && errorData.detail.trim()) {
          message = errorData.detail.trim();
        } else if (Array.isArray(errorData.detail) && errorData.detail.length > 0) {
          message = errorData.detail.map((d: any) => d.msg || JSON.stringify(d)).join("; ");
        } else if (typeof errorData.message === "string" && errorData.message.trim()) {
          message = errorData.message.trim();
        }
        setErrorCode(code);
        setError(message);
        if (shouldOfferPasteFallback(code, message)) {
          setShowPasteFallback(true);
        }
        return;
      }
      const data: FactCheckedBrief = await response.json();
      setBriefResult(data);
      setShowPasteFallback(false);
      // Explicitly reset all outreach state so the newly researched company starts completely fresh
      setOutreachResult(null);
      setContactName("");
      setContactRole("");
      setContactNotes("");
      setSelectedEmailToneIndex(0);
      setShowDossierCheatSheet(false);
      if (data.fact_checks.length > 0) setSelectedClaim(data.fact_checks[0]);
    } catch (err: any) {
      console.error("API error (/api/brief):", err);
      const formatted = formatApiErrorMessage(err, "/api/brief");
      setError(formatted);
      if (shouldOfferPasteFallback(null, formatted)) {
        setShowPasteFallback(true);
      }
    } finally {
      setIsLoadingBrief(false);
    }
  };

  const handleGenerateBrief = async (e?: React.FormEvent) => {
    if (e) e.preventDefault();
    await submitBriefRequest(showPasteFallback && pastedText.trim() ? pastedText : undefined);
  };

  const handleGenerateOutreach = async () => {
    if (!briefResult) {
      setError("Generate an Account Brief first.");
      return;
    }
    setError(null);
    setIsLoadingOutreach(true);

    try {
      const response = await fetchWithTimeout(`${API_BASE_URL}/api/outreach`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          account_brief: briefResult.brief,
          contact_name: contactName.trim() || undefined,
          contact_role: contactRole.trim() || undefined,
          contact_linkedin_or_notes: contactNotes.trim() || undefined,
        }),
      });
      if (!response.ok) {
        const errorData = await response.json().catch(() => ({}));
        let message = `HTTP ${response.status}: ${response.statusText}`;
        if (typeof errorData.detail === "string" && errorData.detail.trim()) {
          message = errorData.detail.trim();
        } else if (Array.isArray(errorData.detail) && errorData.detail.length > 0) {
          message = errorData.detail.map((d: any) => d.msg || JSON.stringify(d)).join("; ");
        } else if (typeof errorData.message === "string" && errorData.message.trim()) {
          message = errorData.message.trim();
        }
        throw new Error(message);
      }
      const data: FactCheckedOutreach = await response.json();
      setOutreachResult(data);
      setActiveTab("outreach");
      if (data.fact_checks.length > 0) setSelectedClaim(data.fact_checks[0]);
    } catch (err: any) {
      console.error("API error (/api/outreach):", err);
      setError(formatApiErrorMessage(err, "/api/outreach"));
    } finally {
      setIsLoadingOutreach(false);
    }
  };

  const handleCopy = (text: string, key: string) => {
    navigator.clipboard.writeText(text);
    setCopiedKey(key);
    setTimeout(() => setCopiedKey(null), 2000);
  };

  /* ---- Visual Helpers ---- */

  const getFitBadge = (label: ICPFitLabel, score: number | null) => {
    const map: Record<ICPFitLabel, { cls: string; dot: string; text: string }> = {
      strong_fit: { cls: "bg-emerald-950/50 text-emerald-400 border-emerald-800/60", dot: "bg-emerald-400", text: "Strong Fit" },
      possible_fit: { cls: "bg-fn-surface text-fn-text-secondary border-fn-border", dot: "bg-fn-text-secondary", text: "Possible Fit" },
      poor_fit: { cls: "bg-fn-surface text-fn-text-tertiary border-fn-border", dot: "bg-fn-text-tertiary", text: "Out-of-ICP" },
      unknown: { cls: "bg-fn-surface text-fn-text-tertiary border-fn-border", dot: "bg-fn-text-tertiary", text: "Unassessed" },
    };
    const m = map[label] || map.unknown;
    return (
      <div className={`px-3 py-1.5 rounded-full border flex items-center gap-2 text-xs font-medium ${m.cls}`}>
        <span className={`w-2 h-2 rounded-full ${m.dot}`} />
        <span>{m.text}</span>
        {score !== null && <span className="text-fn-text-tertiary">({Math.round(score * 100)}%)</span>}
      </div>
    );
  };

  const StatusBadge = ({ status, skipped }: { status: FactCheckResult["status"]; skipped?: boolean }) => {
    if (skipped) {
      return (
        <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded text-[11px] font-mono font-medium bg-amber-950/50 text-amber-400 border border-amber-800/50">
          <AlertTriangle className="w-3 h-3" /> Skipped
        </span>
      );
    }
    switch (status) {
      case "directly_supported":
        return (
          <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded text-[11px] font-mono font-medium bg-emerald-950/50 text-fn-verified border border-emerald-800/50">
            <CheckCircle2 className="w-3 h-3" /> Verified
          </span>
        );
      case "reasonable_inference":
        return (
          <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded text-[11px] font-mono font-medium bg-fn-elevated text-fn-text-secondary border border-fn-border">
            <Compass className="w-3 h-3" /> Inferred
          </span>
        );
      default:
        return (
          <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded text-[11px] font-mono font-medium bg-rose-950/50 text-fn-flagged border border-rose-800/50">
            <AlertTriangle className="w-3 h-3" /> Flagged
          </span>
        );
    }
  };

  /* ============================================================
     RENDER
     ============================================================ */

  return (
    <main className="min-h-[100dvh] bg-fn-void text-fn-text-primary bg-noise">
      {/* ── Header ─────────────────────────────────────── */}
      <header className="sticky top-0 z-40 bg-fn-void/85 backdrop-blur-lg border-b border-fn-border/60">
        <div className="max-w-[1400px] mx-auto px-5 sm:px-8 h-14 flex items-center justify-between">
          <div className="flex items-center gap-4">
            <h1 className="font-display font-bold text-sm tracking-tight text-fn-text-primary">
              GTM Copilot
            </h1>
            <div className="h-4 w-px bg-fn-border" />
            <span className="text-xs text-fn-text-tertiary hidden sm:inline font-display">
              Sales Intelligence & Grounded Outreach
            </span>
          </div>

          <div className="flex items-center gap-3">
            {/* Pre-warm Server Status Indicator */}
            {isServerWarming && (
              <div className="flex items-center gap-2 px-2.5 py-1 rounded-md bg-amber-950/40 border border-amber-800/40 text-amber-400 text-xs font-mono">
                <span className="w-1.5 h-1.5 rounded-full bg-amber-400 animate-ping shrink-0" />
                <span className="hidden sm:inline">Server warming up...</span>
                <span className="sm:hidden">Warming...</span>
              </div>
            )}

            {/* Live Faithfulness Metric */}
            {(briefResult || outreachResult) && (
              <div className={`flex items-center gap-2 px-3 py-1 rounded-md border ${
                currentSkippedBatches > 0
                  ? "bg-amber-950/50 border-amber-700/50"
                  : "bg-fn-proof-subtle border-amber-800/30"
              }`}>
                {currentSkippedBatches > 0 ? (
                  <AlertTriangle className="w-3.5 h-3.5 text-amber-400" />
                ) : (
                  <ShieldCheck className="w-3.5 h-3.5 text-fn-proof" />
                )}
                <span className="text-xs font-mono font-semibold text-fn-proof">
                  {Math.round(currentFaithfulness * 100)}% Grounded{currentSkippedBatches > 0 ? " (Partial)" : ""}
                </span>
              </div>
            )}

            {/* Pipeline Performance Pill (Header) */}
            {currentMetrics && (
              <div className="relative">
                <button
                  type="button"
                  onClick={() => setShowHeaderMetrics((prev) => !prev)}
                  className="flex items-center gap-1.5 px-2.5 py-1 rounded-md bg-fn-elevated border border-fn-border hover:border-fn-proof/40 transition-colors text-xs font-mono text-fn-text-secondary cursor-pointer"
                  title="Pipeline latency & estimated cost"
                >
                  <Timer className="w-3 h-3 text-fn-proof shrink-0" />
                  <span className="font-semibold text-fn-text-primary tabular-nums">
                    {currentMetrics.total_latency_seconds.toFixed(1)}s
                  </span>
                  {currentMetrics.total_estimated_cost_usd != null && (
                    <>
                      <span className="text-fn-text-tertiary">•</span>
                      <span className="tabular-nums">
                        est. ${currentMetrics.total_estimated_cost_usd < 0.0001
                          ? currentMetrics.total_estimated_cost_usd.toExponential(1)
                          : currentMetrics.total_estimated_cost_usd.toFixed(4)}
                      </span>
                    </>
                  )}
                  <ChevronDown className={`w-3 h-3 text-fn-text-tertiary transition-transform ${showHeaderMetrics ? "rotate-180" : ""}`} />
                </button>

                {showHeaderMetrics && (
                  <div className="absolute right-0 mt-2 w-80 p-3.5 rounded-xl bg-fn-surface border border-fn-border shadow-2xl z-50 animate-fade-in-up">
                    <div className="flex items-center justify-between pb-2 mb-2 border-b border-fn-border">
                      <span className="text-[11px] font-mono font-semibold uppercase tracking-wider text-fn-text-primary">
                        Pipeline Performance
                      </span>
                      <span className="text-[10px] font-mono text-fn-text-tertiary">
                        {currentMetrics.total_tokens ? `${currentMetrics.total_tokens} tok` : ""}
                      </span>
                    </div>

                    <div className="space-y-1.5">
                      {(currentMetrics.per_agent_breakdown || currentMetrics.agent_calls || []).map((call, idx) => (
                        <div key={idx} className="flex items-center justify-between text-xs font-mono py-1 border-b border-fn-border/40 last:border-none">
                          <span className="text-fn-text-secondary truncate max-w-[150px]">{call.agent_name}</span>
                          <div className="flex items-center gap-2 text-fn-text-tertiary tabular-nums">
                            <span>{call.latency_seconds.toFixed(2)}s</span>
                            {call.total_tokens != null && <span>({call.total_tokens} tok)</span>}
                          </div>
                        </div>
                      ))}
                    </div>
                  </div>
                )}
              </div>
            )}
          </div>
        </div>
      </header>

      {/* ── Main Container ─────────────────────────────── */}
      <div className="max-w-[1400px] mx-auto px-5 sm:px-8 pt-8 pb-24">
        {/* ── Command Bar ────────────────────────────── */}
        <div className="mb-8">
          <form onSubmit={handleGenerateBrief} className="bg-fn-surface rounded-xl border border-fn-border p-6">
            <div className="flex flex-col sm:flex-row sm:items-end gap-4">
              <div className="flex-1">
                <label className="block text-xs font-mono font-medium text-fn-text-tertiary mb-1.5 uppercase tracking-wider">
                  Company
                </label>
                <div className="relative">
                  <Building2 className="w-4 h-4 absolute left-3 top-2.5 text-fn-text-tertiary" />
                  <input
                    type="text"
                    value={companyName}
                    onChange={(e) => setCompanyName(e.target.value)}
                    placeholder="e.g. Notion"
                    disabled={isLoadingBrief || isLoadingOutreach}
                    className="w-full pl-9 pr-3 py-2 rounded-lg bg-fn-void border border-fn-border text-fn-text-primary placeholder-fn-text-tertiary text-sm font-display focus:outline-none focus:border-fn-proof/50 transition-colors disabled:opacity-50"
                  />
                </div>
              </div>
              <div className="flex-1">
                <label className="block text-xs font-mono font-medium text-fn-text-tertiary mb-1.5 uppercase tracking-wider">
                  URL
                </label>
                <div className="relative">
                  <Globe className="w-4 h-4 absolute left-3 top-2.5 text-fn-text-tertiary" />
                  <input
                    type="url"
                    value={url}
                    onChange={(e) => setUrl(e.target.value)}
                    placeholder="https://www.notion.so"
                    disabled={isLoadingBrief || isLoadingOutreach}
                    className="w-full pl-9 pr-3 py-2 rounded-lg bg-fn-void border border-fn-border text-fn-text-primary placeholder-fn-text-tertiary text-sm font-display focus:outline-none focus:border-fn-proof/50 transition-colors disabled:opacity-50"
                  />
                </div>
              </div>
              <button
                type="submit"
                disabled={isLoadingBrief || isLoadingOutreach}
                className="px-6 py-2.5 rounded-lg bg-fn-proof hover:bg-fn-proof-muted text-fn-void text-xs font-display font-bold tracking-wide transition-all flex items-center justify-center gap-2 disabled:opacity-40 cursor-pointer btn-tactile shrink-0"
              >
                {isLoadingBrief ? (
                  <><RefreshCw className="w-3.5 h-3.5 animate-spin" /> Researching...</>
                ) : (
                  <><Zap className="w-3.5 h-3.5" /> Research & Qualify</>
                )}
              </button>
            </div>

            {/* Presets & Saved Real Pipeline Runs */}
            <div className="mt-4 pt-3.5 border-t border-fn-border/40 flex flex-col sm:flex-row sm:items-center justify-between gap-3 text-xs">
              <div className="flex items-center gap-2">
                <span className="text-fn-text-tertiary font-mono uppercase tracking-wider text-[11px]">Presets:</span>
                <button
                  type="button"
                  onClick={() => { setCompanyName("Notion"); setUrl("https://www.notion.so"); setError(null); setErrorCode(null); setShowPasteFallback(false); setPastedText(""); }}
                  disabled={isLoadingBrief || isLoadingOutreach}
                  className="px-2 py-0.5 rounded bg-fn-elevated hover:bg-fn-border text-fn-text-secondary text-xs font-display transition-colors cursor-pointer"
                >
                  Notion
                </button>
                <button
                  type="button"
                  onClick={() => { setCompanyName("GitHub"); setUrl("https://github.com"); setError(null); setErrorCode(null); setShowPasteFallback(false); setPastedText(""); }}
                  disabled={isLoadingBrief || isLoadingOutreach}
                  className="px-2 py-0.5 rounded bg-fn-elevated hover:bg-fn-border text-fn-text-secondary text-xs font-display transition-colors cursor-pointer"
                >
                  GitHub
                </button>
                <button
                  type="button"
                  onClick={() => setShowPasteFallback((prev) => !prev)}
                  disabled={isLoadingBrief || isLoadingOutreach}
                  className="px-2 py-0.5 rounded bg-fn-elevated hover:bg-fn-border text-fn-text-tertiary hover:text-fn-text-secondary text-xs font-display transition-colors cursor-pointer"
                >
                  {showPasteFallback ? "Hide paste box" : "Paste text instead"}
                </button>
              </div>

              <div className="flex items-center gap-2 flex-wrap">
                <span className="text-fn-text-tertiary font-mono uppercase tracking-wider text-[11px] flex items-center gap-1">
                  <Sparkles className="w-3 h-3 text-fn-proof" /> Saved Runs:
                </span>
                {STATIC_EXAMPLES.map((ex) => (
                  <button
                    key={ex.id}
                    type="button"
                    onClick={() => handleLoadExample(ex.id)}
                    disabled={isLoadingBrief || isLoadingOutreach}
                    className="px-2.5 py-1 rounded bg-amber-950/30 border border-amber-800/40 hover:bg-amber-900/30 text-fn-proof text-xs font-display font-medium transition-colors cursor-pointer flex items-center gap-1.5"
                    title={`Saved output from a real run on ${new Date(ex.metadata.generated_at).toLocaleString()} using ${ex.metadata.model}`}
                  >
                    <span>⚡ {ex.name}</span>
                    <span className="text-[10px] opacity-75 font-mono">
                      {Math.round(ex.metadata.faithfulness_score * 100)}%
                    </span>
                  </button>
                ))}
              </div>
            </div>
          </form>
        </div>

        {/* ── Error ───────────────────────────────────── */}
        {error && (
          <div className="mb-8 p-4 rounded-lg border-l-2 border-fn-proof bg-fn-surface border border-fn-border animate-fade-in-up">
            <div className="flex items-start gap-3">
              <XCircle className="w-4 h-4 shrink-0 mt-0.5 text-fn-flagged" />
              <div className="flex-1">
                <div className="flex items-center gap-2 flex-wrap">
                  <span className="font-display font-semibold text-xs text-fn-flagged">Website &amp; Research Diagnostics</span>
                  {errorCode && (
                    <span className="px-2 py-0.5 rounded bg-rose-950/60 border border-rose-800/50 font-mono text-[10px] text-rose-300">
                      {errorCode}
                    </span>
                  )}
                </div>
                <p className="mt-1 text-fn-text-secondary whitespace-pre-line font-mono text-[11px] leading-relaxed">{error}</p>
              </div>
            </div>
          </div>
        )}

        {/* ── Paste About Text Fallback ───────────────── */}
        {showPasteFallback && !isLoadingBrief && (
          <div className="mb-8 p-5 rounded-xl bg-fn-surface border border-fn-border animate-fade-in-up">
            <div className="flex items-center justify-between gap-2 mb-2">
              <label
                htmlFor="paste-about-text"
                className="text-xs font-mono font-semibold text-fn-proof uppercase tracking-wider flex items-center gap-1.5"
              >
                <FileText className="w-3.5 h-3.5" /> Paste the company&apos;s About text instead
              </label>
              <span className="text-[10px] font-mono text-fn-text-tertiary">
                Used as [User-provided text] for extraction &amp; claim audit
              </span>
            </div>
            <textarea
              id="paste-about-text"
              rows={5}
              value={pastedText}
              onChange={(e) => setPastedText(e.target.value)}
              placeholder="Paste the company's About page, product overview, or press release text here..."
              className="w-full p-3 rounded-lg bg-fn-void border border-fn-border text-fn-text-primary placeholder-fn-text-tertiary text-xs font-display leading-relaxed focus:outline-none focus:border-fn-proof/50"
            />
            <div className="mt-3 flex items-center justify-end gap-2">
              <button
                type="button"
                onClick={() => { setShowPasteFallback(false); setPastedText(""); }}
                className="px-3 py-1.5 rounded-lg bg-fn-elevated hover:bg-fn-border text-fn-text-secondary text-xs font-display cursor-pointer"
              >
                Cancel
              </button>
              <button
                type="button"
                onClick={() => submitBriefRequest(pastedText)}
                disabled={!pastedText.trim() || isLoadingBrief}
                className="px-4 py-1.5 rounded-lg bg-fn-proof hover:bg-fn-proof-muted text-fn-void text-xs font-display font-bold flex items-center gap-1.5 disabled:opacity-40 cursor-pointer btn-tactile"
              >
                <Zap className="w-3.5 h-3.5" /> Analyze Pasted Text
              </button>
            </div>
          </div>
        )}

        {/* ── Pipeline Stepper (Loading) ──────────────── */}
        {(isLoadingBrief || isLoadingOutreach) && (
          <div className="mb-8 bg-fn-surface rounded-xl border border-fn-border p-6 animate-fade-in-up">
            <div className="flex items-center justify-between mb-6">
              <div className="flex items-center gap-2.5">
                <Activity className="w-4 h-4 text-fn-proof animate-pulse" />
                <span className="text-xs font-display font-semibold text-fn-text-primary">
                  {isLoadingOutreach ? "Generating Grounded Outreach" : "4-Stage Research & Verification Pipeline"}
                </span>
              </div>
              <span className="text-xs font-mono text-fn-text-tertiary">{elapsedSeconds}s</span>
            </div>

            {/* Horizontal Timeline */}
            <div className="flex items-center gap-0">
              {STAGES.map((s, idx) => {
                const isDone = idx < activeStageIndex;
                const isCurrent = idx === activeStageIndex;
                return (
                  <React.Fragment key={s.step}>
                    <div className="flex flex-col items-center flex-1 min-w-0">
                      {/* Node */}
                      <div
                        className={`w-8 h-8 rounded-full flex items-center justify-center text-xs font-mono font-bold transition-all ${
                          isDone
                            ? "bg-emerald-950 text-fn-verified border border-emerald-800/60"
                            : isCurrent
                            ? "bg-fn-proof text-fn-void animate-pulse-amber"
                            : "bg-fn-elevated text-fn-text-tertiary border border-fn-border"
                        }`}
                      >
                        {isDone ? <Check className="w-3.5 h-3.5" /> : s.step}
                      </div>
                      {/* Label */}
                      <span className={`mt-2 text-[11px] font-display font-medium text-center leading-tight ${isCurrent ? "text-fn-text-primary" : isDone ? "text-fn-text-secondary" : "text-fn-text-tertiary"}`}>
                        {s.agent}
                      </span>
                      <span className="text-[10px] text-fn-text-tertiary text-center leading-tight mt-0.5 hidden sm:block">{s.desc}</span>
                    </div>
                    {/* Connector line */}
                    {idx < STAGES.length - 1 && (
                      <div className={`h-px flex-1 mx-1 mt-[-20px] ${isDone ? "bg-fn-verified/40" : "bg-fn-border"}`} />
                    )}
                  </React.Fragment>
                );
              })}
            </div>
          </div>
        )}

        {/* ── Empty State ─────────────────────────────── */}
        {!briefResult && !isLoadingBrief && !error && (
          <div className="py-24 text-center animate-fade-in-up">
            <p className="font-serif italic text-xl sm:text-2xl text-fn-text-secondary leading-relaxed max-w-lg mx-auto">
              Enter a company to begin intelligence gathering.
            </p>
            <p className="mt-4 text-xs text-fn-text-tertiary font-mono">
              Research → ICP Qualification → Synthesis → Fact-Check
            </p>
          </div>
        )}

        {/* ── Results Layout: Content + Evidence Rail ── */}
        {briefResult && !isLoadingBrief && (
          <div className="grid grid-cols-1 lg:grid-cols-12 gap-8 animate-fade-in-up">
            {/* ── Left Column: Content (7/12) ─────────── */}
            <div className="lg:col-span-7 space-y-8">
              {/* Saved real pipeline run banner */}
              {selectedExampleMetadata && (
                <div className="p-3.5 rounded-xl bg-fn-surface border border-fn-border flex flex-col sm:flex-row sm:items-center justify-between gap-2 text-xs font-mono">
                  <div className="flex items-center gap-2 text-fn-text-primary">
                    <Sparkles className="w-3.5 h-3.5 text-fn-proof shrink-0" />
                    <span>
                      Saved output from a real run on {new Date(selectedExampleMetadata.generated_at).toLocaleDateString()} using {selectedExampleMetadata.model}
                    </span>
                  </div>
                  <div className="flex items-center gap-3 text-fn-text-tertiary text-[11px]">
                    <span>Commit: <span className="text-fn-text-secondary">{selectedExampleMetadata.git_commit.slice(0, 7)}</span></span>
                    <span>Faithfulness: <span className="text-fn-proof font-semibold">{Math.round(selectedExampleMetadata.faithfulness_score * 100)}%</span></span>
                  </div>
                </div>
              )}

              {/* Hero: Company + Faithfulness Score */}
              <div className="bg-fn-surface rounded-xl border border-fn-border p-6">
                <div className="flex flex-col sm:flex-row sm:items-start justify-between gap-4">
                  <div>
                    <div className="flex items-center gap-3">
                      <h2 className="text-2xl font-display font-bold tracking-tight">{briefResult.brief.company_name}</h2>
                      <span className="px-2.5 py-0.5 rounded text-xs font-mono bg-fn-elevated text-fn-text-secondary border border-fn-border">
                        {briefResult.brief.industry || "General / Enterprise"}
                      </span>
                    </div>
                    {briefResult.brief.source_urls.length > 0 && (
                      <div className="mt-2 flex flex-wrap items-center gap-2 text-xs font-mono text-fn-text-tertiary">
                        <Globe className="w-3 h-3 shrink-0" />
                        {briefResult.brief.source_urls.map((u) => (
                          <a key={u} href={u} target="_blank" rel="noopener noreferrer" className="hover:text-fn-proof underline flex items-center gap-1 transition-colors">
                            {u} <ExternalLink className="w-2.5 h-2.5" />
                          </a>
                        ))}
                      </div>
                    )}
                  </div>

                  <div className="flex items-center gap-3 shrink-0">
                    {getFitBadge(briefResult.brief.icp_classification.fit_label, briefResult.brief.icp_classification.fit_score)}
                  </div>
                </div>

                {/* Hero Faithfulness Score */}
                <div className="mt-6 pt-6 border-t border-fn-border flex items-center gap-6">
                  <div className="text-center">
                    <div className="text-5xl font-display font-bold text-fn-proof tabular-nums">
                      {Math.round(currentFaithfulness * 100)}
                      <span className="text-2xl text-fn-proof-muted">%</span>
                    </div>
                    <div className="text-[10px] font-mono uppercase tracking-wider text-fn-text-tertiary mt-1">
                      {currentSkippedBatches > 0 ? "Faithfulness (Partial)" : "Faithfulness"}
                    </div>
                  </div>
                  <div className="flex-1 text-xs text-fn-text-secondary font-display">
                    <span className="text-fn-verified font-semibold">{directlyCount}</span> directly quoted ·{" "}
                    <span className="text-fn-text-secondary font-semibold">{inferenceCount}</span> inferred ·{" "}
                    {flaggedCount > 0 ? (
                      <span className="text-fn-flagged font-semibold">{flaggedCount} flagged</span>
                    ) : (
                      <span className="text-fn-text-tertiary">{flaggedCount} flagged</span>
                    )}
                    <span className="block mt-1 text-fn-text-tertiary">
                      {auditedFactChecks.length} of {currentFactChecks.length} claims audited against source context
                    </span>
                    {currentSkippedBatches > 0 && (
                      <span className="block mt-1 text-amber-400 font-mono text-[11px]">
                        Partial score: {currentSkippedBatches} audit {currentSkippedBatches === 1 ? "batch" : "batches"} failed and skipped.
                      </span>
                    )}
                  </div>
                </div>

                {/* Pipeline Performance — Brief */}
                <PipelineMetricsWidget metrics={briefResult.metrics} />
              </div>


              {/* ── Tab Switcher ──────────────────────── */}
              {briefResult && (
                <div className="flex items-center gap-0 border-b border-fn-border">
                  <button
                    type="button"
                    onClick={() => setActiveTab("brief")}
                    className={`px-4 py-2.5 text-xs font-display font-semibold transition-colors relative cursor-pointer ${
                      activeTab === "brief" ? "text-fn-text-primary" : "text-fn-text-tertiary hover:text-fn-text-secondary"
                    }`}
                  >
                    Account Dossier
                    {activeTab === "brief" && <div className="absolute bottom-0 left-0 right-0 h-0.5 bg-fn-proof" />}
                  </button>
                  <button
                    type="button"
                    onClick={() => setActiveTab("outreach")}
                    className={`px-4 py-2.5 text-xs font-display font-semibold transition-colors relative cursor-pointer flex items-center gap-1.5 ${
                      activeTab === "outreach" ? "text-fn-text-primary" : briefResult ? "text-fn-text-tertiary hover:text-fn-text-secondary" : "text-fn-text-tertiary cursor-not-allowed"
                    }`}
                  >
                    Outreach Studio
                    {outreachResult && <span className="w-1.5 h-1.5 rounded-full bg-fn-verified" />}
                    {activeTab === "outreach" && <div className="absolute bottom-0 left-0 right-0 h-0.5 bg-fn-proof" />}
                  </button>
                </div>
              )}

              {/* ── MODE 1: ACCOUNT DOSSIER ──────────── */}
              {activeTab === "brief" && (
                <div className="space-y-6">
                  {/* ICP Rationale */}
                  <div className="p-5 rounded-lg bg-fn-surface border border-fn-border">
                    <div className="text-[11px] font-mono uppercase tracking-wider text-fn-text-tertiary mb-2 flex items-center gap-1.5">
                      <Target className="w-3.5 h-3.5" /> ICP FIT RATIONALE
                    </div>
                    <p className="text-sm text-fn-text-secondary font-serif leading-relaxed">
                      {briefResult.brief.icp_classification.rationale}
                    </p>
                    {(briefResult.brief.icp_classification.matched_criteria.length > 0 || briefResult.brief.icp_classification.mismatched_criteria.length > 0) && (
                      <div className="mt-4 pt-4 border-t border-fn-border grid grid-cols-1 sm:grid-cols-2 gap-4 text-xs">
                        {briefResult.brief.icp_classification.matched_criteria.length > 0 && (
                          <div>
                            <span className="text-fn-verified font-mono text-[11px] font-semibold flex items-center gap-1 mb-1.5">
                              <CheckCircle2 className="w-3 h-3" /> Matched
                            </span>
                            <ul className="space-y-1 text-fn-text-secondary font-display">
                              {briefResult.brief.icp_classification.matched_criteria.map((c, i) => (
                                <li key={i} className="flex items-start gap-1.5"><span className="text-fn-verified">✓</span> {c}</li>
                              ))}
                            </ul>
                          </div>
                        )}
                        {briefResult.brief.icp_classification.mismatched_criteria.length > 0 && (
                          <div>
                            <span className="text-fn-text-tertiary font-mono text-[11px] font-semibold flex items-center gap-1 mb-1.5">
                              <AlertTriangle className="w-3 h-3" /> Gaps
                            </span>
                            <ul className="space-y-1 text-fn-text-tertiary font-display">
                              {briefResult.brief.icp_classification.mismatched_criteria.map((c, i) => (
                                <li key={i} className="flex items-start gap-1.5">• {c}</li>
                              ))}
                            </ul>
                          </div>
                        )}
                      </div>
                    )}
                  </div>

                  {/* Executive Summary — Editorial Serif */}
                  <div className="p-6 rounded-lg bg-fn-surface border border-fn-border">
                    <div className="text-[11px] font-mono uppercase tracking-wider text-fn-text-tertiary mb-3 flex items-center gap-1.5">
                      <FileText className="w-3.5 h-3.5" /> EXECUTIVE SUMMARY
                    </div>
                    <p className="prose-editorial text-[15px] text-fn-text-primary leading-[1.8]">
                      {briefResult.brief.executive_summary}
                    </p>
                  </div>

                  {/* Products */}
                  <div className="p-6 rounded-lg bg-fn-surface border border-fn-border">
                    <div className="text-[11px] font-mono uppercase tracking-wider text-fn-text-tertiary mb-3 flex items-center gap-1.5">
                      <Boxes className="w-3.5 h-3.5" /> KEY PRODUCTS & SERVICES
                    </div>
                    <div className="flex flex-wrap gap-2">
                      {briefResult.brief.key_products_or_services.map((p, i) => (
                        <span key={i} className="px-3 py-1 rounded-md bg-fn-elevated text-fn-text-secondary text-xs font-display border border-fn-border">{p}</span>
                      ))}
                    </div>
                  </div>

                  {/* Pain Points */}
                  <div className="p-6 rounded-lg bg-fn-surface border border-fn-border">
                    <div className="text-[11px] font-mono uppercase tracking-wider text-fn-text-tertiary mb-3 flex items-center gap-1.5">
                      <Flame className="w-3.5 h-3.5" /> IDENTIFIED PAIN POINTS
                    </div>
                    <ul className="space-y-3">
                      {briefResult.brief.likely_pain_points.map((pain, i) => (
                        <li key={i} className="flex items-start gap-3 text-sm text-fn-text-secondary font-display">
                          <span className="text-fn-proof font-mono text-xs font-bold mt-0.5">0{i + 1}</span>
                          <span>{pain}</span>
                        </li>
                      ))}
                    </ul>
                  </div>

                  {/* Talk Tracks */}
                  <div className="p-6 rounded-lg bg-fn-surface border border-fn-border">
                    <div className="text-[11px] font-mono uppercase tracking-wider text-fn-text-tertiary mb-3 flex items-center gap-1.5">
                      <MessageSquare className="w-3.5 h-3.5" /> SALES TALK TRACKS
                    </div>
                    <div className="space-y-3">
                      {briefResult.brief.suggested_talk_tracks.map((track, i) => (
                        <div key={i} className="p-4 rounded-lg bg-fn-void border border-fn-border flex items-start justify-between gap-4 group hover:border-fn-border-focus transition-colors">
                          <div className="space-y-1 flex-1">
                            <span className="text-[10px] font-mono text-fn-text-tertiary uppercase tracking-wider block">Track #{i + 1}</span>
                            <p className="text-sm text-fn-text-secondary font-serif italic leading-relaxed">"{track}"</p>
                          </div>
                          <button
                            type="button"
                            onClick={() => handleCopy(track, `track-${i}`)}
                            className="p-2 rounded bg-fn-elevated hover:bg-fn-border text-fn-text-tertiary transition-colors shrink-0 cursor-pointer btn-tactile"
                            title="Copy"
                          >
                            {copiedKey === `track-${i}` ? <Check className="w-3.5 h-3.5 text-fn-verified" /> : <Copy className="w-3.5 h-3.5" />}
                          </button>
                        </div>
                      ))}
                    </div>
                  </div>

                  {/* Transition CTA */}
                  <div className="p-6 rounded-xl bg-fn-surface border border-fn-proof/30 flex flex-col sm:flex-row items-center justify-between gap-4">
                    <div>
                      <div className="flex items-center gap-2 text-fn-proof font-mono text-xs font-semibold uppercase tracking-wider mb-1">
                        <CheckCircle2 className="w-4 h-4" /> Research Complete · {Math.round(briefResult.overall_faithfulness_score * 100)}% Grounded{(briefResult.skipped_batches ?? 0) > 0 ? " (Partial)" : ""}
                      </div>
                      <h4 className="font-display font-bold text-base text-fn-text-primary">
                        Generate Outreach for {briefResult.brief.company_name}
                      </h4>
                      <p className="text-xs text-fn-text-tertiary mt-1 max-w-xl font-display">
                        Pass this verified dossier into outreach generation — 4 email tone variants and a follow-up cadence.
                      </p>
                    </div>
                    <button
                      type="button"
                      onClick={() => setActiveTab("outreach")}
                      className="px-5 py-3 rounded-lg bg-fn-proof hover:bg-fn-proof-muted text-fn-void text-xs font-display font-bold flex items-center gap-2 cursor-pointer shrink-0 transition-all btn-tactile"
                    >
                      Compose Outreach <ArrowRight className="w-4 h-4" />
                    </button>
                  </div>
                </div>
              )}

              {/* ── MODE 2: OUTREACH STUDIO ──────────── */}
              {activeTab === "outreach" && (
                <div className="space-y-6">
                  {/* Connected Context Banner */}
                  <div className="p-5 rounded-lg bg-fn-surface border border-fn-border">
                    <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3 pb-3 border-b border-fn-border">
                      <div>
                        <span className="text-[10px] font-mono text-fn-proof uppercase tracking-wider font-semibold block">
                          Connected Account Context
                        </span>
                        <div className="text-sm font-display font-bold text-fn-text-primary flex items-center gap-2 mt-0.5">
                          {briefResult.brief.company_name}
                          <span className="text-fn-text-tertiary font-normal">·</span>
                          <span className="text-xs font-mono text-fn-text-secondary font-normal">
                            {briefResult.brief.industry || "General / Enterprise"}
                          </span>
                        </div>
                      </div>
                      <div className="flex items-center gap-2">
                        <button
                          type="button"
                          onClick={() => setShowDossierCheatSheet(!showDossierCheatSheet)}
                          className="px-2.5 py-1 rounded bg-fn-elevated hover:bg-fn-border text-fn-text-secondary text-xs font-display border border-fn-border transition-all flex items-center gap-1.5 cursor-pointer"
                        >
                          <Eye className="w-3 h-3" />
                          {showDossierCheatSheet ? "Hide" : "Cheat Sheet"}
                          <ChevronDown className={`w-3 h-3 transition-transform ${showDossierCheatSheet ? "rotate-180" : ""}`} />
                        </button>
                        <button
                          type="button"
                          onClick={() => setActiveTab("brief")}
                          className="px-2.5 py-1 rounded bg-fn-elevated hover:bg-fn-border text-fn-text-secondary text-xs font-display border border-fn-border transition-all flex items-center gap-1.5 cursor-pointer"
                        >
                          Full Dossier ↗
                        </button>
                      </div>
                    </div>

                    {showDossierCheatSheet && (
                      <div className="mt-3 pt-3 border-t border-fn-border grid grid-cols-1 sm:grid-cols-2 gap-3 text-xs">
                        <div className="p-3 rounded bg-fn-void border border-fn-border">
                          <span className="font-mono text-[11px] text-fn-text-tertiary uppercase tracking-wider block mb-1">Pain Points:</span>
                          <ul className="space-y-1 text-fn-text-secondary font-display text-[11px]">
                            {briefResult.brief.likely_pain_points.slice(0, 3).map((pp, i) => (
                              <li key={i}>• {pp}</li>
                            ))}
                          </ul>
                        </div>
                        <div className="p-3 rounded bg-fn-void border border-fn-border">
                          <span className="font-mono text-[11px] text-fn-text-tertiary uppercase tracking-wider block mb-1">Primary Talk Track:</span>
                          <p className="text-fn-text-secondary font-serif italic text-[11px]">
                            "{briefResult.brief.suggested_talk_tracks[0] || "N/A"}"
                          </p>
                        </div>
                      </div>
                    )}
                  </div>

                  {/* Prospect Input */}
                  <div className="p-6 rounded-lg bg-fn-surface border border-fn-border">
                    <div className="text-[11px] font-mono uppercase tracking-wider text-fn-text-tertiary mb-4 flex items-center gap-1.5">
                      <User className="w-3.5 h-3.5" /> PROSPECT CUSTOMIZATION
                    </div>
                    <div className="grid grid-cols-1 sm:grid-cols-2 gap-4 mb-4">
                      <div>
                        <label className="block text-xs font-mono text-fn-text-tertiary mb-1">Contact Name</label>
                        <input type="text" value={contactName} onChange={(e) => setContactName(e.target.value)}
                          placeholder="e.g. Alex Chen"
                          className="w-full px-3 py-2 rounded-lg bg-fn-void border border-fn-border text-fn-text-primary text-xs font-display focus:outline-none focus:border-fn-proof/50" />
                      </div>
                      <div>
                        <label className="block text-xs font-mono text-fn-text-tertiary mb-1">Role / Title</label>
                        <input type="text" value={contactRole} onChange={(e) => setContactRole(e.target.value)}
                          placeholder="e.g. VP of Sales"
                          className="w-full px-3 py-2 rounded-lg bg-fn-void border border-fn-border text-fn-text-primary text-xs font-display focus:outline-none focus:border-fn-proof/50" />
                      </div>
                    </div>
                    <div className="mb-4">
                      <label className="block text-xs font-mono text-fn-text-tertiary mb-1">Prospect Notes</label>
                      <textarea rows={2} value={contactNotes} onChange={(e) => setContactNotes(e.target.value)}
                        placeholder="Context, LinkedIn posts, or areas of focus..."
                        className="w-full px-3 py-2 rounded-lg bg-fn-void border border-fn-border text-fn-text-primary text-xs font-display focus:outline-none focus:border-fn-proof/50" />
                    </div>
                    <button
                      type="button"
                      onClick={handleGenerateOutreach}
                      disabled={isLoadingOutreach}
                      className="w-full py-2.5 rounded-lg bg-fn-proof hover:bg-fn-proof-muted text-fn-void text-xs font-display font-bold tracking-wide transition-all flex items-center justify-center gap-2 cursor-pointer btn-tactile disabled:opacity-40"
                    >
                      {isLoadingOutreach ? (
                        <><RefreshCw className="w-3.5 h-3.5 animate-spin" /> Compiling Outreach...</>
                      ) : (
                        <><Send className="w-3.5 h-3.5" /> Generate Grounded Outreach</>
                      )}
                    </button>
                  </div>

                  {/* Outreach Results */}
                  {outreachResult && (
                    <div className="space-y-6">
                      {/* Email Composer */}
                      <div className="p-6 rounded-lg bg-fn-surface border border-fn-border">
                        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3 pb-4 mb-4 border-b border-fn-border">
                          <div className="text-[11px] font-mono uppercase tracking-wider text-fn-text-tertiary flex items-center gap-1.5">
                            <MessageSquare className="w-3.5 h-3.5" /> EMAIL VARIANTS ({outreachResult.outreach.email_variants.length} Tones)
                          </div>
                          <span className="text-xs font-mono text-fn-text-tertiary">
                            To: {outreachResult.outreach.contact_name || "General Lead"}
                          </span>
                        </div>

                        {/* Underline Tone Tabs */}
                        <div className="flex items-center gap-0 border-b border-fn-border mb-5">
                          {outreachResult.outreach.email_variants.map((v, i) => (
                            <button
                              key={i}
                              type="button"
                              onClick={() => setSelectedEmailToneIndex(i)}
                              className={`px-3 py-2 text-xs font-display font-medium uppercase tracking-wider transition-colors relative cursor-pointer ${
                                selectedEmailToneIndex === i ? "text-fn-proof" : "text-fn-text-tertiary hover:text-fn-text-secondary"
                              }`}
                            >
                              {v.tone_label}
                              {selectedEmailToneIndex === i && <div className="absolute bottom-0 left-0 right-0 h-0.5 bg-fn-proof" />}
                            </button>
                          ))}
                        </div>

                        {/* Email Body */}
                        {(() => {
                          const v = outreachResult.outreach.email_variants[selectedEmailToneIndex] || outreachResult.outreach.email_variants[0];
                          if (!v) return null;
                          return (
                            <div className="p-5 rounded-lg bg-fn-void border border-fn-border space-y-4">
                              <div className="flex items-start justify-between gap-4 pb-3 border-b border-fn-border">
                                <div>
                                  <span className="text-[10px] font-mono text-fn-text-tertiary uppercase tracking-wider block">Subject</span>
                                  <span className="text-sm font-display font-semibold text-fn-text-primary">{v.subject}</span>
                                </div>
                                <button
                                  type="button"
                                  onClick={() => handleCopy(`Subject: ${v.subject}\n\n${v.body}`, `variant-${selectedEmailToneIndex}`)}
                                  className="p-2 rounded bg-fn-elevated hover:bg-fn-border text-fn-text-tertiary transition-colors shrink-0 cursor-pointer btn-tactile"
                                >
                                  {copiedKey === `variant-${selectedEmailToneIndex}` ? <Check className="w-3.5 h-3.5 text-fn-verified" /> : <Copy className="w-3.5 h-3.5" />}
                                </button>
                              </div>
                              <div className="prose-editorial text-sm text-fn-text-secondary whitespace-pre-line">{v.body}</div>
                            </div>
                          );
                        })()}
                      </div>

                      {/* Follow-up Timeline */}
                      <div className="p-6 rounded-lg bg-fn-surface border border-fn-border">
                        <div className="text-[11px] font-mono uppercase tracking-wider text-fn-text-tertiary mb-4 flex items-center gap-1.5">
                          <Compass className="w-3.5 h-3.5" /> FOLLOW-UP CADENCE ({outreachResult.outreach.follow_up_sequence.length} Touches)
                        </div>
                        <div className="space-y-0">
                          {outreachResult.outreach.follow_up_sequence.map((fu, idx) => (
                            <div key={idx} className="flex gap-4">
                              {/* Timeline spine */}
                              <div className="flex flex-col items-center">
                                <div className="w-6 h-6 rounded-full bg-fn-elevated border border-fn-border flex items-center justify-center text-[10px] font-mono font-bold text-fn-text-secondary">{fu.sequence_position}</div>
                                {idx < outreachResult.outreach.follow_up_sequence.length - 1 && <div className="w-px flex-1 bg-fn-border my-1" />}
                              </div>
                              {/* Content */}
                              <div className="flex-1 pb-5">
                                <div className="flex items-center justify-between mb-1">
                                  <span className="text-xs font-display font-semibold text-fn-text-primary">Touch #{fu.sequence_position}</span>
                                  <span className="text-[10px] font-mono text-fn-text-tertiary">+{fu.send_after_days}d</span>
                                </div>
                                <p className="text-xs font-display font-medium text-fn-text-secondary">{fu.subject}</p>
                                <p className="text-xs text-fn-text-tertiary font-display leading-relaxed whitespace-pre-line mt-1">{fu.body}</p>
                              </div>
                            </div>
                          ))}
                        </div>
                      </div>

                      {/* Personalization */}
                      <div className="p-6 rounded-lg bg-fn-surface border border-fn-border">
                        <div className="text-[11px] font-mono uppercase tracking-wider text-fn-text-tertiary mb-3 flex items-center gap-1.5">
                          <Sparkles className="w-3.5 h-3.5" /> PERSONALIZATION SIGNALS
                        </div>
                        <ul className="space-y-2 text-xs text-fn-text-secondary font-display">
                          {outreachResult.outreach.personalization_notes.map((note, i) => (
                            <li key={i} className="flex items-start gap-2">
                              <span className="text-fn-proof mt-0.5">▸</span> {note}
                            </li>
                          ))}
                        </ul>
                      </div>

                      {/* Pipeline Performance — Outreach */}
                      {outreachResult.metrics && (
                        <div className="p-5 rounded-lg bg-fn-surface border border-fn-border">
                          <PipelineMetricsWidget metrics={outreachResult.metrics} />
                        </div>
                      )}
                    </div>
                  )}
                </div>
              )}
            </div>

            {/* ── Right Column: The Amber Evidence Rail (5/12) ── */}
            <div className="lg:col-span-5">
              <div className="bg-fn-surface rounded-xl border border-fn-border evidence-rail p-6 sticky top-20">
                <div className="flex items-center justify-between pb-4 border-b border-fn-border">
                  <div className="flex items-center gap-2">
                    <ShieldCheck className="w-4 h-4 text-fn-proof" />
                    <span className="text-xs font-display font-bold text-fn-text-primary uppercase tracking-wider">
                      Grounding Inspector
                    </span>
                  </div>
                  <span className="text-[11px] font-mono text-fn-text-tertiary">
                    {currentFactChecks.length} claims
                  </span>
                </div>

                {/* Scorecard */}
                <div className="mt-4 grid grid-cols-3 gap-2 text-center">
                  <div className="p-3 rounded-lg bg-fn-void border border-fn-border">
                    <div className="text-lg font-display font-bold text-fn-verified tabular-nums">{directlyCount}</div>
                    <div className="text-[9px] font-mono uppercase text-fn-text-tertiary mt-0.5">Verified</div>
                  </div>
                  <div className="p-3 rounded-lg bg-fn-void border border-fn-border">
                    <div className="text-lg font-display font-bold text-fn-text-secondary tabular-nums">{inferenceCount}</div>
                    <div className="text-[9px] font-mono uppercase text-fn-text-tertiary mt-0.5">Inferred</div>
                  </div>
                  <div className="p-3 rounded-lg bg-fn-void border border-fn-border">
                    <div className={`text-lg font-display font-bold tabular-nums ${flaggedCount > 0 ? "text-fn-flagged" : "text-fn-text-tertiary"}`}>{flaggedCount}</div>
                    <div className="text-[9px] font-mono uppercase text-fn-text-tertiary mt-0.5">Flagged</div>
                  </div>
                </div>

                {/* Skipped Audit Batch Alert */}
                {currentSkippedBatches > 0 && (
                  <div className="mt-4 p-3 rounded-lg bg-amber-950/30 border border-amber-800/40 text-xs">
                    <div className="font-mono font-semibold flex items-center gap-1.5 text-amber-400 text-[11px]">
                      <AlertTriangle className="w-3 h-3" /> Partial Audit ({currentSkippedBatches} {currentSkippedBatches === 1 ? "batch" : "batches"} skipped)
                    </div>
                    <p className="mt-1 text-[11px] text-amber-200/80 font-display">
                      Automated verification failed on {currentSkippedBatches} {currentSkippedBatches === 1 ? "batch" : "batches"}. Faithfulness reflects only completed claims.
                    </p>
                  </div>
                )}

                {/* Flagged Alert */}
                {currentFlaggedClaims.length > 0 && (
                  <div className="mt-4 p-3 rounded-lg bg-rose-950/30 border border-rose-800/40 text-xs">
                    <div className="font-mono font-semibold flex items-center gap-1.5 mb-1 text-fn-flagged text-[11px]">
                      <AlertTriangle className="w-3 h-3" /> Unsupported Claims:
                    </div>
                    <ul className="list-disc list-inside space-y-1 text-[11px] text-rose-300/80 font-display">
                      {currentFlaggedClaims.map((claim, idx) => (
                        <li key={idx}>{claim}</li>
                      ))}
                    </ul>
                  </div>
                )}

                {/* Claim List */}
                <div className="mt-5">
                  <div className="text-[10px] font-mono uppercase tracking-wider text-fn-text-tertiary mb-2.5 flex items-center justify-between">
                    <span>{activeTab === "outreach" ? "Outreach Audit" : "Brief Audit"}</span>
                    <span>Status</span>
                  </div>
                  <div className="max-h-72 overflow-y-auto space-y-1.5 pr-1">
                    {currentFactChecks.map((fc, i) => {
                      const isActive = selectedClaim?.claim === fc.claim;
                      return (
                        <button
                          key={i}
                          type="button"
                          onClick={() => setSelectedClaim(fc)}
                          className={`w-full text-left p-3 rounded-lg transition-all text-xs cursor-pointer ${
                            isActive
                              ? "claim-active"
                              : "bg-fn-void border border-fn-border hover:border-fn-border-focus"
                          }`}
                        >
                          <div className="flex items-center justify-between gap-2 mb-1">
                            <span className="font-mono text-[10px] text-fn-text-tertiary">#{i + 1}</span>
                            <StatusBadge status={fc.status} skipped={isSkippedClaim(fc)} />
                          </div>
                          <p className="text-fn-text-secondary text-xs line-clamp-2 font-display">"{fc.claim}"</p>
                        </button>
                      );
                    })}
                  </div>
                </div>

                {/* Selected Claim Evidence */}
                {selectedClaim && (
                  <div className="mt-5 p-4 rounded-lg bg-fn-void border border-fn-border space-y-2.5">
                    <div className="flex items-center justify-between">
                      <span className="font-mono text-[10px] text-fn-text-tertiary uppercase tracking-wider">Source Evidence</span>
                      <StatusBadge status={selectedClaim.status} skipped={isSkippedClaim(selectedClaim)} />
                    </div>
                    <p className="text-fn-text-primary font-display text-xs font-medium leading-snug">
                      "{selectedClaim.claim}"
                    </p>
                    <div className="p-3 rounded bg-fn-surface border border-fn-border text-fn-text-secondary font-mono text-[11px] leading-relaxed">
                      <span className="text-fn-proof font-bold block mb-1 text-[10px]">PRIMARY SOURCE CITATION:</span>
                      {selectedClaim.supporting_evidence || "Grounded in source context."}
                    </div>
                  </div>
                )}
              </div>
            </div>
          </div>
        )}
      </div>
    </main>
  );
}
