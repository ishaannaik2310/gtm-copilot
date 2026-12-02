"""Replay FactCheckAgent verification audit N times on a frozen AccountBrief and source context.

Loads a saved example JSON from frontend/public/examples/<slug>.json, freezes the
AccountBrief and stored source_context, executes FactCheckAgent N times at
temperature=0.0, and writes a detailed Markdown stability report to
docs/eval/audit_replay_<slug>.md.
"""

import argparse
import asyncio
from datetime import datetime, timezone
import json
import logging
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from gtm_copilot.agents.fact_check_agent import FactCheckAgent
from gtm_copilot.config import DEFAULT_GEMINI_MODEL
from gtm_copilot.llm import LLMProvider, get_default_llm_provider
from gtm_copilot.models import AccountBrief, FactCheckedBrief

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("audit_replay")

EXAMPLES_DIR = PROJECT_ROOT / "frontend" / "public" / "examples"
EVAL_DIR = PROJECT_ROOT / "docs" / "eval"
LABELS = ("directly_supported", "reasonable_inference", "unsupported")


def _escape_md_cell(text: str) -> str:
    """Escape pipe characters and collapse newlines for clean Markdown table rendering."""
    return " ".join(text.splitlines()).replace("|", "\\|").strip()


async def replay_audit(
    brief: AccountBrief,
    source_context: List[str],
    runs: int = 5,
    llm_provider: Optional[LLMProvider] = None,
) -> List[FactCheckedBrief]:
    """Execute FactCheckAgent `runs` times on an identical frozen brief and source context."""
    provider = llm_provider or get_default_llm_provider()
    agent = FactCheckAgent(llm_provider=provider)
    results: List[FactCheckedBrief] = []

    for run_idx in range(1, runs + 1):
        logger.info("Audit replay run %d/%d for '%s'...", run_idx, runs, brief.company_name)
        res = await agent.run(brief=brief, source_context=list(source_context))
        if res.skipped_batches > 0:
            raise RuntimeError(
                f"Audit replay run {run_idx}/{runs} had {res.skipped_batches} skipped batch(es); "
                "aborting instead of recording a partial run."
            )
        agent.flush_metrics()
        results.append(res)

    return results


def summarize_replay(
    company_name: str,
    slug: str,
    source_file: Path,
    runs: List[FactCheckedBrief],
    metadata: Optional[Dict[str, Any]] = None,
    source_chunk_count: int = 0,
) -> Dict[str, Any]:
    """Aggregate faithfulness scores and per-claim label stability across replay runs."""
    if not runs:
        raise ValueError("Cannot summarize zero replay runs.")

    scores = [r.overall_faithfulness_score for r in runs]
    min_score = min(scores)
    max_score = max(scores)
    mean_score = sum(scores) / len(scores)

    # Preserve claim order starting from the first run
    ordered_claims: List[str] = []
    seen_claims = set()
    for r in runs:
        for fc in r.fact_checks:
            if fc.claim not in seen_claims:
                seen_claims.add(fc.claim)
                ordered_claims.append(fc.claim)

    run_summaries: List[Dict[str, Any]] = []
    per_run_maps: List[Dict[str, str]] = []
    for idx, r in enumerate(runs, start=1):
        claim_map: Dict[str, str] = {}
        counts = {lbl: 0 for lbl in LABELS}
        for fc in r.fact_checks:
            claim_map[fc.claim] = fc.status
            if fc.status in counts:
                counts[fc.status] += 1
        per_run_maps.append(claim_map)
        run_summaries.append(
            {
                "run": idx,
                "faithfulness": r.overall_faithfulness_score,
                "total_claims": len(r.fact_checks),
                "directly_supported": counts["directly_supported"],
                "reasonable_inference": counts["reasonable_inference"],
                "unsupported": counts["unsupported"],
                "flagged_claims": list(r.flagged_claims),
            }
        )

    claim_rows: List[Dict[str, Any]] = []
    flipped_claims: List[Dict[str, Any]] = []
    for idx, claim_text in enumerate(ordered_claims, start=1):
        label_counts = {lbl: 0 for lbl in LABELS}
        run_labels: List[str] = []
        observed_labels = set()
        for r_map in per_run_maps:
            lbl = r_map.get(claim_text)
            if lbl is None:
                run_labels.append("missing")
            else:
                run_labels.append(lbl)
                observed_labels.add(lbl)
                if lbl in label_counts:
                    label_counts[lbl] += 1

        flips = len(observed_labels) > 1 or ("missing" in run_labels and len(observed_labels) >= 1)
        row = {
            "index": idx,
            "claim": claim_text,
            "directly_supported": label_counts["directly_supported"],
            "reasonable_inference": label_counts["reasonable_inference"],
            "unsupported": label_counts["unsupported"],
            "flips": flips,
            "run_labels": run_labels,
        }
        claim_rows.append(row)
        if flips:
            flipped_claims.append(row)

    meta = metadata or {}
    return {
        "company_name": company_name,
        "slug": slug,
        "source_file": str(source_file),
        "model": meta.get("model") or DEFAULT_GEMINI_MODEL,
        "model_version": meta.get("modelVersion") or DEFAULT_GEMINI_MODEL,
        "brief_generated_at": meta.get("generated_at") or "unknown",
        "replayed_at": datetime.now(timezone.utc).isoformat(),
        "num_runs": len(runs),
        "source_chunk_count": source_chunk_count,
        "min_faithfulness": min_score,
        "max_faithfulness": max_score,
        "mean_faithfulness": round(mean_score, 4),
        "run_summaries": run_summaries,
        "claim_rows": claim_rows,
        "flipped_claims": flipped_claims,
    }


def render_markdown_report(summary: Dict[str, Any]) -> str:
    """Format replay summary dict into a structured Markdown report."""
    n = summary["num_runs"]
    lines: List[str] = [
        f"# FactCheckAgent Audit Replay — {summary['company_name']}",
        "",
        f"- **Frozen Brief Source:** `{summary['source_file']}`",
        f"- **Brief Captured At:** `{summary['brief_generated_at']}`",
        f"- **Model:** `{summary['model']}` (`modelVersion`: `{summary['model_version']}`)",
        f"- **Replayed At:** `{summary['replayed_at']}`",
        f"- **Temperature:** `0.0` | **Runs:** `{n}` | **Source Chunks:** `{summary['source_chunk_count']}`",
        "",
        "## Overall Faithfulness Summary",
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| Min faithfulness | `{summary['min_faithfulness']:.4f}` ({summary['min_faithfulness'] * 100:.1f}%) |",
        f"| Max faithfulness | `{summary['max_faithfulness']:.4f}` ({summary['max_faithfulness'] * 100:.1f}%) |",
        f"| Mean faithfulness | `{summary['mean_faithfulness']:.4f}` ({summary['mean_faithfulness'] * 100:.1f}%) |",
        f"| Unique claims audited | {len(summary['claim_rows'])} |",
        f"| Claims whose label flipped | **{len(summary['flipped_claims'])}** |",
        "",
        "## Per-Run Results",
        "",
        "| Run | Faithfulness | `directly_supported` | `reasonable_inference` | `unsupported` | Flagged Count |",
        "|---:|---:|---:|---:|---:|---:|",
    ]

    for rs in summary["run_summaries"]:
        lines.append(
            f"| Run {rs['run']} | `{rs['faithfulness']:.4f}` ({rs['faithfulness'] * 100:.1f}%) | "
            f"{rs['directly_supported']} | {rs['reasonable_inference']} | {rs['unsupported']} | "
            f"{len(rs['flagged_claims'])} |"
        )

    lines.extend(["", "### Flagged Claims per Run", ""])
    for rs in summary["run_summaries"]:
        lines.append(f"**Run {rs['run']} ({rs['faithfulness'] * 100:.1f}%):**")
        if rs["flagged_claims"]:
            for fc in rs["flagged_claims"]:
                lines.append(f"- {fc}")
        else:
            lines.append("- None")
        lines.append("")

    lines.extend(["## Claims Whose Label Flipped Across Runs", ""])
    if summary["flipped_claims"]:
        for row in summary["flipped_claims"]:
            run_seq = ", ".join(f"R{i+1}: `{lbl}`" for i, lbl in enumerate(row["run_labels"]))
            lines.append(
                f"- **Claim #{row['index']}** "
                f"(`directly_supported`: {row['directly_supported']}/{n}, "
                f"`reasonable_inference`: {row['reasonable_inference']}/{n}, "
                f"`unsupported`: {row['unsupported']}/{n}): "
                f"\"{row['claim']}\"  "
            )
            lines.append(f"  Per-run labels: {run_seq}")
    else:
        lines.append(f"None — all {len(summary['claim_rows'])} claims received identical labels across all {n} runs.")

    lines.extend(
        [
            "",
            f"## Per-Claim Label Counts ({n} Runs)",
            "",
            "| # | Claim | `directly_supported` | `reasonable_inference` | `unsupported` | Flips? | Run Labels |",
            "|---:|---|---:|---:|---:|---|---|",
        ]
    )

    for row in summary["claim_rows"]:
        flip_badge = "**YES**" if row["flips"] else "No"
        labels_str = ", ".join(f"`{lbl}`" for lbl in row["run_labels"])
        lines.append(
            f"| {row['index']} | {_escape_md_cell(row['claim'])} | "
            f"{row['directly_supported']}/{n} | {row['reasonable_inference']}/{n} | "
            f"{row['unsupported']}/{n} | {flip_badge} | {labels_str} |"
        )

    lines.append("")
    return "\n".join(lines)


async def run_for_slug(
    slug: str,
    runs: int = 5,
    examples_dir: Path = EXAMPLES_DIR,
    output_dir: Path = EVAL_DIR,
    llm_provider: Optional[LLMProvider] = None,
) -> Tuple[Path, Dict[str, Any]]:
    """Load saved JSON for slug, execute replay, write report markdown, and return summary."""
    input_path = examples_dir / f"{slug}.json"
    if not input_path.exists():
        raise FileNotFoundError(f"Saved example not found: {input_path}")

    with open(input_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    source_context = data.get("source_context")
    if not isinstance(source_context, list) or not source_context:
        raise ValueError(
            f"{input_path} does not contain stored 'source_context'. "
            "Re-run scripts/capture_example.py first so source_context is saved."
        )

    brief = AccountBrief.model_validate(data["brief"])
    metadata = data.get("_metadata", {})
    company_name = metadata.get("company_name") or brief.company_name

    replay_results = await replay_audit(
        brief=brief,
        source_context=source_context,
        runs=runs,
        llm_provider=llm_provider,
    )

    summary = summarize_replay(
        company_name=company_name,
        slug=slug,
        source_file=input_path,
        runs=replay_results,
        metadata=metadata,
        source_chunk_count=len(source_context),
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / f"audit_replay_{slug}.md"
    report_md = render_markdown_report(summary)
    out_path.write_text(report_md, encoding="utf-8")

    return out_path, summary


async def async_main(slugs: List[str], runs: int) -> None:
    provider = get_default_llm_provider()
    for slug in slugs:
        out_path, summary = await run_for_slug(slug=slug, runs=runs, llm_provider=provider)
        print(
            f"\n=== AUDIT REPLAY COMPLETE: {summary['company_name']} ({slug}) ===\n"
            f"Report: {out_path}\n"
            f"Faithfulness min/max/mean: "
            f"{summary['min_faithfulness']:.4f} / {summary['max_faithfulness']:.4f} / {summary['mean_faithfulness']:.4f}\n"
            f"Flips: {len(summary['flipped_claims'])} of {len(summary['claim_rows'])} claims"
        )
        for rs in summary["run_summaries"]:
            print(f"  Run {rs['run']}: {rs['faithfulness'] * 100:.1f}% | flagged={len(rs['flagged_claims'])}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Replay FactCheckAgent N times on saved examples.")
    parser.add_argument(
        "--slugs",
        nargs="+",
        default=["notion", "github"],
        help="Example slugs under frontend/public/examples/ (default: notion github)",
    )
    parser.add_argument("--runs", type=int, default=5, help="Number of audit replay runs (default: 5)")
    args = parser.parse_args()

    try:
        asyncio.run(async_main(slugs=args.slugs, runs=args.runs))
    except Exception as exc:
        logger.error("Audit replay aborted: %s", exc)
        print(f"\n[ERROR] Audit replay failed: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
