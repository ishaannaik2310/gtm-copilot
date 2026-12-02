"""Recompute estimated_cost_usd fields in saved example JSONs from stored token counts.

Uses gtm_copilot.llm.pricing.calculate_gemini_cost so saved metrics match
current published pricing without hand-editing any file.
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from gtm_copilot.llm.pricing import calculate_gemini_cost

DEFAULT_EXAMPLES_DIR = PROJECT_ROOT / "frontend" / "public" / "examples"


def _recompute_call_list(calls: List[Dict[str, Any]]) -> Optional[float]:
    """Update estimated_cost_usd in-place on a list of agent call metric dicts."""
    costs: List[Optional[float]] = []
    for call in calls:
        model = call.get("model_version") or call.get("model") or ""
        prompt_tokens = call.get("prompt_tokens")
        completion_tokens = call.get("completion_tokens")
        recomputed = calculate_gemini_cost(model, prompt_tokens, completion_tokens) if model else None
        call["estimated_cost_usd"] = recomputed
        costs.append(recomputed)

    if costs and all(c is not None for c in costs):
        return round(sum(c for c in costs if c is not None), 8)
    return None


def recompute_file(path: Path, dry_run: bool = False) -> Dict[str, Any]:
    """Recompute cost fields for a single captured JSON file and print summary."""
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    metrics = data.get("metrics") or {}
    old_total = metrics.get("total_estimated_cost_usd")

    agent_calls = metrics.get("agent_calls") or []
    old_per_agent = [
        (c.get("agent_name"), c.get("prompt_tokens"), c.get("completion_tokens"), c.get("estimated_cost_usd"))
        for c in agent_calls
    ]

    new_total = _recompute_call_list(agent_calls)
    if metrics.get("per_agent_breakdown"):
        _recompute_call_list(metrics["per_agent_breakdown"])
    metrics["total_estimated_cost_usd"] = new_total
    data["metrics"] = metrics

    if not dry_run:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)

    print(f"=== {path.name} ({'dry-run' if dry_run else 'updated'}) ===")
    print(f"  total_estimated_cost_usd: {old_total} -> {new_total}")
    for idx, (name, pt, ct, old_c) in enumerate(old_per_agent):
        new_c = agent_calls[idx].get("estimated_cost_usd")
        print(f"  - {name}: prompt={pt}, completion={ct}, cost: {old_c} -> {new_c}")

    return {"file": str(path), "old_total": old_total, "new_total": new_total}


def main() -> None:
    parser = argparse.ArgumentParser(description="Recompute cost fields in saved example JSON files.")
    parser.add_argument(
        "--dir",
        type=Path,
        default=DEFAULT_EXAMPLES_DIR,
        help="Directory containing example JSON files (default: frontend/public/examples)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print recomputed costs without writing files back to disk.",
    )
    args = parser.parse_args()

    files = sorted(args.dir.glob("*.json"))
    if not files:
        print(f"No JSON files found in {args.dir}", file=sys.stderr)
        sys.exit(1)

    for path in files:
        recompute_file(path, dry_run=args.dry_run)


if __name__ == "__main__":
    main()
