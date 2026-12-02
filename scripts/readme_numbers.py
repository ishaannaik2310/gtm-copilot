"""Generate a Markdown summary table directly from captured example JSON files.

Reads frontend/public/examples/*.json and prints a Markdown table of verified
metrics without hardcoding any numbers.
"""

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
EXAMPLES_DIR = PROJECT_ROOT / "frontend" / "public" / "examples"


def build_markdown_table(examples_dir: Path = EXAMPLES_DIR) -> str:
    """Read example JSON payloads and format them as a Markdown table."""
    files = sorted(examples_dir.glob("*.json"))
    if not files:
        raise FileNotFoundError(f"No example JSON files found in {examples_dir}")

    lines = [
        "| Company | Model | modelVersion | fit_label | fit_score | Faithfulness | Generated at |",
        "|---|---|---|---|---|---|---|",
    ]

    for path in files:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)

        meta = data.get("_metadata", {})
        brief = data.get("brief", {})
        icp = brief.get("icp_classification", {})

        company = meta.get("company_name") or brief.get("company_name") or path.stem
        model = meta.get("model") or "N/A"
        model_version = meta.get("modelVersion") or "N/A"
        if isinstance(model_version, list):
            model_version = ", ".join(str(v) for v in model_version)

        fit_label = icp.get("fit_label") or "unknown"
        fit_score = icp.get("fit_score")
        fit_score_str = f"{fit_score}" if fit_score is not None else "N/A"

        faithfulness = data.get("overall_faithfulness_score")
        faithfulness_str = f"{faithfulness * 100:.1f}%" if faithfulness is not None else "N/A"

        generated_at = meta.get("generated_at") or "N/A"

        lines.append(
            f"| {company} | `{model}` | `{model_version}` | `{fit_label}` | {fit_score_str} | {faithfulness_str} | `{generated_at}` |"
        )

    return "\n".join(lines)


if __name__ == "__main__":
    print(build_markdown_table())
