# FactCheckAgent Audit Replay — GitHub

- **Frozen Brief Source:** `W:\gtm-copilot\frontend\public\examples\github.json`
- **Brief Captured At:** `2026-12-02T09:59:23.797856+00:00`
- **Model:** `gemini-3.5-flash-lite` (`modelVersion`: `gemini-3.5-flash-lite`)
- **Replayed At:** `2026-12-02T10:00:56.941870+00:00`
- **Temperature:** `0.0` | **Runs:** `5` | **Source Chunks:** `5`

## Overall Faithfulness Summary

| Metric | Value |
|---|---|
| Min faithfulness | `0.8462` (84.6%) |
| Max faithfulness | `0.9231` (92.3%) |
| Mean faithfulness | `0.8923` (89.2%) |
| Unique claims audited | 13 |
| Claims whose label flipped | **2** |

## Per-Run Results

| Run | Faithfulness | `directly_supported` | `reasonable_inference` | `unsupported` | Flagged Count |
|---:|---:|---:|---:|---:|---:|
| Run 1 | `0.9231` (92.3%) | 8 | 4 | 1 | 1 |
| Run 2 | `0.8462` (84.6%) | 8 | 3 | 2 | 2 |
| Run 3 | `0.9231` (92.3%) | 9 | 3 | 1 | 1 |
| Run 4 | `0.9231` (92.3%) | 8 | 4 | 1 | 1 |
| Run 5 | `0.8462` (84.6%) | 8 | 3 | 2 | 2 |

### Flagged Claims per Run

**Run 1 (92.3%):**
- Pain point or challenge: Eliminating manual administrative research and context fragmentation for large sales, engineering, and support teams trying to synthesize cross-app intelligence.

**Run 2 (84.6%):**
- Pain point or challenge: Orchestrating complex internal go-to-market and technical enablement motions when selling sophisticated AI offerings like Copilot and Advanced Security to enterprise buyers.
- Pain point or challenge: Eliminating manual administrative research and context fragmentation for large sales, engineering, and support teams trying to synthesize cross-app intelligence.

**Run 3 (92.3%):**
- Pain point or challenge: Eliminating manual administrative research and context fragmentation for large sales, engineering, and support teams trying to synthesize cross-app intelligence.

**Run 4 (92.3%):**
- Pain point or challenge: Eliminating manual administrative research and context fragmentation for large sales, engineering, and support teams trying to synthesize cross-app intelligence.

**Run 5 (84.6%):**
- Pain point or challenge: Orchestrating complex internal go-to-market and technical enablement motions when selling sophisticated AI offerings like Copilot and Advanced Security to enterprise buyers.
- Pain point or challenge: Eliminating manual administrative research and context fragmentation for large sales, engineering, and support teams trying to synthesize cross-app intelligence.

## Claims Whose Label Flipped Across Runs

- **Claim #11** (`directly_supported`: 1/5, `reasonable_inference`: 4/5, `unsupported`: 0/5): "Pain point or challenge: Managing extreme operational scale and workflow silos across 225M+ developers and hundreds of millions of repositories."  
  Per-run labels: R1: `reasonable_inference`, R2: `reasonable_inference`, R3: `directly_supported`, R4: `reasonable_inference`, R5: `reasonable_inference`
- **Claim #12** (`directly_supported`: 0/5, `reasonable_inference`: 3/5, `unsupported`: 2/5): "Pain point or challenge: Orchestrating complex internal go-to-market and technical enablement motions when selling sophisticated AI offerings like Copilot and Advanced Security to enterprise buyers."  
  Per-run labels: R1: `reasonable_inference`, R2: `unsupported`, R3: `reasonable_inference`, R4: `reasonable_inference`, R5: `unsupported`

## Per-Claim Label Counts (5 Runs)

| # | Claim | `directly_supported` | `reasonable_inference` | `unsupported` | Flips? | Run Labels |
|---:|---|---:|---:|---:|---|---|
| 1 | GitHub is the world's most widely adopted developer platform, serving over 225 million developers and 90% of the Fortune 100 with massive scale across repositories, pull requests, and advanced CI/CD tooling. | 5/5 | 0/5 | 0/5 | No | `directly_supported`, `directly_supported`, `directly_supported`, `directly_supported`, `directly_supported` |
| 2 | While operating far outside our primary ICP scale (Series B-D, 100-1,000 employees), they represent a massive enterprise ecosystem navigating extreme operational complexity and hyper-growth in AI-assisted development. | 0/5 | 5/5 | 0/5 | No | `reasonable_inference`, `reasonable_inference`, `reasonable_inference`, `reasonable_inference`, `reasonable_inference` |
| 3 | Strategic engagement requires positioning our intelligence synthesis capabilities against their enterprise-scale operational and workflow friction. | 0/5 | 5/5 | 0/5 | No | `reasonable_inference`, `reasonable_inference`, `reasonable_inference`, `reasonable_inference`, `reasonable_inference` |
| 4 | GitHub offers or provides: GitHub Repository hosting, code review, and collaboration | 5/5 | 0/5 | 0/5 | No | `directly_supported`, `directly_supported`, `directly_supported`, `directly_supported`, `directly_supported` |
| 5 | GitHub offers or provides: GitHub Copilot & Copilot Fusion (AI coding agents and model selection) | 5/5 | 0/5 | 0/5 | No | `directly_supported`, `directly_supported`, `directly_supported`, `directly_supported`, `directly_supported` |
| 6 | GitHub offers or provides: GitHub Actions (CI/CD and automation) | 5/5 | 0/5 | 0/5 | No | `directly_supported`, `directly_supported`, `directly_supported`, `directly_supported`, `directly_supported` |
| 7 | GitHub offers or provides: Code Quality analysis, fixes, and enforcement | 5/5 | 0/5 | 0/5 | No | `directly_supported`, `directly_supported`, `directly_supported`, `directly_supported`, `directly_supported` |
| 8 | GitHub offers or provides: Codespaces (Cloud development environments) | 5/5 | 0/5 | 0/5 | No | `directly_supported`, `directly_supported`, `directly_supported`, `directly_supported`, `directly_supported` |
| 9 | GitHub offers or provides: GitHub Advanced Security (Secret protection and vulnerability detection) | 5/5 | 0/5 | 0/5 | No | `directly_supported`, `directly_supported`, `directly_supported`, `directly_supported`, `directly_supported` |
| 10 | GitHub offers or provides: Copilot for Business & Premium Support | 5/5 | 0/5 | 0/5 | No | `directly_supported`, `directly_supported`, `directly_supported`, `directly_supported`, `directly_supported` |
| 11 | Pain point or challenge: Managing extreme operational scale and workflow silos across 225M+ developers and hundreds of millions of repositories. | 1/5 | 4/5 | 0/5 | **YES** | `reasonable_inference`, `reasonable_inference`, `directly_supported`, `reasonable_inference`, `reasonable_inference` |
| 12 | Pain point or challenge: Orchestrating complex internal go-to-market and technical enablement motions when selling sophisticated AI offerings like Copilot and Advanced Security to enterprise buyers. | 0/5 | 3/5 | 2/5 | **YES** | `reasonable_inference`, `unsupported`, `reasonable_inference`, `reasonable_inference`, `unsupported` |
| 13 | Pain point or challenge: Eliminating manual administrative research and context fragmentation for large sales, engineering, and support teams trying to synthesize cross-app intelligence. | 0/5 | 0/5 | 5/5 | No | `unsupported`, `unsupported`, `unsupported`, `unsupported`, `unsupported` |
