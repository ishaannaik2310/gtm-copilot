# FactCheckAgent Audit Replay — Notion

- **Frozen Brief Source:** `W:\gtm-copilot\frontend\public\examples\notion.json`
- **Brief Captured At:** `2026-12-02T09:58:41.818339+00:00`
- **Model:** `gemini-3.5-flash-lite` (`modelVersion`: `gemini-3.5-flash-lite`)
- **Replayed At:** `2026-12-02T10:00:40.992905+00:00`
- **Temperature:** `0.0` | **Runs:** `5` | **Source Chunks:** `5`

## Overall Faithfulness Summary

| Metric | Value |
|---|---|
| Min faithfulness | `1.0000` (100.0%) |
| Max faithfulness | `1.0000` (100.0%) |
| Mean faithfulness | `1.0000` (100.0%) |
| Unique claims audited | 10 |
| Claims whose label flipped | **2** |

## Per-Run Results

| Run | Faithfulness | `directly_supported` | `reasonable_inference` | `unsupported` | Flagged Count |
|---:|---:|---:|---:|---:|---:|
| Run 1 | `1.0000` (100.0%) | 6 | 4 | 0 | 0 |
| Run 2 | `1.0000` (100.0%) | 5 | 5 | 0 | 0 |
| Run 3 | `1.0000` (100.0%) | 4 | 6 | 0 | 0 |
| Run 4 | `1.0000` (100.0%) | 5 | 5 | 0 | 0 |
| Run 5 | `1.0000` (100.0%) | 6 | 4 | 0 | 0 |

### Flagged Claims per Run

**Run 1 (100.0%):**
- None

**Run 2 (100.0%):**
- None

**Run 3 (100.0%):**
- None

**Run 4 (100.0%):**
- None

**Run 5 (100.0%):**
- None

## Claims Whose Label Flipped Across Runs

- **Claim #1** (`directly_supported`: 2/5, `reasonable_inference`: 3/5, `unsupported`: 0/5): "Notion is a prominent enterprise software and knowledge management provider offering a collaborative shared workspace, advanced AI integrations, and custom agent builders."  
  Per-run labels: R1: `directly_supported`, R2: `reasonable_inference`, R3: `reasonable_inference`, R4: `reasonable_inference`, R5: `directly_supported`
- **Claim #9** (`directly_supported`: 4/5, `reasonable_inference`: 1/5, `unsupported`: 0/5): "Pain point or challenge: Ensuring seamless integration and data synchronization across disparate enterprise tools (such as Jira, Zendesk, Salesforce, and Ramp) used by distributed teams."  
  Per-run labels: R1: `directly_supported`, R2: `directly_supported`, R3: `reasonable_inference`, R4: `directly_supported`, R5: `directly_supported`

## Per-Claim Label Counts (5 Runs)

| # | Claim | `directly_supported` | `reasonable_inference` | `unsupported` | Flips? | Run Labels |
|---:|---|---:|---:|---:|---|---|
| 1 | Notion is a prominent enterprise software and knowledge management provider offering a collaborative shared workspace, advanced AI integrations, and custom agent builders. | 2/5 | 3/5 | 0/5 | **YES** | `directly_supported`, `reasonable_inference`, `reasonable_inference`, `reasonable_inference`, `directly_supported` |
| 2 | As an organization operating in the high-demand productivity and enterprise software vertical, they represent a possible fit for our B2B Enterprise SaaS sales motion. | 0/5 | 5/5 | 0/5 | No | `reasonable_inference`, `reasonable_inference`, `reasonable_inference`, `reasonable_inference`, `reasonable_inference` |
| 3 | Engaging Notion requires tailoring our outreach to address the operational and scale complexities typical of fast-growing knowledge management and AI platform providers. | 0/5 | 5/5 | 0/5 | No | `reasonable_inference`, `reasonable_inference`, `reasonable_inference`, `reasonable_inference`, `reasonable_inference` |
| 4 | Notion offers or provides: Notion (shared brain / team knowledge base) | 5/5 | 0/5 | 0/5 | No | `directly_supported`, `directly_supported`, `directly_supported`, `directly_supported`, `directly_supported` |
| 5 | Notion offers or provides: Notion AI | 5/5 | 0/5 | 0/5 | No | `directly_supported`, `directly_supported`, `directly_supported`, `directly_supported`, `directly_supported` |
| 6 | Notion offers or provides: Notion MCP | 5/5 | 0/5 | 0/5 | No | `directly_supported`, `directly_supported`, `directly_supported`, `directly_supported`, `directly_supported` |
| 7 | Notion offers or provides: Company OS | 5/5 | 0/5 | 0/5 | No | `directly_supported`, `directly_supported`, `directly_supported`, `directly_supported`, `directly_supported` |
| 8 | Pain point or challenge: Managing the exponential expansion of enterprise knowledge silos and cross-app collaboration sprawl as their internal team and product surface area scale. | 0/5 | 5/5 | 0/5 | No | `reasonable_inference`, `reasonable_inference`, `reasonable_inference`, `reasonable_inference`, `reasonable_inference` |
| 9 | Pain point or challenge: Ensuring seamless integration and data synchronization across disparate enterprise tools (such as Jira, Zendesk, Salesforce, and Ramp) used by distributed teams. | 4/5 | 1/5 | 0/5 | **YES** | `directly_supported`, `directly_supported`, `reasonable_inference`, `directly_supported`, `directly_supported` |
| 10 | Pain point or challenge: Maintaining high accuracy, context retention, and strict output verification when deploying rapidly evolving AI-driven features like automated form-building agents and Notion AI. | 0/5 | 5/5 | 0/5 | No | `reasonable_inference`, `reasonable_inference`, `reasonable_inference`, `reasonable_inference`, `reasonable_inference` |
