<h1 align="center">
  RCPP-Agents<br>
  <sup><sub>A multi-agent CLI for long-horizon planning.</sub></sup>
</h1>

**RCPP-Agents (Roadside Charging Piles Planning Agents)** is a **multi-agent framework for long-horizon planning** of urban roadside charging infrastructure.

![RCPP-Agents CLI replay of a synthetic three-phase planning task using archived site observations](docs/assets/rcpp-agents-cli.png)

## ✨ Highlights

<table>
<tr>
<td width="55%" valign="middle">
  <h3>🤝 Long-Horizon Multi-Agent Planning</h3>
  <p>Give six specialized agents a complex planning task. They break it down, coordinate decisions across phases, and revise plans based on review feedback.</p>
</td>
<td width="45%" valign="middle">
  <a href="docs/assets/demos/phased-planning.webp"><img src="docs/assets/demos/phased-planning.webp" alt="Six agents work through a simulated three-phase plan as the map updates." width="100%"></a>
</td>
</tr>
<tr>
<td width="55%" valign="middle">
  <h3>🔄 Self-Evolving Planning Strategies</h3>
  <p>Agents learn from previous attempts, experiment with new planning strategies, and keep the ones that perform better on unseen tasks.</p>
</td>
<td width="45%" valign="middle">
  <a href="docs/assets/demos/policy-search.webp"><img src="docs/assets/demos/policy-search.webp" alt="Agents compare strategies on new tasks and apply the best-performing strategy to a simulated plan." width="100%"></a>
</td>
</tr>
<tr>
<td width="55%" valign="middle">
  <h3>🧠 Progressive Retrieval from Long-Term Memory</h3>
  <p>Agents share Scene–Semantic Memory across tasks. They check Scene Memory first and retrieve Semantic Memory only when needed, keeping unnecessary context out of the reasoning process.</p>
</td>
<td width="45%" valign="middle">
  <a href="docs/assets/demos/site-memory.webp"><img src="docs/assets/demos/site-memory.webp" alt="Agents retrieve a saved observation from Scene Memory before looking up related facts in Semantic Memory." width="100%"></a>
</td>
</tr>
</table>

## Overview

![RCPP-Agents architecture with six agents, phased deployment, and review feedback](docs/figures/rcpp-agents-architecture.png)

*Figure 1. RCPP-Agents workflow from planning inputs to phased deployment. The green feedback path on the right connects plan review to strategy self-evolution.*


## Prerequisites

- Python **3.10+** with Tk and a graphical desktop
- SpatiaLite
- PostgreSQL with the PostGIS extension
- Fine-tuned LLM and MLLM
- Optional LLM API key for natural-language parsing or LLM-AHP

## Installation

Clone the repository to your local machine:

```bash
git clone https://github.com/NNUSCENSLAB/RCPP-Agents.git RCPP-Agents
cd RCPP-Agents
```

Install the required packages (Python 3.10+):

```bash
pip install -r requirements.txt
pip install -e ".[planning,postgis]"
```

Create `configs/.env` for secrets and overrides. Set `RCPP_POSTGIS_DSN` or
`RCPP_POSTGIS_DSN_FILE` to connect to PostgreSQL with PostGIS. Live planning uses this
database for spatial layers, site memory and decision evidence. Replay reads the saved events offline.

## CLI Usage

For a new dataset, place the files in `data/<area>/` and import them once.
Replace `<area>` with your area identifier.

```bash
rcpp data import --area <area>
rcpp
```

In the split window, type `/run` to start planning. Follow the agents on the left
and inspect the map (`M`), strategy changes (`P`), or review (`R`) on the right.
Press `Esc` to use shortcuts or type `/help` for commands.

```bash
rcpp plan watch <run-id>     # Reconnect to a running plan
rcpp replay <run-id>         # Replay saved events offline
```

## Project Structure

| Component | Where to start |
| --- | --- |
| CLI | [Shell commands](rcpp_cli/app.py) and [split window](rcpp_cli/tui/) |
| Multi-agent planning | [Six agents](src/), [workflow](rcpp_core/planning_workflow.py), and [runtime](rcpp_core/runtime.py) |
| Strategy optimization | [Plan search](rcpp_core/planning_search.py), [strategy validation](rcpp_core/planning_policy_evolution.py), and [release](rcpp_core/planning_policy_release.py) |
| Long-term memory | [Progressive retrieval](rcpp_core/graph_memory_repository.py), [PostGIS storage](rcpp_core/postgis_memory.py), and [spatial layers](rcpp_core/postgis_spatial.py) |
| Run history | [SQLite checkpoints](rcpp_core/run_store.py) and [replay events](rcpp_core/runtime_events.py) |
| Agent tools | [Tool implementations](tools/), [tool calls and budgets](rcpp_core/agent_runtime.py), and [routing](rcpp_core/routing.py) |
| Configuration | [Data paths](configs/data_config.py) and [model registry](rcpp_core/model_registry.py) |
| Experiments | [Training](training/), [evaluation](evaluation/), and [experiment scripts](experiments/) |
| Verification | [Tests](tests/) and [behavior specifications](openspec/README.md) |

## Changelog

### 2026-12-22 Split-Pane CLI and Offline Replay

- Follow agents in a split window, reconnect to live runs, and replay saved events offline.
- Updated the README with three animated demos, a shorter CLI guide, and links to key modules.

### 2026-12-13 Self-Evolving Phased Planning Strategies

- Agents use feedback from each stage to adjust planning weights, replace parking stalls, or change when stalls enter the deployment plan.
- Future tasks can reuse validated strategies when the scenario, planning stage, and service gaps match.
- Decision traces connect agent recommendations to the stalls that changed and the measured impact on each stage.

### 2026-11-25 Agent Runtime

Added structured agent collaboration, shared budgets, persistent sessions, human review, and CLI execution traces.

### 2026-11-25 Phased Planning Strategy Optimization

Added layout and strategy search, cumulative evaluation, and reproducible planning experiments.

### 2026-09-21 v1.2

1. Added Scene–Semantic graph long-term memory with immutable versions, facts, provenance, and evidence paths.
2. Added per-RPS Scene→Semantic progressive retrieval; Scene failures no longer query Semantic memory.
3. Moved runtime memory reads to a persistent store.
4. Added audited dry-run/apply migration plus memory inspect, history, trace, and route explanation commands.
5. Added the `scene-semantic-progressive-graph-memory` OpenSpec change and progressive retrieval regression tests.
6. Added an evaluation-only Eager baseline with per-RPS routing metrics, token/context accounting, latency percentiles, and street-cluster bootstrap confidence intervals.

### 2026-09-20 v1.1

1. Added the `rcpp` CLI as the only supported runtime entrypoint, with run manifests, status inspection, and checkpoint resume.
2. Added independently versioned Scene and Semantic memories with lifecycle states, quality gates, expiry handling, and version lineage.
3. Added policy-driven memory-aware dynamic routing for memory reuse, incremental inference, conflict refresh, validation fallback, and human review.
4. Added Provider-neutral LLM configuration, credential isolation, and production-safe Shadow model execution.
5. Added OpenSpec change specifications, regression tests, offline evaluation utilities, and model promotion gates.
6. Moved the LangGraph workflow runtime from `src/rcpp_agent.py` to `rcpp_core/runtime.py` and updated the project documentation.

### 2026-04-22 v1.0

1. Created the RCPP-Agents.
