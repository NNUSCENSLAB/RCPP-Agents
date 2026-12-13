# RCPP-Agents

RCPP-Agents is a multi-agent framework for phased urban roadside charging planning. It turns street-view imagery and spatial data into site assessments and deployment plans for different policy priorities.

## ✨ Highlights

- **🔄 Self-Evolving Planning Strategies.** Agents use evaluation feedback to propose strategy updates. Validated updates can guide future phased planning tasks.
- **🧠 Progressive long-term memory.** Agents retrieve relevant site observations, urban context, and assessment evidence as each decision requires.
- **📋 Traceable site assessment.** Each suitability decision links to the rules and evidence behind it.
- **🤝 Coordinated multi-agent planning.** Specialized agents carry the workflow from perception to review, with structured handoffs and resumable execution.

## Overview

Six agents coordinate task orchestration, environmental perception, suitability assessment, scenario evaluation, phased decision-making, and review.

![RCPP-Agents architecture with six agents, phased deployment, and review feedback](docs/figures/rcpp-agents-architecture-illustrated.png)

*Figure 1. RCPP-Agents workflow from planning inputs to phased deployment. The green feedback path on the right connects plan review to strategy self-evolution.*


## Prerequisites

- Python **3.10+**
- SpatiaLite
- PostgreSQL with the PostGIS extension
- Fine-tuned LLM and MLLM
- Optional LLM API key for natural-language parsing or LLM-AHP

## Installation

Clone the repository to your local machine:

```bash
git clone https://github.com/NNUSCENSLAB/RCPP-Agent.git RCPP-Agents
cd RCPP-Agents
```

Install the required packages (Python 3.10+):

```bash
pip install -r requirements.txt
pip install -e ".[planning,postgis]"
```

Create `configs/.env` for secrets and overrides. Set `RCPP_POSTGIS_DSN` or
`RCPP_POSTGIS_DSN_FILE` to connect to the spatial and memory database.

## CLI usage

`rcpp` is the only supported executable entrypoint. Start with a readiness check:

```bash
rcpp doctor
```

Import study-area data and run a structured plan without a cloud language-model API:

```bash
rcpp data import --area <district_slug>
rcpp plan run --area <district_slug> --scenario balance_oriented \
  --start-year 2025 --end-year 2030 --weight-source cached
```

Inspect or resume a run:

```bash
rcpp plan status <run-id>
rcpp plan resume <run-id>
rcpp plan reviews <run-id>
rcpp plan review <run-id> --file review.json
rcpp agents trace <run-id>
rcpp router explain <run-id>
rcpp router stats
```

Inspect the evidence for a site or trace its use in a run:

```bash
rcpp memory inspect --area <district_slug> --rps <site_id>
rcpp memory history --area <district_slug> --rps <site_id> --kind scene
rcpp memory trace --run-id <run-id> --rps <site_id>
```

Run `rcpp --help` for additional commands and options.

`--instruction "..."` is an optional CLI path that invokes the configured
`general_reasoning` provider. Structured arguments are preferred for reproducibility.
The former standalone Python script entrypoint has been removed; use `rcpp` for all
runtime operations.

## Project Structure

```
RCPP-Agents/
├── configs/
│   ├── config.py               # Multi-agent configurations
│   └── data_config.py          # Data configurations
├── rcpp_core/
│   ├── prompts.py              # Prompt templates for agents
│   ├── model_registry.py       # Versioned model pool and selection policy
│   ├── semantic_rules.py       # Deterministic semantic labels and evidence
│   ├── memory_schema.py        # Validation and memory metadata
│   ├── memory_lifecycle.py     # Active, expired, conflicted, and superseded states
│   ├── postgis_memory.py       # Site memory and assessment evidence
│   ├── memory_migration.py     # Audited legacy JSON migration
│   ├── memory_refresh.py       # Per-RPS Scene and Semantic refresh workers
│   ├── routing.py              # Memory-aware model routing policy
│   ├── runtime.py              # Planning workflow entrypoint
│   ├── run_store.py            # SQLite state and stage coordination
│   ├── agent_runtime.py        # Tool calling and shared budgets
│   ├── planning_tools.py       # Planning diagnostics and operations
│   ├── planning_search.py      # Layout and strategy optimization
│   ├── scene_semantic_inference.py   # Multimodal inference glue
│   └── planning_policy_release.py # Validated strategy publication
├── src/
│   ├── task_orchestration_agent.py   # Top orchestrator
│   ├── environment_perception_agent.py   # scene-semantic memory construction
│   ├── suitability_assessment_agent.py   # RCP suitability scoring
│   ├── multi_scenario_evaluation_agent.py   # Scenario weights via LLM-AHP
│   ├── phased_decision_making_agent.py   # Phased strategy and candidate scores
│   └── review_agent.py         # Plan review and readjust signal
├── tools/
│   ├── base.py / registry.py   # Tool base class and registration
│   ├── llm_ahp_tool.py         # AHP weights and consistency checks
│   ├── rcpp_paths.py           # Workspace path helpers
│   ├── data_flow_tool/         # SpatiaLite ingest
│   ├── memory_construction_tool/   # Perception pipeline tools
│   ├── multi_scenario_evaluation_tool/   # MCDA calculators
│   └── review_tool/            # Review metrics tools
├── training/                    # Reserved model experiment utilities
├── evaluation/                  # Model evaluation and promotion utilities
│   └── retrieval_ablation.py   # Eager vs. progressive retrieval experiment
├── rcpp_cli/                    # Public CLI entrypoint and subcommands
├── openspec/                    # Behavior specs and implementation checklists
└── tests/                       # Rule, schema, routing, split, compatibility tests
```

See [`openspec/`](openspec/README.md) for behavior specifications and implementation checklists.

## Changelog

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
