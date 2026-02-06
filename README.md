# Agentic AI Toolkit & Workflow Orchestration

[![CI](https://github.com/gcarvalho-DataAI/agentic-ai-toolkit-and-workflow-orchestration/actions/workflows/ci.yml/badge.svg)](https://github.com/gcarvalho-DataAI/agentic-ai-toolkit-and-workflow-orchestration/actions/workflows/ci.yml)

A production-ready agentic toolkit and orchestration workflow for turning product specifications into structured plans. The reference implementation targets the Email Router domain and outputs user stories, product features, and engineering tasks.

## Highlights

- Reusable agent library (prompt, knowledge, evaluator, router, action planner)
- Deterministic offline mode for CI and demos
- CLI for running the workflow end-to-end
- Clean project structure with tests and docs

## Use Cases

- Demonstrate agentic workflow patterns for product planning
- Generate a structured plan from a product specification
- Extend the agent library for new orchestration workflows

## Quickstart

```bash
uv sync --group dev
uv run agentic-toolkit workflow plan
uv run agentic-toolkit workflow run --offline --format json
```

## CLI

- `agentic-toolkit agents test [--live]`: Validate agents or run a live LLM call.
- `agentic-toolkit workflow plan`: Print the standard workflow steps.
- `agentic-toolkit workflow run`: Run the Email Router workflow.

## Environment

- `OPENAI_API_KEY`: required for live runs.
- `OPENAI_BASE_URL`: optional, defaults to `https://openai.vocareum.com/v1`.

## Project Layout

- `src/agentic_toolkit/agents/` - Agent implementations
- `src/agentic_toolkit/workflow/` - Workflow orchestration
- `examples/specs/` - Example product specifications
- `examples/outputs/` - Example workflow outputs
- `tests/` - Unit and CLI tests
- `docs/product_overview.md` - Product overview
- `docs/architecture.md` - System architecture
- `docs/requirements.md` - Requirements
- `docs/usage.md` - Usage examples

## Development

```bash
uv sync --group dev
uv run --group dev pytest -q
```

## Design Decisions

- Action Planning splits high-level goals into steps to keep the workflow modular.
- Routing delegates steps to specialized agents based on role descriptions.
- Evaluation enforces output formats so artifacts are consistent and reviewable.
- Offline mode provides deterministic outputs for CI and demos.

## Roadmap

- Add config-driven workflows and richer role catalogs.
- Add structured schemas for each output stage.
- Add optional persistence for outputs and metrics.

## Docs

- `docs/usage.md` - CLI usage and examples
