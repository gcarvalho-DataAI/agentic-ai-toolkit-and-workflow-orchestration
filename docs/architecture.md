# Architecture

## Overview

The system is a small, modular agent toolkit paired with a reference workflow. The workflow uses the Action Planning agent to break down the request, the Routing agent to assign steps to the right specialist, and Evaluation agents to enforce formatting constraints.

## Components

- `agentic_toolkit/agents/base_agents.py`: core agent classes
- `agentic_toolkit/workflow/email_router.py`: orchestration workflow
- CLI entrypoint in `agentic_toolkit/cli.py`

## Data Flow

1. CLI loads product specification.
2. Action Planning agent derives workflow steps.
3. Routing agent assigns steps to role-specific agents.
4. Evaluation agents validate outputs.
5. Results are aggregated into a structured plan.
