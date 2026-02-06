# Product Overview

The Agentic AI Toolkit provides a reusable library of agent classes and a reference orchestration workflow for product planning. The initial workflow targets the Email Router project and generates user stories, product features, and engineering tasks from a product specification.

## Target Users

- Engineers and TPMs prototyping agentic workflows
- Product teams that need structured outputs from a product spec
- Developers extending the agent toolkit for new domains

## Core Capabilities

- Reusable prompt-based agents (direct, augmented, knowledge-based)
- Evaluator/optimizer loop for quality checks
- Routing agent for task delegation
- Action planning agent to derive workflow steps
- Email Router workflow as a reference implementation

## Non-Goals

- Production-grade LLM orchestration platform
- External integrations or persistent storage
- Real-time processing at scale

## Future Directions

- Add config-driven workflows
- Improve routing with hybrid keyword + embedding strategies
- Add structured output schemas for each stage
