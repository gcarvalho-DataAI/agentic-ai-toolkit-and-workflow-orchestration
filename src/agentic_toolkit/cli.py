from __future__ import annotations

import argparse
import os
from pathlib import Path

from agentic_toolkit.workflow.email_router import (
    DEFAULT_WORKFLOW_PROMPT,
    format_json_output,
    format_text_output,
    load_product_spec,
    run_email_router_workflow,
)


def _require_api_key() -> str:
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise SystemExit("OPENAI_API_KEY not set. Provide it via environment variables.")
    return api_key


def _write_output(text: str, output_path: str | None) -> None:
    if output_path:
        Path(output_path).write_text(text, encoding="utf-8")
    else:
        print(text)


def handle_agents_test(args: argparse.Namespace) -> int:
    if args.live:
        api_key = _require_api_key()
        from agentic_toolkit.agents.base_agents import DirectPromptAgent

        agent = DirectPromptAgent(api_key)
        response = agent.respond("Say hello in one sentence.")
        print(response)
        return 0

    print("OK - agents imported successfully (offline)")
    return 0


def handle_workflow_plan(_: argparse.Namespace) -> int:
    steps = [
        "STEP 1: Define user stories",
        "STEP 2: Define product features",
        "STEP 3: Define engineering tasks",
    ]
    print("\n".join(steps))
    return 0


def handle_workflow_run(args: argparse.Namespace) -> int:
    spec_path = args.spec
    workflow_prompt = args.prompt or DEFAULT_WORKFLOW_PROMPT

    if args.offline:
        api_key = ""
    else:
        api_key = _require_api_key()

    product_spec = load_product_spec(spec_path)
    sections = run_email_router_workflow(
        openai_api_key=api_key,
        product_spec=product_spec,
        workflow_prompt=workflow_prompt,
        offline=args.offline,
    )

    if args.format == "json":
        text = format_json_output(sections)
    else:
        text = format_text_output(sections)

    _write_output(text, args.output)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="agentic-toolkit")
    subparsers = parser.add_subparsers(dest="command", required=True)

    agents_parser = subparsers.add_parser("agents", help="Agent utilities")
    agents_sub = agents_parser.add_subparsers(dest="agents_command", required=True)
    agents_test = agents_sub.add_parser("test", help="Run a simple agent test")
    agents_test.add_argument("--live", action="store_true", help="Call the LLM live")
    agents_test.set_defaults(func=handle_agents_test)

    workflow_parser = subparsers.add_parser("workflow", help="Workflow utilities")
    workflow_sub = workflow_parser.add_subparsers(dest="workflow_command", required=True)

    workflow_plan = workflow_sub.add_parser("plan", help="Print workflow steps")
    workflow_plan.set_defaults(func=handle_workflow_plan)

    workflow_run = workflow_sub.add_parser("run", help="Run the Email Router workflow")
    workflow_run.add_argument(
        "--spec",
        default="examples/specs/Product-Spec-Email-Router.txt",
        help="Path to product specification",
    )
    workflow_run.add_argument("--prompt", help="Optional workflow prompt")
    workflow_run.add_argument(
        "--format",
        choices=["text", "json"],
        default="text",
        help="Output format",
    )
    workflow_run.add_argument("--out", dest="output", help="Write output to file")
    workflow_run.add_argument("--offline", action="store_true", help="Run without LLM calls")
    workflow_run.set_defaults(func=handle_workflow_run)

    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
