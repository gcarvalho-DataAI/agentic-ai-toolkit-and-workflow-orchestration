from __future__ import annotations

import json
from pathlib import Path
from typing import Dict

from agentic_toolkit.agents.base_agents import (
    ActionPlanningAgent,
    KnowledgeAugmentedPromptAgent,
    EvaluationAgent,
    RoutingAgent,
)


DEFAULT_WORKFLOW_PROMPT = "Generate the full Email Router development plan."


def load_product_spec(path: str | Path) -> str:
    return Path(path).read_text(encoding="utf-8").strip()


def _offline_output() -> Dict[str, str]:
    return {
        "user_stories": (
            "As a Customer Support Representative, I want the Email Router system to automatically categorize incoming messages "
            "so that I can efficiently handle routine inquiries and focus on complex issues.\n\n"
            "As a Subject Matter Expert (SME), I want the Email Router system to intelligently route complex communications to me "
            "so that I can address inquiries requiring specialized expertise.\n\n"
            "As an IT Administrator, I want the Email Router system to provide a performance dashboard so that I can monitor "
            "system health and response metrics."
        ),
        "product_features": (
            "Feature Name: Email Ingestion System\n"
            "Description: Seamless integration with SMTP/IMAP/API for real-time email retrieval.\n"
            "Key Functionality: Connectors, metadata extraction, preprocessing.\n"
            "User Benefit: Faster, more reliable ingestion of inbound emails.\n\n"
            "Feature Name: Message Classification Module\n"
            "Description: LLM-based classification for intent and category.\n"
            "Key Functionality: Intent detection, confidence scoring.\n"
            "User Benefit: Accurate routing and automation decisions."
        ),
        "engineering_tasks": (
            "Task ID: 1\n"
            "Task Title: Implement email ingestion connectors\n"
            "Related User Story: US-1\n"
            "Description: Build SMTP/IMAP/API integration for inbound email retrieval.\n"
            "Acceptance Criteria: Emails retrieved, parsed, and stored with metadata.\n"
            "Estimated Effort: 8 hours\n"
            "Dependencies: None\n\n"
            "Task ID: 2\n"
            "Task Title: Build message classification service\n"
            "Related User Story: US-2\n"
            "Description: Implement LLM-based classification and confidence scoring.\n"
            "Acceptance Criteria: Accuracy thresholds met; confidence scores returned.\n"
            "Estimated Effort: 16 hours\n"
            "Dependencies: Task 1"
        ),
    }


def run_email_router_workflow(
    openai_api_key: str,
    product_spec: str,
    workflow_prompt: str = DEFAULT_WORKFLOW_PROMPT,
    offline: bool = False,
) -> Dict[str, str]:
    """Run the Email Router workflow and return structured output sections."""
    if offline:
        return _offline_output()

    knowledge_action_planning = (
        "Return EXACTLY the following three steps, one per line:\n"
        "STEP 1: Define user stories\n"
        "STEP 2: Define product features\n"
        "STEP 3: Define engineering tasks\n"
        "Do NOT add anything else. No explanation. Pure list."
    )

    action_planning_agent = ActionPlanningAgent(
        openai_api_key=openai_api_key,
        knowledge=knowledge_action_planning,
    )

    persona_product_manager = "You are a Product Manager, responsible for defining user stories."
    knowledge_product_manager = (
        "Write user stories using ONLY the Email Router product specification below.\n"
        "Output MUST contain MULTIPLE user stories, all following EXACTLY:\n"
        "As a [type of user], I want [action/feature] so that [benefit/value].\n\n"
        "=== PRODUCT SPEC ===\n"
        + product_spec
    )

    product_manager_knowledge_agent = KnowledgeAugmentedPromptAgent(
        openai_api_key=openai_api_key,
        persona=persona_product_manager,
        knowledge=knowledge_product_manager,
    )

    pm_eval = EvaluationAgent(
        openai_api_key=openai_api_key,
        persona="You are an evaluation agent that checks the answers of other worker agents",
        evaluation_criteria=(
            "The answer should be stories that follow the following structure: "
            "As a [type of user], I want [an action or feature] so that [benefit/value]."
        ),
        worker_agent=product_manager_knowledge_agent,
        max_interactions=5,
    )

    persona_program_manager = "You are a Program Manager who defines product features."
    knowledge_program_manager = (
        "Group user stories into MULTIPLE product features.\n"
        "Each feature MUST follow EXACTLY this block (repeat for each feature):\n"
        "Feature Name: <title>\n"
        "Description: <brief purpose>\n"
        "Key Functionality: <capabilities>\n"
        "User Benefit: <value created>\n\n"
        "Use ONLY the Email Router specification below.\n\n"
        "=== PRODUCT SPEC ===\n"
        + product_spec
    )

    program_manager_knowledge_agent = KnowledgeAugmentedPromptAgent(
        openai_api_key=openai_api_key,
        persona=persona_program_manager,
        knowledge=knowledge_program_manager,
    )

    persona_program_manager_eval = "You are an evaluation agent that checks product features."
    pgm_eval = EvaluationAgent(
        openai_api_key=openai_api_key,
        persona=persona_program_manager_eval,
        evaluation_criteria=(
            "The answer should be product features that follow the following structure: "
            "Feature Name: A clear, concise title that identifies the capability\n"
            "Description: A brief explanation of what the feature does and its purpose\n"
            "Key Functionality: The specific capabilities or actions the feature provides\n"
            "User Benefit: How this feature creates value for the user"
        ),
        worker_agent=program_manager_knowledge_agent,
        max_interactions=5,
    )

    persona_dev_engineer = "You are a Development Engineer responsible for detailed tasks."
    knowledge_dev_engineer = (
        "For the Email Router, produce MULTIPLE engineering tasks.\n"
        "Each task MUST follow EXACTLY this block (repeat for each task):\n"
        "Task ID: <unique id>\n"
        "Task Title: <brief work item>\n"
        "Related User Story: <story reference>\n"
        "Description: <technical explanation>\n"
        "Acceptance Criteria: <requirements>\n"
        "Estimated Effort: <estimate>\n"
        "Dependencies: <task dependencies>\n\n"
        "Use ONLY the Email Router specification below.\n\n"
        "=== PRODUCT SPEC ===\n"
        + product_spec
    )

    development_engineer_knowledge_agent = KnowledgeAugmentedPromptAgent(
        openai_api_key=openai_api_key,
        persona=persona_dev_engineer,
        knowledge=knowledge_dev_engineer,
    )

    persona_dev_engineer_eval = "You are an evaluation agent that checks engineering tasks."
    dev_eval = EvaluationAgent(
        openai_api_key=openai_api_key,
        persona=persona_dev_engineer_eval,
        evaluation_criteria=(
            "The answer should be tasks following this exact structure: "
            "Task ID: A unique identifier for tracking purposes\n"
            "Task Title: Brief description of the specific development work\n"
            "Related User Story: Reference to the parent user story\n"
            "Description: Detailed explanation of the technical work required\n"
            "Acceptance Criteria: Specific requirements that must be met for completion\n"
            "Estimated Effort: Time or complexity estimation\n"
            "Dependencies: Any tasks that must be completed first"
        ),
        worker_agent=development_engineer_knowledge_agent,
        max_interactions=5,
    )

    def pm_support(step: str) -> str:
        response = product_manager_knowledge_agent.respond(step)
        result = pm_eval.evaluate(step, response)
        return result["final_response"]

    def pgm_support(step: str) -> str:
        response = program_manager_knowledge_agent.respond(step)
        result = pgm_eval.evaluate(step, response)
        return result["final_response"]

    def dev_support(step: str) -> str:
        response = development_engineer_knowledge_agent.respond(step)
        result = dev_eval.evaluate(step, response)
        return result["final_response"]

    router = RoutingAgent(
        openai_api_key=openai_api_key,
        agents=[
            {
                "name": "Product Manager",
                "description": (
                    "Responsible for defining product personas and user stories only. "
                    "Does not define features or tasks. Does not group stories."
                ),
                "func": pm_support,
            },
            {
                "name": "Program Manager",
                "description": (
                    "Responsible for defining product features only based on user stories. "
                    "Does not write user stories or engineering tasks."
                ),
                "func": pgm_support,
            },
            {
                "name": "Development Engineer",
                "description": (
                    "Responsible for defining detailed engineering tasks only. "
                    "Does not write user stories or product features."
                ),
                "func": dev_support,
            },
        ],
    )

    steps = action_planning_agent.extract_steps_from_prompt(workflow_prompt)

    completed = []
    for step in steps:
        result = router.route(step)
        completed.append(result)

    stories = ""
    features = ""
    tasks = ""
    for step, result in zip(steps, completed):
        text = result
        sl = step.lower()
        if "user stories" in sl:
            stories = text
        elif "product features" in sl:
            features = text
        elif "engineering tasks" in sl:
            tasks = text

    return {
        "user_stories": stories,
        "product_features": features,
        "engineering_tasks": tasks,
    }


def format_text_output(sections: Dict[str, str]) -> str:
    return (
        "# User Stories\n"
        f"{sections['user_stories']}\n\n"
        "# Product Features\n"
        f"{sections['product_features']}\n\n"
        "# Engineering Tasks\n"
        f"{sections['engineering_tasks']}\n"
    )


def format_json_output(sections: Dict[str, str]) -> str:
    return json.dumps(sections, indent=2, ensure_ascii=False)
