from agentic_toolkit.workflow.email_router import run_email_router_workflow


def test_offline_workflow_contains_sections():
    sections = run_email_router_workflow(
        openai_api_key="",
        product_spec="stub",
        offline=True,
    )

    assert "user_stories" in sections
    assert "product_features" in sections
    assert "engineering_tasks" in sections
    assert "As a" in sections["user_stories"]
    assert "Feature Name:" in sections["product_features"]
    assert "Task ID:" in sections["engineering_tasks"]
