import json
import subprocess


def test_cli_workflow_run_offline_json():
    result = subprocess.run(
        [
            "uv",
            "run",
            "agentic-toolkit",
            "workflow",
            "run",
            "--offline",
            "--format",
            "json",
            "--spec",
            "examples/specs/Product-Spec-Email-Router.txt",
        ],
        check=True,
        capture_output=True,
        text=True,
    )

    payload = json.loads(result.stdout)
    assert "user_stories" in payload
    assert "product_features" in payload
    assert "engineering_tasks" in payload
