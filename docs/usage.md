# Usage

## CLI Examples

### Offline demo (deterministic)

```bash
uv run agentic-toolkit workflow run --offline --format json
```

### Live run (requires LLM credentials)

```bash
export OPENAI_API_KEY="your-key"
uv run agentic-toolkit workflow run --format json --out examples/outputs/email_router_live.json
```

### Print workflow steps

```bash
uv run agentic-toolkit workflow plan
```

## Sample Output (excerpt)

```json
{
  "user_stories": "As a Customer Support Representative, I want...",
  "product_features": "Feature Name: Email Ingestion System...",
  "engineering_tasks": "Task ID: 1\nTask Title: Set up Email Ingestion System..."
}
```
