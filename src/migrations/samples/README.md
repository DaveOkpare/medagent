# Sample generated chat sessions

Illustrative fixtures for the two input shapes `migrate_chat_sessions` accepts.
They are **not** loaded by default (the loader reads `data/chat_sessions/`); they
document the expected format and back the loader's tests. Point the loader at
them explicitly with:

```bash
CHAT_SESSIONS_DIR=migrations/samples uv run python -m migrations.migrate_chat_sessions
```

- `example_shape.json` — the engine-output shape (`turns`, `role`, `thought`,
  structured `tool_calls`), plus a `tool_result` to exercise `chat_tool_result`.
- `historical_shape.json` — the codebase `HistoricalChatSession` shape
  (`dialogue_trajectory`, `speaker`, `CoT`, `executed_tool`).
