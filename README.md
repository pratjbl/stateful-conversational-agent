# Project C — Stateful Multi-Turn Agent Framework

A conversational agent that holds context across 15–20+ turns via a rolling
LangChain summary buffer, with durable session persistence (SQLite or
Redis) and a per-turn Context Retention Score logger.

## Layout

```
Stateful Conversational Agent/
├── main.py             # CLI chat loop
├── stateful_agent.py   # Memory, persistence, retention logger
├── requirements.txt
└── mock_data/
    └── sample_dialogue.txt
```

## Quick start

```bash
cd "Stateful Conversational Agent"
pip install -r requirements.txt
export OPENAI_API_KEY=sk-...               # optional; mock backend works without
python main.py --session demo-user --backend sqlite
```

In-session commands:

| Command | Effect |
|---------|--------|
| `/stats` | Print Context Retention Score summary. |
| `/reset` | Clear durable history for this session. |
| `/quit` | Exit. |

Restart `main.py` with the same `--session` to verify the agent remembers
prior turns.

## Components

### Memory (`ConversationSummaryBufferMemory`)
Recent turns are kept verbatim until a token budget is exceeded
(`--summary-token-budget`, default 600); older turns are folded into a
rolling summary. The agent uses LangChain when installed and falls back to
an in-process implementation otherwise.

### Persistence (`SessionStore`)
- **SQLite** (default): `agent_state.db` with `turns` and `summaries` tables.
- **Redis**: pass `--backend redis --db redis://localhost:6379/0`.

Sessions are keyed by `--session`, so the same process can serve multiple
users and survive restarts.

### Context Retention Score
For every turn the `RetentionLogger` records:

- `summary_tokens` — tokens injected from the rolling summary
- `recent_tokens` — tokens injected from the verbatim recent buffer
- `total_history_tokens` — tokens of full durable history
- `retention_score = (summary + recent) / total_history`, clipped to 1.0

Use `/stats` (or call `agent.retention_stats()`) to retrieve the running
average — useful for monitoring how much earlier-session signal still
reaches the prompt.

## Configuration knobs

| Flag | Default | Purpose |
|------|---------|---------|
| `--session` | `default` | Session identity for persistence. |
| `--backend` | `sqlite` | `sqlite` or `redis`. |
| `--db` | `agent_state.db` | SQLite path or Redis URL. |
| `--summary-token-budget` | `600` | Buffer before summarization. |
| `--mock` | off | Skip OpenAI/LangChain; use deterministic stub. |
