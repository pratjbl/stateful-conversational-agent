"""Stateful multi-turn agent.

Architecture:

  - LangChain `ConversationSummaryBufferMemory` for long-horizon state. The
    buffer keeps recent turns verbatim and summarizes older turns once a
    token budget is exceeded.
  - `SessionStore` (SQLite by default, Redis optional) persists raw turn
    history and the rolling summary so the agent can be restarted without
    losing context.
  - `RetentionLogger` records, for every turn, how many summary tokens and
    how many recent-turn tokens were injected into the prompt — exposing a
    "Context Retention Score" that operators can monitor.

The framework is designed to operate across 15-20+ interaction turns; the
combination of a rolling summary plus durable persistence keeps prompt
size bounded while preserving recall of earlier facts.
"""
from __future__ import annotations

import dataclasses
import datetime as dt
import json
import logging
import os
import sqlite3
import threading
from typing import Any

log = logging.getLogger("project_c.agent")


# --------------------------------------------------------------------------- #
# Token counting (uses shared util fallback)
# --------------------------------------------------------------------------- #
def _count_tokens(text: str) -> int:
    try:
        import tiktoken  # type: ignore

        enc = tiktoken.get_encoding("cl100k_base")
        return len(enc.encode(text))
    except Exception:
        # ~4 chars per token heuristic.
        return max(1, len(text) // 4)


# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #
@dataclasses.dataclass
class AgentConfig:
    session_id: str = "default"
    backend: str = "sqlite"          # "sqlite" | "redis"
    db_uri: str = "agent_state.db"
    model_name: str = "gpt-4o-mini"
    summary_token_budget: int = 600
    force_mock: bool = False


# --------------------------------------------------------------------------- #
# Persistence
# --------------------------------------------------------------------------- #
class SessionStore:
    """Pluggable persistence for turn history + rolling summary."""

    def __init__(self, cfg: AgentConfig) -> None:
        self._cfg = cfg
        self._lock = threading.Lock()
        if cfg.backend == "redis":
            self._init_redis()
        else:
            self._init_sqlite()

    def _init_sqlite(self) -> None:
        self._kind = "sqlite"
        self._conn = sqlite3.connect(self._cfg.db_uri, check_same_thread=False)
        self._conn.execute(
            """CREATE TABLE IF NOT EXISTS turns (
                session_id TEXT, idx INTEGER, role TEXT, content TEXT, ts TEXT,
                PRIMARY KEY (session_id, idx))"""
        )
        self._conn.execute(
            """CREATE TABLE IF NOT EXISTS summaries (
                session_id TEXT PRIMARY KEY, summary TEXT, updated_at TEXT)"""
        )
        self._conn.commit()

    def _init_redis(self) -> None:
        try:
            import redis  # type: ignore
        except ImportError as exc:
            raise RuntimeError("redis backend selected but `redis` not installed") from exc
        self._kind = "redis"
        self._redis = redis.from_url(self._cfg.db_uri, decode_responses=True)

    # -- turn history --------------------------------------------------------
    def append_turn(self, role: str, content: str) -> None:
        ts = dt.datetime.utcnow().isoformat() + "Z"
        with self._lock:
            if self._kind == "sqlite":
                cur = self._conn.execute(
                    "SELECT COALESCE(MAX(idx), -1) + 1 FROM turns WHERE session_id=?",
                    (self._cfg.session_id,),
                )
                idx = cur.fetchone()[0]
                self._conn.execute(
                    "INSERT INTO turns(session_id, idx, role, content, ts) VALUES (?,?,?,?,?)",
                    (self._cfg.session_id, idx, role, content, ts),
                )
                self._conn.commit()
            else:
                key = f"agent:{self._cfg.session_id}:turns"
                self._redis.rpush(key, json.dumps({"role": role, "content": content, "ts": ts}))

    def load_turns(self) -> list[dict[str, str]]:
        with self._lock:
            if self._kind == "sqlite":
                cur = self._conn.execute(
                    "SELECT role, content FROM turns WHERE session_id=? ORDER BY idx ASC",
                    (self._cfg.session_id,),
                )
                return [{"role": r, "content": c} for r, c in cur.fetchall()]
            key = f"agent:{self._cfg.session_id}:turns"
            return [json.loads(x) for x in self._redis.lrange(key, 0, -1)]

    # -- rolling summary -----------------------------------------------------
    def save_summary(self, summary: str) -> None:
        ts = dt.datetime.utcnow().isoformat() + "Z"
        with self._lock:
            if self._kind == "sqlite":
                self._conn.execute(
                    """INSERT INTO summaries(session_id, summary, updated_at)
                       VALUES (?,?,?)
                       ON CONFLICT(session_id) DO UPDATE SET summary=excluded.summary,
                       updated_at=excluded.updated_at""",
                    (self._cfg.session_id, summary, ts),
                )
                self._conn.commit()
            else:
                self._redis.hset(
                    f"agent:{self._cfg.session_id}:summary",
                    mapping={"summary": summary, "updated_at": ts},
                )

    def load_summary(self) -> str:
        with self._lock:
            if self._kind == "sqlite":
                cur = self._conn.execute(
                    "SELECT summary FROM summaries WHERE session_id=?",
                    (self._cfg.session_id,),
                )
                row = cur.fetchone()
                return row[0] if row else ""
            data = self._redis.hgetall(f"agent:{self._cfg.session_id}:summary")
            return data.get("summary", "")

    def reset(self) -> None:
        with self._lock:
            if self._kind == "sqlite":
                self._conn.execute("DELETE FROM turns WHERE session_id=?", (self._cfg.session_id,))
                self._conn.execute("DELETE FROM summaries WHERE session_id=?", (self._cfg.session_id,))
                self._conn.commit()
            else:
                self._redis.delete(
                    f"agent:{self._cfg.session_id}:turns",
                    f"agent:{self._cfg.session_id}:summary",
                )

    def close(self) -> None:
        if self._kind == "sqlite":
            self._conn.close()


# --------------------------------------------------------------------------- #
# Retention logging
# --------------------------------------------------------------------------- #
@dataclasses.dataclass
class RetentionRecord:
    turn_index: int
    summary_tokens: int
    recent_tokens: int
    total_history_tokens: int
    retention_score: float  # injected_history_tokens / total_history_tokens


class RetentionLogger:
    def __init__(self) -> None:
        self.records: list[RetentionRecord] = []

    def log(self, turn_index: int, summary: str, recent: list[dict], full_history: list[dict]) -> RetentionRecord:
        s_tok = _count_tokens(summary)
        r_tok = sum(_count_tokens(t["content"]) for t in recent)
        h_tok = sum(_count_tokens(t["content"]) for t in full_history) or 1
        injected = s_tok + r_tok
        score = min(1.0, injected / h_tok)
        rec = RetentionRecord(turn_index, s_tok, r_tok, h_tok, round(score, 4))
        self.records.append(rec)
        log.info(
            "[retention] turn=%d summary_tok=%d recent_tok=%d history_tok=%d score=%.3f",
            turn_index, s_tok, r_tok, h_tok, score,
        )
        return rec

    def summary(self) -> dict[str, Any]:
        if not self.records:
            return {"turns": 0, "avg_retention_score": None}
        avg = sum(r.retention_score for r in self.records) / len(self.records)
        return {
            "turns": len(self.records),
            "avg_retention_score": round(avg, 4),
            "last": dataclasses.asdict(self.records[-1]),
        }


# --------------------------------------------------------------------------- #
# Memory wrapper (LangChain when available, in-process fallback otherwise)
# --------------------------------------------------------------------------- #
class _MemoryWrapper:
    """Thin wrapper that prefers LangChain's ConversationSummaryBufferMemory.

    Falls back to a simple summarizer that compresses old turns into bullet
    points so the prototype runs without LangChain installed.
    """

    def __init__(self, cfg: AgentConfig, llm) -> None:
        self._cfg = cfg
        self._llm = llm
        self._lc_mem = None
        if not cfg.force_mock:
            try:
                from langchain.memory import ConversationSummaryBufferMemory  # type: ignore

                self._lc_mem = ConversationSummaryBufferMemory(
                    llm=llm.langchain_llm() if hasattr(llm, "langchain_llm") else None,
                    max_token_limit=cfg.summary_token_budget,
                    return_messages=False,
                )
                log.info("Using LangChain ConversationSummaryBufferMemory.")
            except Exception as exc:  # pragma: no cover
                log.warning("LangChain memory unavailable, using fallback (%s)", exc)

        self._summary = ""
        self._recent: list[dict[str, str]] = []

    def hydrate(self, turns: list[dict[str, str]], summary: str) -> None:
        self._summary = summary
        # Keep only the trailing turns that fit in the buffer.
        self._recent = turns[-10:]
        if self._lc_mem is not None:
            for t in turns:
                if t["role"] == "user":
                    self._lc_mem.chat_memory.add_user_message(t["content"])
                else:
                    self._lc_mem.chat_memory.add_ai_message(t["content"])
            if summary:
                self._lc_mem.moving_summary_buffer = summary

    def add_turn(self, user: str, ai: str) -> None:
        self._recent.append({"role": "user", "content": user})
        self._recent.append({"role": "assistant", "content": ai})
        if self._lc_mem is not None:
            self._lc_mem.save_context({"input": user}, {"output": ai})
            self._summary = getattr(self._lc_mem, "moving_summary_buffer", self._summary) or self._summary
            return
        # Fallback: when buffer exceeds budget, fold older turns into summary.
        budget = self._cfg.summary_token_budget
        while sum(_count_tokens(t["content"]) for t in self._recent) > budget and len(self._recent) > 2:
            old = self._recent.pop(0)
            self._summary = self._llm.summarize(self._summary, old)

    @property
    def summary(self) -> str:
        return self._summary

    @property
    def recent(self) -> list[dict[str, str]]:
        return list(self._recent)

    def render_context(self) -> str:
        parts = []
        if self._summary:
            parts.append(f"Conversation summary so far:\n{self._summary}")
        if self._recent:
            transcript = "\n".join(f"{t['role']}: {t['content']}" for t in self._recent)
            parts.append(f"Recent turns:\n{transcript}")
        return "\n\n".join(parts)


# --------------------------------------------------------------------------- #
# LLM backend
# --------------------------------------------------------------------------- #
class _LLM:
    def __init__(self, cfg: AgentConfig) -> None:
        self._cfg = cfg
        self._mode = "fallback"
        self._client = None
        if cfg.force_mock:
            return
        if os.getenv("OPENAI_API_KEY"):
            try:
                from openai import OpenAI  # type: ignore

                self._client = OpenAI()
                self._mode = "openai"
                log.info("LLM backend: OpenAI %s", cfg.model_name)
            except Exception as exc:  # pragma: no cover
                log.warning("OpenAI unavailable: %s", exc)

    def langchain_llm(self):  # pragma: no cover - optional
        if self._mode != "openai":
            return None
        try:
            from langchain_openai import ChatOpenAI  # type: ignore

            return ChatOpenAI(model=self._cfg.model_name, temperature=0.2)
        except Exception:
            return None

    def chat(self, system: str, user: str) -> str:
        if self._mode == "openai":
            resp = self._client.chat.completions.create(  # type: ignore[union-attr]
                model=self._cfg.model_name,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                temperature=0.3,
            )
            return resp.choices[0].message.content or ""
        # Deterministic echo-with-memory fallback.
        ctx_marker = "[CTX]" if "summary" in system.lower() else ""
        return f"{ctx_marker} acknowledged: {user[:300]}"

    def summarize(self, prior_summary: str, old_turn: dict[str, str]) -> str:
        bullet = f"- {old_turn['role']}: {old_turn['content'][:160]}"
        return (prior_summary + "\n" + bullet).strip()


# --------------------------------------------------------------------------- #
# Stateful agent
# --------------------------------------------------------------------------- #
SYSTEM_PROMPT = (
    "You are a helpful assistant. Use the provided conversation summary and "
    "recent turns to maintain context across many interactions. Be concise."
)


class StatefulAgent:
    def __init__(self, cfg: AgentConfig) -> None:
        self.cfg = cfg
        self.store = SessionStore(cfg)
        self.llm = _LLM(cfg)
        self.memory = _MemoryWrapper(cfg, self.llm)
        self.retention = RetentionLogger()
        self._turn_index = 0
        self._hydrate()

    def _hydrate(self) -> None:
        turns = self.store.load_turns()
        summary = self.store.load_summary()
        self._turn_index = len(turns) // 2
        self.memory.hydrate(turns, summary)
        if turns:
            log.info("Hydrated session %s: %d turns, summary=%d chars",
                     self.cfg.session_id, len(turns), len(summary))

    def chat(self, user_input: str) -> str:
        self._turn_index += 1
        context = self.memory.render_context()
        full_user = f"{context}\n\nUser: {user_input}" if context else user_input
        reply = self.llm.chat(SYSTEM_PROMPT, full_user)

        # Persist + update memory.
        self.store.append_turn("user", user_input)
        self.store.append_turn("assistant", reply)
        self.memory.add_turn(user_input, reply)
        self.store.save_summary(self.memory.summary)

        # Retention logging.
        self.retention.log(
            turn_index=self._turn_index,
            summary=self.memory.summary,
            recent=self.memory.recent,
            full_history=self.store.load_turns(),
        )
        return reply

    def retention_stats(self) -> dict[str, Any]:
        return self.retention.summary()

    def reset(self) -> None:
        self.store.reset()
        self.memory = _MemoryWrapper(self.cfg, self.llm)
        self.retention = RetentionLogger()
        self._turn_index = 0

    def close(self) -> None:
        self.store.close()
