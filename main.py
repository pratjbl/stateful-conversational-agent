"""Project C — Stateful Multi-Turn Agent Framework.

CLI chat loop entrypoint. Delegates to `stateful_agent.StatefulAgent`.

Usage:
    python main.py --session demo-user --backend sqlite
"""
from __future__ import annotations

import argparse
import logging
import sys

from stateful_agent import AgentConfig, StatefulAgent

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Stateful Multi-Turn Agent")
    ap.add_argument("--session", default="default", help="Session id (persists across runs).")
    ap.add_argument("--backend", default="sqlite", choices=["sqlite", "redis"])
    ap.add_argument("--db", default="agent_state.db", help="SQLite path or Redis URL.")
    ap.add_argument("--summary-token-budget", type=int, default=600)
    ap.add_argument("--mock", action="store_true")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    cfg = AgentConfig(
        session_id=args.session,
        backend=args.backend,
        db_uri=args.db,
        summary_token_budget=args.summary_token_budget,
        force_mock=args.mock,
    )
    agent = StatefulAgent(cfg)
    print(f"[stateful-agent] session={args.session} backend={args.backend}. Type /quit to exit, /stats for retention.")
    try:
        while True:
            try:
                user = input("you> ").strip()
            except EOFError:
                break
            if not user:
                continue
            if user in {"/quit", "/exit"}:
                break
            if user == "/stats":
                stats = agent.retention_stats()
                print(f"[retention] {stats}")
                continue
            if user == "/reset":
                agent.reset()
                print("[reset] history cleared for this session.")
                continue
            reply = agent.chat(user)
            print(f"bot> {reply}")
    finally:
        agent.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
