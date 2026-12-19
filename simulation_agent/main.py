"""Simulon CLI entry point."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path


def _setup_wizard() -> "SimulonConfig":
    """Interactive first-run configuration wizard."""
    from .config import SimulonConfig
    print("\n  Welcome to Simulon! Let's set up your LLM API.\n")
    api_base = input("  API base URL (default: https://api.deepseek.com/v1): ").strip()
    if not api_base:
        api_base = "https://api.deepseek.com/v1"
    api_key = input("  API key: ").strip()
    model = input("  Model (default: deepseek-chat): ").strip()
    if not model:
        model = "deepseek-chat"
    cfg = SimulonConfig(api_key=api_key, api_base=api_base, model=model)
    cfg.save()
    print(f"\n  Config saved to ~/.simulon/config.json\n")
    return cfg


def _run_once(config, message: str) -> None:
    """Non-interactive single-turn agent run, printing events to stdout."""
    from .agent.core import SimulationAgent
    from .agent.events import AgentEvent
    from .memory.schemas import SessionMemo

    agent = SimulationAgent(config)
    session = agent.memory.new_session(goal=message)

    for event in agent.run(message, session=session):
        if event.type == "thinking":
            print(f"\033[2m[thinking] {event.text}\033[0m", end="", flush=True)
        elif event.type == "text":
            print(event.text, end="", flush=True)
        elif event.type == "tool_call":
            print(f"\n\033[34m[tool] → {event.text}\033[0m")
        elif event.type == "tool_result":
            status = "✓" if event.data.get("success") else "✗"
            print(f"\033[32m[{status}] {event.text} returned\033[0m")
        elif event.type == "verify":
            icon = "✓ PASS" if event.data.get("passed") else "✗ FAIL"
            print(f"\n\033[1m[VERIFY] {icon}: {event.text}\033[0m")
        elif event.type == "plan":
            print(f"\n\033[33m[plan]\033[0m\n{event.text}")
        elif event.type == "error":
            print(f"\n\033[31m[ERROR] {event.text}\033[0m")
        elif event.type == "memory":
            print(f"\033[35m[mem] {event.text}\033[0m")
        elif event.type == "info":
            print(f"\033[33m[info] {event.text}\033[0m")
        elif event.type == "done":
            print("\n\033[32m[done]\033[0m")


def _cmd_verify(config, args) -> None:
    """CLI: simulon verify <workflow> <run_dir>"""
    import json
    from .tools import build_default_registry, ToolContext
    registry = build_default_registry()
    ctx = ToolContext(simulon_root=config.simulon_root, memory_dir=config.memory_dir)
    result = registry.execute("verify_simulation", {"workflow": args.workflow, "run_dir": args.run_dir}, ctx)
    print(result.to_message_content())


def _cmd_memory(config, args) -> None:
    """CLI: simulon memory [runs|lessons|sessions]"""
    from .memory import MemoryStore
    store = MemoryStore(config.memory_dir)
    kind = getattr(args, "kind", "runs")
    if kind == "runs":
        records = store.list_runs(limit=20)
        if not records:
            print("No runs recorded.")
        for r in records:
            status = "PASS" if r.passed else "FAIL"
            print(f"[{r.run_id}] {r.workflow:10} {r.timestamp[:19]}  {status}  {r.run_dir}")
    elif kind == "lessons":
        records = store.list_lessons(limit=20)
        if not records:
            print("No lessons recorded.")
        for l in records:
            print(f"[{l.lesson_id}] {l.timestamp[:19]}  {l.error_type}")
            print(f"  {l.avoid_strategy[:120]}")
    elif kind == "sessions":
        records = store.list_sessions(limit=20)
        if not records:
            print("No sessions recorded.")
        for s in records:
            print(f"[{s.session_id}] {s.created_at[:19]}  {s.goal[:60]}")


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="simulon",
        description="Simulon — LLM-driven molecular dynamics simulation agent",
    )
    parser.add_argument("--once", metavar="MESSAGE", help="Run a single query non-interactively and exit")
    parser.add_argument("--config", action="store_true", help="Show current configuration")
    parser.add_argument("--setup", action="store_true", help="Re-run the setup wizard")

    subparsers = parser.add_subparsers(dest="command")

    # simulon verify <workflow> <run_dir>
    verify_p = subparsers.add_parser("verify", help="Verify a simulation run directory")
    verify_p.add_argument("workflow", choices=["tensile", "crack", "indent"])
    verify_p.add_argument("run_dir")

    # simulon memory <kind>
    memory_p = subparsers.add_parser("memory", help="Query memory records")
    memory_p.add_argument("kind", choices=["runs", "lessons", "sessions"], default="runs", nargs="?")

    args = parser.parse_args()

    from .config import SimulonConfig
    config = SimulonConfig.load()

    if args.config:
        print(f"model:    {config.model}")
        print(f"api_base: {config.api_base}")
        print(f"key:      {'set' if config.api_key else 'NOT SET'}")
        print(f"root:     {config.simulon_root}")
        return

    if args.setup or (not args.command and not args.once and not config.is_configured()):
        config = _setup_wizard()

    if not config.is_configured():
        print("API key not configured. Run: simulon --setup")
        sys.exit(1)

    if args.command == "verify":
        _cmd_verify(config, args)
        return

    if args.command == "memory":
        _cmd_memory(config, args)
        return

    if args.once:
        _run_once(config, args.once)
        return

    # Default: launch TUI
    try:
        from .tui.app import SimulonApp
    except ImportError as exc:
        print("Textual TUI dependencies are missing.")
        print("Install them in the agent environment, for example: pip install textual rich")
        print("You can still run non-interactive mode with: simulon --once \"your task\"")
        print(f"Import error: {exc}")
        sys.exit(1)
    app = SimulonApp(config)
    app.run()


if __name__ == "__main__":
    main()
