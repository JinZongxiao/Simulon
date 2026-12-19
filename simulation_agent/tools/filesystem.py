"""Filesystem inspection tools (read-only)."""
from __future__ import annotations

import fnmatch
import json
from pathlib import Path

from .permissions import RiskLevel
from .registry import ToolContext, ToolSpec, ToolRegistry


def _read_file(args: dict, ctx: ToolContext) -> str:
    path = Path(args["path"])
    if not path.is_absolute():
        path = Path(ctx.simulon_root) / path
    if not path.exists():
        return f"[File not found: {path}]"
    try:
        text = path.read_text(errors="replace")
        limit = int(args.get("limit", 4000))
        if len(text) > limit:
            text = text[:limit] + f"\n... [truncated, {len(text)} total chars]"
        return text
    except Exception as exc:
        return f"[Error reading {path}: {exc}]"


def _list_dir(args: dict, ctx: ToolContext) -> list:
    path = Path(args.get("path", "."))
    if not path.is_absolute():
        path = Path(ctx.simulon_root) / path
    if not path.exists():
        return [f"[Directory not found: {path}]"]
    entries = []
    for p in sorted(path.iterdir()):
        kind = "dir" if p.is_dir() else "file"
        size = p.stat().st_size if p.is_file() else 0
        entries.append({"name": p.name, "type": kind, "size": size})
    return entries


def _glob_files(args: dict, ctx: ToolContext) -> list:
    base = Path(args.get("base", "."))
    if not base.is_absolute():
        base = Path(ctx.simulon_root) / base
    pattern = args.get("pattern", "**/*")
    matches = [str(p.relative_to(base)) for p in base.glob(pattern) if p.is_file()]
    limit = int(args.get("limit", 100))
    return matches[:limit]


def _search_text(args: dict, ctx: ToolContext) -> list:
    path = Path(args.get("path", "."))
    if not path.is_absolute():
        path = Path(ctx.simulon_root) / path
    query = args.get("query", "")
    if not query:
        return []
    results = []
    files = [path] if path.is_file() else list(path.rglob("*.py")) + list(path.rglob("*.json")) + list(path.rglob("*.csv"))
    for f in files[:50]:
        try:
            for i, line in enumerate(f.read_text(errors="replace").splitlines(), 1):
                if query.lower() in line.lower():
                    results.append({"file": str(f), "line": i, "text": line.strip()})
                    if len(results) >= 50:
                        return results
        except Exception:
            pass
    return results


def _inspect_json(args: dict, ctx: ToolContext) -> dict | str:
    path = Path(args["path"])
    if not path.is_absolute():
        path = Path(ctx.simulon_root) / path
    if not path.exists():
        return f"[File not found: {path}]"
    try:
        data = json.loads(path.read_text())
        keys = args.get("keys")
        if keys and isinstance(data, dict):
            return {k: data.get(k) for k in (keys if isinstance(keys, list) else [keys])}
        return data
    except Exception as exc:
        return f"[JSON parse error: {exc}]"


def build_filesystem_tools(registry: ToolRegistry) -> None:
    registry.register(ToolSpec(
        name="read_file",
        description="Read the contents of a file. Paths relative to simulon root.",
        parameters={
            "type": "object",
            "properties": {
                "path": {"type": "string"},
                "limit": {"type": "integer", "description": "Max characters to return", "default": 4000},
            },
            "required": ["path"],
        },
        handler=_read_file,
    ))

    registry.register(ToolSpec(
        name="list_dir",
        description="List files and directories in a path.",
        parameters={
            "type": "object",
            "properties": {"path": {"type": "string", "default": "."}},
            "required": [],
        },
        handler=_list_dir,
    ))

    registry.register(ToolSpec(
        name="glob_files",
        description="Find files matching a glob pattern.",
        parameters={
            "type": "object",
            "properties": {
                "base": {"type": "string", "default": "."},
                "pattern": {"type": "string", "description": "Glob pattern, e.g. run_output/**/*.csv"},
                "limit": {"type": "integer", "default": 100},
            },
            "required": ["pattern"],
        },
        handler=_glob_files,
    ))

    registry.register(ToolSpec(
        name="search_text",
        description="Search for text in files.",
        parameters={
            "type": "object",
            "properties": {
                "path": {"type": "string"},
                "query": {"type": "string"},
            },
            "required": ["path", "query"],
        },
        handler=_search_text,
    ))

    registry.register(ToolSpec(
        name="inspect_json",
        description="Read a JSON file and optionally extract specific keys.",
        parameters={
            "type": "object",
            "properties": {
                "path": {"type": "string"},
                "keys": {
                    "description": "Key or list of keys to extract",
                    "oneOf": [{"type": "string"}, {"type": "array", "items": {"type": "string"}}],
                },
            },
            "required": ["path"],
        },
        handler=_inspect_json,
    ))
