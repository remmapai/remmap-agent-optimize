"""Zero-dependency stdio MCP server for remmap-agent-optimize."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

from . import __version__
from .engine import scan_path
from .scanner_mcp import _extract_tools_from_json
from .tokens import estimate_tokens, estimate_tool_tokens

PROTOCOL_VERSION = "2024-11-05"

MCP_TOOLS: list[dict[str, Any]] = [
    {
        "name": "scan_agent_optimization",
        "description": (
            "Audit a local file or repository for AI agent optimization and health issues "
            "(MCP token bloat, prompt efficiency, cache/model-tier cost, and loop guardrails)."
        ),
        "inputSchema": {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "path": {
                    "type": "string",
                    "description": "Local file or directory path to audit.",
                    "maxLength": 1024,
                },
                "severity_filter": {
                    "type": "string",
                    "enum": ["all", "high", "medium", "low"],
                    "description": "Optional minimum severity filter.",
                },
            },
            "required": ["path"],
        },
    },
    {
        "name": "estimate_schema_tokens",
        "description": (
            "Estimate exact token overhead, byte size, nesting depth, and per-tool token "
            "breakdown for an MCP tools/list, OpenAI function-calling, or Anthropic tool JSON schema."
        ),
        "inputSchema": {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "schema_json": {
                    "type": "string",
                    "description": "Raw JSON string of an MCP tools/list or tool schema array.",
                    "maxLength": 500000,
                },
                "file_path": {
                    "type": "string",
                    "description": "Optional local path to a JSON schema file (used if schema_json is omitted).",
                    "maxLength": 1024,
                },
            },
        },
    },
]


def _handle_scan_agent_optimization(args: dict[str, Any]) -> dict[str, Any]:
    target = args.get("path")
    if not isinstance(target, str) or not target.strip():
        raise ValueError("'path' must be a non-empty string.")
    result = scan_path(target)
    data = result.to_dict()
    sev = args.get("severity_filter", "all")
    if sev in ("high", "medium", "low"):
        order = {"low": 1, "medium": 2, "high": 3}
        min_v = order[sev]
        data["findings"] = [
            f for f in data["findings"] if order.get(f["severity"], 0) >= min_v
        ]
    return data


def _handle_estimate_schema_tokens(args: dict[str, Any]) -> dict[str, Any]:
    raw_json = args.get("schema_json")
    file_path = args.get("file_path")
    filename = "inline.json"
    if isinstance(raw_json, str) and raw_json.strip():
        text = raw_json
    elif isinstance(file_path, str) and file_path.strip():
        p = Path(file_path).resolve()
        if not p.is_file():
            raise FileNotFoundError(f"Schema file not found: {file_path}")
        text = p.read_text(encoding="utf-8", errors="replace")
        filename = p.name
    else:
        raise ValueError("Provide either 'schema_json' or 'file_path'.")

    data = json.loads(text)
    fmt, tools, server_count = _extract_tools_from_json(data, filename)
    per_tool = [estimate_tool_tokens(t["raw"]) for t in tools]
    per_tool.sort(key=lambda x: x["tokens"], reverse=True)
    total_tokens = sum(t["tokens"] for t in per_tool) if per_tool else estimate_tokens(text)
    return {
        "format": fmt or "raw-json",
        "tool_count": len(tools),
        "mcp_server_count": server_count,
        "total_tokens": total_tokens,
        "total_bytes": len(text.encode("utf-8")),
        "total_chars": len(text),
        "max_schema_depth": max((t["depth"] for t in per_tool), default=0),
        "per_tool": per_tool,
    }


def handle_jsonrpc_message(msg: dict[str, Any]) -> dict[str, Any] | None:
    """Process one JSON-RPC 2.0 MCP message and return response dict (or None for notifications)."""
    method = msg.get("method")
    req_id = msg.get("id")
    params = msg.get("params") if isinstance(msg.get("params"), dict) else {}

    if req_id is None and method == "notifications/initialized":
        return None

    if method == "initialize":
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "protocolVersion": PROTOCOL_VERSION,
                "capabilities": {"tools": {}},
                "serverInfo": {
                    "name": "remmap-agent-optimize",
                    "version": __version__,
                },
            },
        }

    if method == "ping":
        return {"jsonrpc": "2.0", "id": req_id, "result": {}}

    if method == "tools/list":
        return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": MCP_TOOLS}}

    if method == "tools/call":
        tname = params.get("name")
        targs = params.get("arguments") if isinstance(params.get("arguments"), dict) else {}
        try:
            if tname == "scan_agent_optimization":
                payload = _handle_scan_agent_optimization(targs)
            elif tname == "estimate_schema_tokens":
                payload = _handle_estimate_schema_tokens(targs)
            else:
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {"code": -32601, "message": f"Unknown tool: {tname}"},
                }
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": [
                        {"type": "text", "text": json.dumps(payload, indent=2, ensure_ascii=False)}
                    ],
                    "isError": False,
                },
            }
        except Exception as exc:
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": [{"type": "text", "text": json.dumps({"error": str(exc)})}],
                    "isError": True,
                },
            }

    if req_id is None:
        return None

    return {
        "jsonrpc": "2.0",
        "id": req_id,
        "error": {"code": -32601, "message": f"Method not found: {method}"},
    }


def run_stdio_server() -> int:
    """Run newline-delimited JSON-RPC 2.0 MCP server over stdin/stdout."""
    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except json.JSONDecodeError as exc:
            err = {
                "jsonrpc": "2.0",
                "id": None,
                "error": {"code": -32700, "message": f"Parse error: {exc}"},
            }
            sys.stdout.write(json.dumps(err) + "\n")
            sys.stdout.flush()
            continue

        if not isinstance(msg, dict):
            continue
        resp = handle_jsonrpc_message(msg)
        if resp is not None:
            sys.stdout.write(json.dumps(resp, ensure_ascii=False) + "\n")
            sys.stdout.flush()
    return 0
