"""Command-line interface for remmap-agent-optimize."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from . import __version__
from .engine import scan_path
from .formatters import format_json, format_markdown, format_sarif, format_text
from .mcp_server import run_stdio_server
from .models import SEVERITY_ORDER
from .rules import list_rules


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="remmap-agent-optimize",
        description=(
            "Zero-dependency offline AI agent optimization and health auditor: "
            "MCP tool-schema token bloat, prompt efficiency, cache/model-tier cost, "
            "and runtime loop guardrails."
        ),
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
    )

    sub = parser.add_subparsers(dest="command")

    scan_p = sub.add_parser("scan", help="Audit a file or directory for agent optimization & health")
    scan_p.add_argument("path", help="File or directory path to audit")
    scan_p.add_argument(
        "--format",
        choices=("text", "json", "markdown", "sarif"),
        default="text",
        help="Output format (default: text)",
    )
    scan_p.add_argument(
        "--fail-on",
        choices=("high", "medium", "low", "never"),
        default="high",
        help="Exit non-zero when findings at or above this severity exist (default: high)",
    )
    scan_p.add_argument(
        "--output",
        "-o",
        default="",
        help="Optional file path to write the formatted report",
    )

    sub.add_parser("mcp", help="Run the zero-dependency stdio MCP server")
    sub.add_parser("list-rules", help="List all built-in optimization and health rules")

    return parser


def _should_fail(findings_severities: list[str], fail_on: str) -> bool:
    if fail_on == "never":
        return False
    threshold = SEVERITY_ORDER[fail_on]
    return any(SEVERITY_ORDER.get(s, 0) >= threshold for s in findings_severities)


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.command == "list-rules":
        for spec in list_rules():
            print(f"{spec.rule_id}  [{spec.severity.upper():6s}]  ({spec.pillar})  {spec.title}")
        return 0

    if args.command == "mcp":
        return run_stdio_server()

    if args.command == "scan":
        try:
            result = scan_path(args.path)
        except FileNotFoundError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2

        if args.format == "json":
            rendered = format_json(result)
        elif args.format == "markdown":
            rendered = format_markdown(result)
        elif args.format == "sarif":
            rendered = format_sarif(result)
        else:
            rendered = format_text(result)

        if args.output:
            out_path = Path(args.output)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(rendered + "\n", encoding="utf-8")
        else:
            print(rendered)

        sevs = [f.severity for f in result.findings]
        return 1 if _should_fail(sevs, args.fail_on) else 0

    parser.print_help()
    return 0
