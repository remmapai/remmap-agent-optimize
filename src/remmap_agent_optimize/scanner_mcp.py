"""Pillar 1: MCP & Tool-Schema Token Bloat scanner (OPT-MCP-001..006)."""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from .models import Finding, ToolSchemaStats
from .rules import RULES
from .tokens import estimate_tokens, estimate_tool_tokens, json_schema_depth

MAX_TOOLS_PER_MANIFEST = 20
MAX_SERVERS_PER_MCP_CONFIG = 10
MAX_DESCRIPTION_CHARS = 300
TARGET_DESCRIPTION_CHARS = 220
MAX_SCHEMA_DEPTH = 4

_VERB_GROUPS: dict[str, str] = {
    "get": "read",
    "fetch": "read",
    "retrieve": "read",
    "load": "read",
    "read": "read",
    "show": "read",
    "lookup": "read",
    "list": "list",
    "enumerate": "list",
    "browse": "list",
    "search": "search",
    "find": "search",
    "query": "search",
    "filter": "search",
    "create": "create",
    "add": "create",
    "new": "create",
    "insert": "create",
    "make": "create",
    "update": "update",
    "edit": "update",
    "modify": "update",
    "patch": "update",
    "set": "update",
    "delete": "delete",
    "remove": "delete",
    "destroy": "delete",
    "drop": "delete",
    "erase": "delete",
    "run": "exec",
    "execute": "exec",
    "invoke": "exec",
    "call": "exec",
}

_GENERIC_TOOL_NAMES: set[str] = {
    "run",
    "execute",
    "helper",
    "process",
    "handle",
    "do_task",
    "get_data",
    "fetch_data",
    "call_api",
    "api_call",
    "query_data",
    "run_tool",
    "execute_tool",
    "do_action",
}

_BOUNDED_PARAM_NAMES: set[str] = {
    "status",
    "state",
    "mode",
    "format",
    "output_format",
    "severity",
    "level",
    "log_level",
    "priority",
    "env",
    "environment",
    "sort_order",
    "order",
    "direction",
    "role",
    "category",
    "kind",
    "tier",
}

_FORMAT_PARAM_HINTS: dict[str, str] = {
    "email": "email",
    "url": "uri",
    "uri": "uri",
    "endpoint": "uri",
    "uuid": "uuid",
    "date": "date",
    "timestamp": "date-time",
    "created_at": "date-time",
    "updated_at": "date-time",
}

_DISCRETE_CHOICE_RE = re.compile(
    r"\b(?:one of|must be one of|allowed values|valid values|either)\b",
    re.IGNORECASE,
)

_QUERY_STRING_PARAM_NAMES: set[str] = {
    "query",
    "q",
    "search",
    "prompt",
    "content",
    "body",
    "text",
    "input",
    "payload",
    "command",
    "sql",
}


def _find_line(text: str, needle: str) -> int:
    """Find 1-based line number of a JSON key or tool name in text."""
    if not needle:
        return 1
    idx = text.find(f'"{needle}"')
    if idx == -1:
        idx = text.find(needle)
    if idx == -1:
        return 1
    return text.count("\n", 0, idx) + 1


def _normalize_tool(raw: Any) -> dict[str, Any] | None:
    """Normalize MCP, OpenAI, or Anthropic tool dicts into a uniform view."""
    if not isinstance(raw, dict):
        return None
    if raw.get("type") == "function" and isinstance(raw.get("function"), dict):
        fn = raw["function"]
        name = fn.get("name")
        if not isinstance(name, str):
            return None
        return {
            "name": name,
            "description": str(fn.get("description") or ""),
            "schema": fn.get("parameters") if isinstance(fn.get("parameters"), dict) else {},
            "raw": raw,
        }
    name = raw.get("name")
    if not isinstance(name, str):
        return None
    schema = raw.get("inputSchema") or raw.get("input_schema") or raw.get("parameters")
    if not isinstance(schema, dict):
        if "description" not in raw:
            return None
        schema = {}
    return {
        "name": name,
        "description": str(raw.get("description") or ""),
        "schema": schema,
        "raw": raw,
    }


def _extract_tools_from_json(data: Any, filename: str) -> tuple[str, list[dict[str, Any]], int]:
    """Return (format_label, normalized_tools, mcp_server_count)."""
    tools: list[dict[str, Any]] = []
    server_count = 0

    if isinstance(data, dict):
        if isinstance(data.get("result"), dict) and isinstance(data["result"].get("tools"), list):
            for item in data["result"]["tools"]:
                t = _normalize_tool(item)
                if t:
                    tools.append(t)
            if tools:
                return ("mcp-tools-list", tools, 0)

        if isinstance(data.get("tools"), list):
            for item in data["tools"]:
                t = _normalize_tool(item)
                if t:
                    tools.append(t)
            if tools:
                fmt = (
                    "openai-functions"
                    if any(isinstance(i, dict) and i.get("type") == "function" for i in data["tools"])
                    else "mcp-tools-manifest"
                )
                return (fmt, tools, 0)

        servers = data.get("mcpServers") or (
            data.get("servers") if "mcp" in filename.lower() else None
        )
        if isinstance(servers, dict):
            server_count = len(servers)
            for srv in servers.values():
                if isinstance(srv, dict) and isinstance(srv.get("tools"), list):
                    for item in srv["tools"]:
                        t = _normalize_tool(item)
                        if t:
                            tools.append(t)
            return ("mcp-config", tools, server_count)

    elif isinstance(data, list) and data:
        for item in data:
            t = _normalize_tool(item)
            if t:
                tools.append(t)
        if tools and len(tools) == len(data):
            fmt = (
                "openai-functions"
                if any(isinstance(i, dict) and i.get("type") == "function" for i in data)
                else "tool-schema-list"
            )
            return (fmt, tools, 0)

    return ("", [], 0)


def _collect_property_descriptions(schema: Any, out: list[tuple[str, str]]) -> None:
    """Recursively collect (prop_name, description) pairs from a JSON schema."""
    if not isinstance(schema, dict):
        return
    props = schema.get("properties")
    if isinstance(props, dict):
        for pname, pval in props.items():
            if isinstance(pval, dict):
                desc = pval.get("description")
                if isinstance(desc, str) and len(desc.strip()) >= 40:
                    out.append((pname, desc.strip()))
                _collect_property_descriptions(pval, out)
    items = schema.get("items")
    if isinstance(items, dict):
        _collect_property_descriptions(items, out)


def _tokenize_tool_name(name: str) -> tuple[str, str]:
    """Split a tool name like 'get_user_profile' or 'getUserProfile' into (verb, rest)."""
    snake = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", name).lower()
    parts = [p for p in re.split(r"[_\-.]+", snake) if p]
    if len(parts) < 2:
        return (parts[0] if parts else "", "")
    return (parts[0], "_".join(parts[1:]))


def scan_mcp_json(path: Path, rel_path: str, text: str) -> tuple[list[Finding], ToolSchemaStats | None]:
    """Scan a JSON file for MCP / tool-schema optimization findings (OPT-MCP-001..006)."""
    try:
        data = json.loads(text)
    except (json.JSONDecodeError, ValueError):
        return ([], None)

    fmt, tools, server_count = _extract_tools_from_json(data, path.name)
    if not fmt:
        return ([], None)

    findings: list[Finding] = []
    per_tool_stats = [estimate_tool_tokens(t["raw"]) for t in tools]
    total_tokens = sum(s["tokens"] for s in per_tool_stats) if tools else estimate_tokens(text)
    total_bytes = len(text.encode("utf-8"))
    total_chars = len(text)
    max_depth = max((s["depth"] for s in per_tool_stats), default=0)

    stats = ToolSchemaStats(
        file=rel_path,
        format=fmt,
        tool_count=len(tools),
        total_tokens=total_tokens,
        total_bytes=total_bytes,
        total_chars=total_chars,
        max_schema_depth=max_depth,
        per_tool_tokens=per_tool_stats,
    )

    # OPT-MCP-001: Oversized tool count (> 20 tools) or too many MCP servers (> 10)
    if len(tools) > MAX_TOOLS_PER_MANIFEST:
        sorted_desc = sorted(per_tool_stats, key=lambda x: x["tokens"], reverse=True)
        excess_tokens = sum(s["tokens"] for s in sorted_desc[MAX_TOOLS_PER_MANIFEST:])
        reclaimable = max(excess_tokens, int(total_tokens * 0.35))
        rule = RULES["OPT-MCP-001"]
        findings.append(
            Finding(
                rule_id=rule.rule_id,
                pillar=rule.pillar,
                severity=rule.severity,
                file=rel_path,
                line=1,
                message=(
                    f"Manifest exposes {len(tools)} tools ({total_tokens:,} estimated schema tokens), "
                    f"exceeding the recommended limit of {MAX_TOOLS_PER_MANIFEST} tools per server."
                ),
                remediation=rule.remediation,
                estimated_token_savings=reclaimable,
                evidence=f"tool_count={len(tools)}, total_schema_tokens={total_tokens}",
            )
        )
    elif server_count > MAX_SERVERS_PER_MCP_CONFIG:
        est_savings = (server_count - MAX_SERVERS_PER_MCP_CONFIG) * 1200
        rule = RULES["OPT-MCP-001"]
        findings.append(
            Finding(
                rule_id=rule.rule_id,
                pillar=rule.pillar,
                severity=rule.severity,
                file=rel_path,
                line=_find_line(text, "mcpServers"),
                message=(
                    f"MCP config loads {server_count} servers simultaneously (recommended <= {MAX_SERVERS_PER_MCP_CONFIG}), "
                    f"causing heavy tool-schema context bloat."
                ),
                remediation=rule.remediation,
                estimated_token_savings=est_savings,
                evidence=f"mcp_servers={server_count}",
            )
        )

    all_prop_descs: list[tuple[str, str, str]] = []
    canonical_buckets: dict[tuple[str, str], list[str]] = defaultdict(list)

    for t in tools:
        tname = t["name"]
        desc = t["description"]
        schema = t["schema"]
        tline = _find_line(text, tname)

        # OPT-MCP-002: Verbose tool description (> 300 chars)
        if len(desc) > MAX_DESCRIPTION_CHARS:
            savings = max(1, estimate_tokens(desc) - estimate_tokens(desc[:TARGET_DESCRIPTION_CHARS]))
            rule = RULES["OPT-MCP-002"]
            findings.append(
                Finding(
                    rule_id=rule.rule_id,
                    pillar=rule.pillar,
                    severity=rule.severity,
                    file=rel_path,
                    line=tline,
                    message=(
                        f"Tool '{tname}' description is {len(desc)} chars "
                        f"({estimate_tokens(desc)} tokens), exceeding {MAX_DESCRIPTION_CHARS} chars."
                    ),
                    remediation=rule.remediation,
                    estimated_token_savings=savings,
                    evidence=desc[:120] + "...",
                )
            )

        # OPT-MCP-003: Deeply nested JSON schema (depth > 4)
        depth = json_schema_depth(schema)
        if depth > MAX_SCHEMA_DEPTH:
            rule = RULES["OPT-MCP-003"]
            tool_toks = estimate_tokens(json.dumps(schema))
            findings.append(
                Finding(
                    rule_id=rule.rule_id,
                    pillar=rule.pillar,
                    severity=rule.severity,
                    file=rel_path,
                    line=tline,
                    message=(
                        f"Tool '{tname}' input schema has nesting depth {depth} "
                        f"(recommended <= {MAX_SCHEMA_DEPTH})."
                    ),
                    remediation=rule.remediation,
                    estimated_token_savings=max(20, int(tool_toks * 0.2)),
                    evidence=f"schema_depth={depth}",
                )
            )

        prop_descs: list[tuple[str, str]] = []
        _collect_property_descriptions(schema, prop_descs)
        for pname, pdesc in prop_descs:
            all_prop_descs.append((tname, pname, pdesc))

        # OPT-MCP-004: Missing enum, type, or format constraints on bounded parameters
        props = schema.get("properties") if isinstance(schema, dict) else None
        if isinstance(props, dict):
            unconstrained: list[str] = []
            for pname, pval in props.items():
                if not isinstance(pval, dict):
                    continue
                plower = pname.lower()
                ptype = pval.get("type")
                pdesc = str(pval.get("description") or "")
                has_enum = isinstance(pval.get("enum"), list) and len(pval["enum"]) > 0
                has_const = "const" in pval
                has_combinator = any(k in pval for k in ("anyOf", "oneOf", "allOf", "$ref"))

                if not ptype and not has_enum and not has_const and not has_combinator:
                    unconstrained.append(f"{pname} (missing type)")
                elif (plower in _BOUNDED_PARAM_NAMES or _DISCRETE_CHOICE_RE.search(pdesc)) and not (
                    has_enum or has_const or has_combinator or ptype in ("boolean", "integer", "number")
                ):
                    unconstrained.append(f"{pname} (missing enum)")
                elif plower in _FORMAT_PARAM_HINTS and ptype == "string" and not (
                    pval.get("format") or pval.get("pattern") or has_enum
                ):
                    unconstrained.append(f"{pname} (missing format '{_FORMAT_PARAM_HINTS[plower]}')")

            if unconstrained:
                rule = RULES["OPT-MCP-004"]
                findings.append(
                    Finding(
                        rule_id=rule.rule_id,
                        pillar=rule.pillar,
                        severity=rule.severity,
                        file=rel_path,
                        line=tline,
                        message=(
                            f"Tool '{tname}' has unconstrained parameter(s): "
                            f"{', '.join(unconstrained[:5])}."
                        ),
                        remediation=rule.remediation,
                        estimated_token_savings=0,
                        evidence=", ".join(unconstrained[:5]),
                    )
                )

        # OPT-MCP-005: Generic or overlapping tool names
        tname_lower = tname.lower()
        if tname_lower in _GENERIC_TOOL_NAMES:
            rule = RULES["OPT-MCP-005"]
            findings.append(
                Finding(
                    rule_id=rule.rule_id,
                    pillar=rule.pillar,
                    severity=rule.severity,
                    file=rel_path,
                    line=tline,
                    message=f"Tool '{tname}' uses a generic, ambiguous name that degrades model tool selection.",
                    remediation=rule.remediation,
                    estimated_token_savings=0,
                    evidence=tname,
                )
            )
        else:
            verb, rest = _tokenize_tool_name(tname)
            canon_verb = _VERB_GROUPS.get(verb)
            if canon_verb and rest:
                canonical_buckets[(canon_verb, rest)].append(tname)

        # OPT-MCP-006: Missing additionalProperties: false or strict array/string bounds
        if isinstance(schema, dict) and schema.get("type") == "object" and isinstance(props, dict) and props:
            missing_bounds: list[str] = []
            if schema.get("additionalProperties") is not False:
                missing_bounds.append("additionalProperties: false")
            for pname, pval in props.items():
                if not isinstance(pval, dict):
                    continue
                if pval.get("type") == "array" and "maxItems" not in pval:
                    missing_bounds.append(f"{pname}.maxItems")
                elif (
                    pval.get("type") == "string"
                    and pname.lower() in _QUERY_STRING_PARAM_NAMES
                    and "maxLength" not in pval
                    and "enum" not in pval
                ):
                    missing_bounds.append(f"{pname}.maxLength")
            if missing_bounds:
                rule = RULES["OPT-MCP-006"]
                findings.append(
                    Finding(
                        rule_id=rule.rule_id,
                        pillar=rule.pillar,
                        severity=rule.severity,
                        file=rel_path,
                        line=tline,
                        message=(
                            f"Tool '{tname}' schema lacks strict bounds: {', '.join(missing_bounds[:5])}."
                        ),
                        remediation=rule.remediation,
                        estimated_token_savings=0,
                        evidence=", ".join(missing_bounds[:5]),
                    )
                )

    # OPT-MCP-003 (part 2): Repeated identical verbose property descriptions (>= 3 times)
    desc_counts = Counter(pdesc for _, _, pdesc in all_prop_descs)
    for pdesc, count in desc_counts.items():
        if count >= 3:
            savings = estimate_tokens(pdesc) * (count - 1)
            rule = RULES["OPT-MCP-003"]
            findings.append(
                Finding(
                    rule_id=rule.rule_id,
                    pillar=rule.pillar,
                    severity=rule.severity,
                    file=rel_path,
                    line=_find_line(text, pdesc[:40]),
                    message=(
                        f"Identical verbose property description ({len(pdesc)} chars) is repeated "
                        f"{count} times across tool schemas; deduplicate with concise wording or $defs."
                    ),
                    remediation=rule.remediation,
                    estimated_token_savings=savings,
                    evidence=pdesc[:100],
                )
            )

    # OPT-MCP-005 (part 2): Overlapping synonymous tool pairs
    for (canon_verb, rest), names in canonical_buckets.items():
        unique_names = sorted(set(names))
        if len(unique_names) >= 2:
            rule = RULES["OPT-MCP-005"]
            merged_savings = sum(
                s["tokens"] for s in per_tool_stats if s["name"] in unique_names[1:]
            )
            findings.append(
                Finding(
                    rule_id=rule.rule_id,
                    pillar=rule.pillar,
                    severity=rule.severity,
                    file=rel_path,
                    line=_find_line(text, unique_names[0]),
                    message=(
                        f"Overlapping synonymous tools detected for '{canon_verb}:{rest}': "
                        f"{', '.join(unique_names)}."
                    ),
                    remediation=rule.remediation,
                    estimated_token_savings=merged_savings,
                    evidence=", ".join(unique_names),
                )
            )

    return (findings, stats)
