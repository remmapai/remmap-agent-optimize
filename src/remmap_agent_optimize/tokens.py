"""Deterministic, zero-dependency BPE-approximate token estimator."""

from __future__ import annotations

import json
import math
import re
from typing import Any

# Regex approximating cl100k_base / o200k_base pre-tokenization chunks:
# contractions, words (splitting long camelCase/snake_case), numbers, punctuation, whitespace runs.
_TOKEN_CHUNK_RE = re.compile(
    r"(?:'s|'t|'re|'ve|'m|'ll|'d)"
    r"|[A-Z]?[a-z]+"
    r"|[A-Z]+(?=[A-Z][a-z]|\b)"
    r"|[0-9]{1,3}"
    r"|[^\sA-Za-z0-9]"
    r"|\n+"
)


def estimate_tokens(text: str) -> int:
    """Estimate LLM token count deterministically without external dependencies.

    Approximates BPE tokenizers (cl100k_base / o200k_base) within ~10% on English
    prose, Markdown, code, and JSON schemas.
    """
    if not text:
        return 0
    chunks = _TOKEN_CHUNK_RE.findall(text)
    if not chunks:
        return max(1, math.ceil(len(text) / 4))
    total = 0
    for chunk in chunks:
        length = len(chunk)
        if length <= 4:
            total += 1
        elif length <= 10:
            total += 1 if length <= 7 else 2
        else:
            total += math.ceil(length / 4.5)
    # JSON punctuation pairs like '": ' or '",\n' often merge in BPE; apply a small
    # structural merge adjustment for JSON-heavy text so estimates stay realistic.
    json_merges = text.count('": ') + text.count('",') + text.count("{\n") + text.count("}\n")
    adjusted = total - (json_merges // 2)
    return max(1, adjusted)


def json_schema_depth(obj: Any, current_depth: int = 0) -> int:
    """Compute nesting depth of a JSON schema's structural object/array definitions."""
    if not isinstance(obj, dict):
        if isinstance(obj, list):
            return max((json_schema_depth(item, current_depth) for item in obj), default=current_depth)
        return current_depth

    max_d = current_depth
    props = obj.get("properties")
    if isinstance(props, dict) and props:
        for prop_val in props.values():
            max_d = max(max_d, json_schema_depth(prop_val, current_depth + 1))

    items = obj.get("items")
    if isinstance(items, (dict, list)):
        max_d = max(max_d, json_schema_depth(items, current_depth + 1))

    for comb in ("anyOf", "oneOf", "allOf"):
        branches = obj.get(comb)
        if isinstance(branches, list):
            for branch in branches:
                max_d = max(max_d, json_schema_depth(branch, current_depth + 1))

    add_props = obj.get("additionalProperties")
    if isinstance(add_props, dict):
        max_d = max(max_d, json_schema_depth(add_props, current_depth + 1))

    for defs_key in ("$defs", "definitions"):
        defs = obj.get(defs_key)
        if isinstance(defs, dict):
            for def_val in defs.values():
                max_d = max(max_d, json_schema_depth(def_val, current_depth + 1))

    return max_d


def count_schema_fields(obj: Any) -> int:
    """Count total named properties in a JSON schema."""
    if not isinstance(obj, dict):
        if isinstance(obj, list):
            return sum(count_schema_fields(i) for i in obj)
        return 0
    count = 0
    props = obj.get("properties")
    if isinstance(props, dict):
        count += len(props)
        for v in props.values():
            count += count_schema_fields(v)
    items = obj.get("items")
    if isinstance(items, (dict, list)):
        count += count_schema_fields(items)
    for comb in ("anyOf", "oneOf", "allOf"):
        if isinstance(obj.get(comb), list):
            count += count_schema_fields(obj[comb])
    return count


def estimate_tool_tokens(tool_obj: dict[str, Any]) -> dict[str, Any]:
    """Compute token, byte, char, field, and depth stats for a single tool schema."""
    serialized = json.dumps(tool_obj, separators=(",", ":"), ensure_ascii=False)
    name = tool_obj.get("name")
    schema = tool_obj.get("inputSchema") or tool_obj.get("input_schema") or tool_obj.get("parameters")
    if not name and isinstance(tool_obj.get("function"), dict):
        fn = tool_obj["function"]
        name = fn.get("name")
        schema = fn.get("parameters")
    return {
        "name": str(name or "<unnamed>"),
        "tokens": estimate_tokens(serialized),
        "bytes": len(serialized.encode("utf-8")),
        "chars": len(serialized),
        "fields": count_schema_fields(schema) if isinstance(schema, dict) else 0,
        "depth": json_schema_depth(schema) if isinstance(schema, dict) else 0,
    }
