"""Pillar 3: Prompt-Cache & Model-Tier Cost Efficiency scanner (OPT-COST-001..005)."""

from __future__ import annotations

import ast
import re
from pathlib import Path

from .models import Finding
from .rules import RULES
from .tokens import estimate_tokens

LARGE_SYSTEM_PROMPT_TOKENS = 1500

_DYNAMIC_PREFIX_RE = re.compile(
    r"(?:\{\{\s*(?:timestamp|now|current_time|current_date|date|uuid|request_id|session_id|user_query|user_input|query)\s*\}\}"
    r"|datetime\.(?:now|utcnow)\("
    r"|time\.time\("
    r"|uuid\.uuid4\("
    r"|new\s+Date\("
    r"|Date\.now\("
    r"|crypto\.randomUUID\("
    r"|Math\.random\()",
    re.IGNORECASE,
)

_FRONTIER_MODEL_RE = re.compile(
    r"\b(claude-(?:3-|4-)?opus[^\s\"']*|"
    r"claude-opus-[^\s\"']*|"
    r"o1(?:-pro|-preview)?\b|"
    r"o3(?:-pro)?\b|"
    r"gpt-5(?:\.\d+)?(?:-pro)?\b|"
    r"gpt-4\.5[^\s\"']*|"
    r"grok-4(?:\.\d+)?(?:-heavy)?\b|"
    r"gemini-2\.5-pro[^\s\"']*)",
    re.IGNORECASE,
)

_LIGHTWEIGHT_TASK_RE = re.compile(
    r"(?<![a-z])(rout(?:e|er|ing)|classif(?:y|ier|ication)|triage|intent|summariz(?:e|er|ation)|"
    r"title|tag(?:ger|ging)?|sentiment|moderat(?:e|or|ion)|guardrail|extract_?json|label(?:er)?)(?![a-z])",
    re.IGNORECASE,
)

_LLM_CALL_NAMES: set[str] = {
    "create",
    "generate_content",
    "ChatOpenAI",
    "ChatAnthropic",
    "AzureChatOpenAI",
}

_MAX_TOKENS_KW: set[str] = {
    "max_tokens",
    "max_completion_tokens",
    "max_output_tokens",
    "max_tokens_to_sample",
    "maxTokens",
    "maxCompletionTokens",
    "maxOutputTokens",
}

_CACHE_MARKER_RE = re.compile(
    r"\b(?:cache_control|cacheControl|prompt_cache_key|promptCacheKey|cached_content|cachedContent|ephemeral)\b"
)

_TOOL_IO_CALL_RE = re.compile(
    r"\b(?:subprocess\.(?:run|check_output|Popen)|"
    r"requests\.(?:get|post|put|delete|request)|"
    r"httpx\.(?:get|post|Client|AsyncClient)|"
    r"urllib\.request\.urlopen|"
    r"\.fetchall\(|"
    r"fetch\(|"
    r"execSync\(|"
    r"spawnSync\()",
)

_TRUNCATION_RE = re.compile(
    r"(?:\[\s*:\s*[A-Za-z0-9_]+\s*\]"
    r"|\.slice\(\s*0\s*,"
    r"|\.substring\(\s*0\s*,"
    r"|\b(?:truncate|max_chars|max_bytes|max_len|max_output|MAX_OUTPUT|limit_output|clip_text)\b)",
    re.IGNORECASE,
)


def _is_lightweight_name(name: str) -> bool:
    norm = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", name)
    return bool(_LIGHTWEIGHT_TASK_RE.search(norm))


def _line_of_offset(text: str, offset: int) -> int:
    return text.count("\n", 0, offset) + 1


def _get_call_chain(node: ast.AST) -> str:
    """Return dotted name of an AST Call's func (e.g., 'client.chat.completions.create')."""
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        parent = _get_call_chain(node.value)
        return f"{parent}.{node.attr}" if parent else node.attr
    return ""


def _is_llm_api_call(chain: str) -> bool:
    if not chain:
        return False
    parts = chain.split(".")
    last = parts[-1]
    if last in ("ChatOpenAI", "ChatAnthropic", "AzureChatOpenAI", "generate_content"):
        return True
    if last == "create":
        lower_chain = chain.lower()
        return any(
            seg in lower_chain
            for seg in ("completions", "messages", "responses", "openai", "anthropic", "client")
        )
    return False


def _is_tool_function(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    if fn.name.lower().startswith("tool_"):
        return True
    for dec in fn.decorator_list:
        dec_name = _get_call_chain(dec.func if isinstance(dec, ast.Call) else dec).lower()
        if dec_name == "tool" or dec_name.endswith(".tool") or "mcp_tool" in dec_name:
            return True
    return False


def _check_python_ast(rel_path: str, text: str) -> list[Finding]:
    """Run AST-backed cost/cache checks on Python source."""
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return []

    findings: list[Finding] = []
    lines = text.splitlines()
    file_has_cache_marker = bool(_CACHE_MARKER_RE.search(text))
    file_has_llm_call = False
    large_static_prompts: list[tuple[int, str, int]] = []

    # 1. Inspect assignments for system prompts (OPT-COST-001 & OPT-COST-005)
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            targets = [t.id for t in node.targets if isinstance(t, ast.Name)]
            is_sys_var = any(
                "system" in name.lower() and "prompt" in name.lower()
                or name.lower() in ("system_prompt", "system_message", "sys_prompt", "system_instructions")
                for name in targets
            )
            if not is_sys_var:
                continue

            # OPT-COST-001: f-string with dynamic expression at the beginning
            if isinstance(node.value, ast.JoinedStr) and node.value.values:
                prefix_src = ""
                total_len = 0
                for part in node.value.values:
                    if isinstance(part, ast.Constant) and isinstance(part.value, str):
                        total_len += len(part.value)
                    else:
                        total_len += 20
                prefix_budget = max(200, int(total_len * 0.25))
                seen_chars = 0
                for part in node.value.values:
                    if isinstance(part, ast.Constant) and isinstance(part.value, str):
                        seen_chars += len(part.value)
                        if _DYNAMIC_PREFIX_RE.search(part.value) and seen_chars <= prefix_budget + len(part.value):
                            prefix_src = part.value[:80]
                            break
                    elif isinstance(part, ast.FormattedValue):
                        if seen_chars <= prefix_budget:
                            seg = ast.get_source_segment(text, part.value) or ""
                            if _DYNAMIC_PREFIX_RE.search(seg) or re.search(
                                r"\b(?:now|timestamp|today|date|uuid|request_id|user_query|query|session_id)\b",
                                seg,
                                re.IGNORECASE,
                            ):
                                prefix_src = seg
                                break
                        seen_chars += 20
                if prefix_src:
                    rule = RULES["OPT-COST-001"]
                    findings.append(
                        Finding(
                            rule_id=rule.rule_id,
                            pillar=rule.pillar,
                            severity=rule.severity,
                            file=rel_path,
                            line=node.lineno,
                            message=(
                                f"System prompt '{targets[0]}' places dynamic data ({prefix_src.strip()}) "
                                "near the start of the prompt, breaking KV prompt caching."
                            ),
                            remediation=rule.remediation,
                            estimated_token_savings=0,
                            evidence=prefix_src.strip()[:100],
                        )
                    )

            # Constant string system prompt -> check OPT-COST-001 (template vars) and OPT-COST-005 (large static)
            elif isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
                val = node.value.value
                prefix_window = val[: max(200, len(val) // 4)]
                dyn_m = _DYNAMIC_PREFIX_RE.search(prefix_window)
                if dyn_m:
                    rule = RULES["OPT-COST-001"]
                    findings.append(
                        Finding(
                            rule_id=rule.rule_id,
                            pillar=rule.pillar,
                            severity=rule.severity,
                            file=rel_path,
                            line=node.lineno,
                            message=(
                                f"System prompt '{targets[0]}' starts with dynamic placeholder "
                                f"'{dyn_m.group(0)}', invalidating prompt-cache prefix reuse."
                            ),
                            remediation=rule.remediation,
                            estimated_token_savings=0,
                            evidence=dyn_m.group(0),
                        )
                    )
                toks = estimate_tokens(val)
                if toks > LARGE_SYSTEM_PROMPT_TOKENS:
                    large_static_prompts.append((node.lineno, targets[0], toks))

    # 2. Inspect functions for OPT-COST-002 (model-tier mismatch) and OPT-COST-003 (unbounded tool output)
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            fn_src = "\n".join(lines[node.lineno - 1 : (node.end_lineno or node.lineno)])

            # OPT-COST-002: Lightweight function using a frontier model
            if _is_lightweight_name(node.name):
                fm = _FRONTIER_MODEL_RE.search(fn_src)
                if fm:
                    rule = RULES["OPT-COST-002"]
                    findings.append(
                        Finding(
                            rule_id=rule.rule_id,
                            pillar=rule.pillar,
                            severity=rule.severity,
                            file=rel_path,
                            line=node.lineno,
                            message=(
                                f"Lightweight task function '{node.name}' hardcodes frontier model "
                                f"'{fm.group(1)}'; use a fast/mini or local tier instead."
                            ),
                            remediation=rule.remediation,
                            estimated_token_savings=0,
                            evidence=f"{node.name} -> {fm.group(1)}",
                        )
                    )

            # OPT-COST-003: Tool handler returning unbounded I/O output
            if _is_tool_function(node):
                if _TOOL_IO_CALL_RE.search(fn_src) and not _TRUNCATION_RE.search(fn_src):
                    # Verify the function returns a value
                    has_return = any(
                        isinstance(sub, ast.Return) and sub.value is not None
                        for sub in ast.walk(node)
                    )
                    if has_return:
                        rule = RULES["OPT-COST-003"]
                        findings.append(
                            Finding(
                                rule_id=rule.rule_id,
                                pillar=rule.pillar,
                                severity=rule.severity,
                                file=rel_path,
                                line=node.lineno,
                                message=(
                                    f"Tool handler '{node.name}' returns raw subprocess/HTTP/DB output "
                                    "without length truncation or token-budget slicing."
                                ),
                                remediation=rule.remediation,
                                estimated_token_savings=0,
                                evidence=node.name,
                            )
                        )

    # 3. Inspect LLM API calls for OPT-COST-004 (missing max_tokens) and OPT-COST-001 inline system role
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            chain = _get_call_chain(node.func)
            if _is_llm_api_call(chain):
                file_has_llm_call = True
                kw_names = {kw.arg for kw in node.keywords if kw.arg}
                has_star_kwargs = any(kw.arg is None for kw in node.keywords)
                if not has_star_kwargs and not (kw_names & _MAX_TOKENS_KW):
                    rule = RULES["OPT-COST-004"]
                    findings.append(
                        Finding(
                            rule_id=rule.rule_id,
                            pillar=rule.pillar,
                            severity=rule.severity,
                            file=rel_path,
                            line=node.lineno,
                            message=(
                                f"LLM call '{chain}(...)' omits max_tokens / max_completion_tokens cap."
                            ),
                            remediation=rule.remediation,
                            estimated_token_savings=0,
                            evidence=chain,
                        )
                    )

    # OPT-COST-005: Large static system prompt (>1,500 tokens) without caching markers in file
    if large_static_prompts and not file_has_cache_marker and file_has_llm_call:
        for lineno, var_name, toks in large_static_prompts:
            rule = RULES["OPT-COST-005"]
            # Caching typically saves ~75-90% of repeated prefix input tokens
            findings.append(
                Finding(
                    rule_id=rule.rule_id,
                    pillar=rule.pillar,
                    severity=rule.severity,
                    file=rel_path,
                    line=lineno,
                    message=(
                        f"Large static system prompt '{var_name}' ({toks:,} tokens) is used with LLM calls "
                        "without prompt-caching markers (cache_control / prompt_cache_key)."
                    ),
                    remediation=rule.remediation,
                    estimated_token_savings=int(toks * 0.8),
                    evidence=f"{var_name} ({toks} tokens)",
                )
            )

    return findings


def _check_ts_js_source(rel_path: str, text: str) -> list[Finding]:
    """Run deterministic cost/cache checks on TypeScript / JavaScript agent source."""
    findings: list[Finding] = []

    # OPT-COST-001: Template literal or string assigned to systemPrompt starting with dynamic expr
    sys_assign_re = re.compile(
        r"(?:const|let|var)\s+(\w*system\w*prompt\w*)\s*=\s*`([\s\S]*?)`",
        re.IGNORECASE,
    )
    for m in sys_assign_re.finditer(text):
        var_name, body = m.group(1), m.group(2)
        prefix = body[: max(200, len(body) // 4)]
        dyn_m = _DYNAMIC_PREFIX_RE.search(prefix) or re.search(
            r"\$\{[^}]*(?:now|date|timestamp|uuid|requestId|userQuery|query)[^}]*\}",
            prefix,
            re.IGNORECASE,
        )
        if dyn_m:
            rule = RULES["OPT-COST-001"]
            findings.append(
                Finding(
                    rule_id=rule.rule_id,
                    pillar=rule.pillar,
                    severity=rule.severity,
                    file=rel_path,
                    line=_line_of_offset(text, m.start()),
                    message=(
                        f"System prompt '{var_name}' places dynamic data ('{dyn_m.group(0)}') "
                        "at the prefix, breaking KV prompt caching."
                    ),
                    remediation=rule.remediation,
                    estimated_token_savings=0,
                    evidence=dyn_m.group(0)[:80],
                )
            )
        toks = estimate_tokens(body)
        if toks > LARGE_SYSTEM_PROMPT_TOKENS and not _CACHE_MARKER_RE.search(text):
            rule = RULES["OPT-COST-005"]
            findings.append(
                Finding(
                    rule_id=rule.rule_id,
                    pillar=rule.pillar,
                    severity=rule.severity,
                    file=rel_path,
                    line=_line_of_offset(text, m.start()),
                    message=(
                        f"Large static system prompt '{var_name}' ({toks:,} tokens) lacks prompt-caching markers."
                    ),
                    remediation=rule.remediation,
                    estimated_token_savings=int(toks * 0.8),
                    evidence=f"{var_name} ({toks} tokens)",
                )
            )

    # OPT-COST-002: Lightweight TS/JS function using frontier model
    fn_re = re.compile(
        r"(?:async\s+)?function\s+(\w+)\s*\([^)]*\)\s*\{([\s\S]{0,1200}?)\n\}",
    )
    for m in fn_re.finditer(text):
        fname, fbody = m.group(1), m.group(2)
        if _is_lightweight_name(fname):
            fm = _FRONTIER_MODEL_RE.search(fbody)
            if fm:
                rule = RULES["OPT-COST-002"]
                findings.append(
                    Finding(
                        rule_id=rule.rule_id,
                        pillar=rule.pillar,
                        severity=rule.severity,
                        file=rel_path,
                        line=_line_of_offset(text, m.start()),
                        message=(
                            f"Lightweight function '{fname}' hardcodes frontier model '{fm.group(1)}'."
                        ),
                        remediation=rule.remediation,
                        estimated_token_savings=0,
                        evidence=f"{fname} -> {fm.group(1)}",
                    )
                )

    # OPT-COST-003: server.tool(...) returning raw fetch/execSync without slicing
    ts_tool_re = re.compile(r"\.tool\(\s*[\"']([^\"']+)[\"'][\s\S]{0,1200}?\)\s*;")
    for m in ts_tool_re.finditer(text):
        tname, tbody = m.group(1), m.group(0)
        if _TOOL_IO_CALL_RE.search(tbody) and not _TRUNCATION_RE.search(tbody):
            rule = RULES["OPT-COST-003"]
            findings.append(
                Finding(
                    rule_id=rule.rule_id,
                    pillar=rule.pillar,
                    severity=rule.severity,
                    file=rel_path,
                    line=_line_of_offset(text, m.start()),
                    message=(
                        f"Tool handler '{tname}' returns unbounded fetch/subprocess output into LLM context."
                    ),
                    remediation=rule.remediation,
                    estimated_token_savings=0,
                    evidence=tname,
                )
            )

    # OPT-COST-004: LLM create() call missing max_tokens / maxTokens
    llm_call_re = re.compile(
        r"(?:completions|messages|responses)\.create\(\s*\{([\s\S]{0,800}?)\}\s*\)"
    )
    for m in llm_call_re.finditer(text):
        body = m.group(1)
        if not any(k in body for k in _MAX_TOKENS_KW):
            rule = RULES["OPT-COST-004"]
            findings.append(
                Finding(
                    rule_id=rule.rule_id,
                    pillar=rule.pillar,
                    severity=rule.severity,
                    file=rel_path,
                    line=_line_of_offset(text, m.start()),
                    message="LLM API call omits max_tokens / max_completion_tokens / maxTokens cap.",
                    remediation=rule.remediation,
                    estimated_token_savings=0,
                    evidence="create({...}) without max_tokens",
                )
            )

    return findings


def _check_yaml_json_config(rel_path: str, text: str) -> list[Finding]:
    """Run cost/cache checks on YAML or JSON agent configs & prompt templates."""
    findings: list[Finding] = []

    # OPT-COST-001: system_prompt block starting with dynamic template variable
    sys_block_re = re.compile(
        r"(?:system_prompt|systemPrompt)\s*[:=]\s*[\"|'|>|-]*\s*\n?([\s\S]{0,300})",
        re.IGNORECASE,
    )
    for m in sys_block_re.finditer(text):
        head = m.group(1)
        dyn_m = _DYNAMIC_PREFIX_RE.search(head[:200])
        if dyn_m:
            rule = RULES["OPT-COST-001"]
            findings.append(
                Finding(
                    rule_id=rule.rule_id,
                    pillar=rule.pillar,
                    severity=rule.severity,
                    file=rel_path,
                    line=_line_of_offset(text, m.start()),
                    message=(
                        f"Config system_prompt begins with dynamic variable '{dyn_m.group(0)}', "
                        "preventing KV prompt-cache prefix hits."
                    ),
                    remediation=rule.remediation,
                    estimated_token_savings=0,
                    evidence=dyn_m.group(0),
                )
            )

    # OPT-COST-002: Lightweight node/agent configured with a frontier model
    lines = text.splitlines()
    for idx, line in enumerate(lines):
        if _LIGHTWEIGHT_TASK_RE.search(line):
            window = "\n".join(lines[idx : min(len(lines), idx + 8)])
            fm = _FRONTIER_MODEL_RE.search(window)
            if fm:
                rule = RULES["OPT-COST-002"]
                findings.append(
                    Finding(
                        rule_id=rule.rule_id,
                        pillar=rule.pillar,
                        severity=rule.severity,
                        file=rel_path,
                        line=idx + 1,
                        message=(
                            f"Lightweight agent/node config assigns frontier model '{fm.group(1)}'."
                        ),
                        remediation=rule.remediation,
                        estimated_token_savings=0,
                        evidence=f"{line.strip()[:60]} -> {fm.group(1)}",
                    )
                )
                break

    return findings


def scan_cost_file(path: Path, rel_path: str, text: str) -> list[Finding]:
    """Scan code or config file for Pillar 3 cost & prompt-cache findings (OPT-COST-001..005)."""
    suffix = path.suffix.lower()
    if suffix == ".py":
        return _check_python_ast(rel_path, text)
    if suffix in (".ts", ".tsx", ".js", ".mjs", ".cjs"):
        return _check_ts_js_source(rel_path, text)
    if suffix in (".yaml", ".yml", ".json"):
        return _check_yaml_json_config(rel_path, text)
    return []
