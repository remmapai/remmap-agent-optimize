"""Pillar 4: Agent Runtime Health & Loop Guardrails scanner (OPT-HEALTH-001..006)."""

from __future__ import annotations

import ast
import json
import re
from pathlib import Path
from typing import Any

from .models import Finding
from .rules import RULES
from .tokens import estimate_tokens

_AGENT_RUNNER_NAMES: set[str] = {
    "AgentExecutor",
    "Crew",
    "GroupChat",
    "GroupChatManager",
    "UserProxyAgent",
}

_LOOP_CAP_KWS: set[str] = {
    "max_iterations",
    "max_iter",
    "max_steps",
    "max_turns",
    "recursion_limit",
    "max_consecutive_auto_reply",
    "max_round",
    "max_execution_time",
    "maxIterations",
    "maxSteps",
    "maxTurns",
    "recursionLimit",
}

_LOOP_CAP_TEXT_RE = re.compile(
    r"\b(?:max_iterations|max_iter|max_steps|max_turns|recursion_limit|"
    r"max_consecutive_auto_reply|max_round|maxIterations|maxSteps|maxTurns|recursionLimit)\b"
)

_HTTP_CALLS: set[str] = {
    "requests.get",
    "requests.post",
    "requests.put",
    "requests.delete",
    "requests.patch",
    "requests.head",
    "requests.request",
    "httpx.get",
    "httpx.post",
    "httpx.put",
    "httpx.delete",
    "httpx.request",
    "httpx.Client",
    "httpx.AsyncClient",
    "urllib.request.urlopen",
    "urlopen",
}

_SUBPROCESS_CALLS: set[str] = {
    "subprocess.run",
    "subprocess.call",
    "subprocess.check_call",
    "subprocess.check_output",
}

_CONCURRENCY_BUDGET_RE = re.compile(
    r"\b(?:Semaphore|BoundedSemaphore|max_workers|max_concurrency|maxConcurrency|"
    r"pLimit|p_limit|max_rpm|max_cost|cost_budget|token_budget|max_tokens_total|"
    r"circuit_breaker|CircuitBreaker|RateLimiter)\b"
)

_BACKOFF_RE = re.compile(
    r"(?:\*\*|backoff|jitter|random\.uniform|random\.random|exponential|2\s*\*\*|wait_exponential)",
    re.IGNORECASE,
)

_TOOL_FALLIBLE_IO_RE = re.compile(
    r"\b(?:subprocess\.(?:run|call|check_output|Popen)|"
    r"requests\.(?:get|post|put|delete|request)|"
    r"httpx\.(?:get|post|Client|AsyncClient)|"
    r"urllib\.request\.urlopen|"
    r"open\(|"
    r"fetch\(|"
    r"execSync\(|"
    r"fs\.readFile)",
)


def _line_of_offset(text: str, offset: int) -> int:
    return text.count("\n", 0, offset) + 1


def _get_call_chain(node: ast.AST) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        parent = _get_call_chain(node.value)
        return f"{parent}.{node.attr}" if parent else node.attr
    return ""


def _is_tool_function(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    if fn.name.lower().startswith("tool_"):
        return True
    for dec in fn.decorator_list:
        dec_name = _get_call_chain(dec.func if isinstance(dec, ast.Call) else dec).lower()
        if dec_name == "tool" or dec_name.endswith(".tool") or "mcp_tool" in dec_name:
            return True
    return False


def _is_while_true(node: ast.While) -> bool:
    return isinstance(node.test, ast.Constant) and node.test.value is True


def _check_python_health(rel_path: str, text: str) -> list[Finding]:
    """Run AST-backed runtime health checks on Python agent/tool source."""
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return []

    findings: list[Finding] = []
    lines = text.splitlines()
    file_has_budget = bool(_CONCURRENCY_BUDGET_RE.search(text))

    # OPT-HEALTH-001: Missing loop cap on AgentExecutor / Crew / Runner.run / LangGraph invoke / while True agent loop
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            chain = _get_call_chain(node.func)
            last = chain.split(".")[-1] if chain else ""
            kw_names = {kw.arg for kw in node.keywords if kw.arg}
            has_star_kwargs = any(kw.arg is None for kw in node.keywords)

            if last in _AGENT_RUNNER_NAMES and not has_star_kwargs and not (kw_names & _LOOP_CAP_KWS):
                rule = RULES["OPT-HEALTH-001"]
                findings.append(
                    Finding(
                        rule_id=rule.rule_id,
                        pillar=rule.pillar,
                        severity=rule.severity,
                        file=rel_path,
                        line=node.lineno,
                        message=(
                            f"Agent runner '{last}(...)' omits an explicit iteration/step cap "
                            "(max_iterations / max_steps / max_round)."
                        ),
                        remediation=rule.remediation,
                        estimated_token_savings=0,
                        evidence=chain,
                    )
                )

            elif chain in ("Runner.run", "Runner.run_sync") and not has_star_kwargs and not (kw_names & _LOOP_CAP_KWS):
                rule = RULES["OPT-HEALTH-001"]
                findings.append(
                    Finding(
                        rule_id=rule.rule_id,
                        pillar=rule.pillar,
                        severity=rule.severity,
                        file=rel_path,
                        line=node.lineno,
                        message=f"'{chain}(...)' omits max_turns loop cap.",
                        remediation=rule.remediation,
                        estimated_token_savings=0,
                        evidence=chain,
                    )
                )

            elif last in ("invoke", "ainvoke", "stream", "astream") and "graph" in chain.lower():
                call_src = ast.get_source_segment(text, node) or ""
                if not _LOOP_CAP_TEXT_RE.search(call_src):
                    rule = RULES["OPT-HEALTH-001"]
                    findings.append(
                        Finding(
                            rule_id=rule.rule_id,
                            pillar=rule.pillar,
                            severity=rule.severity,
                            file=rel_path,
                            line=node.lineno,
                            message=(
                                f"Graph execution '{chain}(...)' omits 'recursion_limit' in config."
                            ),
                            remediation=rule.remediation,
                            estimated_token_savings=0,
                            evidence=chain,
                        )
                    )

            # OPT-HEALTH-002: Missing timeout on HTTP or subprocess calls
            if (chain in _HTTP_CALLS or chain in _SUBPROCESS_CALLS) and not has_star_kwargs:
                if "timeout" not in kw_names:
                    rule = RULES["OPT-HEALTH-002"]
                    findings.append(
                        Finding(
                            rule_id=rule.rule_id,
                            pillar=rule.pillar,
                            severity=rule.severity,
                            file=rel_path,
                            line=node.lineno,
                            message=f"Call '{chain}(...)' omits an explicit timeout parameter.",
                            remediation=rule.remediation,
                            estimated_token_savings=0,
                            evidence=chain,
                        )
                    )

            # OPT-HEALTH-003: max_retries=None or max_retries=-1
            for kw in node.keywords:
                if kw.arg in ("max_retries", "retries"):
                    if isinstance(kw.value, ast.Constant) and kw.value.value is None:
                        rule = RULES["OPT-HEALTH-003"]
                        findings.append(
                            Finding(
                                rule_id=rule.rule_id,
                                pillar=rule.pillar,
                                severity=rule.severity,
                                file=rel_path,
                                line=node.lineno,
                                message=f"Unbounded retries configured ({kw.arg}=None).",
                                remediation=rule.remediation,
                                estimated_token_savings=0,
                                evidence=f"{kw.arg}=None",
                            )
                        )
                    elif (
                        isinstance(kw.value, ast.UnaryOp)
                        and isinstance(kw.value.op, ast.USub)
                        and isinstance(kw.value.operand, ast.Constant)
                        and kw.value.operand.value == 1
                    ):
                        rule = RULES["OPT-HEALTH-003"]
                        findings.append(
                            Finding(
                                rule_id=rule.rule_id,
                                pillar=rule.pillar,
                                severity=rule.severity,
                                file=rel_path,
                                line=node.lineno,
                                message=f"Unbounded retries configured ({kw.arg}=-1).",
                                remediation=rule.remediation,
                                estimated_token_savings=0,
                                evidence=f"{kw.arg}=-1",
                            )
                        )

            # OPT-HEALTH-004: Multi-agent / subagent fan-out without concurrency or budget guard
            if chain == "asyncio.gather":
                call_src = ast.get_source_segment(text, node) or ""
                if (
                    "*" in call_src
                    and any(k in call_src.lower() for k in ("agent", "task", "prompt", "llm", "subagent", "worker"))
                    and not file_has_budget
                ):
                    rule = RULES["OPT-HEALTH-004"]
                    findings.append(
                        Finding(
                            rule_id=rule.rule_id,
                            pillar=rule.pillar,
                            severity=rule.severity,
                            file=rel_path,
                            line=node.lineno,
                            message=(
                                "Unbounded asyncio.gather(*[...]) multi-agent fan-out without a "
                                "Semaphore concurrency limit or cost/token budget guard."
                            ),
                            remediation=rule.remediation,
                            estimated_token_savings=0,
                            evidence="asyncio.gather(*...)",
                        )
                    )
            elif last in ("ThreadPoolExecutor", "ProcessPoolExecutor"):
                if "max_workers" not in kw_names and not node.args and not file_has_budget:
                    rule = RULES["OPT-HEALTH-004"]
                    findings.append(
                        Finding(
                            rule_id=rule.rule_id,
                            pillar=rule.pillar,
                            severity=rule.severity,
                            file=rel_path,
                            line=node.lineno,
                            message=f"'{last}()' spawned without an explicit max_workers limit.",
                            remediation=rule.remediation,
                            estimated_token_savings=0,
                            evidence=last,
                        )
                    )
            elif last == "Crew" and "agents" in kw_names and not file_has_budget:
                rule = RULES["OPT-HEALTH-004"]
                findings.append(
                    Finding(
                        rule_id=rule.rule_id,
                        pillar=rule.pillar,
                        severity=rule.severity,
                        file=rel_path,
                        line=node.lineno,
                        message=(
                            "Multi-agent Crew(...) configured without max_rpm, concurrency cap, "
                            "or cost/token budget circuit breaker."
                        ),
                        remediation=rule.remediation,
                        estimated_token_savings=0,
                        evidence="Crew(agents=...)",
                    )
                )

    # Inspect while True loops for OPT-HEALTH-001 (agent loop) and OPT-HEALTH-003 (retry loop)
    for node in ast.walk(tree):
        if isinstance(node, ast.While) and _is_while_true(node):
            loop_src = "\n".join(lines[node.lineno - 1 : (node.end_lineno or node.lineno)])
            has_try = any(isinstance(sub, ast.Try) for sub in ast.walk(node))
            has_sleep = "sleep(" in loop_src
            has_attempt_cap = bool(
                re.search(
                    r"\b(?:max_retries|max_attempts|max_steps|max_iterations|max_turns|attempt\s*>=|step\s*>=|retries\s*>=)\b",
                    loop_src,
                    re.IGNORECASE,
                )
            )
            if has_try and has_sleep and not has_attempt_cap:
                rule = RULES["OPT-HEALTH-003"]
                findings.append(
                    Finding(
                        rule_id=rule.rule_id,
                        pillar=rule.pillar,
                        severity=rule.severity,
                        file=rel_path,
                        line=node.lineno,
                        message="Uncapped 'while True' retry loop without a maximum attempt limit.",
                        remediation=rule.remediation,
                        estimated_token_savings=0,
                        evidence="while True retry loop",
                    )
                )
            elif has_try and has_sleep and not _BACKOFF_RE.search(loop_src):
                rule = RULES["OPT-HEALTH-003"]
                findings.append(
                    Finding(
                        rule_id=rule.rule_id,
                        pillar=rule.pillar,
                        severity=rule.severity,
                        file=rel_path,
                        line=node.lineno,
                        message="Retry loop sleeps a constant interval without exponential backoff or jitter.",
                        remediation=rule.remediation,
                        estimated_token_savings=0,
                        evidence="constant sleep in retry loop",
                    )
                )
            elif (
                any(k in loop_src.lower() for k in ("tool_calls", "completions.create", "messages.create", "agent"))
                and not has_attempt_cap
            ):
                rule = RULES["OPT-HEALTH-001"]
                findings.append(
                    Finding(
                        rule_id=rule.rule_id,
                        pillar=rule.pillar,
                        severity=rule.severity,
                        file=rel_path,
                        line=node.lineno,
                        message="Agent 'while True' execution loop lacks a maximum step/iteration cap.",
                        remediation=rule.remediation,
                        estimated_token_savings=0,
                        evidence="while True agent loop",
                    )
                )

    # OPT-HEALTH-005: Tool handler performing fallible I/O without try/except
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and _is_tool_function(node):
            fn_src = "\n".join(lines[node.lineno - 1 : (node.end_lineno or node.lineno)])
            if _TOOL_FALLIBLE_IO_RE.search(fn_src):
                has_try = any(isinstance(sub, ast.Try) for sub in ast.walk(node))
                if not has_try:
                    rule = RULES["OPT-HEALTH-005"]
                    findings.append(
                        Finding(
                            rule_id=rule.rule_id,
                            pillar=rule.pillar,
                            severity=rule.severity,
                            file=rel_path,
                            line=node.lineno,
                            message=(
                                f"Tool handler '{node.name}' performs network/subprocess/file I/O "
                                "without try/except structured error handling."
                            ),
                            remediation=rule.remediation,
                            estimated_token_savings=0,
                            evidence=node.name,
                        )
                    )

    return findings


def _check_ts_js_health(rel_path: str, text: str) -> list[Finding]:
    """Run deterministic runtime health checks on TypeScript / JavaScript agent source."""
    findings: list[Finding] = []
    file_has_budget = bool(_CONCURRENCY_BUDGET_RE.search(text))

    # OPT-HEALTH-001: while (true) agent loop without step cap
    for m in re.finditer(r"while\s*\(\s*true\s*\)\s*\{([\s\S]{0,1200}?)\n\}", text):
        body = m.group(1)
        if any(k in body.lower() for k in ("tool_calls", "completions", "messages", "agent")) and not _LOOP_CAP_TEXT_RE.search(body):
            rule = RULES["OPT-HEALTH-001"]
            findings.append(
                Finding(
                    rule_id=rule.rule_id,
                    pillar=rule.pillar,
                    severity=rule.severity,
                    file=rel_path,
                    line=_line_of_offset(text, m.start()),
                    message="Agent 'while (true)' loop lacks a maxSteps/maxIterations cap.",
                    remediation=rule.remediation,
                    estimated_token_savings=0,
                    evidence="while (true)",
                )
            )

    # OPT-HEALTH-002: fetch(...) without signal/AbortSignal.timeout
    for m in re.finditer(r"\bfetch\(([^;]{0,300})\)", text):
        args = m.group(1)
        if "signal" not in args and "timeout" not in args.lower():
            rule = RULES["OPT-HEALTH-002"]
            findings.append(
                Finding(
                    rule_id=rule.rule_id,
                    pillar=rule.pillar,
                    severity=rule.severity,
                    file=rel_path,
                    line=_line_of_offset(text, m.start()),
                    message="fetch() call omits AbortSignal.timeout / signal timeout guard.",
                    remediation=rule.remediation,
                    estimated_token_savings=0,
                    evidence=m.group(0)[:80],
                )
            )

    # OPT-HEALTH-004: Promise.all(items.map(...)) multi-agent fan-out without concurrency cap
    for m in re.finditer(r"Promise\.all\(\s*[\w.]+\.map\(([\s\S]{0,300}?)\)\s*\)", text):
        body = m.group(1)
        if any(k in body.lower() for k in ("agent", "llm", "prompt", "subagent", "task")) and not file_has_budget:
            rule = RULES["OPT-HEALTH-004"]
            findings.append(
                Finding(
                    rule_id=rule.rule_id,
                    pillar=rule.pillar,
                    severity=rule.severity,
                    file=rel_path,
                    line=_line_of_offset(text, m.start()),
                    message="Unbounded Promise.all(*.map(...)) multi-agent fan-out without concurrency/budget limit.",
                    remediation=rule.remediation,
                    estimated_token_savings=0,
                    evidence="Promise.all(*.map(...))",
                )
            )

    # OPT-HEALTH-005: server.tool(...) with I/O and no try/catch
    for m in re.finditer(r"\.tool\(\s*[\"']([^\"']+)[\"'][\s\S]{0,1200}?\)\s*;", text):
        tname, tbody = m.group(1), m.group(0)
        if _TOOL_FALLIBLE_IO_RE.search(tbody) and "try" not in tbody:
            rule = RULES["OPT-HEALTH-005"]
            findings.append(
                Finding(
                    rule_id=rule.rule_id,
                    pillar=rule.pillar,
                    severity=rule.severity,
                    file=rel_path,
                    line=_line_of_offset(text, m.start()),
                    message=f"Tool handler '{tname}' performs I/O without try/catch error handling.",
                    remediation=rule.remediation,
                    estimated_token_savings=0,
                    evidence=tname,
                )
            )

    return findings


def _is_a2a_agent_card(path: Path, data: Any) -> bool:
    if not isinstance(data, dict):
        return False
    lower_name = path.name.lower()
    if lower_name in ("agent.json", "agent-card.json") or lower_name.endswith(".agent.json"):
        return "name" in data and ("skills" in data or "capabilities" in data or "url" in data)
    return (
        isinstance(data.get("name"), str)
        and isinstance(data.get("url"), str)
        and isinstance(data.get("skills"), list)
    )


def _check_a2a_agent_card(path: Path, rel_path: str, text: str) -> list[Finding]:
    """OPT-HEALTH-006: Audit A2A Agent Card (agent.json) health & operational bounds."""
    try:
        data = json.loads(text)
    except (json.JSONDecodeError, ValueError):
        return []
    if not _is_a2a_agent_card(path, data):
        return []

    findings: list[Finding] = []
    issues: list[str] = []
    est_savings = 0

    if not (data.get("authentication") or data.get("securitySchemes") or data.get("security")):
        issues.append("missing authentication/securitySchemes metadata")

    if not isinstance(data.get("capabilities"), dict):
        issues.append("missing capabilities object")

    if not (data.get("defaultInputModes") and data.get("defaultOutputModes")):
        issues.append("missing defaultInputModes/defaultOutputModes")

    skills = data.get("skills")
    if isinstance(skills, list):
        if len(skills) > 20:
            issues.append(f"oversized skill list ({len(skills)} > 20)")
            est_savings += estimate_tokens(json.dumps(skills[20:]))
        verbose_skills = []
        for sk in skills:
            if isinstance(sk, dict):
                sdesc = str(sk.get("description") or "")
                if len(sdesc) > 300:
                    verbose_skills.append(str(sk.get("id") or sk.get("name") or "unnamed"))
                    est_savings += max(1, estimate_tokens(sdesc) - estimate_tokens(sdesc[:220]))
        if verbose_skills:
            issues.append(f"bloated skill description(s) (>300 chars): {', '.join(verbose_skills[:4])}")

    if issues:
        rule = RULES["OPT-HEALTH-006"]
        findings.append(
            Finding(
                rule_id=rule.rule_id,
                pillar=rule.pillar,
                severity=rule.severity,
                file=rel_path,
                line=1,
                message=f"A2A Agent Card health issue(s): {'; '.join(issues)}.",
                remediation=rule.remediation,
                estimated_token_savings=est_savings,
                evidence="; ".join(issues[:3]),
            )
        )

    return findings


def scan_health_file(path: Path, rel_path: str, text: str) -> list[Finding]:
    """Scan code or A2A manifest for Pillar 4 runtime health findings (OPT-HEALTH-001..006)."""
    suffix = path.suffix.lower()
    if suffix == ".py":
        return _check_python_health(rel_path, text)
    if suffix in (".ts", ".tsx", ".js", ".mjs", ".cjs"):
        return _check_ts_js_health(rel_path, text)
    if suffix == ".json":
        return _check_a2a_agent_card(path, rel_path, text)
    return []
