"""Pillar 2: Instruction & Skill Prompt Optimization scanner (OPT-PROMPT-001..006)."""

from __future__ import annotations

import re
from pathlib import Path

from .models import Finding
from .rules import RULES
from .tokens import estimate_tokens

MAX_PROMPT_TOKENS = 4000
TARGET_PROMPT_TOKENS = 2500
MIN_TOKENS_FOR_STOP_CHECK = 250

_PROMPT_EXACT_NAMES: set[str] = {
    "agents.md",
    "claude.md",
    "skill.md",
    "gemini.md",
    ".cursorrules",
    "copilot-instructions.md",
    "instructions.md",
    "system_prompt.md",
    "system_prompt.txt",
    "system-prompt.md",
    "system-prompt.txt",
}

_PROMPT_NAME_RE = re.compile(
    r"(?:system[-_]?prompt|agent[-_]?prompt|prompt[-_]?template|instructions)\.(?:md|txt)$",
    re.IGNORECASE,
)

_ASK_ALWAYS_RE = re.compile(
    r"\b(?:always ask (?:the user |before |for (?:permission|confirmation|approval))|"
    r"must ask (?:the user |before |for confirmation)|"
    r"never act without (?:asking|confirmation|approval))\b",
    re.IGNORECASE,
)
_ACT_AUTONOMOUS_RE = re.compile(
    r"\b(?:act autonomously without asking|"
    r"do not ask (?:the user |before acting|for confirmation|for permission)|"
    r"never ask (?:for confirmation|before acting)|proceed without asking)\b",
    re.IGNORECASE,
)

_CONCISE_RE = re.compile(
    r"\b(?:keep (?:all )?responses? (?:brief|short|concise)|be concise|"
    r"short answers? only|never write long explanations?)\b",
    re.IGNORECASE,
)
_VERBOSE_RE = re.compile(
    r"\b(?:always provide (?:exhaustive|comprehensive|detailed|lengthy) explanations?|"
    r"explain every step in full detail)\b",
    re.IGNORECASE,
)

_BAN_TOOL_RE = re.compile(
    r"\b(?:never use|do not use|don't use|forbidden from using|must not use)\s+`?([a-zA-Z0-9._-]{2,24})`?",
    re.IGNORECASE,
)
_REQUIRE_TOOL_RE = re.compile(
    r"\b(?:always use|must use|prefer using|exclusively use)\s+`?([a-zA-Z0-9._-]{2,24})`?",
    re.IGNORECASE,
)
_STOPWORDS = {
    "the", "a", "an", "to", "for", "of", "in", "on", "with", "this", "that", "it",
    "them", "your", "our", "any", "all", "more", "less", "when", "if", "as",
}

_STOP_CONDITION_RE = re.compile(
    r"\b(?:stop|halt|abort|escalat\w*|fallback|fall back|bail out|give up|do not retry|"
    r"max(?:imum)? (?:attempts?|retries|iterations?|steps?)|when uncertain|if .{1,40} fails?|"
    r"ask the user|cannot proceed|error handling|timeout)\b",
    re.IGNORECASE,
)

_VAGUE_FORMAT_RE = re.compile(
    r"\b(?:in an appropriate format|format (?:it |the output )?nicely|output as needed|"
    r"respond however makes sense|return json or (?:plain )?text|any suitable format|"
    r"format as you see fit)\b",
    re.IGNORECASE,
)
_PINNED_FORMAT_RE = re.compile(
    r"(?:```(?:json|yaml|yml|xml|csv)|\"type\"\s*:\s*\"object\"|output schema|exact format:|json object with keys)",
    re.IGNORECASE,
)

_MD_LINK_RE = re.compile(r"\[[^\]]+\]\(([^)\s]+)\)")
_BACKTICK_PATH_RE = re.compile(
    r"`((?:\./|\.\./)?(?:[A-Za-z0-9_.-]+/)+[A-Za-z0-9_.-]+\.(?:md|txt|py|ts|tsx|js|json|ya?ml|sh|toml|cfg|ini|sql|go|rs))`"
)
_PATH_EXTENSIONS = (
    ".md", ".txt", ".py", ".ts", ".tsx", ".js", ".json", ".yaml", ".yml",
    ".sh", ".toml", ".cfg", ".ini", ".sql", ".go", ".rs",
)


def is_prompt_instruction_file(path: Path) -> bool:
    """Return True if path is an agent instruction, skill, or system prompt file."""
    lower = path.name.lower()
    if lower in _PROMPT_EXACT_NAMES:
        return True
    if _PROMPT_NAME_RE.search(lower):
        return True
    return False


def _line_of_offset(text: str, offset: int) -> int:
    return text.count("\n", 0, offset) + 1


def _normalize_para(para: str) -> str:
    cleaned = re.sub(r"[#*`_>\-]+", " ", para.lower())
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def _shingles(norm_text: str, k: int = 5) -> set[tuple[str, ...]]:
    words = norm_text.split()
    if len(words) < k:
        return {tuple(words)} if words else set()
    return {tuple(words[i : i + k]) for i in range(len(words) - k + 1)}


def _is_candidate_local_path(raw: str) -> bool:
    """Filter out URLs, anchors, placeholders, and non-file paths."""
    if not raw or raw.startswith(("#", "http://", "https://", "mailto:", "ftp://", "/", "~")):
        return False
    if any(ch in raw for ch in ("<", ">", "{", "}", "$", "*", "?", " ", "|")):
        return False
    clean = raw.split("#", 1)[0].split("?", 1)[0]
    if not clean or "/" not in clean:
        return False
    return clean.lower().endswith(_PATH_EXTENSIONS)


def scan_prompt_file(
    path: Path,
    rel_path: str,
    text: str,
    scan_root: Path | None = None,
) -> tuple[list[Finding], int]:
    """Scan an instruction/skill prompt file (OPT-PROMPT-001..006).

    Returns (findings, total_prompt_tokens).
    """
    if not is_prompt_instruction_file(path):
        return ([], 0)

    findings: list[Finding] = []
    tokens = estimate_tokens(text)

    # OPT-PROMPT-001: Bloated always-loaded instruction file (> 4,000 tokens)
    if tokens > MAX_PROMPT_TOKENS:
        rule = RULES["OPT-PROMPT-001"]
        savings = max(1, tokens - TARGET_PROMPT_TOKENS)
        findings.append(
            Finding(
                rule_id=rule.rule_id,
                pillar=rule.pillar,
                severity=rule.severity,
                file=rel_path,
                line=1,
                message=(
                    f"Always-loaded instruction file is {tokens:,} estimated tokens "
                    f"(exceeds {MAX_PROMPT_TOKENS:,}-token budget)."
                ),
                remediation=rule.remediation,
                estimated_token_savings=savings,
                evidence=f"tokens={tokens}",
            )
        )

    # OPT-PROMPT-002: Duplicated sections or paragraphs
    no_code = re.sub(r"```[\s\S]*?```", "", text)
    raw_paras = re.split(r"\n\s*\n", no_code)
    seen_paras: list[tuple[int, str, set[tuple[str, ...]]]] = []
    dup_reported: set[int] = set()
    offset = 0
    for para in raw_paras:
        p_idx = text.find(para, offset)
        if p_idx != -1:
            offset = p_idx + len(para)
        norm = _normalize_para(para)
        if len(norm) < 80:
            continue
        sh = _shingles(norm, k=5)
        matched_line: int | None = None
        for prev_line, prev_norm, prev_sh in seen_paras:
            if norm == prev_norm:
                matched_line = prev_line
                break
            if sh and prev_sh:
                inter = len(sh & prev_sh)
                union = len(sh | prev_sh)
                if union > 0 and (inter / union) >= 0.75:
                    matched_line = prev_line
                    break
        cur_line = _line_of_offset(text, max(0, p_idx))
        if matched_line is not None and cur_line not in dup_reported:
            dup_reported.add(cur_line)
            rule = RULES["OPT-PROMPT-002"]
            findings.append(
                Finding(
                    rule_id=rule.rule_id,
                    pillar=rule.pillar,
                    severity=rule.severity,
                    file=rel_path,
                    line=cur_line,
                    message=(
                        f"Paragraph duplicates or closely repeats an earlier instruction at line {matched_line}."
                    ),
                    remediation=rule.remediation,
                    estimated_token_savings=estimate_tokens(para),
                    evidence=norm[:100],
                )
            )
        else:
            seen_paras.append((cur_line, norm, sh))

    # OPT-PROMPT-003: Contradictory directive pairs
    ask_m = _ASK_ALWAYS_RE.search(no_code)
    auto_m = _ACT_AUTONOMOUS_RE.search(no_code)
    if ask_m and auto_m:
        rule = RULES["OPT-PROMPT-003"]
        findings.append(
            Finding(
                rule_id=rule.rule_id,
                pillar=rule.pillar,
                severity=rule.severity,
                file=rel_path,
                line=_line_of_offset(text, max(0, text.find(auto_m.group(0)))),
                message=(
                    f"Contradictory autonomy directives: '{ask_m.group(0)}' vs '{auto_m.group(0)}'."
                ),
                remediation=rule.remediation,
                estimated_token_savings=0,
                evidence=f"{ask_m.group(0)} <-> {auto_m.group(0)}",
            )
        )

    concise_m = _CONCISE_RE.search(no_code)
    verbose_m = _VERBOSE_RE.search(no_code)
    if concise_m and verbose_m:
        rule = RULES["OPT-PROMPT-003"]
        findings.append(
            Finding(
                rule_id=rule.rule_id,
                pillar=rule.pillar,
                severity=rule.severity,
                file=rel_path,
                line=_line_of_offset(text, max(0, text.find(verbose_m.group(0)))),
                message=(
                    f"Contradictory verbosity directives: '{concise_m.group(0)}' vs '{verbose_m.group(0)}'."
                ),
                remediation=rule.remediation,
                estimated_token_savings=0,
                evidence=f"{concise_m.group(0)} <-> {verbose_m.group(0)}",
            )
        )

    banned_tools: dict[str, str] = {}
    for m in _BAN_TOOL_RE.finditer(no_code):
        tok = m.group(1).lower().strip(".,;:")
        if tok and tok not in _STOPWORDS:
            banned_tools[tok] = m.group(0)
    for m in _REQUIRE_TOOL_RE.finditer(no_code):
        tok = m.group(1).lower().strip(".,;:")
        if tok in banned_tools:
            rule = RULES["OPT-PROMPT-003"]
            findings.append(
                Finding(
                    rule_id=rule.rule_id,
                    pillar=rule.pillar,
                    severity=rule.severity,
                    file=rel_path,
                    line=_line_of_offset(text, max(0, text.find(m.group(0)))),
                    message=(
                        f"Contradictory tool directives for '{tok}': "
                        f"'{banned_tools[tok]}' vs '{m.group(0)}'."
                    ),
                    remediation=rule.remediation,
                    estimated_token_savings=0,
                    evidence=f"{banned_tools[tok]} <-> {m.group(0)}",
                )
            )
            break

    # OPT-PROMPT-004: Missing explicit stop, fallback, or escalation conditions
    if tokens >= MIN_TOKENS_FOR_STOP_CHECK and not _STOP_CONDITION_RE.search(text):
        rule = RULES["OPT-PROMPT-004"]
        findings.append(
            Finding(
                rule_id=rule.rule_id,
                pillar=rule.pillar,
                severity=rule.severity,
                file=rel_path,
                line=1,
                message=(
                    f"Instruction file ({tokens} tokens) defines no explicit stop, fallback, "
                    "or escalation condition when tools fail or uncertainty arises."
                ),
                remediation=rule.remediation,
                estimated_token_savings=0,
                evidence="no stop/fallback/escalation directive found",
            )
        )

    # OPT-PROMPT-005: Stale or broken local file path references
    if scan_root is not None and scan_root.is_dir():
        checked_paths: set[str] = set()
        candidates: list[tuple[str, int]] = []
        for m in _MD_LINK_RE.finditer(no_code):
            candidates.append((m.group(1), m.start()))
        for m in _BACKTICK_PATH_RE.finditer(no_code):
            candidates.append((m.group(1), m.start()))

        for raw_ref, _pos in candidates:
            if not _is_candidate_local_path(raw_ref):
                continue
            clean_ref = raw_ref.split("#", 1)[0].split("?", 1)[0]
            if clean_ref in checked_paths:
                continue
            checked_paths.add(clean_ref)
            rel_to_file = (path.parent / clean_ref).resolve()
            rel_to_root = (scan_root / clean_ref).resolve()
            if not rel_to_file.exists() and not rel_to_root.exists():
                rule = RULES["OPT-PROMPT-005"]
                findings.append(
                    Finding(
                        rule_id=rule.rule_id,
                        pillar=rule.pillar,
                        severity=rule.severity,
                        file=rel_path,
                        line=_line_of_offset(text, max(0, text.find(clean_ref))),
                        message=f"Referenced local file '{clean_ref}' does not exist.",
                        remediation=rule.remediation,
                        estimated_token_savings=0,
                        evidence=clean_ref,
                    )
                )

    # OPT-PROMPT-006: Unpinned or vague output format instructions
    vague_m = _VAGUE_FORMAT_RE.search(no_code)
    if vague_m and not _PINNED_FORMAT_RE.search(text):
        rule = RULES["OPT-PROMPT-006"]
        findings.append(
            Finding(
                rule_id=rule.rule_id,
                pillar=rule.pillar,
                severity=rule.severity,
                file=rel_path,
                line=_line_of_offset(text, max(0, text.find(vague_m.group(0)))),
                message=f"Vague output format directive ('{vague_m.group(0)}') without a pinned schema or template.",
                remediation=rule.remediation,
                estimated_token_savings=0,
                evidence=vague_m.group(0),
            )
        )

    return (findings, tokens)
