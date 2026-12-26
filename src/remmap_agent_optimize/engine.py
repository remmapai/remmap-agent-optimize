"""Core scan orchestration engine for remmap-agent-optimize."""

from __future__ import annotations

from pathlib import Path

from . import __version__
from .models import (
    SEVERITY_ORDER,
    SEVERITY_PENALTY,
    Finding,
    ScanResult,
    ScanSummary,
    ToolSchemaStats,
)
from .scanner_cost import scan_cost_file
from .scanner_health import scan_health_file
from .scanner_mcp import scan_mcp_json
from .scanner_prompt import is_prompt_instruction_file, scan_prompt_file

_SKIP_DIRS: set[str] = {
    ".git",
    ".hg",
    ".svn",
    "node_modules",
    "__pycache__",
    ".venv",
    "venv",
    ".mypy_cache",
    ".pytest_cache",
    ".ruff_cache",
    "dist",
    "build",
    ".eggs",
    ".tox",
    "coverage",
    "target",
}

_SCANNABLE_SUFFIXES: set[str] = {
    ".json",
    ".md",
    ".txt",
    ".py",
    ".ts",
    ".tsx",
    ".js",
    ".mjs",
    ".cjs",
    ".yaml",
    ".yml",
}

MAX_FILE_BYTES = 2 * 1024 * 1024  # 2 MB cap per file


def _discover_files(target: Path) -> list[Path]:
    if target.is_file():
        return [target]
    files: list[Path] = []
    for item in sorted(target.rglob("*")):
        if not item.is_file():
            continue
        if any(part in _SKIP_DIRS for part in item.relative_to(target).parts):
            continue
        if item.suffix.lower() in _SCANNABLE_SUFFIXES or is_prompt_instruction_file(item):
            files.append(item)
    return files


def _compute_health_score(findings: list[Finding]) -> int:
    """Compute a 0-100 health score from findings, capped cleanly at 0."""
    penalty = sum(SEVERITY_PENALTY.get(f.severity, 2) for f in findings)
    return max(0, 100 - penalty)


def scan_path(target_path: str | Path) -> ScanResult:
    """Scan a file or directory across all 4 RemMap Agent Optimization pillars."""
    target = Path(target_path).resolve()
    if not target.exists():
        raise FileNotFoundError(f"Target path does not exist: {target_path}")

    files = _discover_files(target)

    findings: list[Finding] = []
    schema_stats: list[ToolSchemaStats] = []
    total_prompt_tokens = 0
    files_scanned = 0

    for fpath in files:
        try:
            if fpath.stat().st_size > MAX_FILE_BYTES:
                continue
            text = fpath.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue

        files_scanned += 1
        rel_path = (
            fpath.name
            if target.is_file()
            else str(fpath.relative_to(target)).replace("\\", "/")
        )

        # Pillar 1: MCP & Tool-Schema Token Bloat
        if fpath.suffix.lower() == ".json":
            mcp_findings, stats = scan_mcp_json(fpath, rel_path, text)
            findings.extend(mcp_findings)
            if stats is not None:
                schema_stats.append(stats)

        # Pillar 2: Instruction & Skill Prompt Optimization
        prompt_findings, p_tokens = scan_prompt_file(
            fpath,
            rel_path,
            text,
            scan_root=target if target.is_dir() else None,
        )
        findings.extend(prompt_findings)
        total_prompt_tokens += p_tokens

        # Pillar 3: Prompt-Cache & Model-Tier Cost Efficiency
        findings.extend(scan_cost_file(fpath, rel_path, text))

        # Pillar 4: Agent Runtime Health & Loop Guardrails
        findings.extend(scan_health_file(fpath, rel_path, text))

    findings.sort(
        key=lambda f: (-SEVERITY_ORDER.get(f.severity, 0), f.file, f.line, f.rule_id)
    )

    by_severity = {"high": 0, "medium": 0, "low": 0}
    by_pillar: dict[str, int] = {
        "mcp-schema": 0,
        "prompt-efficiency": 0,
        "cost-cache": 0,
        "runtime-health": 0,
    }
    for f in findings:
        by_severity[f.severity] = by_severity.get(f.severity, 0) + 1
        by_pillar[f.pillar] = by_pillar.get(f.pillar, 0) + 1

    total_schema_tokens = sum(s.total_tokens for s in schema_stats)
    reclaimable = sum(f.estimated_token_savings for f in findings)
    health_score = _compute_health_score(findings)

    summary = ScanSummary(
        files_scanned=files_scanned,
        total_findings=len(findings),
        by_severity=by_severity,
        by_pillar=by_pillar,
        total_schema_tokens=total_schema_tokens,
        total_prompt_tokens=total_prompt_tokens,
        estimated_reclaimable_tokens=reclaimable,
        health_score=health_score,
    )

    return ScanResult(
        target=str(target_path),
        version=__version__,
        summary=summary,
        findings=findings,
        schema_stats=schema_stats,
    )
