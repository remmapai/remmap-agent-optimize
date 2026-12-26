"""Core data models for remmap-agent-optimize."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

SEVERITY_ORDER: dict[str, int] = {
    "low": 1,
    "medium": 2,
    "high": 3,
}

SEVERITY_TO_SARIF: dict[str, str] = {
    "high": "error",
    "medium": "warning",
    "low": "note",
}

SEVERITY_PENALTY: dict[str, int] = {
    "high": 12,
    "medium": 5,
    "low": 2,
}


@dataclass(frozen=True)
class RuleSpec:
    """Metadata for a single optimization or health rule."""

    rule_id: str
    title: str
    pillar: str
    severity: str
    description: str
    remediation: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class Finding:
    """A single optimization or health finding."""

    rule_id: str
    pillar: str
    severity: str
    file: str
    line: int
    message: str
    remediation: str
    estimated_token_savings: int = 0
    evidence: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "rule_id": self.rule_id,
            "pillar": self.pillar,
            "severity": self.severity,
            "file": self.file,
            "line": self.line,
            "message": self.message,
            "remediation": self.remediation,
            "estimated_token_savings": self.estimated_token_savings,
            "evidence": self.evidence,
        }


@dataclass
class ToolSchemaStats:
    """Token and structural statistics for a single tool or schema file."""

    file: str
    format: str
    tool_count: int
    total_tokens: int
    total_bytes: int
    total_chars: int
    max_schema_depth: int
    per_tool_tokens: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ScanSummary:
    """Aggregate summary metrics for a scan."""

    files_scanned: int
    total_findings: int
    by_severity: dict[str, int]
    by_pillar: dict[str, int]
    total_schema_tokens: int
    total_prompt_tokens: int
    estimated_reclaimable_tokens: int
    health_score: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ScanResult:
    """Complete result of scanning a file or directory."""

    target: str
    version: str
    summary: ScanSummary
    findings: list[Finding]
    schema_stats: list[ToolSchemaStats] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "target": self.target,
            "version": self.version,
            "summary": self.summary.to_dict(),
            "findings": [f.to_dict() for f in self.findings],
            "schema_stats": [s.to_dict() for s in self.schema_stats],
        }
