"""Output formatters: text, JSON, Markdown, and SARIF 2.1.0."""

from __future__ import annotations

import json
from typing import Any

from .models import SEVERITY_TO_SARIF, ScanResult
from .rules import RULES


def format_text(result: ScanResult) -> str:
    """Format scan result as crisp human-readable terminal text."""
    s = result.summary
    lines: list[str] = [
        f"RemMap Agent Optimize v{result.version} — {result.target}",
        "=" * 68,
        "Token & Optimization Summary:",
        f"  Health Score:                 {s.health_score}/100",
        f"  Files Scanned:                {s.files_scanned}",
        f"  Total Findings:               {s.total_findings} "
        f"(high={s.by_severity['high']}, medium={s.by_severity['medium']}, low={s.by_severity['low']})",
        f"  Total Schema Tokens:          {s.total_schema_tokens:,}",
        f"  Total Prompt Tokens:          {s.total_prompt_tokens:,}",
        f"  Estimated Reclaimable Tokens: {s.estimated_reclaimable_tokens:,}",
        "",
    ]

    if result.schema_stats:
        lines.append("Tool Schema Breakdown:")
        for st in result.schema_stats:
            lines.append(
                f"  - {st.file} ({st.format}): {st.tool_count} tools, "
                f"{st.total_tokens:,} tokens, max depth {st.max_schema_depth}"
            )
        lines.append("")

    if not result.findings:
        lines.append("No optimization or health issues found.")
        return "\n".join(lines)

    lines.append("Findings:")
    for f in result.findings:
        sev = f.severity.upper().ljust(6)
        savings_tag = (
            f" [~{f.estimated_token_savings:,} tokens reclaimable]"
            if f.estimated_token_savings > 0
            else ""
        )
        lines.append(f"  [{sev}] {f.rule_id} {f.file}:{f.line}{savings_tag}")
        lines.append(f"           {f.message}")
        lines.append(f"           Fix: {f.remediation}")
    return "\n".join(lines)


def format_json(result: ScanResult) -> str:
    """Format scan result as pretty JSON."""
    return json.dumps(result.to_dict(), indent=2, ensure_ascii=False)


def format_markdown(result: ScanResult) -> str:
    """Format scan result as a GitHub-flavored Markdown report."""
    s = result.summary
    lines: list[str] = [
        f"# RemMap Agent Optimize Report (`v{result.version}`)",
        "",
        f"**Target:** `{result.target}`",
        "",
        "## Token & Optimization Summary",
        "",
        "| Metric | Value |",
        "| --- | ---: |",
        f"| Health Score | **{s.health_score} / 100** |",
        f"| Files Scanned | {s.files_scanned} |",
        f"| Findings (High / Medium / Low) | {s.by_severity['high']} / {s.by_severity['medium']} / {s.by_severity['low']} |",
        f"| Total Tool-Schema Tokens | {s.total_schema_tokens:,} |",
        f"| Total Instruction-Prompt Tokens | {s.total_prompt_tokens:,} |",
        f"| Estimated Reclaimable Tokens | **{s.estimated_reclaimable_tokens:,}** |",
        "",
    ]

    if not result.findings:
        lines.append("No optimization or health issues found.")
        return "\n".join(lines)

    lines.extend([
        "## Findings",
        "",
        "| Severity | Rule | Location | Message | Reclaimable Tokens |",
        "| --- | --- | --- | --- | ---: |",
    ])
    for f in result.findings:
        msg = f.message.replace("|", "\\|")
        sav = f"{f.estimated_token_savings:,}" if f.estimated_token_savings > 0 else "—"
        lines.append(
            f"| {f.severity.upper()} | `{f.rule_id}` | `{f.file}:{f.line}` | {msg} | {sav} |"
        )
    return "\n".join(lines)


def format_sarif(result: ScanResult) -> str:
    """Format scan result as valid SARIF 2.1.0 JSON."""
    triggered_ids = sorted({f.rule_id for f in result.findings})
    sarif_rules: list[dict[str, Any]] = []
    for rid in triggered_ids:
        spec = RULES[rid]
        sarif_rules.append(
            {
                "id": spec.rule_id,
                "name": spec.rule_id.replace("-", ""),
                "shortDescription": {"text": spec.title},
                "fullDescription": {"text": spec.description},
                "help": {
                    "text": spec.remediation,
                    "markdown": f"**Remediation:** {spec.remediation}",
                },
                "defaultConfiguration": {
                    "level": SEVERITY_TO_SARIF.get(spec.severity, "warning")
                },
                "properties": {
                    "pillar": spec.pillar,
                    "tags": ["ai-agent", "optimization", spec.pillar],
                },
            }
        )

    sarif_results: list[dict[str, Any]] = []
    for f in result.findings:
        sarif_results.append(
            {
                "ruleId": f.rule_id,
                "level": SEVERITY_TO_SARIF.get(f.severity, "warning"),
                "message": {"text": f"{f.message} Fix: {f.remediation}"},
                "locations": [
                    {
                        "physicalLocation": {
                            "artifactLocation": {"uri": f.file},
                            "region": {"startLine": max(1, f.line)},
                        }
                    }
                ],
                "properties": {
                    "pillar": f.pillar,
                    "severity": f.severity,
                    "estimated_token_savings": f.estimated_token_savings,
                    "evidence": f.evidence,
                },
            }
        )

    sarif: dict[str, Any] = {
        "$schema": "https://json.schemastore.org/sarif-2.1.0.json",
        "version": "2.1.0",
        "runs": [
            {
                "tool": {
                    "driver": {
                        "name": "remmap-agent-optimize",
                        "version": result.version,
                        "informationUri": "https://github.com/remmapai/remmap-agent-optimize",
                        "rules": sarif_rules,
                    }
                },
                "results": sarif_results,
                "properties": {
                    "summary": result.summary.to_dict(),
                },
            }
        ],
    }
    return json.dumps(sarif, indent=2, ensure_ascii=False)
