"""Positive and negative unit tests for Pillar 2 (OPT-PROMPT-001..006)."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from remmap_agent_optimize.engine import scan_path


class TestPromptRules(unittest.TestCase):
    def test_clean_agents_md_zero_findings(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "docs").mkdir()
            (root / "docs" / "runbook.md").write_text("# Runbook\n", encoding="utf-8")
            agents = root / "AGENTS.md"
            agents.write_text(
                "# Agent Instructions\n\n"
                "Follow [the runbook](docs/runbook.md) for deployment checks.\n\n"
                "## Stop & Escalation\n\n"
                "If a tool fails twice or requirements are ambiguous, stop and ask the user.\n\n"
                "## Output Format\n\n"
                "Return a JSON object matching:\n"
                "```json\n{\"status\": \"ok\", \"summary\": \"string\"}\n```\n",
                encoding="utf-8",
            )
            res = scan_path(root)
            self.assertEqual(res.findings, [])
            self.assertGreater(res.summary.total_prompt_tokens, 20)

    def test_opt_prompt_001_bloated_instruction_file(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "CLAUDE.md"
            # Generate > 4000 unique tokens so only OPT-PROMPT-001 triggers (not dup)
            lines = ["# Guide", "", "Stop and ask the user if any command fails.", ""]
            for i in range(450):
                lines.append(
                    f"Rule {i}: Verify module_{i} configuration parameter alpha_{i} and beta_{i} "
                    f"before invoking deployment pipeline stage_{i} in environment cluster_{i}."
                )
            p.write_text("\n".join(lines), encoding="utf-8")
            res = scan_path(p)
            self.assertIn("OPT-PROMPT-001", [f.rule_id for f in res.findings])
            self.assertGreater(res.summary.estimated_reclaimable_tokens, 1000)

    def test_opt_prompt_002_duplicated_paragraphs(self):
        para = (
            "Always run the complete offline unit test suite before pushing changes to the main "
            "branch and confirm that every single assertion passes cleanly without warnings."
        )
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "AGENTS.md"
            p.write_text(f"# Rules\n\n{para}\n\n## Reminder\n\n{para}\n\nStop if tests fail.\n", encoding="utf-8")
            res = scan_path(p)
            self.assertIn("OPT-PROMPT-002", [f.rule_id for f in res.findings])

    def test_opt_prompt_003_contradictory_directives(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "SKILL.md"
            p.write_text(
                "# Deploy Skill\n\n"
                "Always ask before making any repository changes.\n\n"
                "Act autonomously without asking to keep deployments fast.\n\n"
                "Never use curl for health checks. Always use curl for local endpoints.\n\n"
                "Stop if deployment fails.\n",
                encoding="utf-8",
            )
            res = scan_path(p)
            c_findings = [f for f in res.findings if f.rule_id == "OPT-PROMPT-003"]
            self.assertGreaterEqual(len(c_findings), 2)

    def test_opt_prompt_004_missing_stop_condition(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "AGENTS.md"
            # >250 tokens without any stop/fallback/escalation language
            body = "\n\n".join(
                f"Section {i}: Inspect repository component_{i}, analyze code structure, "
                f"review naming conventions, update documentation notes, verify formatting rules, "
                f"and keep pull request descriptions aligned with team engineering standards."
                for i in range(18)
            )
            p.write_text(f"# Engineering Guide\n\n{body}\n", encoding="utf-8")
            res = scan_path(p)
            self.assertIn("OPT-PROMPT-004", [f.rule_id for f in res.findings])

    def test_opt_prompt_005_broken_local_path_reference(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            p = root / "AGENTS.md"
            p.write_text(
                "# Agent\n\nRead `docs/nonexistent_guide.md` before editing.\n"
                "Stop if blocked.\n",
                encoding="utf-8",
            )
            res = scan_path(root)
            self.assertIn("OPT-PROMPT-005", [f.rule_id for f in res.findings])

    def test_opt_prompt_006_vague_output_format(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "system_prompt.md"
            p.write_text(
                "# Summarizer\n\nSummarize the logs and return the result in an appropriate format.\n"
                "Stop if input is empty.\n",
                encoding="utf-8",
            )
            res = scan_path(p)
            self.assertIn("OPT-PROMPT-006", [f.rule_id for f in res.findings])


if __name__ == "__main__":
    unittest.main()
