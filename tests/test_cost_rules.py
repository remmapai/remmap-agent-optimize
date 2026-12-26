"""Positive and negative unit tests for Pillar 3 (OPT-COST-001..005)."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from remmap_agent_optimize.engine import scan_path


class TestCostRules(unittest.TestCase):
    def _scan_file(self, filename: str, content: str):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / filename
            p.write_text(content, encoding="utf-8")
            return scan_path(p)

    def test_clean_python_agent_zero_cost_findings(self):
        code = '''
from datetime import datetime
import subprocess

SYSTEM_PROMPT = """You are a precise code review assistant.
Follow repository conventions and report concise findings.
"""

def classify_intent(client, text: str):
    return client.chat.completions.create(
        model="gpt-4o-mini",
        max_tokens=256,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Timestamp: {datetime.now().isoformat()}\\n{text}"},
        ],
    )

@tool
def run_git_status():
    try:
        res = subprocess.run(["git", "status"], capture_output=True, text=True, timeout=15)
        return res.stdout[:4000]
    except Exception as exc:
        return {"error": str(exc)}
'''
        res = self._scan_file("agent.py", code)
        cost_ids = [f.rule_id for f in res.findings if f.pillar == "cost-cache"]
        self.assertEqual(cost_ids, [])

    def test_opt_cost_001_prompt_cache_prefix_breakage(self):
        py_code = '''
from datetime import datetime
SYSTEM_PROMPT = f"Current time: {datetime.now().isoformat()}\\nYou are a helpful coding assistant with many rules."
'''
        res = self._scan_file("agent.py", py_code)
        self.assertIn("OPT-COST-001", [f.rule_id for f in res.findings])

        yaml_cfg = '''
agent:
  name: support
  system_prompt: |
    {{timestamp}} Request {{request_id}}
    You are a support assistant. Follow all company guidelines carefully.
'''
        res_yaml = self._scan_file("agent.yaml", yaml_cfg)
        self.assertIn("OPT-COST-001", [f.rule_id for f in res_yaml.findings])

    def test_opt_cost_002_model_tier_mismatch(self):
        code = '''
def route_user_intent(client, message: str):
    return client.messages.create(
        model="claude-opus-4-1",
        max_tokens=64,
        messages=[{"role": "user", "content": message}],
    )
'''
        res = self._scan_file("router.py", code)
        self.assertIn("OPT-COST-002", [f.rule_id for f in res.findings])

    def test_opt_cost_003_unbounded_tool_output(self):
        code = '''
import subprocess

@mcp.tool()
def fetch_system_logs():
    try:
        proc = subprocess.run(["dmesg"], capture_output=True, text=True, timeout=10)
        return proc.stdout
    except Exception as exc:
        return str(exc)
'''
        res = self._scan_file("tools.py", code)
        self.assertIn("OPT-COST-003", [f.rule_id for f in res.findings])

    def test_opt_cost_004_missing_max_tokens(self):
        code = '''
def answer_question(client, prompt: str):
    return client.chat.completions.create(
        model="gpt-4o",
        messages=[{"role": "user", "content": prompt}],
    )
'''
        res = self._scan_file("llm.py", code)
        self.assertIn("OPT-COST-004", [f.rule_id for f in res.findings])

    def test_opt_cost_005_missing_prompt_caching_on_large_prompt(self):
        big_prompt = "\n".join(
            f"Policy guideline {i}: Always verify security boundary {i} and record audit event {i} before responding."
            for i in range(160)
        )
        code = f'''
SYSTEM_PROMPT = """{big_prompt}"""

def run_agent(client, query: str):
    return client.messages.create(
        model="claude-sonnet-4-5",
        max_tokens=1024,
        system=SYSTEM_PROMPT,
        messages=[{{"role": "user", "content": query}}],
    )
'''
        res = self._scan_file("big_prompt.py", code)
        self.assertIn("OPT-COST-005", [f.rule_id for f in res.findings])
        self.assertGreater(res.summary.estimated_reclaimable_tokens, 1000)

        # Negative test: adding cache_control suppresses OPT-COST-005
        cached_code = code.replace(
            'system=SYSTEM_PROMPT,',
            'system=[{"type": "text", "text": SYSTEM_PROMPT, "cache_control": {"type": "ephemeral"}}],',
        )
        res_clean = self._scan_file("big_prompt_cached.py", cached_code)
        self.assertNotIn("OPT-COST-005", [f.rule_id for f in res_clean.findings])



    def test_ts_cost_rules_positive_and_negative(self):
        bad_ts = """
const systemPrompt = `${new Date().toISOString()} You are an assistant.`;
async function classifyTicket(text: string) {
  return client.chat.completions.create({
    model: "gpt-5-pro",
    messages: [{ role: "user", content: text }]
  });
}
server.tool("fetch_logs", async () => {
  const res = await fetch("https://example.com/logs");
  return await res.text();
});
"""
        res = self._scan_file("agent.ts", bad_ts)
        ids = {f.rule_id for f in res.findings}
        self.assertIn("OPT-COST-001", ids)
        self.assertIn("OPT-COST-002", ids)
        self.assertIn("OPT-COST-003", ids)
        self.assertIn("OPT-COST-004", ids)

if __name__ == "__main__":
    unittest.main()
