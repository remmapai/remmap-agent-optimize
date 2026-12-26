"""Positive and negative unit tests for Pillar 4 (OPT-HEALTH-001..006)."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from remmap_agent_optimize.engine import scan_path


class TestHealthRules(unittest.TestCase):
    def _scan_file(self, filename: str, content: str):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / filename
            p.write_text(content, encoding="utf-8")
            return scan_path(p)

    def test_clean_python_agent_zero_health_findings(self):
        code = '''
import asyncio
import random
import time
import requests

SEM = asyncio.Semaphore(4)

def build_executor(agent, tools):
    return AgentExecutor(agent=agent, tools=tools, max_iterations=15)

@tool
def fetch_status(url: str):
    for attempt in range(3):
        try:
            resp = requests.get(url, timeout=15)
            return resp.text[:4000]
        except Exception as exc:
            if attempt == 2:
                return {"error": str(exc)}
            time.sleep((2 ** attempt) + random.uniform(0, 0.5))

async def run_batch(agent_tasks):
    async def guarded(t):
        async with SEM:
            return await t
    return await asyncio.gather(*[guarded(t) for t in agent_tasks])
'''
        res = self._scan_file("healthy_agent.py", code)
        health_ids = [f.rule_id for f in res.findings if f.pillar == "runtime-health"]
        self.assertEqual(health_ids, [])

    def test_opt_health_001_missing_loop_caps(self):
        code = '''
executor = AgentExecutor(agent=my_agent, tools=my_tools)
result = graph.invoke({"messages": []})
'''
        res = self._scan_file("runner.py", code)
        h1 = [f for f in res.findings if f.rule_id == "OPT-HEALTH-001"]
        self.assertEqual(len(h1), 2)

    def test_opt_health_002_missing_timeouts(self):
        code = '''
import requests, subprocess

def check_endpoint(url):
    r = requests.get(url)
    p = subprocess.run(["echo", "ok"], capture_output=True)
    return r.status_code, p.returncode
'''
        res = self._scan_file("net.py", code)
        h2 = [f for f in res.findings if f.rule_id == "OPT-HEALTH-002"]
        self.assertEqual(len(h2), 2)

    def test_opt_health_003_unbounded_retries_and_constant_sleep(self):
        code = '''
import time

client = OpenAI(max_retries=None)

def poll_api():
    while True:
        try:
            return call_remote()
        except Exception:
            time.sleep(1)
'''
        res = self._scan_file("retry.py", code)
        h3 = [f for f in res.findings if f.rule_id == "OPT-HEALTH-003"]
        self.assertGreaterEqual(len(h3), 2)

    def test_opt_health_004_unbounded_fanout(self):
        code = '''
import asyncio

async def fan_out_subagents(prompts):
    return await asyncio.gather(*[run_subagent(p) for p in prompts])
'''
        res = self._scan_file("fanout.py", code)
        self.assertIn("OPT-HEALTH-004", [f.rule_id for f in res.findings])

    def test_opt_health_005_unhandled_tool_io(self):
        code = '''
import requests

@tool
def lookup_weather(city: str):
    resp = requests.get(f"https://example.com/{city}", timeout=10)
    return resp.text[:1000]
'''
        res = self._scan_file("tool_no_try.py", code)
        self.assertIn("OPT-HEALTH-005", [f.rule_id for f in res.findings])

    def test_opt_health_006_a2a_agent_card_positive_and_negative(self):
        bad_card = {
            "name": "ops-agent",
            "url": "https://agent.example.com",
            "skills": [
                {
                    "id": "triage",
                    "name": "Triage",
                    "description": "A" * 350,
                }
            ],
        }
        res_bad = self._scan_file("agent.json", json.dumps(bad_card))
        self.assertIn("OPT-HEALTH-006", [f.rule_id for f in res_bad.findings])

        clean_card = {
            "name": "ops-agent",
            "url": "https://agent.example.com",
            "capabilities": {"streaming": True, "pushNotifications": False},
            "authentication": {"schemes": ["oauth2"]},
            "defaultInputModes": ["text/plain"],
            "defaultOutputModes": ["application/json"],
            "skills": [
                {
                    "id": "triage",
                    "name": "Triage",
                    "description": "Classify incoming alerts and return structured severity.",
                }
            ],
        }
        res_clean = self._scan_file("agent.json", json.dumps(clean_card))
        self.assertNotIn("OPT-HEALTH-006", [f.rule_id for f in res_clean.findings])



    def test_ts_health_rules_positive(self):
        bad_ts = """
async function runLoop() {
  while (true) {
    const res = await fetch("https://example.com/api");
    if (!res.ok) break;
    await call_agent_tool_calls(res);
  }
}
async function fanOut(tasks: any[]) {
  return Promise.all(tasks.map((t) => runSubagent(t)));
}
server.tool("read_api", async () => {
  const r = await fetch("https://example.com/data");
  return await r.text();
});
"""
        res = self._scan_file("runner.ts", bad_ts)
        ids = {f.rule_id for f in res.findings}
        self.assertIn("OPT-HEALTH-001", ids)
        self.assertIn("OPT-HEALTH-002", ids)
        self.assertIn("OPT-HEALTH-004", ids)
        self.assertIn("OPT-HEALTH-005", ids)

if __name__ == "__main__":
    unittest.main()
