"""End-to-end tests for CLI, SARIF 2.1.0, token estimator, and stdio MCP server."""

from __future__ import annotations

import io
import json
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from remmap_agent_optimize.cli import main as cli_main
from remmap_agent_optimize.mcp_server import handle_jsonrpc_message
from remmap_agent_optimize.rules import RULES
from remmap_agent_optimize.tokens import estimate_tokens


class TestCliSarifAndMcp(unittest.TestCase):
    def test_rule_registry_count_and_pillars(self):
        self.assertEqual(len(RULES), 23)
        pillars = {r.pillar for r in RULES.values()}
        self.assertEqual(
            pillars,
            {"mcp-schema", "prompt-efficiency", "cost-cache", "runtime-health"},
        )

    def test_token_estimator_monotonic_and_reasonable(self):
        self.assertEqual(estimate_tokens(""), 0)
        short_t = estimate_tokens("Hello world")
        long_t = estimate_tokens("Hello world " * 100)
        self.assertGreater(short_t, 0)
        self.assertGreater(long_t, short_t * 20)

    def test_cli_formats_and_fail_on_exit_codes(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "agent.py").write_text(
                "import requests\ndef go(u):\n    return requests.get(u)\n",
                encoding="utf-8",
            )
            sarif_out = root / "out.sarif"

            # High finding exists -> --fail-on high returns 1
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = cli_main(["scan", str(root), "--format", "text", "--fail-on", "high"])
            self.assertEqual(rc, 1)
            self.assertIn("Token & Optimization Summary:", buf.getvalue())
            self.assertIn("OPT-HEALTH-002", buf.getvalue())

            # --fail-on never returns 0
            buf_json = io.StringIO()
            with redirect_stdout(buf_json):
                rc_json = cli_main(["scan", str(root), "--format", "json", "--fail-on", "never"])
            self.assertEqual(rc_json, 0)
            parsed = json.loads(buf_json.getvalue())
            self.assertEqual(parsed["summary"]["by_severity"]["high"], 1)

            # Markdown output
            buf_md = io.StringIO()
            with redirect_stdout(buf_md):
                rc_md = cli_main(["scan", str(root), "--format", "markdown", "--fail-on", "never"])
            self.assertEqual(rc_md, 0)
            self.assertIn("| Health Score |", buf_md.getvalue())

            # SARIF 2.1.0 output to file
            rc_sarif = cli_main(
                ["scan", str(root), "--format", "sarif", "--fail-on", "never", "--output", str(sarif_out)]
            )
            self.assertEqual(rc_sarif, 0)
            sarif = json.loads(sarif_out.read_text(encoding="utf-8"))
            self.assertEqual(sarif["version"], "2.1.0")
            self.assertEqual(sarif["runs"][0]["tool"]["driver"]["name"], "remmap-agent-optimize")
            self.assertEqual(sarif["runs"][0]["results"][0]["ruleId"], "OPT-HEALTH-002")

            # list-rules
            buf_rules = io.StringIO()
            with redirect_stdout(buf_rules):
                rc_rules = cli_main(["list-rules"])
            self.assertEqual(rc_rules, 0)
            self.assertIn("OPT-MCP-001", buf_rules.getvalue())
            self.assertIn("OPT-HEALTH-006", buf_rules.getvalue())

    def test_mcp_server_jsonrpc_handlers_and_stdio_smoke(self):
        init_resp = handle_jsonrpc_message({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
        self.assertIsNotNone(init_resp)
        self.assertEqual(init_resp["result"]["serverInfo"]["name"], "remmap-agent-optimize")

        list_resp = handle_jsonrpc_message({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
        tool_names = [t["name"] for t in list_resp["result"]["tools"]]
        self.assertEqual(tool_names, ["scan_agent_optimization", "estimate_schema_tokens"])

        # Call estimate_schema_tokens
        sample_schema = json.dumps({
            "tools": [
                {
                    "name": "ping_host",
                    "description": "Ping a host.",
                    "inputSchema": {
                        "type": "object",
                        "additionalProperties": False,
                        "properties": {"host": {"type": "string"}},
                    },
                }
            ]
        })
        est_resp = handle_jsonrpc_message({
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {"name": "estimate_schema_tokens", "arguments": {"schema_json": sample_schema}},
        })
        self.assertFalse(est_resp["result"]["isError"])
        est_payload = json.loads(est_resp["result"]["content"][0]["text"])
        self.assertEqual(est_payload["tool_count"], 1)
        self.assertGreater(est_payload["total_tokens"], 10)

        # End-to-end subprocess stdio test
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "clean.py"
            p.write_text("x = 1\n", encoding="utf-8")
            requests_payload = "\n".join([
                json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}}),
                json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}),
                json.dumps({
                    "jsonrpc": "2.0",
                    "id": 2,
                    "method": "tools/call",
                    "params": {"name": "scan_agent_optimization", "arguments": {"path": str(p)}},
                }),
            ]) + "\n"
            proc = subprocess.run(
                [sys.executable, "-m", "remmap_agent_optimize", "mcp"],
                input=requests_payload,
                text=True,
                capture_output=True,
                timeout=15,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            out_lines = [json.loads(line) for line in proc.stdout.strip().splitlines()]
            self.assertEqual(len(out_lines), 2)
            scan_data = json.loads(out_lines[1]["result"]["content"][0]["text"])
            self.assertEqual(scan_data["summary"]["health_score"], 100)


if __name__ == "__main__":
    unittest.main()
