"""Positive and negative unit tests for Pillar 1 (OPT-MCP-001..006)."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from remmap_agent_optimize.engine import scan_path


def _clean_tool(name: str, desc: str = "Fetch a single billing invoice by ID.") -> dict:
    return {
        "name": name,
        "description": desc,
        "inputSchema": {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "invoice_id": {"type": "string", "description": "Invoice identifier."},
                "status": {
                    "type": "string",
                    "enum": ["open", "paid", "void"],
                    "description": "Invoice status filter.",
                },
                "email": {"type": "string", "format": "email"},
                "tags": {
                    "type": "array",
                    "items": {"type": "string"},
                    "maxItems": 20,
                },
                "query": {"type": "string", "maxLength": 256},
            },
            "required": ["invoice_id"],
        },
    }


class TestMcpRules(unittest.TestCase):
    def _scan_json(self, filename: str, payload: object):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / filename
            p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            return scan_path(p)

    def test_clean_manifest_zero_findings(self):
        res = self._scan_json(
            "tools.json",
            {
                "result": {
                    "tools": [
                        _clean_tool("get_invoice"),
                        _clean_tool("cancel_subscription", "Cancel an active subscription by ID."),
                    ]
                }
            },
        )
        self.assertEqual(res.findings, [])
        self.assertEqual(res.summary.health_score, 100)
        self.assertGreater(res.summary.total_schema_tokens, 50)

    def test_opt_mcp_001_oversized_tool_set_and_mcp_servers(self):
        # >20 tools
        many_tools = [_clean_tool(f"inspect_resource_{i}") for i in range(25)]
        res = self._scan_json("tools.json", {"tools": many_tools})
        ids = [f.rule_id for f in res.findings]
        self.assertIn("OPT-MCP-001", ids)
        self.assertGreater(res.summary.estimated_reclaimable_tokens, 0)

        # >10 mcpServers
        servers = {f"srv_{i}": {"command": "npx", "args": [f"pkg-{i}"]} for i in range(12)}
        res_cfg = self._scan_json("mcp.json", {"mcpServers": servers})
        self.assertIn("OPT-MCP-001", [f.rule_id for f in res_cfg.findings])

    def test_opt_mcp_001_negative_at_limit(self):
        twenty_tools = [_clean_tool(f"inspect_resource_{i}") for i in range(20)]
        res = self._scan_json("tools.json", {"tools": twenty_tools})
        self.assertNotIn("OPT-MCP-001", [f.rule_id for f in res.findings])

    def test_opt_mcp_002_verbose_description(self):
        verbose = (
            "This tool connects to the internal billing ledger and retrieves complete invoice "
            "records including line items, tax jurisdiction details, customer metadata, payment "
            "intent history, refund adjustments, credit notes, and currency conversion logs. "
            "Use this tool whenever you need detailed billing information for reporting or audits."
        )
        self.assertGreater(len(verbose), 300)
        res = self._scan_json("tools.json", {"tools": [_clean_tool("get_invoice", verbose)]})
        self.assertIn("OPT-MCP-002", [f.rule_id for f in res.findings])
        self.assertGreater(res.summary.estimated_reclaimable_tokens, 0)

    def test_opt_mcp_003_deep_nesting_and_duplicate_descriptions(self):
        deep_schema = {
            "name": "deep_query",
            "description": "Run a deeply nested filter query.",
            "inputSchema": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "l1": {
                        "type": "object",
                        "properties": {
                            "l2": {
                                "type": "object",
                                "properties": {
                                    "l3": {
                                        "type": "object",
                                        "properties": {
                                            "l4": {
                                                "type": "object",
                                                "properties": {
                                                    "l5": {"type": "string"}
                                                },
                                            }
                                        },
                                    }
                                },
                            }
                        },
                    }
                },
            },
        }
        res_deep = self._scan_json("tools.json", {"tools": [deep_schema]})
        self.assertIn("OPT-MCP-003", [f.rule_id for f in res_deep.findings])

        repeated_desc = "The unique organization tenant identifier used to scope every API request."
        dup_tools = [
            {
                "name": f"check_item_{i}",
                "description": "Check an item.",
                "inputSchema": {
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {"tenant_id": {"type": "string", "description": repeated_desc}},
                },
            }
            for i in range(3)
        ]
        res_dup = self._scan_json("tools.json", {"tools": dup_tools})
        self.assertIn("OPT-MCP-003", [f.rule_id for f in res_dup.findings])

    def test_opt_mcp_004_unconstrained_parameters(self):
        bad = {
            "name": "filter_tickets",
            "description": "Filter support tickets.",
            "inputSchema": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "status": {"type": "string", "description": "Ticket status."},
                    "email": {"type": "string"},
                    "untyped_field": {"description": "Anything."},
                },
            },
        }
        res = self._scan_json("tools.json", {"tools": [bad]})
        self.assertIn("OPT-MCP-004", [f.rule_id for f in res.findings])

    def test_opt_mcp_005_overlapping_and_generic_names(self):
        res_overlap = self._scan_json(
            "tools.json",
            {"tools": [_clean_tool("get_user"), _clean_tool("fetch_user")]},
        )
        self.assertIn("OPT-MCP-005", [f.rule_id for f in res_overlap.findings])

        res_generic = self._scan_json(
            "tools.json",
            {"tools": [_clean_tool("get_data")]},
        )
        self.assertIn("OPT-MCP-005", [f.rule_id for f in res_generic.findings])

    def test_opt_mcp_006_missing_strict_bounds(self):
        unbounded = {
            "type": "function",
            "function": {
                "name": "search_logs",
                "description": "Search application logs.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {"type": "string"},
                        "hosts": {"type": "array", "items": {"type": "string"}},
                    },
                },
            },
        }
        res = self._scan_json("openai_tools.json", [unbounded])
        self.assertIn("OPT-MCP-006", [f.rule_id for f in res.findings])


if __name__ == "__main__":
    unittest.main()
