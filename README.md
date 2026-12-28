> **Archived — Consolidated into Flagship [remmapai/remmap](https://github.com/remmapai/remmap) (`v0.12.0+`)**
>
> Full rule parity (OPT-MCP/PROMPT/COST/HEALTH/A2A (26 rules)) now ships directly inside flagship **RemMap** under the modular `finops` module via `remmap optimize` (plus unified `remmap scan` and MCP server tools).
>
> Install flagship RemMap instead:
> ```bash
> pip install remmap
> remmap optimize .
> ```

---

# remmap-agent-optimize

Zero-dependency, offline **AI Agent Optimization & Health** auditor for production agent engineers.

`remmap-agent-optimize` audits MCP & function-calling tool schemas, agent instruction files (`AGENTS.md`, `CLAUDE.md`, `SKILL.md`, `.cursorrules`), prompt-caching & model-tier cost efficiency, and runtime loop/timeout/fan-out guardrails — with deterministic token-savings estimates, a 0–100 health score, SARIF 2.1.0 output, a GitHub Action, and a built-in stdio MCP server.

- **100% offline & deterministic** — Python 3.10+ standard library only, zero third-party packages.
- **23 rules across 4 pillars** — every check targets real production token waste, cache misses, cost leaks, or agent hangs.
- **Token & Optimization Summary** — reports total tool-schema tokens, prompt tokens, estimated reclaimable tokens, and an overall 0–100 health score.

---

## Install

### Homebrew (macOS & Linux)
```bash
brew tap remmapai/tap
brew install remmap-agent-optimize
```

### Scoop (Windows)
```powershell
scoop bucket add remmap https://github.com/remmapai/scoop-bucket
scoop install remmap/remmap-agent-optimize
```

### From source (pip)
```bash
pip install git+https://github.com/remmapai/remmap-agent-optimize.git
```

---

## Usage

### CLI Scan
```bash
# Human-readable report with Token & Optimization Summary
remmap-agent-optimize scan ./my-agent-repo

# JSON, Markdown, or SARIF 2.1.0 output
remmap-agent-optimize scan ./my-agent-repo --format json
remmap-agent-optimize scan ./my-agent-repo --format markdown
remmap-agent-optimize scan ./my-agent-repo --format sarif --output results.sarif

# Control CI exit gate (high | medium | low | never)
remmap-agent-optimize scan ./my-agent-repo --fail-on medium

# List all 23 built-in rules
remmap-agent-optimize list-rules
```

### Stdio MCP Server
Run `remmap-agent-optimize` directly as a local MCP server for your coding or ops agent:
```bash
remmap-agent-optimize mcp
```
Exposes two read-only tools:
- `scan_agent_optimization` — runs a full 4-pillar audit on a local file or directory and returns JSON findings + token summary.
- `estimate_schema_tokens` — computes exact per-tool token overhead, byte/char size, field count, and nesting depth for an MCP `tools/list`, OpenAI function-calling, or Anthropic tool JSON schema.

### GitHub Action
```yaml
- uses: remmapai/remmap-agent-optimize@v0.1.0
  with:
    path: "."
    format: "markdown"
    fail-on: "high"
    sarif-file: "agent-optimize.sarif"
```

---

## Rules (23 across 4 Pillars)

### Pillar 1: MCP & Tool-Schema Token Bloat (`OPT-MCP-001`..`006`)
| Rule | Severity | What It Catches |
| --- | --- | --- |
| `OPT-MCP-001` | HIGH | Oversized tool manifest (>20 tools) or >10 MCP servers in one `mcp.json` |
| `OPT-MCP-002` | MEDIUM | Verbose tool descriptions (>300 chars) inflating every turn's prompt |
| `OPT-MCP-003` | MEDIUM | Deeply nested JSON schemas (depth >4) or repeated verbose property descriptions |
| `OPT-MCP-004` | LOW | Missing `enum`, `type`, or `format` constraints on bounded parameters |
| `OPT-MCP-005` | MEDIUM | Overlapping synonymous tool pairs (e.g. `get_user` / `fetch_user`) or generic names (`get_data`, `run`) |
| `OPT-MCP-006` | MEDIUM | Missing `additionalProperties: false`, `maxItems`, or `maxLength` schema bounds |

### Pillar 2: Instruction & Skill Prompt Optimization (`OPT-PROMPT-001`..`006`)
| Rule | Severity | What It Catches |
| --- | --- | --- |
| `OPT-PROMPT-001` | HIGH | Bloated always-loaded instruction file (>4,000 tokens in `AGENTS.md`, `CLAUDE.md`, `SKILL.md`, `.cursorrules`) |
| `OPT-PROMPT-002` | MEDIUM | Exact or near-duplicate instruction paragraphs (5-gram Jaccard >= 0.75) |
| `OPT-PROMPT-003` | HIGH | Contradictory directive pairs (autonomy, verbosity, or conflicting tool bans/requirements) |
| `OPT-PROMPT-004` | MEDIUM | Substantial instruction files missing explicit stop, fallback, or escalation conditions |
| `OPT-PROMPT-005` | MEDIUM | Stale or broken relative local file path references |
| `OPT-PROMPT-006` | LOW | Vague output format directives without a pinned schema or template |

### Pillar 3: Prompt-Cache & Model-Tier Cost Efficiency (`OPT-COST-001`..`005`)
| Rule | Severity | What It Catches |
| --- | --- | --- |
| `OPT-COST-001` | HIGH | Prompt-cache prefix breakage: dynamic timestamps, UUIDs, or user queries placed at the start of a system prompt |
| `OPT-COST-002` | MEDIUM | Model-tier mismatch: frontier/reasoning models hardcoded on lightweight routers, classifiers, or summarizers |
| `OPT-COST-003` | HIGH | Unbounded tool-output injection: raw subprocess/HTTP/DB output returned without truncation or slicing |
| `OPT-COST-004` | MEDIUM | Missing `max_tokens` / `max_completion_tokens` / `max_output_tokens` cap on LLM calls |
| `OPT-COST-005` | MEDIUM | Large static system prompts (>1,500 tokens) sent without prompt-caching markers (`cache_control` / `prompt_cache_key`) |

### Pillar 4: Agent Runtime Health & Loop Guardrails (`OPT-HEALTH-001`..`006`)
| Rule | Severity | What It Catches |
| --- | --- | --- |
| `OPT-HEALTH-001` | HIGH | Missing loop cap (`max_iterations`, `max_steps`, `max_turns`, `recursion_limit`) on agent runners and loops |
| `OPT-HEALTH-002` | HIGH | Missing execution `timeout` on external HTTP or subprocess calls |
| `OPT-HEALTH-003` | MEDIUM | Infinite retry configs (`max_retries=None/-1`, uncapped retry loops) or constant-sleep retries without backoff/jitter |
| `OPT-HEALTH-004` | MEDIUM | Unbounded multi-agent fan-out (`asyncio.gather`, `Promise.all`, `Crew`, thread pools) without concurrency or budget limits |
| `OPT-HEALTH-005` | MEDIUM | Tool handlers performing fallible I/O without structured `try/except` or `try/catch` error handling |
| `OPT-HEALTH-006` | MEDIUM | A2A Agent Cards (`agent.json`) missing auth/capabilities/IO modes or defining bloated skills |

---

## Related RemMap Tools

Pair `remmap-agent-optimize` with RemMap's complementary open-source security & readiness auditors:
- [remmap-mcp-scan](https://github.com/remmapai/remmap-mcp-scan) — Static security scanner for MCP servers and tool manifests
- [remmap-skill-scan](https://github.com/remmapai/remmap-skill-scan) — Static security scanner for `SKILL.md` and agent instruction files
- [remmap-a2a-audit](https://github.com/remmapai/remmap-a2a-audit) — Security auditor for A2A Agent Cards
- [remmap-llms-lint](https://github.com/remmapai/remmap-llms-lint) — Linter for `llms.txt` and `llms-full.txt`
- [remmap-telemetry-lint](https://github.com/remmapai/remmap-telemetry-lint) — SIEM telemetry readiness linter for AI agents and MCP servers

Browse the full catalog at [remmap.com/tools](https://remmap.com/tools).

## License

MIT
