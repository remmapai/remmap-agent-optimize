"""Registry of all 23 RemMap Agent Optimization & Health rules across 4 pillars."""

from __future__ import annotations

from .models import RuleSpec

RULES: dict[str, RuleSpec] = {
    # Pillar 1: MCP & Tool-Schema Token Bloat
    "OPT-MCP-001": RuleSpec(
        rule_id="OPT-MCP-001",
        title="Oversized MCP or function-calling tool set",
        pillar="mcp-schema",
        severity="high",
        description="Exposing more than 20 tools in a single server or manifest (or >10 MCP servers in one config) inflates every prompt and degrades LLM tool-selection accuracy.",
        remediation="Split tools into focused domain servers, group related operations, or enable dynamic tool discovery/lazy loading to stay at or below 20 active tools.",
    ),
    "OPT-MCP-002": RuleSpec(
        rule_id="OPT-MCP-002",
        title="Verbose tool description",
        pillar="mcp-schema",
        severity="medium",
        description="Tool descriptions exceeding 300 characters bloat context on every turn without improving selection accuracy.",
        remediation="Trim tool descriptions to a crisp 1-2 sentence summary (<= 220 chars) stating what the tool does and when to call it; move long examples to docs.",
    ),
    "OPT-MCP-003": RuleSpec(
        rule_id="OPT-MCP-003",
        title="Deeply nested or redundant JSON schema",
        pillar="mcp-schema",
        severity="medium",
        description="Tool input schemas nested deeper than 4 levels or repeating identical verbose property descriptions increase token usage and schema hallucination rates.",
        remediation="Flatten nested parameter objects to <= 4 levels and deduplicate repeated property descriptions via concise phrasing or shared $defs.",
    ),
    "OPT-MCP-004": RuleSpec(
        rule_id="OPT-MCP-004",
        title="Missing enum, type, or format constraints on bounded parameters",
        pillar="mcp-schema",
        severity="low",
        description="Parameters with bounded domains (status, format, severity, env, sort_order, etc.) or untyped/unformatted fields cause invalid tool calls and wasted retry turns.",
        remediation="Add explicit 'type', 'enum' for discrete options, and 'format' or 'pattern' for structured strings (date-time, uri, email, uuid).",
    ),
    "OPT-MCP-005": RuleSpec(
        rule_id="OPT-MCP-005",
        title="Ambiguous or overlapping tool names",
        pillar="mcp-schema",
        severity="medium",
        description="Synonymous tool pairs (e.g., get_user and fetch_user) or generic names (run, helper, get_data) confuse model tool routing and waste tokens.",
        remediation="Merge overlapping tools into one canonical tool with an explicit mode/enum parameter and give every tool a specific verb_noun name.",
    ),
    "OPT-MCP-006": RuleSpec(
        rule_id="OPT-MCP-006",
        title="Missing strict schema bounds (additionalProperties / maxItems / maxLength)",
        pillar="mcp-schema",
        severity="medium",
        description="Object tool schemas without 'additionalProperties: false' or unbounded array/query fields invite hallucinated arguments and oversized payloads.",
        remediation="Set 'additionalProperties: false' on object input schemas and bound array/string fields with 'maxItems' and 'maxLength'.",
    ),
    # Pillar 2: Instruction & Skill Prompt Optimization
    "OPT-PROMPT-001": RuleSpec(
        rule_id="OPT-PROMPT-001",
        title="Bloated always-loaded instruction file",
        pillar="prompt-efficiency",
        severity="high",
        description="An always-loaded instruction file (AGENTS.md, CLAUDE.md, SKILL.md, .cursorrules, system prompt) exceeds 4,000 estimated tokens, permanently consuming context on every turn.",
        remediation="Keep always-loaded instructions under 2,500 tokens by moving reference material into on-demand skill or docs files loaded only when needed.",
    ),
    "OPT-PROMPT-002": RuleSpec(
        rule_id="OPT-PROMPT-002",
        title="Duplicated instruction sections or paragraphs",
        pillar="prompt-efficiency",
        severity="medium",
        description="Repeated or near-duplicate paragraphs in an instruction file waste tokens and dilute directive priority.",
        remediation="Consolidate duplicate instructions into a single canonical section and cross-reference it if needed.",
    ),
    "OPT-PROMPT-003": RuleSpec(
        rule_id="OPT-PROMPT-003",
        title="Contradictory directive pairs",
        pillar="prompt-efficiency",
        severity="high",
        description="Conflicting directives in the same instruction file (e.g., 'always ask before acting' vs 'act autonomously without asking', or 'never use X' vs 'always use X') cause erratic agent behavior.",
        remediation="Resolve the contradiction by choosing one clear default policy and explicitly scoping any exceptions.",
    ),
    "OPT-PROMPT-004": RuleSpec(
        rule_id="OPT-PROMPT-004",
        title="Missing explicit stop, fallback, or escalation conditions",
        pillar="prompt-efficiency",
        severity="medium",
        description="Substantial agent instructions without stop, fallback, or escalation criteria increase the risk of runaway loops and wasted tokens when tools fail.",
        remediation="Add an explicit stop/escalation section defining when to halt retries, fall back, or ask the user for input.",
    ),
    "OPT-PROMPT-005": RuleSpec(
        rule_id="OPT-PROMPT-005",
        title="Stale or broken local file path reference",
        pillar="prompt-efficiency",
        severity="medium",
        description="The instruction file references a local relative file path that does not exist in the repository, causing wasted tool calls and failed reads.",
        remediation="Update or remove stale local file references so every referenced path resolves cleanly.",
    ),
    "OPT-PROMPT-006": RuleSpec(
        rule_id="OPT-PROMPT-006",
        title="Unpinned or vague output format instruction",
        pillar="prompt-efficiency",
        severity="low",
        description="Vague output directives (e.g., 'format nicely', 'return in an appropriate format', 'json or text') cause inconsistent downstream parsing and retries.",
        remediation="Pin an explicit output schema, JSON/YAML structure, or exact Markdown template.",
    ),
    # Pillar 3: Prompt-Cache & Model-Tier Cost Efficiency
    "OPT-COST-001": RuleSpec(
        rule_id="OPT-COST-001",
        title="Prompt-cache prefix breakage (dynamic data at start of system prompt)",
        pillar="cost-cache",
        severity="high",
        description="Placing dynamic values (timestamps, UUIDs, request IDs, user queries) at the start of a system prompt invalidates KV prompt caching on every request.",
        remediation="Move all static instructions and tool definitions to the front of the system prompt and place dynamic per-request variables at the end or in the user message.",
    ),
    "OPT-COST-002": RuleSpec(
        rule_id="OPT-COST-002",
        title="Model-tier mismatch on lightweight task",
        pillar="cost-cache",
        severity="medium",
        description="A frontier or heavy reasoning model (e.g., Opus, o1/o3, GPT-5, Grok-4) is hardcoded for a lightweight router, classifier, triage, or summarizer node.",
        remediation="Route lightweight classification, routing, tagging, and summarization tasks to a fast/mini or local model tier and reserve frontier models for complex reasoning.",
    ),
    "OPT-COST-003": RuleSpec(
        rule_id="OPT-COST-003",
        title="Unbounded tool-output injection into LLM context",
        pillar="cost-cache",
        severity="high",
        description="A tool handler returns raw, un-truncated subprocess, HTTP, or database output directly to the model, risking massive token spikes and context overflow.",
        remediation="Slice or truncate tool output to a bounded character/token budget (e.g., output[:8000]) and summarize or paginate oversized responses.",
    ),
    "OPT-COST-004": RuleSpec(
        rule_id="OPT-COST-004",
        title="Missing max_tokens output cap on LLM call",
        pillar="cost-cache",
        severity="medium",
        description="An LLM API call omits max_tokens / max_completion_tokens / max_output_tokens, leaving generation length and output cost unbounded.",
        remediation="Set an explicit max_tokens (or max_completion_tokens / max_output_tokens) appropriate for the task.",
    ),
    "OPT-COST-005": RuleSpec(
        rule_id="OPT-COST-005",
        title="Missing prompt caching on large static system prompt",
        pillar="cost-cache",
        severity="medium",
        description="A large static system prompt (>1,500 tokens) is sent to an LLM API without prompt-caching markers (cache_control / prompt_cache_key / cached_content).",
        remediation="Enable provider prompt caching (e.g., cache_control={'type': 'ephemeral'} or prompt_cache_key) on large reusable system prompt prefixes.",
    ),
    # Pillar 4: Agent Runtime Health & Loop Guardrails
    "OPT-HEALTH-001": RuleSpec(
        rule_id="OPT-HEALTH-001",
        title="Missing agent loop cap (max_iterations / max_steps / recursion_limit)",
        pillar="runtime-health",
        severity="high",
        description="An agent executor, graph runner, or agent loop lacks an explicit iteration/step/recursion limit, risking infinite tool-calling loops.",
        remediation="Configure max_iterations, max_steps, max_turns, or recursion_limit (e.g., 15-30) on every agent runner and loop.",
    ),
    "OPT-HEALTH-002": RuleSpec(
        rule_id="OPT-HEALTH-002",
        title="Missing execution timeout on HTTP or subprocess call",
        pillar="runtime-health",
        severity="high",
        description="An external HTTP request or subprocess execution inside agent/tool code lacks a timeout, allowing a single hung dependency to stall the entire agent.",
        remediation="Pass an explicit timeout (e.g., timeout=30 or AbortSignal.timeout(30000)) to every HTTP client and subprocess call.",
    ),
    "OPT-HEALTH-003": RuleSpec(
        rule_id="OPT-HEALTH-003",
        title="Unbounded retry loop or missing retry backoff/jitter",
        pillar="runtime-health",
        severity="medium",
        description="Infinite retries (max_retries=None/-1 or uncapped while-True retry loops) or tight constant-sleep retries amplify outages and burn rate limits.",
        remediation="Cap retry attempts (e.g., max_retries=3) and use exponential backoff with random jitter.",
    ),
    "OPT-HEALTH-004": RuleSpec(
        rule_id="OPT-HEALTH-004",
        title="Missing concurrency or cost budget cap on multi-agent fan-out",
        pillar="runtime-health",
        severity="medium",
        description="Parallel subagent spawning or multi-agent fan-out lacks a concurrency semaphore/worker limit or cost/token circuit breaker.",
        remediation="Bound fan-out with a Semaphore/max_workers limit and enforce a total token or cost budget circuit breaker.",
    ),
    "OPT-HEALTH-005": RuleSpec(
        rule_id="OPT-HEALTH-005",
        title="Missing structured error handling in tool handler",
        pillar="runtime-health",
        severity="medium",
        description="A tool handler performs fallible I/O (network, subprocess, or file read) without try/except or try/catch, causing unhandled exceptions to crash the agent turn.",
        remediation="Wrap tool I/O in try/except (or try/catch) and return a concise structured error payload so the agent can recover gracefully.",
    ),
    "OPT-HEALTH-006": RuleSpec(
        rule_id="OPT-HEALTH-006",
        title="A2A Agent Card missing operational bounds or bloated skills",
        pillar="runtime-health",
        severity="medium",
        description="An A2A Agent Card (agent.json) lacks authentication/security metadata, capability declarations, or defines oversized/verbose skills.",
        remediation="Declare capabilities, authentication/securitySchemes, and input/output modes, and keep A2A skill descriptions concise (<= 300 chars) and skill counts <= 20.",
    ),
}


def list_rules() -> list[RuleSpec]:
    """Return all rules sorted by rule_id."""
    return [RULES[k] for k in sorted(RULES)]
