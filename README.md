# AI Agents with MCP — Consolidated Book Companion

Welcome to the refactored companion repository for **AI Agents with MCP**.
Instead of dozens of near-duplicate step folders per chapter, each chapter now contains **only its core files and variations**, heavily guided with ASCII architecture diagrams and step-by-step docstrings.

```
ai_agents_mcp_examples/
├── ch3/                   # Chapter 3: The MCP Client & Host Loop (Steps 01–18)
│   ├── client.py          #   Core MCPClient wrapper (Stdio + Streamable HTTP)
│   ├── agent.py           #   Core Agent (Tools, Resources, Prompts + --mode variations)
│   └── calculator_server.py  # Math tools, prompt, resource
├── ch4/                   # Chapter 4: Bidirectional Callbacks & Production Clients (Steps 01–10)
│   ├── client.py          #   Core MCPClient (Sampling, Roots, Elicitation, Cache, Watcher, MultiServer)
│   ├── agent.py           #   Core Agent + variations (--mode tool-search, multi-model, multi-server, oauth, registry, subscriptions)
│   ├── calculator_server.py  # Adds sampling, elicitation, roots, runtime tools
│   └── calculator_server_http.py  # Same server over HTTP (port 8000)
├── ch5/                   # Chapter 5: Building MCP Servers (Steps 01–16)
│   └── server.py          #   High-level MCPServer (Tools, Prompts, Resources, Errors) + Low-level Server (--low-level)
├── ch6/                   # Chapter 6: Advanced Server Features (Steps 01–09, 12)
│   └── server.py          #   Completions, Icons, Context, Progress, Cancellation, Elicit via Resolve + Pagination (--pagination)
└── ch7/                   # Chapter 7: Evaluation, OAuth Resource Servers & Deployment (Steps 01–06)
    ├── server.py          #   Calculator Server + Starlette ASGI mount, Stateless HTTP, and OAuth (--mode)
    ├── test.py            #   Tool-selection accuracy benchmark (--mode eval) & HTTP container client (--mode client)
    └── Dockerfile         #   Container deployment image
```

## Setup

1. Install dependencies with [uv](https://docs.astral.sh/uv/):
   ```bash
   uv sync
   ```
2. Copy `.env.example` to `.env` and set `LLM_API_KEY` (and/or `ANTHROPIC_API_KEY`) to your Anthropic API key.

## Quick Reference by Chapter

### Chapter 3 — Building an MCP Client & Host (`ch3/`)
- `uv run ch3/agent.py` — Full agent with Tools, App-Controlled Resources, and User-Controlled Prompts (Step 18)
- `uv run ch3/agent.py --mode no-mcp` — Direct LLM chat without MCP (Step 01)
- `uv run ch3/agent.py --mode tools-only` — Tool use loop with progress notifications (Step 12)
- `uv run ch3/agent.py --mode http` — Connect via Streamable HTTP transport (Steps 05–06); start `uv run ch4/calculator_server_http.py` first

### Chapter 4 — Advanced Client Capabilities & Variations (`ch4/`)
- `uv run ch4/agent.py` — Core agent with Sampling (01), Roots (02), Elicitation (03), and 30s cached per-turn tools (08)
- `uv run ch4/agent.py --mode tool-search` — Dynamic `search_tools` meta-tool (Step 09)
- `uv run ch4/agent.py --mode multi-model` — Vendor-neutral `InternalTool` translation (Step 05)
- `uv run ch4/agent.py --mode multi-server` — `ClientSessionGroup` multi-server aggregation (Step 07)
- `uv run ch4/agent.py --mode oauth` — Streamable HTTP with Bearer token / OAuth 2.1 flow (Step 04)
- `uv run ch4/agent.py --mode subscriptions` — Recovering subscription watcher over HTTP (Step 10)
- `uv run ch4/agent.py --mode registry` — Resolve server connection settings from the MCP Registry (Step 06)

The `oauth` and `subscriptions` modes need `uv run ch4/calculator_server_http.py` running in another terminal.

### Chapter 5 — Building MCP Servers (`ch5/`)
- `uv run ch5/server.py` — Unified high-level `MCPServer` (Steps 05–16: Structured output, images, tool annotations, simple/multi-turn/tool-use/resource prompts, static/template/`FileResource`/sliced resources, error handling)
- `uv run ch5/server.py --http` — Run over Streamable HTTP (Step 05)
- `uv run ch5/server.py --low-level` — Low-level `Server` with manual JSON schemas and lifespan state (Steps 01–04)

### Chapter 6 — Advanced Server Features (`ch6/`)
- `uv run ch6/server.py` — Unified advanced server (Steps 01–07, 09, 12: Completions, Icons, `Context` server/session inspection, structured logging, progress & cancellation, runtime `notify_prompts_changed`, and Elicitation via `Resolve`)
- `uv run ch6/server.py --pagination` — Low-level cursor pagination across 1,000 resources (Step 08)

Sampling and Roots (Steps 10–11) are omitted from the consolidated Chapter 6 server.

### Chapter 7 — Testing, Security & Remote Deployment (`ch7/`)
- `uv run ch7/server.py` — Starlette ASGI mount with `session_manager` lifespan on port 3333 (Steps 05–06)
- `uv run ch7/server.py --mode stateless-http` — Stateless Streamable HTTP with JSON responses (Step 04)
- `uv run ch7/server.py --mode oauth` — OAuth resource-server integration skeleton; rejects all tokens until `MyTokenVerifier` is implemented (Step 03)
- `uv run ch7/test.py --mode eval` — Tool-choice accuracy benchmark (Step 01)
- `uv run ch7/test.py --mode client` — Streamable HTTP smoke check against `http://localhost:3333/mcp` (Step 02)
- `uv run ch7/test.py --mode eval --model MODEL_ID` — Choose the evaluation model; `ANTHROPIC_MODEL` also sets the default.

All HTTP server modes accept `--host` and `--port` (defaults: `127.0.0.1:3333`). OAuth mode accepts `--issuer-url` and `--resource-url`, or `MCP_OAUTH_ISSUER_URL` and `MCP_OAUTH_RESOURCE_URL`. Set the resource URL to the public MCP endpoint, including `/mcp`, when deploying. The default calculator app is unauthenticated; OAuth is a separate example.

Build the Chapter 7 container from the repository root:

```bash
docker build -f ch7/Dockerfile -t ch7-mcp .
docker run --rm -p 8000:8000 ch7-mcp
uv run ch7/test.py --mode client --url http://localhost:8000/mcp
```

Run the offline Chapter 7 regression checks with `uv run python -m unittest ch7.test_chapter`.
