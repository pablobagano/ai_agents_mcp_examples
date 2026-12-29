"""Chapter 4 — Advanced MCP Host Agent & Variations (Steps 01–10)

==============================================================================
               CHAPTER 4: ADVANCED HOST PATTERNS & VARIATIONS
==============================================================================

This single file consolidates all 10 steps of Chapter 4. While `client.py`
handles Sampling (01), Roots (02), and Elicitations (03), `agent.py` showcases
six major host-side variations that you can run with `--mode`:

    uv run agent.py                        # Core: Per-turn cached tools + callbacks (01-03, 08)
    uv run agent.py --mode tool-search     # Step 09: Dynamic `search_tools` meta-tool
    uv run agent.py --mode multi-model     # Step 05: Vendor-neutral `InternalTool` translation
    uv run agent.py --mode multi-server    # Step 07: `ClientSessionGroup` + auto-prompt selection
    uv run agent.py --mode oauth           # Step 04: Streamable HTTP with Bearer / OAuth flow
    uv run agent.py --mode subscriptions   # Step 10: Background stream watcher + HTTP server
    uv run agent.py --mode registry        # Step 06: Resolve server settings from MCP Registry

==============================================================================
VISUAL GUIDE TO CHAPTER 4 HOST VARIATIONS:
------------------------------------------------------------------------------

1. PER-TURN TOOL ASSEMBLY (Step 08 — Default):
   every turn:
   cache (30 s) ──► list_tools ──► assemble tools=[...] ──► LLM
        ▲                                                    │
        └──── list_changed invalidates the cache ◄───────────┘

2. DYNAMIC TOOL SEARCH (Step 09 — `--mode tool-search`):
   turn N      tools = [search_tools]
                  │  "I need to add numbers"
                  ▼
               search_tools ──► match: add
   turn N+     tools = [search_tools, add]   (active for rest of this turn)
   turn N+1    tools = [search_tools]        (match dropped on next turn)

3. REGISTRY RESOLUTION (Step 06 — `--mode registry`):
   "ai.anomalyarmor/armor-mcp" ──► MCP Registry ──► {command, server_args} ──► MCPClient
==============================================================================
"""

import argparse
import asyncio
import json
import logging
import os
import webbrowser
from pathlib import Path
from typing import Any, Literal
from urllib.parse import quote

import httpx2
from anthropic import Anthropic
from client import InternalTool, MCPClient, MultiServerMCPClient
from dotenv import load_dotenv
from mcp.client.auth import OAuthClientProvider
from mcp.client.stdio import StdioServerParameters
from mcp.shared.auth import (
    AuthorizationCodeResult,
    OAuthClientInformationFull,
    OAuthClientMetadata,
    OAuthToken,
)
from mcp_types import (
    Prompt,
    PromptMessage,
    Resource,
    TextContent,
    TextResourceContents,
)

load_dotenv()

LLM_API_KEY = os.environ.get("LLM_API_KEY", "")
anthropic_client = Anthropic(api_key=LLM_API_KEY)
logger = logging.getLogger(__name__)


async def progress_handler(
    progress: float, total: float | None, message: str | None
) -> None:
    if message:
        print(message)
    if total:
        print(f"{progress / total * 100:.0f}% complete")
    else:
        print(f"{progress} complete")


# ============================================================================
# STEP 04 VARIATION: OAuth 2.1 Authorization Helpers (`--mode oauth`)
# ============================================================================
class InMemoryTokenStorage:
    """Step 04: Holds OAuth tokens and client registration in memory.

       Client ── POST /mcp ───────────────────► Server
              ◄── 401 + WWW-Authenticate ───────┘
       Client ── login / token exchange ──────► Authorization Server
       Client ── POST /mcp (Bearer <token>) ──► Server  ✔
    """

    def __init__(self) -> None:
        self._tokens: OAuthToken | None = None
        self._client_info: OAuthClientInformationFull | None = None

    async def get_tokens(self) -> OAuthToken | None:
        return self._tokens

    async def set_tokens(self, tokens: OAuthToken) -> None:
        self._tokens = tokens

    async def get_client_info(self) -> OAuthClientInformationFull | None:
        return self._client_info

    async def set_client_info(
        self, client_info: OAuthClientInformationFull
    ) -> None:
        self._client_info = client_info


async def open_browser(authorization_url: str) -> None:
    """Step 04 Redirect handler: open the authorization server URL."""
    print(f"Opening your browser to authorize: {authorization_url}")
    webbrowser.open(authorization_url)


async def wait_for_callback() -> AuthorizationCodeResult:
    """Step 04 Callback handler: ask user to paste the authorization code."""
    code = input("Paste the authorization code: ").strip()
    state = input("Paste the state parameter: ").strip()
    return AuthorizationCodeResult(code=code, state=state)


async def connect_with_oauth_or_bearer(mcp_client: MCPClient) -> None:
    """Step 04: Connect over HTTP using `MCP_BEARER_TOKEN` or full OAuth 2.1."""
    if token := os.environ.get("MCP_BEARER_TOKEN"):
        mcp_client.headers = {"Authorization": f"Bearer {token}"}
        await mcp_client.connect()
    else:
        oauth_provider = OAuthClientProvider(
            server_url=mcp_client.server_url,
            client_metadata=OAuthClientMetadata(
                client_name="Chapter 4 CLI Agent",
                redirect_uris=["http://localhost:3000/callback"],
                grant_types=["authorization_code", "refresh_token"],
                response_types=["code"],
            ),
            storage=InMemoryTokenStorage(),
            redirect_handler=open_browser,
            callback_handler=wait_for_callback,
        )
        await mcp_client.connect(auth=oauth_provider)


# ============================================================================
# STEP 06 VARIATION: MCP Registry Resolution (`--mode registry`)
# ============================================================================
REGISTRY_URL = "https://registry.modelcontextprotocol.io"
RUNTIMES = {"pypi": "uvx", "npm": "npx"}
Transport = Literal["streamable-http", "stdio"]


async def resolve_server(name: str, transport: Transport) -> dict[str, Any]:
    """Step 06: Look up a server by name in the public MCP Registry and convert
    its metadata into `MCPClient` constructor arguments.

       "calculator" ──► MCP Registry ──► entry { package, transport, url }
                                               │
                                               ▼
                                     connection settings ──► MCPClient
    """
    async with httpx2.AsyncClient(base_url=REGISTRY_URL) as http:
        response = await http.get(
            f"/v0.1/servers/{quote(name, safe='')}/versions/latest"
        )
        response.raise_for_status()
        server = response.json()["server"]

    match transport:
        case "streamable-http":
            for remote in server.get("remotes", []):
                if remote["type"] == "streamable-http":
                    return {"server_url": remote["url"]}

        case "stdio":
            for package in server.get("packages", []):
                if package["transport"]["type"] != "stdio":
                    continue
                runtime = package.get("runtimeHint") or RUNTIMES.get(
                    package["registryType"]
                )
                if runtime not in ("uvx", "npx"):
                    continue
                args = [
                    argument["value"]
                    for argument in package.get("runtimeArguments", [])
                ]
                return {
                    "command": runtime,
                    "server_args": [*args, package["identifier"]],
                }

    raise ValueError(f"{name} has no {transport} connection method")


async def run_registry_demo() -> None:
    """Step 06: Resolve sample servers from the MCP Registry."""
    for name, transport in [
        ("ai.anomalyarmor/armor-mcp", "streamable-http"),
        ("ai.anomalyarmor/armor-mcp", "stdio"),
        ("com.mcparmory/github", "stdio"),
    ]:
        try:
            settings = await resolve_server(name, transport)  # type: ignore[arg-type]
            print(f"{name} ({transport}): {settings}")
        except (ValueError, httpx2.HTTPError) as e:
            print(f"{name} ({transport}): could not resolve — {e}")

    if not os.environ.get("RUN_REGISTRY_CONNECT"):
        print(
            "\nSet RUN_REGISTRY_CONNECT=1 to also connect to the resolved "
            "stdio server (downloads and runs the package with uvx)."
        )
        return

    settings = await resolve_server("ai.anomalyarmor/armor-mcp", "stdio")
    mcp_client = MCPClient(
        name="armor_connection",
        llm_client=anthropic_client,
        **settings,
    )
    await mcp_client.connect()
    available_tools = await mcp_client.get_available_tools()
    print(f"Connected; server offers {len(available_tools)} tools")
    await mcp_client.disconnect()


# ============================================================================
# STEP 09 VARIATION: Tool Search Meta-Tool Definitions (`--mode tool-search`)
# ============================================================================
SEARCH_TOOLS_DEFINITION: dict[str, Any] = {
    "name": "search_tools",
    "description": (
        "Search the connected MCP server for tools by keyword. "
        "Call this first to make matching tools available for the rest of this turn."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": (
                    "Keyword to match against tool names and descriptions "
                    "(for example: 'add', 'divide', 'gpa', 'math')."
                ),
            }
        },
        "required": ["query"],
    },
}

TOOL_SEARCH_SYSTEM_PROMPT = (
    "Server tools are not loaded upfront. Call search_tools with a short "
    "keyword to load relevant tools before trying to use them."
)


# ============================================================================
# CORE & VARIATION AGENT (Steps 01–05, 07–10)
# ============================================================================
class Agent:
    """Consolidated Chapter 4 Host Agent supporting:
    • Standard per-turn cached tools (`mode="core"`, Step 08)
    • Dynamic tool search (`mode="tool-search"`, Step 09)
    • Multi-model `InternalTool` translation (`mode="multi-model"`, Step 05)
    • Multi-server `ClientSessionGroup` + auto-prompt selection (`mode="multi-server"`, Step 07)
    • OAuth / Bearer HTTP connection (`mode="oauth"`, Step 04)
    • Recovering change subscriptions (`mode="subscriptions"`, Step 10)
    """

    def __init__(
        self,
        mcp_client: MCPClient,
        anthropic_client: Anthropic,
        mode: str = "core",
    ):
        self.mcp_client = mcp_client
        self.anthropic_client = anthropic_client
        self.mode = mode
        self.available_resources: dict[str, Resource] = {}
        self.available_prompts: dict[str, Prompt] = {}

    def display_prompts(self) -> None:
        if not self.available_prompts:
            print("No prompts available on this server.")
            return

        print("\nAvailable prompts:")
        for name, prompt in self.available_prompts.items():
            print(f"  {name}: {prompt.description or '(no description)'}")
            for argument in prompt.arguments or []:
                required = "required" if argument.required else "optional"
                print(
                    f"      - {argument.name} ({required}) "
                    f"{argument.description or ''}"
                )
        print()

    def _collect_prompt_arguments(self, prompt: Prompt) -> dict[str, str]:
        arguments: dict[str, str] = {}
        for argument in prompt.arguments or []:
            label = argument.name
            if argument.description:
                label += f" ({argument.description})"
            value = input(f"  {label}: ").strip()
            if not value and argument.required:
                value = input(
                    f"  {argument.name} is required — please provide a value: "
                ).strip()
            if value:
                arguments[argument.name] = value
        return arguments

    async def _use_prompt(self, name: str) -> list[dict[str, Any]]:
        prompt = self.available_prompts[name]
        arguments = self._collect_prompt_arguments(prompt)

        prompt_messages: list[PromptMessage] = await self.mcp_client.load_prompt(
            name=name, arguments=arguments
        )

        conversation_messages: list[dict[str, Any]] = []
        for message in prompt_messages:
            content = message.content
            if isinstance(content, TextContent):
                conversation_messages.append(
                    {"role": message.role, "content": content.text}
                )
            else:
                logger.warning(
                    f"Skipping unsupported prompt content type: {content.type}"
                )
        return conversation_messages

    async def _select_resources(self, prompt: str) -> list[str]:
        if not self.available_resources:
            return []

        resource_descriptions = {
            name: resource.description or f"Resource: {name}"
            for name, resource in self.available_resources.items()
        }

        selection_prompt = f"""
Given this user question: "{prompt}"

And these available resources:
{json.dumps(resource_descriptions, indent=2)}

Which resources (if any) would be helpful to answer the user's question?
Return a JSON array of resource names, or an empty array if no resources are needed.
Only include resources that are directly relevant.

Example: ["math-constants"] or []
"""

        try:
            response = self.anthropic_client.messages.create(
                max_tokens=200,
                messages=[{"role": "user", "content": selection_prompt}],
                model="claude-sonnet-5",
            )

            response_text = response.content[0].text.strip()
            if "[" in response_text and "]" in response_text:
                start = response_text.find("[")
                end = response_text.rfind("]") + 1
                json_part = response_text[start:end]
                selected_resources = json.loads(json_part)
                return [
                    r for r in selected_resources if r in self.available_resources
                ]

        except Exception as e:
            logger.warning(f"Failed to select resources with LLM: {e}")

        return []

    # ------------------------------------------------------------------------
    # STEP 07 VARIATION: LLM-Driven Automatic Prompt Selection (`multi-server`)
    # ------------------------------------------------------------------------
    async def _select_prompts(self, user_query: str) -> list[dict[str, Any]]:
        """Step 07 Variation: Let the LLM pick relevant prompt templates automatically."""
        if not self.available_prompts:
            return []

        prompts = [
            prompt.model_dump_json() for prompt in self.available_prompts.values()
        ]
        selection_prompt = f"""
Given this user question: "{user_query}"

And these available prompt templates:
{json.dumps(prompts, indent=2)}

Which prompts (if any) would provide helpful instructions or guidance for answering this question?
Return a JSON array of prompt objects which have a name (string) and arguments (objects where the
keys are the named parameter name and value is the argument value), or an empty array if no prompts
are needed. Only include prompts that are directly relevant.
"""
        try:
            response = self.anthropic_client.messages.create(
                max_tokens=200,
                messages=[{"role": "user", "content": selection_prompt}],
                model="claude-sonnet-5",
            )
            response_text = response.content[0].text.strip()
            if "[" in response_text and "]" in response_text:
                start = response_text.find("[")
                end = response_text.rfind("]") + 1
                selected_prompts = json.loads(response_text[start:end])
                return [
                    p
                    for p in selected_prompts
                    if p["name"] in self.available_prompts
                ]
        except Exception as e:
            logger.warning(f"Failed to select prompts with LLM: {e}")
        return []

    async def _load_selected_resources(
        self, resource_names: list[str]
    ) -> list[dict[str, Any]]:
        context_messages = []

        for resource_name in resource_names:
            if resource_name in self.available_resources:
                resource = self.available_resources[resource_name]
                try:
                    contents = await self.mcp_client.get_resource(
                        str(resource.uri)
                    )
                    for content in contents:
                        if isinstance(content, TextResourceContents):
                            context_messages.append(
                                {
                                    "type": "text",
                                    "text": (
                                        f"Resource '{resource.name}' "
                                        f"({resource.description}):\n{content.text}"
                                    ),
                                }
                            )
                        else:
                            logger.warning(
                                f"Skipping binary resource content type "
                                f"{content.mime_type} for resource {resource_name}"
                            )
                except Exception as e:
                    logger.warning(
                        f"Error loading resource {resource_name}: {e}"
                    )

        return context_messages

    # ------------------------------------------------------------------------
    # STEP 09 VARIATION: Keyword Tool Search (`--mode tool-search`)
    # ------------------------------------------------------------------------
    @staticmethod
    def _search_tools(
        tools: list[dict[str, Any]], query: str
    ) -> list[dict[str, Any]]:
        """Step 09: Filter server tools by matching keyword against name & description."""
        terms = query.lower().split()
        return [
            tool
            for tool in tools
            if any(
                term in f"{tool['name']} {tool.get('description') or ''}".lower()
                for term in terms
            )
        ]

    async def _load_selected_prompts(
        self, selected_prompts: list[dict[str, Any]]
    ) -> str:
        """Render the selected prompts and join their text into system instructions."""
        instructions: list[str] = []
        for selected in selected_prompts:
            try:
                messages = await self.mcp_client.load_prompt(
                    name=selected["name"],
                    arguments=selected.get("arguments") or {},
                )
            except Exception as e:
                logger.warning(f"Error loading prompt {selected['name']}: {e}")
                continue
            instructions.extend(
                message.content.text
                for message in messages
                if isinstance(message.content, TextContent)
            )
        return "\n\n".join(instructions)

    async def _run_tool(self, tool_use: Any) -> dict[str, Any]:
        """Execute one tool call and build its `tool_result` block.

        A failure is reported to the model instead of ending the program, so
        it can correct its arguments or explain the problem.
        """
        print(f"Using tool: {tool_use.name}")
        result: dict[str, Any] = {
            "type": "tool_result",
            "tool_use_id": tool_use.id,
        }
        try:
            output = await self.mcp_client.use_tool(
                tool_name=tool_use.name,
                arguments=tool_use.input,
                progress_callback=progress_handler,
            )
            return {**result, "content": "\n".join(output)}
        except Exception as e:
            logger.warning(f"Tool {tool_use.name} failed: {e}")
            return {**result, "content": str(e), "is_error": True}

    async def _refresh(self) -> None:
        available_resources = await self.mcp_client.get_available_resources()
        self.available_resources = {
            resource.name: resource for resource in available_resources
        }
        available_prompts = await self.mcp_client.get_available_prompts()
        self.available_prompts = {
            prompt.name: prompt for prompt in available_prompts
        }

    async def _assemble_turn_tools(self) -> list[dict[str, Any]]:
        """Assemble the tool list for the current turn based on the active Chapter 4 variation."""
        if self.mode in ("multi-model", "multi-server"):
            # Steps 05 & 07: Fetch neutral InternalTool objects and translate for Anthropic
            internal_tools: list[InternalTool] = (
                await self.mcp_client.get_available_internal_tools()
            )
            return [t.translate_to_anthropic() for t in internal_tools]
        return await self.mcp_client.get_available_tools()

    async def run(self) -> None:
        watch_task: asyncio.Task | None = None
        try:
            print(
                f"Welcome to your AI Assistant (Chapter 4 mode: {self.mode}). "
                "Type 'goodbye' to quit, 'refresh' to reload resources, or 'prompts' for prompts."
            )

            # Connect according to the chosen variation
            if self.mode == "oauth":
                await connect_with_oauth_or_bearer(self.mcp_client)
            elif self.mode == "multi-server" and isinstance(
                self.mcp_client, MultiServerMCPClient
            ):
                await self.mcp_client.connect_server(
                    StdioServerParameters(
                        command="uv",
                        args=[
                            "--directory",
                            str(Path(__file__).parent.resolve()),
                            "run",
                            "calculator_server.py",
                        ],
                    )
                )
            else:
                await self.mcp_client.connect()

            # Step 10: Start background subscription recovery watcher
            if self.mode == "subscriptions":
                watch_task = asyncio.create_task(
                    self.mcp_client.watch_server_changes()
                )

            await self._refresh()

            while True:
                if self.mode == "subscriptions":
                    # Wait in a thread so the watcher keeps receiving events.
                    user_input = await asyncio.to_thread(input, "You: ")
                else:
                    user_input = input("You: ")

                system_instructions = (
                    TOOL_SEARCH_SYSTEM_PROMPT if self.mode == "tool-search" else ""
                )

                # Step 08: Per-turn tool assembly (served from 30s TTL cache unless invalidated)
                available_tools = await self._assemble_turn_tools()

                # Step 09: In tool-search mode, start each turn with ONLY `search_tools`
                active_tools = (
                    [SEARCH_TOOLS_DEFINITION]
                    if self.mode == "tool-search"
                    else available_tools
                )

                if user_input.lower() == "goodbye":
                    print("AI Assistant: Goodbye!")
                    break
                if user_input.lower() == "refresh":
                    await self._refresh()
                    continue

                if user_input.lower() == "prompts":
                    self.display_prompts()
                    name = input(
                        "Select a prompt by name (Enter to cancel): "
                    ).strip()
                    if not name:
                        continue
                    if name not in self.available_prompts:
                        print(f"No prompt named {name!r}.")
                        continue
                    conversation_messages = await self._use_prompt(name)
                else:
                    selected = await self._select_resources(user_input)
                    context_messages = await self._load_selected_resources(
                        selected
                    )
                    user_content = [{"type": "text", "text": user_input}]
                    if context_messages:
                        user_content.extend(context_messages)
                    conversation_messages = [
                        {"role": "user", "content": user_content}
                    ]

                    # Step 07: Let the LLM pick prompt templates as instructions
                    if self.mode == "multi-server":
                        system_instructions = await self._load_selected_prompts(
                            await self._select_prompts(user_input)
                        )

                # Tool use loop
                while True:
                    create_kwargs: dict[str, Any] = {
                        "max_tokens": 4096,
                        "messages": conversation_messages,
                        "model": "claude-sonnet-5",
                        "tools": active_tools,
                        "tool_choice": {"type": "auto"},
                    }
                    if system_instructions:
                        create_kwargs["system"] = system_instructions

                    current_response = self.anthropic_client.messages.create(
                        **create_kwargs
                    )
                    conversation_messages.append(
                        {
                            "role": "assistant",
                            "content": current_response.content,
                        }
                    )

                    if current_response.stop_reason == "tool_use":
                        tool_use_blocks = [
                            block
                            for block in current_response.content
                            if block.type == "tool_use"
                        ]
                        tool_results = []
                        for tool_use in tool_use_blocks:
                            # Step 09: Intercept `search_tools` meta-tool locally
                            if (
                                self.mode == "tool-search"
                                and tool_use.name == "search_tools"
                            ):
                                found = self._search_tools(
                                    available_tools, tool_use.input["query"]
                                )
                                active_tools.extend(
                                    tool
                                    for tool in found
                                    if tool not in active_tools
                                )
                                print(
                                    f"[tool-search] Loaded tools for turn: "
                                    f"{[t['name'] for t in found]}"
                                )
                                tool_results.append(
                                    {
                                        "type": "tool_result",
                                        "tool_use_id": tool_use.id,
                                        "content": ", ".join(
                                            tool["name"] for tool in found
                                        )
                                        or "No matching tools. Try another keyword.",
                                    }
                                )
                                continue

                            tool_results.append(await self._run_tool(tool_use))
                        conversation_messages.append(
                            {"role": "user", "content": tool_results}
                        )
                        continue
                    else:
                        text_blocks = [
                            content.text
                            for content in current_response.content
                            if hasattr(content, "text") and content.text.strip()
                        ]

                        if text_blocks:
                            print(f"Assistant: {text_blocks[0]}")
                        else:
                            print("Assistant: [No text response available]")
                        break
        finally:
            if watch_task is not None:
                watch_task.cancel()
            await self.mcp_client.disconnect()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Chapter 4 Consolidated MCP Host Agent & Variations"
    )
    parser.add_argument(
        "--mode",
        choices=[
            "core",
            "tool-search",
            "multi-model",
            "multi-server",
            "oauth",
            "subscriptions",
            "registry",
        ],
        default="core",
        help=(
            "core (Steps 01-03, 08: callbacks + 30s cached per-turn tools), "
            "tool-search (Step 09: dynamic search_tools meta-tool), "
            "multi-model (Step 05: vendor-neutral InternalTool adapter), "
            "multi-server (Step 07: ClientSessionGroup), "
            "oauth (Step 04: Streamable HTTP + OAuth/Bearer), "
            "subscriptions (Step 10: HTTP stream + watch_server_changes), "
            "registry (Step 06: resolve server from MCP Registry)"
        ),
    )
    args = parser.parse_args()

    if args.mode == "registry":
        asyncio.run(run_registry_demo())
    else:
        default_roots = [f"file:///{str(Path(__file__).parent.resolve())}"]
        if args.mode == "multi-server":
            client: MCPClient = MultiServerMCPClient(
                name="multi_server_group",
                llm_client=anthropic_client,
                file_roots=default_roots,
            )
        elif args.mode in ("oauth", "subscriptions"):
            client = MCPClient(
                name="calculator_http_connection",
                server_url=os.environ.get(
                    "MCP_SERVER_URL", "http://localhost:8000/mcp"
                ),
                llm_client=anthropic_client,
                file_roots=default_roots,
                cache_ttl_seconds=None if args.mode == "subscriptions" else 30.0,
            )
        else:
            client = MCPClient(
                name="calculator_server_connection",
                command="uv",
                server_args=[
                    "--directory",
                    str(Path(__file__).parent.resolve()),
                    "run",
                    "calculator_server.py",
                ],
                llm_client=anthropic_client,
                file_roots=default_roots,
            )

        agent = Agent(client, anthropic_client, mode=args.mode)
        asyncio.run(agent.run())
