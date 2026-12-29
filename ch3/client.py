"""Chapter 3 — MCP Client Core (Steps 02–17)

==============================================================================
                       CHAPTER 3: THE MCP CLIENT WRAPPER
==============================================================================

In MCP, your Host application (agent.py) should not wrestle with raw JSON-RPC
streams or transport lifecycles directly. Instead, we wrap the SDK's `Client`
inside a clean `MCPClient` class that exposes four high-level capabilities:

    ┌─────────────────────────────────────────────────────────────────────┐
    │                           Host (agent.py)                           │
    └──────────────────────────────────┬──────────────────────────────────┘
                                       │
              ┌────────────────────────┼────────────────────────┐
              ▼                        ▼                        ▼
    get_available_tools()   get_available_resources()  get_available_prompts()
         use_tool()               get_resource()           load_prompt()
              │                        │                        │
              └────────────────────────┼────────────────────────┘
                                       ▼
    ┌─────────────────────────────────────────────────────────────────────┐
    │                         MCPClient (client.py)                       │
    │   • Manages AsyncExitStack lifecycle (`async with MCPClient(...)`)  │
    │   • Bridges transport: Stdio (Steps 03-04) OR HTTP (Steps 05-06)    │
    └──────────────────────────────────┬──────────────────────────────────┘
                                       │
                         ┌─────────────┴─────────────┐
                         ▼                           ▼
               [Stdio Subprocess]          [Streamable HTTP Server]
             (calculator_server.py)         (http://localhost:8000)

==============================================================================
HOW THE 18 GRANULAR STEPS MAP TO THIS FILE:
------------------------------------------------------------------------------
• Step 02: Define the empty `MCPClient` interface stubs.
• Step 03–04: Store `command` + `server_args` and connect via `stdio_client`.
• Step 05–06: Variation — store `server_url` + `headers` and connect via
              `streamable_http_client` (using `httpx2.AsyncClient`).
• Step 07: Add `__aenter__` and `__aexit__` so the client works as an async
           context manager (`async with MCPClient(...) as client:`).
• Step 09: Implement `get_available_tools()` -> wraps `list_tools()`.
• Step 10–11: Implement `use_tool()` with an optional `progress_callback`.
• Step 13–14: Implement `get_available_resources()`,
              `get_available_resource_templates()`, and `get_resource()`.
• Step 16–17: Implement `get_available_prompts()` and `load_prompt()`.
==============================================================================
"""

import logging
from contextlib import AsyncExitStack
from typing import Any, Callable

import httpx2
from mcp.client import Client
from mcp.client.stdio import StdioServerParameters, stdio_client
from mcp.client.streamable_http import streamable_http_client
from mcp_types import (
    BlobResourceContents,
    CallToolResult,
    Prompt,
    PromptMessage,
    Resource,
    ResourceTemplate,
    TextResourceContents,
)

logger = logging.getLogger(__name__)


class ToolCallError(RuntimeError):
    """The server ran the tool and reported a failure (`is_error=True`)."""


def unwrap_tool_result(tool_name: str, result: CallToolResult) -> list[str]:
    """Flatten a tool result's content blocks to strings, or raise on failure."""
    results: list[str] = []
    for content in result.content:
        match content.type:
            case "text":
                results.append(content.text)
            case "image" | "audio":
                results.append(content.data)
            case "resource":
                if isinstance(content.resource, TextResourceContents):
                    results.append(content.resource.text)
                else:
                    results.append(content.resource.blob)
            case "resource_link":
                results.append(f"{content.name}: {content.uri}")

    if result.is_error:
        raise ToolCallError("\n".join(results) or f"Tool {tool_name} failed")
    if not results:
        logger.warning(f"No content in tool call result for tool {tool_name}")
    return results


class MCPClient:
    """Unified MCP Client supporting both Stdio (Steps 03–04, 08+) and
    Streamable HTTP (Steps 05–06) transports.

    ┌─────────────────────────────────────────────────────────────────┐
    │ TRANSPORT VARIATIONS (Steps 03–06)                              │
    │                                                                 │
    │ 1. Stdio Transport (Default — local subprocess):                │
    │    MCPClient --(stdin/stdout pipes)--> `uv run server.py`       │
    │                                                                 │
    │ 2. Streamable HTTP Transport (Variation — remote server):       │
    │    MCPClient --(HTTP POST / SSE stream)--> `https://.../mcp`    │
    └─────────────────────────────────────────────────────────────────┘
    """

    def __init__(
        self,
        name: str,
        # --- Variation A: Stdio Transport (Steps 03-04, 08-18) ---
        command: str | None = None,
        server_args: list[str] | None = None,
        env_vars: dict[str, str] | None = None,
        # --- Variation B: Streamable HTTP Transport (Steps 05-06) ---
        server_url: str | None = None,
        headers: dict[str, str] | None = None,
    ) -> None:
        self.name = name
        self.command = command
        self.server_args = server_args or []
        self.env_vars = env_vars
        self.server_url = server_url
        self.headers = headers

        self._client: Client | None = None
        self._exit_stack: AsyncExitStack = AsyncExitStack()
        self._connected: bool = False

    # =========================================================================
    # STEP 07: Async Context Manager (`async with MCPClient(...)`)
    # =========================================================================
    async def __aenter__(self) -> "MCPClient":
        """Entering `async with MCPClient(...)` connects automatically."""
        await self.connect()
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb) -> None:
        """Leaving `async with MCPClient(...)` guarantees clean teardown."""
        await self.disconnect()

    # =========================================================================
    # STEPS 04 & 06: Connecting & Disconnecting (Stdio vs Streamable HTTP)
    # =========================================================================
    async def connect(self) -> None:
        """Open the transport and initialize the MCP session.

        Lifecycle diagram:
            connect()
               ├─► Choose transport (Stdio subprocess OR HTTP client)
               ├─► Client(transport)
               ├─► await exit_stack.enter_async_context(client)
               │      └─► sends JSON-RPC `initialize` + `notifications/initialized`
               └─► _connected = True
        """
        if self._connected:
            raise RuntimeError("Client is already connected")

        if self.server_url:
            # --- VARIATION: Streamable HTTP Transport (Step 06) ---
            if self.headers:
                http_client = await self._exit_stack.enter_async_context(
                    httpx2.AsyncClient(headers=self.headers)
                )
                transport = streamable_http_client(
                    self.server_url, http_client=http_client
                )
            else:
                transport = streamable_http_client(self.server_url)
        elif self.command:
            # --- CORE: Stdio Transport (Step 04 & Step 08+) ---
            server_parameters = StdioServerParameters(
                command=self.command,
                args=self.server_args,
                env=self.env_vars if self.env_vars else None,
            )
            transport = stdio_client(server_parameters)
        else:
            raise ValueError(
                "Must provide either `command` (stdio) or `server_url` (HTTP)."
            )

        self._client = Client(transport)
        await self._exit_stack.enter_async_context(self._client)
        self._connected = True

    async def disconnect(self) -> None:
        """Close the session and terminate any child process / HTTP client."""
        if self._exit_stack:
            await self._exit_stack.aclose()
            self._connected = False
            self._client = None

    # =========================================================================
    # STEPS 09–11: Tools (Discovery, Execution & Progress Notifications)
    # =========================================================================
    async def get_available_tools(self) -> list[dict[str, Any]]:
        """Step 09: Fetch tools from the server and format them for Anthropic.

           Client ── tools/list ──► Server
                  ◄── [Tool(...)] ──┘
                  ──► [{"name": ..., "description": ..., "input_schema": ...}]
        """
        if not self._connected:
            raise RuntimeError("Client not connected to a server")

        tools_result = await self._client.list_tools()
        if not tools_result.tools:
            logger.warning("No tools found on server")
        return [
            {
                "name": tool.name,
                "description": tool.description,
                "input_schema": tool.input_schema,
            }
            for tool in tools_result.tools
        ]

    async def use_tool(
        self,
        tool_name: str,
        arguments: dict[str, Any] | None = None,
        progress_callback: Callable[
            [float, float | None, str | None], Any
        ] | None = None,
    ) -> list[str]:
        """Steps 10 & 11: Call a server tool and unwrap its content blocks.

           Client ── tools/call(name, args) ────────────► Server
                  ◄── notifications/progress (Step 11) ──┤
                  ◄── CallToolResult(content=[...]) ─────┘
        """
        if not self._connected:
            raise RuntimeError("Client not connected to a server")

        tool_call_result = await self._client.call_tool(
            name=tool_name,
            arguments=arguments,
            progress_callback=progress_callback,
        )

        return unwrap_tool_result(tool_name, tool_call_result)

    # =========================================================================
    # STEPS 13–14: Resources (Listing & Reading App-Controlled Context)
    # =========================================================================
    async def get_available_resources(self) -> list[Resource]:
        """Step 13: List static resources (`resources/list`).

           Client ── resources/list ──► Server ──► [Resource(uri, name, ...)]
        """
        if not self._connected:
            raise RuntimeError("Client not connected to a server")

        resources_result = await self._client.list_resources()
        if not resources_result.resources:
            logger.warning("No resources found on server")
        return resources_result.resources

    async def get_available_resource_templates(self) -> list[ResourceTemplate]:
        """Step 13: List URI templates (`resources/templates/list`)."""
        if not self._connected:
            raise RuntimeError("Client not connected to a server")

        resource_templates_result = await self._client.list_resource_templates()
        if not resource_templates_result.resource_templates:
            logger.warning("No resource templates found on server")
        return resource_templates_result.resource_templates

    async def get_resource(
        self, uri: str
    ) -> list[BlobResourceContents | TextResourceContents]:
        """Step 14: Read the contents of a specific resource URI (`resources/read`).

           Client ── resources/read(uri) ──► Server ──► [TextResourceContents | BlobResourceContents]
        """
        if not self._connected:
            raise RuntimeError("Client not connected to a server")

        resource_read_result = await self._client.read_resource(uri=uri)
        if not resource_read_result.contents:
            logger.warning(f"No content read for resource URI {uri}")
        return resource_read_result.contents

    # =========================================================================
    # STEPS 16–17: Prompts (Listing & Loading User-Controlled Templates)
    # =========================================================================
    async def get_available_prompts(self) -> list[Prompt]:
        """Step 16: List prompt templates (`prompts/list`)."""
        if not self._connected:
            raise RuntimeError("Client not connected to a server")

        prompt_result = await self._client.list_prompts()
        if not prompt_result.prompts:
            logger.warning("No prompts found on server")
        return prompt_result.prompts

    async def load_prompt(
        self, name: str, arguments: dict[str, str]
    ) -> list[PromptMessage]:
        """Step 17: Render a prompt template on the server with user arguments (`prompts/get`).

           Client ── prompts/get(name, arguments) ──► Server ──► [PromptMessage(role, content)]
        """
        if not self._connected:
            raise RuntimeError("Client not connected to a server")

        prompt_load_result = await self._client.get_prompt(
            name=name, arguments=arguments
        )
        if not prompt_load_result.messages:
            logger.warning(f"No prompt found for prompt {name}")
        else:
            logger.info(
                f"Loaded prompt {name} with description "
                f"{prompt_load_result.description}"
            )
        return prompt_load_result.messages
