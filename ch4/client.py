"""Chapter 4 — Advanced MCP Client Core & Multi-Server Variations (Steps 01–10)

==============================================================================
             CHAPTER 4: CLIENT CAPABILITIES & ADVANCED TRANSPORTS
==============================================================================

In Chapter 3, communication flowed one way: the Client asked the Server for
tools, resources, and prompts. In Chapter 4, the protocol becomes bidirectional
and production-hardened:

    ┌─────────────────────────────────────────────────────────────────────┐
    │                      BIDIRECTIONAL CALLBACKS                        │
    │                                                                     │
    │   Server ── sampling/createMessage ──► _handle_sampling (Step 01)   │
    │   Server ── roots/list ──────────────► _handle_roots    (Step 02)   │
    │   Server ── elicitation/create ──────► _handle_elicitation (Step 03)│
    │   Server ── notifications/message ───► _handle_logs     (Step 01)   │
    └─────────────────────────────────────────────────────────────────────┘

    ┌─────────────────────────────────────────────────────────────────────┐
    │                 PRODUCTION CLIENT VARIATIONS (Steps 04–10)          │
    │                                                                     │
    │   • Step 04: Streamable HTTP + Bearer Headers / OAuthClientProvider │
    │   • Step 05: Vendor-neutral `InternalTool` (Anthropic + OpenAI)     │
    │   • Step 07: `MultiServerMCPClient` via `ClientSessionGroup`        │
    │   • Step 08: 30-second TTL `CacheConfig` for per-turn tool assembly │
    │   • Step 10: `watch_server_changes()` auto-reconnecting listener    │
    └─────────────────────────────────────────────────────────────────────┘
==============================================================================
"""

import asyncio
import json
import logging
import webbrowser
from contextlib import AsyncExitStack
from typing import Any, Callable

import httpx2
from anthropic import Anthropic
from mcp.client import Client
from mcp.client.caching import CacheConfig
from mcp.client.session import ClientRequestContext
from mcp.client.session_group import (
    ClientSessionGroup,
    ClientSessionParameters,
    ServerParameters,
)
from mcp.client.stdio import StdioServerParameters, stdio_client
from mcp.client.streamable_http import streamable_http_client
from mcp.client.subscriptions import (
    ListenNotSupportedError,
    SubscriptionLost,
)
from mcp.shared.exceptions import MCPError
from mcp_types import (
    BlobResourceContents,
    CallToolResult,
    CreateMessageRequestParams,
    CreateMessageResult,
    ElicitRequestFormParams,
    ElicitRequestURLParams,
    ElicitResult,
    ErrorData,
    ListRootsResult,
    LoggingMessageNotificationParams,
    Prompt,
    PromptMessage,
    Resource,
    ResourceTemplate,
    Root,
    TextContent,
    TextResourceContents,
)

logger = logging.getLogger(__name__)

RECONNECT_DELAY_SECONDS = 5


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


# ============================================================================
# STEP 05 VARIATION: Vendor-Neutral Tool Adapter (`InternalTool`)
# ============================================================================
class InternalTool:
    """Step 05: Decouples MCP tool definitions from any specific LLM vendor.

       MCP Tool ──► InternalTool ──┬──► translate_to_anthropic()
                    (neutral)      └──► translate_to_openai()

       One neutral format in the client; one small adapter per model provider.
    """

    def __init__(
        self,
        name: str,
        input_schema: dict[str, Any],
        description: str | None = None,
    ) -> None:
        self.name = name
        self.input_schema = input_schema
        self.description = description

    def translate_to_openai(self) -> dict[str, Any]:
        return {
            "type": "function",
            "name": self.name,
            "description": self.description,
            "parameters": self.input_schema,
        }

    def translate_to_anthropic(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "input_schema": self.input_schema,
        }


# ============================================================================
# CORE CLIENT (Steps 01–06, 08–10): Single-Server Client with All Callbacks
# ============================================================================
class MCPClient:
    """Unified Chapter 4 MCPClient supporting Sampling, Roots, Elicitations,
    Stdio/HTTP+OAuth transports, TTL Caching, and Subscription Recovery.
    """

    def __init__(
        self,
        name: str,
        llm_client: Anthropic,
        # --- Transport Option A: Stdio (Steps 01-03, 05-06, 08-09) ---
        command: str | None = None,
        server_args: list[str] | None = None,
        env_vars: dict[str, str] | None = None,
        # --- Transport Option B: Streamable HTTP + OAuth (Steps 04, 10) ---
        server_url: str | None = None,
        headers: dict[str, str] | None = None,
        # --- Step 02: Filesystem Roots ---
        file_roots: list[str] | None = None,
        # --- Step 08: Per-Turn Caching ---
        cache_ttl_seconds: float | None = 30.0,
    ) -> None:
        self.name = name
        self._llm_client = llm_client
        self.command = command
        self.server_args = server_args or []
        self.env_vars = env_vars
        self.server_url = server_url
        self.headers = headers
        self.file_roots = file_roots
        self.cache_ttl_seconds = cache_ttl_seconds

        self._client: Client | None = None
        self._exit_stack: AsyncExitStack = AsyncExitStack()
        self._connected: bool = False

    async def __aenter__(self) -> "MCPClient":
        await self.connect()
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb) -> None:
        await self.disconnect()

    # =========================================================================
    # STEP 01: Logging & Sampling Callbacks (Server borrows the Host's LLM)
    # =========================================================================
    async def _handle_logs(
        self, params: LoggingMessageNotificationParams
    ) -> None:
        """Step 01: Print server log notifications (`notifications/message`)."""
        if params.level != "debug":
            print(f"[{params.level}] - {params.data}")

    async def _handle_sampling(
        self,
        context: ClientRequestContext,
        params: CreateMessageRequestParams,
    ) -> CreateMessageResult | ErrorData:
        """Step 01: Answer `sampling/createMessage` using the host's LLM client.

           ┌────────┐  tools/call             ┌────────────┐
           │ Server │◄────────────────────────│   Client   │
           │        │  sampling/createMessage │            │
           │        │────────────────────────►│  callback ─┼──► LLM (host's key)
           │        │◄─── completion ─────────│            │◄──
           └────────┘                         └────────────┘
           The SERVER borrows the HOST's model. No API key lives on the server.
        """
        messages = []
        for message in params.messages:
            if isinstance(message.content, TextContent):
                messages.append(
                    {"role": message.role, "content": message.content.text}
                )
            else:
                messages.append(
                    {"role": message.role, "content": str(message.content)}
                )

        response = self._llm_client.messages.create(
            max_tokens=params.max_tokens,
            messages=messages,
            model="claude-sonnet-5",
        )

        if response.content and hasattr(response.content[0], "text"):
            content_data = TextContent(
                type="text", text=response.content[0].text
            )
        else:
            content_data = TextContent(type="text", text=str(response.content))

        return CreateMessageResult(
            role=response.role,
            content=content_data,
            model="claude-sonnet-5",
        )

    # =========================================================================
    # STEP 02: Providing Roots Callback (Filesystem Boundaries)
    # =========================================================================
    async def _handle_roots(
        self,
        context: ClientRequestContext,
    ) -> ListRootsResult | ErrorData:
        """Step 02: Answer `roots/list` with the `file:///` URIs configured by the host.

           Server: "which directories may I touch?"
              │  roots/list
              ▼
           Client ──► [ file:///proj/docs , file:///proj/data ]
           Only the URIs the host configured are exposed to the server.
        """
        roots_result = []
        for root in self.file_roots or []:
            if not root.startswith("file:///"):
                logger.warning(
                    f"Root {root} does not start with file:///, ignoring"
                )
            else:
                roots_result.append(Root(uri=root))
        if not roots_result:
            return ErrorData(code=-32602, message="No valid file roots provided")
        return ListRootsResult(roots=roots_result)

    # =========================================================================
    # STEP 03: Returning Elicitations Callback (Forms & URLs)
    # =========================================================================
    def _collect_form_data(
        self, schema: dict[str, Any]
    ) -> dict[str, Any] | None:
        """Step 03 helper: Prompt the user field-by-field for a JSON Schema form."""
        print(f"\n{'='*60}")
        print("FORM DATA REQUIRED")
        print(f"{'='*60}")

        if "properties" in schema:
            print("Required fields:")
            for field_name, field_info in schema["properties"].items():
                field_type = field_info.get("type", "string")
                description = field_info.get("description", "")
                required = field_name in schema.get("required", [])
                required_text = " (required)" if required else " (optional)"
                print(
                    f"  - {field_name}: {field_type}"
                    f"{required_text} - {description}"
                )

            print("\nEnter values for each field (or 'cancel' to abort):")
            form_data: dict[str, Any] = {}

            for field_name, field_info in schema["properties"].items():
                field_type = field_info.get("type", "string")
                description = field_info.get("description", "")
                required = field_name in schema.get("required", [])

                prompt_text = f"{field_name}"
                if description:
                    prompt_text += f" ({description})"
                prompt_text += ": "

                while True:
                    user_input = input(prompt_text).strip()

                    if user_input.lower() == "cancel":
                        return None

                    if not user_input and not required:
                        break

                    if not user_input and required:
                        print(f"  {field_name} is required. Please enter a value.")
                        continue

                    try:
                        if field_type == "integer":
                            form_data[field_name] = int(user_input)
                        elif field_type == "number":
                            form_data[field_name] = float(user_input)
                        elif field_type == "boolean":
                            form_data[field_name] = user_input.lower() in (
                                "true",
                                "yes",
                                "1",
                                "y",
                            )
                        else:
                            form_data[field_name] = user_input
                        break
                    except ValueError:
                        print(
                            f"  Invalid {field_type} value. Please try again."
                        )

            return form_data
        else:
            print(f"Schema: {json.dumps(schema, indent=2)}")
            print("Enter JSON data (or 'cancel' to abort):")
            user_input = input("JSON: ").strip()
            if user_input.lower() == "cancel":
                return None
            try:
                return json.loads(user_input)
            except json.JSONDecodeError as e:
                print(f"Invalid JSON: {e}")
                return None

    async def _handle_elicitation(
        self,
        context: ClientRequestContext,
        params: ElicitRequestURLParams | ElicitRequestFormParams,
    ) -> ElicitResult | ErrorData:
        """Step 03: Present a server's Form or URL elicitation and return accept/decline/cancel.

           Server ── elicit(form | url) ──► Client ──► USER
                                              ▲          │
                                              └──────────┘
                              accept (+ data) | decline | cancel
        """
        print(f"\n{'='*60}")
        print(f"SERVER REQUEST: {params.message}")
        print(f"{'='*60}")

        if isinstance(params, ElicitRequestURLParams):
            print(f"URL to visit: {params.url}")
            print(f"Elicitation ID: {params.elicitation_id}")
            print("\nOptions:")
            print("  1. Accept and open URL in browser")
            print("  2. Decline")
            print("  3. Cancel")

            while True:
                choice = input("\nYour choice (1/2/3): ").strip()
                if choice == "1":
                    print(f"Opening {params.url} in browser...")
                    webbrowser.open(params.url)
                    return ElicitResult(action="accept")
                elif choice == "2":
                    return ElicitResult(action="decline")
                elif choice == "3":
                    return ElicitResult(action="cancel")
                else:
                    print("Invalid choice. Please enter 1, 2, or 3.")

        elif isinstance(params, ElicitRequestFormParams):
            print("\nThe server is requesting form data.")
            print("\nOptions:")
            print("  1. Provide form data")
            print("  2. Decline")
            print("  3. Cancel")

            while True:
                choice = input("\nYour choice (1/2/3): ").strip()
                if choice == "1":
                    form_data = self._collect_form_data(params.requested_schema)
                    if form_data is None:
                        return ElicitResult(action="cancel")
                    return ElicitResult(action="accept", content=form_data)
                elif choice == "2":
                    return ElicitResult(action="decline")
                elif choice == "3":
                    return ElicitResult(action="cancel")
                else:
                    print("Invalid choice. Please enter 1, 2, or 3.")
        else:
            return ErrorData(
                code=-32602,
                message=f"Unsupported elicitation mode: {type(params)}",
            )

    # =========================================================================
    # STEPS 04 & 08: Connect (Stdio vs HTTP+OAuth, with optional CacheConfig)
    # =========================================================================
    async def connect(self, auth: httpx2.Auth | None = None) -> None:
        """Connect over Stdio or Streamable HTTP (with optional OAuth/Headers and TTL Cache).

        Step 04 OAuth / Bearer flow:
           Client ── POST /mcp ───────────────────► Server
                  ◄── 401 + WWW-Authenticate ───────┘
           Client ── login / token exchange ──────► Authorization Server
           Client ── POST /mcp                      ┐
                     Authorization: Bearer <token> ─┴► Server  ✔
        """
        if self._connected:
            raise RuntimeError("Client is already connected")

        if self.server_url:
            # --- Step 04 & Step 10: Streamable HTTP Transport ---
            if self.headers or auth:
                http_client = await self._exit_stack.enter_async_context(
                    httpx2.AsyncClient(headers=self.headers, auth=auth)
                )
                transport = streamable_http_client(
                    self.server_url, http_client=http_client
                )
            else:
                transport = streamable_http_client(self.server_url)
        elif self.command:
            # --- Steps 01-03, 05-06, 08-09: Stdio Transport ---
            server_parameters = StdioServerParameters(
                command=self.command,
                args=self.server_args,
                env=self.env_vars if self.env_vars else None,
            )
            transport = stdio_client(server_parameters)
        else:
            raise ValueError(
                "Provide either `command` (stdio) or `server_url` (HTTP)."
            )

        # Step 08: Cache list_tools / list_resources / list_prompts for 30s
        cache = (
            CacheConfig(default_ttl_ms=int(self.cache_ttl_seconds * 1000))
            if self.cache_ttl_seconds is not None
            else None
        )

        self._client = Client(
            transport,
            logging_callback=self._handle_logs,
            log_level="info",  # opt in: 2026-07-28 servers send no logs otherwise
            sampling_callback=self._handle_sampling,
            list_roots_callback=self._handle_roots,
            elicitation_callback=self._handle_elicitation,
            cache=cache,
        )
        await self._exit_stack.enter_async_context(self._client)
        self._connected = True

    async def disconnect(self) -> None:
        """Clean up transport and session resources."""
        if self._exit_stack:
            await self._exit_stack.aclose()
            self._connected = False
            self._client = None

    # =========================================================================
    # TOOLS, RESOURCES, PROMPTS (with Step 05 `InternalTool` support)
    # =========================================================================
    async def get_available_tools(self) -> list[dict[str, Any]]:
        """Return tools formatted as Anthropic tool dictionaries."""
        return [
            tool.translate_to_anthropic()
            for tool in await self.get_available_internal_tools()
        ]

    async def get_available_internal_tools(self) -> list[InternalTool]:
        """Step 05 Variation: Return vendor-neutral `InternalTool` objects."""
        if not self._connected:
            raise RuntimeError("Client not connected to a server")

        tools_result = await self._client.list_tools()
        if not tools_result.tools:
            logger.warning("No tools found on server")
        return [
            InternalTool(
                name=tool.name,
                description=tool.description,
                input_schema=tool.input_schema,
            )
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
        if not self._connected:
            raise RuntimeError("Client not connected to a server")

        tool_call_result = await self._client.call_tool(
            name=tool_name,
            arguments=arguments,
            progress_callback=progress_callback,
        )
        return unwrap_tool_result(tool_name, tool_call_result)

    async def get_available_resources(self) -> list[Resource]:
        if not self._connected:
            raise RuntimeError("Client not connected to a server")
        resources_result = await self._client.list_resources()
        if not resources_result.resources:
            logger.warning("No resources found on server")
        return resources_result.resources

    async def get_available_resource_templates(self) -> list[ResourceTemplate]:
        if not self._connected:
            raise RuntimeError("Client not connected to a server")
        resource_templates_result = await self._client.list_resource_templates()
        if not resource_templates_result.resource_templates:
            logger.warning("No resource templates found on server")
        return resource_templates_result.resource_templates

    async def get_resource(
        self, uri: str
    ) -> list[BlobResourceContents | TextResourceContents]:
        if not self._connected:
            raise RuntimeError("Client not connected to a server")
        resource_read_result = await self._client.read_resource(uri=uri)
        if not resource_read_result.contents:
            logger.warning(f"No content read for resource URI {uri}")
        return resource_read_result.contents

    async def get_available_prompts(self) -> list[Prompt]:
        if not self._connected:
            raise RuntimeError("Client not connected to a server")
        prompt_result = await self._client.list_prompts()
        if not prompt_result.prompts:
            logger.warning("No prompts found on server")
        return prompt_result.prompts

    async def load_prompt(
        self, name: str, arguments: dict[str, str]
    ) -> list[PromptMessage]:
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

    # =========================================================================
    # STEP 10: Recovering Subscriptions Watcher
    # =========================================================================
    async def watch_server_changes(self) -> None:
        """Step 10: Hold a change subscription open and auto-reconnect on drop.

           Server ═══ stream ═══► Client       watch_server_changes()
           Server ═══ x drop x               │
           Client ── reconnect ─► re-listen ─┘
           list_changed events keep arriving after the stream drops.
        """
        while self._connected:
            try:
                async with self._client.listen(
                    tools_list_changed=True,
                    prompts_list_changed=True,
                    resources_list_changed=True,
                ) as subscription:
                    async for event in subscription:
                        logger.info(f"Server change: {event}")
                        print(f"[watcher] Server change: {type(event).__name__}")
            except ListenNotSupportedError:
                logger.warning("Server does not support change streams")
                return
            except SubscriptionLost:
                logger.warning("Change stream dropped, re-listening")
            await asyncio.sleep(RECONNECT_DELAY_SECONDS)


# ============================================================================
# STEP 07 VARIATION: Multi-Server Client (`ClientSessionGroup`)
# ============================================================================
class MultiServerMCPClient(MCPClient):
    """Step 07 Variation: Aggregates tools, resources, and prompts across multiple
    MCP servers using `ClientSessionGroup`.

                  ┌──► calculator server
       Agent ──► ClientSessionGroup ──► (more servers...)
                  └──► merged tools, resources & prompts
    """

    def __init__(
        self,
        name: str,
        llm_client: Anthropic,
        file_roots: list[str] | None = None,
    ) -> None:
        super().__init__(
            name=name, llm_client=llm_client, file_roots=file_roots
        )
        self._session_group = ClientSessionGroup()

    async def connect_server(self, server_params: ServerParameters) -> None:
        """Add a server to the session group with our sampling/roots/elicitation callbacks."""
        session_params = ClientSessionParameters(
            logging_callback=self._handle_logs,
            sampling_callback=self._handle_sampling,
            list_roots_callback=self._handle_roots,
            elicitation_callback=self._handle_elicitation,
        )
        await self._session_group.connect_to_server(
            server_params, session_params=session_params
        )

    async def get_available_internal_tools(self) -> list[InternalTool]:
        tools = self._session_group.tools
        if not tools:
            logger.warning("No tools found on server group")
        return [
            InternalTool(
                name=name,
                description=tool.description,
                input_schema=tool.input_schema,
            )
            for name, tool in tools.items()
        ]

    async def use_tool(
        self,
        tool_name: str,
        arguments: dict[str, Any] | None = None,
        progress_callback: Callable[
            [float, float | None, str | None], Any
        ] | None = None,
    ) -> list[str]:
        """The group routes the call to whichever server owns the tool."""
        tool_call_result = await self._session_group.call_tool(
            name=tool_name,
            arguments=arguments,
            progress_callback=progress_callback,
        )
        return unwrap_tool_result(tool_name, tool_call_result)

    async def get_available_resources(self) -> list[Resource]:
        return list(self._session_group.resources.values())

    async def get_available_resource_templates(self) -> list[ResourceTemplate]:
        templates: list[ResourceTemplate] = []
        for session in self._session_group.sessions:
            result = await session.list_resource_templates()
            templates.extend(result.resource_templates)
        return templates

    async def get_resource(
        self, uri: str
    ) -> list[BlobResourceContents | TextResourceContents]:
        """The group has no read_resource, so ask each server in turn."""
        for session in self._session_group.sessions:
            try:
                return (await session.read_resource(uri=uri)).contents
            except MCPError as e:
                logger.debug(f"Resource {uri} not on this server: {e}")
        raise ValueError(f"No connected server provides resource {uri}")

    async def get_available_prompts(self) -> list[Prompt]:
        return list(self._session_group.prompts.values())

    async def load_prompt(
        self, name: str, arguments: dict[str, str]
    ) -> list[PromptMessage]:
        """The group has no get_prompt, so ask each server in turn."""
        for session in self._session_group.sessions:
            try:
                result = await session.get_prompt(name=name, arguments=arguments)
                return result.messages
            except MCPError as e:
                logger.debug(f"Prompt {name} not on this server: {e}")
        raise ValueError(f"No connected server could load prompt {name}")

    async def disconnect(self) -> None:
        # Last connected, first closed: transports must unwind in reverse order.
        for session in reversed(self._session_group.sessions):
            await self._session_group.disconnect_from_server(session)
