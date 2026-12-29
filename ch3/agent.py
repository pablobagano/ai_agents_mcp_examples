"""Chapter 3 — The MCP Host & Agent Loop (Steps 01–18)

==============================================================================
                      CHAPTER 3: BUILDING AN MCP HOST AGENT
==============================================================================

This file consolidates all 18 steps of Chapter 3 into a single, well-guided
Host application. You can run the complete agent (Step 18) or inspect/run
earlier milestones via `--mode`:

    uv run agent.py                     # Full agent (Tools + Resources + Prompts)
    uv run agent.py --mode no-mcp       # Step 01: Direct LLM chat without MCP
    uv run agent.py --mode tools-only   # Step 12: Tool loop + progress notifications
    uv run agent.py --mode http         # Steps 05-06: Connect over Streamable HTTP

==============================================================================
ARCHITECTURE & TURN LIFECYCLE (Steps 08–18):
------------------------------------------------------------------------------

   USER INPUT ("What is 42 * 7?" or "prompts" or "refresh")
       │
       ├──► If "prompts" (Step 18: User-Controlled Prompts):
       │       1. Display server prompts (`prompts/list`)
       │       2. Collect required arguments from the user
       │       3. Load rendered `PromptMessage` list (`prompts/get`)
       │
       └──► Otherwise (Step 15: App-Controlled Resources):
               1. Ask LLM which resources match the question (`_select_resources`)
               2. Fetch matching resources (`resources/read`)
               3. Attach resource contents to the user message
       │
       ▼
   ┌──────────────────────────────────────────────────────────────────────┐
   │                       THE TOOL LOOP (Step 12)                        │
   │                                                                      │
   │   conversation_messages + available_tools ──► Anthropic LLM          │
   │                                                    │                 │
   │         ┌─────── stop_reason == "tool_use" ◄───────┴───────┐         │
   │         ▼ (Yes)                                            ▼ (No)    │
   │   mcp_client.use_tool(name, input, progress_handler)   Print final   │
   │         │                                              Assistant     │
   │   Append tool_result & loop again                      reply & break │
   └──────────────────────────────────────────────────────────────────────┘
==============================================================================
"""

import argparse
import asyncio
import json
import logging
import os
from pathlib import Path
from typing import Any

from anthropic import Anthropic
from client import MCPClient
from dotenv import load_dotenv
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


# ============================================================================
# VARIATION 1 (Step 01): Host With No MCP Client
# ============================================================================
def run_no_mcp_host() -> None:
    """Step 01 starting point: Chat directly with the model without MCP.

       User ──► Host (agent.py) ──► Anthropic API ──► Text Reply
       (No tools, no resources, no external context)
    """
    print("Welcome to your AI Assistant (Step 01: No MCP). Type 'goodbye' to quit.")
    while True:
        prompt = input("You: ")
        if prompt.lower() == "goodbye":
            print("AI Assistant: Goodbye!")
            break
        message = anthropic_client.messages.create(
            max_tokens=4096,
            messages=[{"role": "user", "content": prompt}],
            model="claude-sonnet-5",
        )
        for response in message.content:
            print(f"Assistant: {response.text}")


# ============================================================================
# STEP 11: Progress Notification Callback
# ============================================================================
async def progress_handler(
    progress: float, total: float | None, message: str | None
) -> None:
    """Step 11: Passed to `use_tool()` to display real-time server progress.

       Server ── notifications/progress(progress, total, message) ──► Host
    """
    if message:
        print(message)
    if total:
        print(f"{progress / total * 100:.0f}% complete")
    else:
        print(f"{progress} complete")


# ============================================================================
# CORE AGENT (Steps 08–18): Tools, Resources, and Prompts
# ============================================================================
class Agent:
    """Full Chapter 3 Host Agent integrating Tools, Resources, and Prompts."""

    def __init__(
        self,
        mcp_client: MCPClient,
        anthropic_client: Anthropic,
        tools_only: bool = False,
    ):
        self.mcp_client = mcp_client
        self.anthropic_client = anthropic_client
        self.tools_only = tools_only
        self.available_resources: dict[str, Resource] = {}
        self.available_prompts: dict[str, Prompt] = {}

    # ------------------------------------------------------------------------
    # STEP 18: User-Controlled Prompts (Display, Argument Collection, Loading)
    # ------------------------------------------------------------------------
    def display_prompts(self) -> None:
        """Print each prompt's name, description, and arguments so the user can pick one.

           Prompts are USER-CONTROLLED: the host exposes a menu (e.g. slash
           commands or typing 'prompts') and the user explicitly chooses one.
        """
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
        """Prompt the user in the terminal for each template argument."""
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
        """Render a server prompt and convert its messages for the Anthropic API."""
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

    # ------------------------------------------------------------------------
    # STEP 15: App-Controlled Resources (Selection & Context Injection)
    # ------------------------------------------------------------------------
    async def _select_resources(self, prompt: str) -> list[str]:
        """Use the LLM to decide which server resources are relevant to the user's question.

           Resources are APP-CONTROLLED: the host application decides when and
           how to fetch them (here, via a lightweight pre-flight LLM call).
        """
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

    async def _load_selected_resources(
        self, resource_names: list[str]
    ) -> list[dict[str, Any]]:
        """Read selected resources from the server and wrap them as context blocks."""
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
        """Reload the server's catalog of resources and prompts."""
        available_resources = await self.mcp_client.get_available_resources()
        self.available_resources = {
            resource.name: resource for resource in available_resources
        }
        available_prompts = await self.mcp_client.get_available_prompts()
        self.available_prompts = {
            prompt.name: prompt for prompt in available_prompts
        }

    # ------------------------------------------------------------------------
    # STEPS 08, 12, 15, 18: Main Agent Loop
    # ------------------------------------------------------------------------
    async def run(self) -> None:
        try:
            print(
                "Welcome to your AI Assistant. Type 'goodbye' to quit, "
                "'refresh' to reload resources, or 'prompts' to use a prompt template."
            )
            await self.mcp_client.connect()
            available_tools = await self.mcp_client.get_available_tools()
            if not self.tools_only:
                await self._refresh()

            while True:
                user_input = input("You: ")

                if user_input.lower() == "goodbye":
                    print("AI Assistant: Goodbye!")
                    break
                if not self.tools_only and user_input.lower() == "refresh":
                    await self._refresh()
                    continue

                # Step 18: Start from a rendered server prompt if requested
                if not self.tools_only and user_input.lower() == "prompts":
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
                    # Step 15: Attach relevant server resources to the user message
                    user_content = [{"type": "text", "text": user_input}]
                    if not self.tools_only:
                        selected = await self._select_resources(user_input)
                        context_messages = await self._load_selected_resources(
                            selected
                        )
                        if context_messages:
                            user_content.extend(context_messages)
                    conversation_messages = [
                        {"role": "user", "content": user_content}
                    ]

                # Step 12: Model-Controlled Tool Use Loop
                while True:
                    current_response = self.anthropic_client.messages.create(
                        max_tokens=4096,
                        messages=conversation_messages,
                        model="claude-sonnet-5",
                        tools=available_tools,
                        tool_choice={"type": "auto"},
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
            await self.mcp_client.disconnect()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Chapter 3 Consolidated MCP Host Agent"
    )
    parser.add_argument(
        "--mode",
        choices=["full", "no-mcp", "tools-only", "http"],
        default="full",
        help=(
            "full (Step 18: tools+resources+prompts over stdio), "
            "no-mcp (Step 01: raw LLM chat), "
            "tools-only (Step 12: tool loop without resources/prompts), "
            "http (Steps 05-06: connect via streamable HTTP)"
        ),
    )
    parser.add_argument(
        "--server-url",
        default="http://localhost:8000/mcp",
        help="Server URL when running with --mode http",
    )
    args = parser.parse_args()

    if args.mode == "no-mcp":
        run_no_mcp_host()
    else:
        if args.mode == "http":
            mcp_client = MCPClient(
                name="calculator_http_connection",
                server_url=args.server_url,
            )
        else:
            mcp_client = MCPClient(
                name="calculator_server_connection",
                command="uv",
                server_args=[
                    "--directory",
                    str(Path(__file__).parent.resolve()),
                    "run",
                    "calculator_server.py",
                ],
            )
        agent = Agent(
            mcp_client,
            anthropic_client,
            tools_only=(args.mode == "tools-only"),
        )
        asyncio.run(agent.run())
