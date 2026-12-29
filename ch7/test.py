"""Chapter 7 — Evaluation & Remote Container Client (Steps 01 & 02)

==============================================================================
               CHAPTER 7: EVALUATING TOOLS & CONNECTING REMOTELY
==============================================================================

This file combines the two client-side / evaluation scripts from Chapter 7:

1. STEP 01: Tool Selection Evaluation (`uv run test.py`)
   Tests whether the LLM chooses the expected tool for a benchmark set of
   prompts and reports a tool-choice accuracy score:

       TEST_PROMPT_TOOL_CHOICE_PAIRS
            │ ("What is 2 + 2?", "add")
            ▼
       Anthropic API (tools=[add, subtract, multiply, divide])
            │
            ▼
       Compare `tool_use_blocks[0].name == expected` ──► Accuracy %

2. STEP 02: Streamable HTTP Container Client (`uv run test.py --mode client`)
   Uses the SDK `Client` to negotiate the protocol and test a
   containerized or remote MCP server (Steps 04–06):

       Client("http://localhost:3333/mcp") -> tools/list + tools/call
==============================================================================
"""

import argparse
import asyncio
import os

from anthropic import Anthropic
from dotenv import load_dotenv
from mcp.client import Client

if __package__:
    from .server import mcp
else:
    from server import mcp

load_dotenv()


# ============================================================================
# STEP 01: Simple Tool-Selection Evaluation
# ============================================================================
TEST_PROMPT_TOOL_CHOICE_PAIRS = [
    ("What is 2 + 2?", "add"),
    ("What is 2 - 2?", "subtract"),
    ("What is 2 * 2?", "multiply"),
    ("What is 2 / 2?", "divide"),
]


async def evaluation_tools() -> list[dict]:
    """Read the actual MCP schemas rather than maintaining a second copy."""
    expected_names = {name for _, name in TEST_PROMPT_TOOL_CHOICE_PAIRS}
    async with Client(mcp) as client:
        tools = (await client.list_tools()).tools
    return [
        {
            "name": tool.name,
            "description": tool.description or "",
            "input_schema": tool.input_schema,
        }
        for tool in tools
        if tool.name in expected_names
    ]


def run_evaluation(model: str = "claude-sonnet-4-5-20250929") -> None:
    """Step 01: Evaluate Claude's tool selection accuracy across benchmark prompts."""
    api_key = os.environ.get("ANTHROPIC_API_KEY") or os.environ.get(
        "LLM_API_KEY"
    )
    if not api_key:
        raise ValueError(
            "ANTHROPIC_API_KEY (or LLM_API_KEY) environment variable not set. "
            "Please create a .env file with your API key."
        )

    tools = asyncio.run(evaluation_tools())
    client = Anthropic(api_key=api_key)

    with client:
        tool_choice_score = 0
        for prompt, expected_tool_choice in TEST_PROMPT_TOOL_CHOICE_PAIRS:
            conversation_messages = [
                {"role": "user", "content": prompt},
            ]
            response = client.messages.create(
                model=model,
                max_tokens=4096,
                messages=conversation_messages,
                tools=tools,
                tool_choice={"type": "auto"},
            )

            if response.stop_reason == "tool_use":
                tool_use_blocks = [
                    block
                    for block in response.content
                    if block.type == "tool_use"
                ]

                if (
                    len(tool_use_blocks) == 1
                    and tool_use_blocks[0].name == expected_tool_choice
                ):
                    tool_choice_score += 1

        print(f"Tool choice score: {tool_choice_score}")
        print(
            f"Tool choice accuracy: "
            f"{tool_choice_score / len(TEST_PROMPT_TOOL_CHOICE_PAIRS) * 100}%"
        )


# ============================================================================
# STEP 02: Streamable HTTP Container Client Smoke Test
# ============================================================================
async def run_container_client(url: str) -> None:
    """Step 02: Connect to a remote/containerized Streamable HTTP MCP server."""
    async with Client(url) as client:
        tools = await client.list_tools()
        result = await client.call_tool("add", {"a": 2, "b": 2})
        if result.is_error:
            raise RuntimeError(f"Remote add tool failed: {result.content}")
        print(f"Connected to {url}! Tools: {[t.name for t in tools.tools]}")
        print(f"add(2, 2): {result.content}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Chapter 7 Tool Evaluation (Step 01) & Container Client (Step 02)"
    )
    parser.add_argument(
        "--mode",
        choices=["eval", "client"],
        default="eval",
        help="eval (Step 01: tool-choice accuracy benchmark), client (Step 02: HTTP container client)",
    )
    parser.add_argument(
        "--url",
        default="http://localhost:3333/mcp",
        help="Server URL for --mode client",
    )
    parser.add_argument(
        "--model",
        default=os.environ.get("ANTHROPIC_MODEL", "claude-sonnet-4-5-20250929"),
        help="Anthropic model used by --mode eval",
    )
    args = parser.parse_args()

    if args.mode == "client":
        asyncio.run(run_container_client(args.url))
    else:
        run_evaluation(args.model)
