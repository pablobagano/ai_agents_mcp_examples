"""Chapter 5 — Building MCP Servers: High-Level & Low-Level (Steps 01–16)

==============================================================================
               CHAPTER 5: THE COMPLETE MCP SERVER REFERENCE
==============================================================================

Chapter 5 teaches two ways to build an MCP server, plus every primitive a
server can expose (Tools, Prompts, Resources, and Error Handling):

    ┌─────────────────────────────────────────────────────────────────────┐
    │ 1. HIGH-LEVEL API (`MCPServer` — Steps 05–16, Default)              │
    │    Decorators infer JSON schemas from Python type hints & Pydantic: │
    │      • @mcp.tool()     -> Tools, Structured Output, Images, Errors  │
    │      • @mcp.prompt()   -> String, Multi-turn, Tool-use & Resource   │
    │      • @mcp.resource() -> Static URIs, URI Templates, FileResource  │
    ├─────────────────────────────────────────────────────────────────────┤
    │ 2. LOW-LEVEL API (`mcp.server.Server` — Steps 01–04, `--low-level`) │
    │    You wire raw JSON-RPC handlers and JSON Schemas yourself:        │
    │      • on_list_tools / on_call_tool                                 │
    │      • input_schema / output_schema + structured_content            │
    │      • @asynccontextmanager lifespan(server) -> ctx.lifespan_context│
    └─────────────────────────────────────────────────────────────────────┘

Run with:
    uv run server.py                  # High-level MCPServer (Steps 05–16)
    uv run server.py --http           # High-level MCPServer over Streamable HTTP
    uv run server.py --low-level      # Low-level Server with Lifespan (Steps 01–04)
==============================================================================
"""

import argparse
import asyncio
import json
import random
import sys
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from datetime import datetime
from io import BytesIO
from pathlib import Path
from random import randint

from mcp import MCPError
from mcp.server import NotificationOptions, Server, ServerRequestContext
from mcp.server.mcpserver import Image, MCPServer
from mcp.server.mcpserver.prompts.base import AssistantMessage, UserMessage
from mcp.server.mcpserver.resources import FileResource
from mcp.server.models import InitializationOptions
from mcp.server.stdio import stdio_server
from mcp_types import (
    INVALID_REQUEST,
    CallToolRequestParams,
    CallToolResult,
    ListToolsResult,
    PaginatedRequestParams,
    ResourceLink,
    TextContent,
    Tool,
    ToolAnnotations,
)
from PIL import Image as PILImage
from PIL import ImageDraw
from pydantic import BaseModel

CHAPTER_DIR = Path(__file__).parent


# ############################################################################
# PART 1: THE LOW-LEVEL SERVER (Steps 01–04)
# ############################################################################
#
#    server start ─► lifespan(): open shared state { "logs": [] }
#         │               │ ctx.lifespan_context in every handler
#         ▼               ▼
#    Client ── tools/list ─► list_tools() ─► [ Tool(input_schema, output_schema) ]
#    Client ── tools/call ─► add()        ─► CallToolResult(content, structured_content)
#         │
#    server stop ─► lifespan(): cleanup & print logs
# ############################################################################


@asynccontextmanager
async def low_level_lifespan(
    server: Server,
) -> AsyncGenerator[dict[str, list[str]]]:
    """Step 04: Lifespan context manager shares state across requests."""
    logs: list[str] = []
    logs.append(f"{datetime.now()}: Server started")
    print(logs[-1], file=sys.stderr)
    try:
        logs.append(f"{datetime.now()}: logs yielded")
        yield {"logs": logs}
    finally:
        logs.append(f"{datetime.now()}: Server stopped, printing all logs")
        print(logs, file=sys.stderr)


async def low_level_list_tools(
    ctx: ServerRequestContext, params: PaginatedRequestParams | None
) -> ListToolsResult:
    """Steps 02–04: Manually advertise tools with input_schema and output_schema."""
    logs = ctx.lifespan_context["logs"]
    logs.append(f"{datetime.now()}: list_tools called")
    print(logs[-1], file=sys.stderr)

    return ListToolsResult(
        tools=[
            Tool(
                name="add",
                description="Add two numbers together.",
                input_schema={
                    "type": "object",
                    "properties": {
                        "a": {
                            "type": "number",
                            "description": "The first number to add",
                        },
                        "b": {
                            "type": "number",
                            "description": "The second number to add",
                        },
                    },
                    "required": ["a", "b"],
                },
                output_schema={
                    "type": "object",
                    "properties": {
                        "augend": {
                            "type": "number",
                            "description": "The first number to add",
                        },
                        "addend": {
                            "type": "number",
                            "description": "The second number to add",
                        },
                        "sum": {
                            "type": "number",
                            "description": "The result of the addition",
                        },
                    },
                    "required": ["augend", "addend", "sum"],
                },
            )
        ]
    )


async def low_level_call_tool(
    ctx: ServerRequestContext, params: CallToolRequestParams
) -> CallToolResult:
    """Steps 02–04: Handle `tools/call` and return text + structured_content."""
    if params.name != "add":
        raise ValueError(f"Unknown tool: {params.name}")
    args = params.arguments or {}
    result = {
        "augend": args["a"],
        "addend": args["b"],
        "sum": args["a"] + args["b"],
    }
    logs = ctx.lifespan_context["logs"]
    logs.append(f"{datetime.now()}: add called")
    print(logs[-1], file=sys.stderr)
    return CallToolResult(
        content=[TextContent(type="text", text=json.dumps(result))],
        structured_content=result,
    )


low_level_server = Server(
    "low-level-server",
    version="0.1.0",
    lifespan=low_level_lifespan,
    on_list_tools=low_level_list_tools,
    on_call_tool=low_level_call_tool,
)


async def run_low_level_server() -> None:
    """Steps 01–04: Run the low-level stdio server loop."""
    print("Running low-level server (Steps 01-04)", file=sys.stderr)
    initialization_options = InitializationOptions(
        server_name="low-level-server",
        server_version="0.1.0",
        capabilities=low_level_server.get_capabilities(
            notification_options=NotificationOptions(),
            experimental_capabilities={},
        ),
    )

    async with stdio_server() as (read_stream, write_stream):
        await low_level_server.run(
            read_stream=read_stream,
            write_stream=write_stream,
            initialization_options=initialization_options,
        )


# ############################################################################
# PART 2: THE HIGH-LEVEL `MCPServer` (Steps 05–16)
# ############################################################################
#
#    MCPServer("ch5-unified-server").run()
#       ├─► @mcp.tool()     (Steps 06, 07, 10, 15)
#       ├─► @mcp.prompt()   (Steps 08, 09, 10, 11)
#       └─► @mcp.resource() (Steps 11, 12, 13, 14, 16)
# ############################################################################

mcp = MCPServer("ch5-unified-server")


# ============================================================================
# STEPS 06, 07 & 15: Tools, Structured Output, Images, Annotations & Errors
# ============================================================================
class Course(BaseModel):
    title: str
    grade: int
    instructor: str
    credits: int


class ReportCard(BaseModel):
    name: str
    grades: list[Course]
    weighted_gpa: float | None = None
    unweighted_gpa: float | None = None


def _generate_courses() -> list[Course]:
    return [
        Course(
            title="Math",
            grade=randint(0, 100),
            instructor="Mr. Smith",
            credits=randint(1, 4),
        ),
        Course(
            title="Science",
            grade=randint(0, 100),
            instructor="Mrs. Johnson",
            credits=randint(1, 4),
        ),
        Course(
            title="History",
            grade=randint(0, 100),
            instructor="Mr. Brown",
            credits=randint(1, 4),
        ),
    ]


@mcp.tool(title="Generate Report Card")
def grader_generate_report_card(
    name: str, courses: list[Course] | None = None
) -> ReportCard:
    """Step 06 & 07: Return a Pydantic model to automatically generate
    `outputSchema` and `structuredContent`.

       @mcp.tool(title="Generate Report Card")
          ├─ typed args (`list[Course]`) ─► inputSchema
          └─ return type (`ReportCard`)  ─► outputSchema + structured JSON
    """
    if not courses:
        courses = _generate_courses()

    weighted_gpa = grader_calculate_gpa(courses)
    unweighted_gpa = grader_calculate_gpa(courses, weighted=False)
    return ReportCard(
        name=name,
        grades=courses,
        weighted_gpa=weighted_gpa,
        unweighted_gpa=unweighted_gpa,
    )


@mcp.tool(
    title="Calculate GPA",
    annotations=ToolAnnotations(read_only_hint=True),
    structured_output=False,
)
def grader_calculate_gpa(
    courses: list[Course], weighted: bool = True
) -> float:
    """Step 07: Attach `ToolAnnotations(read_only_hint=True)` and opt out of
    structured output when returning a bare primitive.
    """
    if weighted:
        return sum(course.grade * course.credits for course in courses) / sum(
            course.credits for course in courses
        )
    return sum(course.grade for course in courses) / len(courses)


@mcp.tool()
async def generate_report_card_image(report_card: ReportCard) -> Image:
    """Step 06: Return an `Image` helper to emit base64 image content blocks.

       @mcp.tool ─► returns Image(data=..., format="png") ─► ImageContent
    """
    image = PILImage.new("RGB", (400, 200), color=(255, 255, 255))
    draw = ImageDraw.Draw(image)
    draw.text((100, 100), report_card.name, fill=(0, 0, 0))
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    return Image(data=buffer.getvalue(), format="png")


GRADES_POSTED = True
GRADEBOOK = {"Ada Lovelace": 98, "Alan Turing": 94, "Grace Hopper": 97}


@mcp.tool()
def grader_get_grade(student: str) -> int:
    """Step 15: Two channels for tool errors:

       tools/call grader_get_grade(student)
            ├─ protocol-level refusal ─► raise MCPError(INVALID_REQUEST, ...)
            └─ model-recoverable err  ─► raise ValueError(...) -> isError=True
    """
    if not GRADES_POSTED:
        raise MCPError(
            INVALID_REQUEST,
            "Grades have not been posted yet. No results are available.",
        )
    if student not in GRADEBOOK:
        raise ValueError(f"No student named {student!r} in the gradebook.")
    return GRADEBOOK[student]


# ============================================================================
# STEPS 08, 09, 10 & 11: Prompts (Simple, Multi-Turn, Tool-Use, ResourceLink)
# ============================================================================
@mcp.prompt()
async def simple_string_prompt() -> str:
    """Step 08: Simplest static prompt returning a `str`."""
    return "Say hello to the user."


@mcp.prompt()
async def simple_prompt_input(username: str) -> str:
    """Step 08: Prompt taking an argument (`username`)."""
    return f"Say hello to the user using their name: {username}"


@mcp.prompt()
async def simple_example_prompt(user_text: str) -> UserMessage:
    """Step 08: Prompt returning an explicit `UserMessage` with XML structure."""
    return UserMessage(
        content=f"""
<instruction>
Create a list of 3 main ideas from the following text:
</instruction>

<text>
{user_text}
</text>
    """
    )


@mcp.prompt()
async def multiturn_prompt(
    main_idea_count: int, user_text: str
) -> list[UserMessage | AssistantMessage]:
    """Step 09: Multi-turn prompt that seeds both a user message and an
    assistant prefill.

       prompts/get ──► [ UserMessage(...), AssistantMessage("Here are N main ideas:\n1.") ]
    """
    user_input = UserMessage(
        content=f"""
<instruction>
Create a list of {main_idea_count} main ideas from the following text:
</instruction>

<text>
{user_text}
</text>
    """
    )
    assistant_prefill = AssistantMessage(
        content=f"\nHere are {main_idea_count} main ideas from the text:\n1.\n"
    )
    return [user_input, assistant_prefill]


@mcp.tool()
async def analyze_sentiment() -> str:
    """Step 10 helper tool: Returns a sentiment classification."""
    return random.choice(["positive", "negative", "neutral"])


@mcp.prompt()
async def request_tool_use(user_request: str) -> UserMessage:
    """Step 10 Variation A: Prompt that instructs the LLM to call `analyze_sentiment`.

       Prompt (<tool_instruction>) ──► LLM ──► tools/call analyze_sentiment
    """
    return UserMessage(
        content=f"""
<user_request>
{user_request}
</user_request>
<tool_instruction>
Use the analyze_sentiment tool if available to you to get the sentiment of the
user's request. Respond in such a way to move the user's sentiment to neutral.
</tool_instruction>
    """
    )


@mcp.prompt()
async def force_tool_use(
    user_request: str,
) -> list[UserMessage | AssistantMessage]:
    """Step 10 Variation B: Prompt that executes `analyze_sentiment()` directly
    on the server and prefills the assistant's response with the result.
    """
    user_request_message = UserMessage(content=user_request)
    tool_result = await analyze_sentiment()
    assistant_prefill = AssistantMessage(
        content=f"Your request was {tool_result}, let's "
    )
    return [user_request_message, assistant_prefill]


@mcp.prompt()
async def knowledge_base_prompt(user_request: str) -> list[UserMessage]:
    """Step 11: Prompt embedding a `ResourceLink` so the client can dereference
    `file://knowledge.txt` on demand.

       prompts/get ──► [ UserMessage(question),
                         UserMessage(ResourceLink(file://knowledge.txt)) ]
                                  │
       Client ── resources/read ──┘
    """
    user_request_message = UserMessage(content=user_request)
    instruction_message = UserMessage(
        content="Use the attached knowledge base to answer the user's request."
    )
    resource_link = UserMessage(
        content=ResourceLink(
            type="resource_link",
            uri="file://knowledge.txt",
            name="Knowledge Base",
            description="The knowledge base for the server",
            mime_type="text/plain",
        )
    )
    return [user_request_message, instruction_message, resource_link]


# ============================================================================
# STEPS 12, 13, 14 & 16: Resources (Static, Templates, FileResource, Slicing)
# ============================================================================
@mcp.resource("file://knowledge.txt")
async def knowledge_base() -> str:
    """Step 12: Basic static resource (`file://knowledge.txt`).

       Client ── resources/read("file://knowledge.txt") ──► text contents
    """
    knowledge_path = CHAPTER_DIR / "knowledge.txt"
    return knowledge_path.read_text(encoding="utf-8")


@mcp.resource("file:///{filename}")
async def resource_template(filename: str) -> FileResource:
    """Steps 13 & 14: URI Template (`file:///{filename}`) returning a
    `FileResource` object (SDK handles text/binary reading and base64 encoding).

       file:///{filename}
             ├─ file:///1.txt ─► FileResource(..., encoding="utf-8")
             └─ file:///2.png ─► FileResource(..., encoding=None) (binary blob)
    """
    file_to_load = CHAPTER_DIR / filename
    encoding = "utf-8" if file_to_load.suffix.lower() == ".txt" else None
    return FileResource(
        uri=f"file:///{filename}", path=file_to_load, encoding=encoding
    )


# Step 14: Registering a concrete `FileResource` instance directly via `add_resource`
mcp.add_resource(
    FileResource(uri="file:///1.txt", path=CHAPTER_DIR / "1.txt")
)


@mcp.resource("exports://orders/latest")
async def latest_export() -> str:
    """Step 16 Variation A: Return a signed URL pointer instead of a multi-GB payload."""
    return "https://data.example.com/exports/orders-2026.parquet?expires=1785000000"


@mcp.resource("logs://{filename}{?start,count}")
async def log_slice(filename: str, start: int = 0, count: int = 100) -> str:
    """Step 16 Variation B: Page through large files using RFC 6570 query parameters.

       logs://{filename}{?start,count} ──► [ start .. start+count ]
    """
    log_path = CHAPTER_DIR / filename
    lines = log_path.read_text(encoding="utf-8").splitlines()
    return "\n".join(lines[start : start + count])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Chapter 5 Consolidated MCP Server (High-Level & Low-Level)"
    )
    parser.add_argument(
        "--low-level",
        action="store_true",
        help="Run the Low-Level Server with Lifespan (Steps 01-04) instead of MCPServer",
    )
    parser.add_argument(
        "--http",
        action="store_true",
        help="Run MCPServer over streamable-http instead of stdio (Step 05)",
    )
    args = parser.parse_args()

    if args.low_level:
        asyncio.run(run_low_level_server())
    elif args.http:
        mcp.run("streamable-http")
    else:
        mcp.run()
