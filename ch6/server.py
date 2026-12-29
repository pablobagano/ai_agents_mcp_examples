"""Chapter 6 — Advanced Server Features & Bidirectional Flows (Steps 01–09, 12)

==============================================================================
           CHAPTER 6: CONTEXT, NOTIFICATIONS, & SERVER->CLIENT CALLS
==============================================================================

Chapter 6 turns your server into an interactive participant in the protocol.
Steps 01–09 and cancellation from Step 12 are unified here.
Sampling and Roots (Steps 10–11) are omitted.

    ┌─────────────────────────────────────────────────────────────────────┐
    │ 1. UX POLISH (Steps 01–02)                                          │
    │    • @mcp.completion() -> Argument autocomplete for prompts/URIs    │
    │    • Icon(...)         -> Attach icons to servers, tools, prompts   │
    ├─────────────────────────────────────────────────────────────────────┤
    │ 2. THE `Context` OBJECT & NOTIFICATIONS (Steps 03–07, 12)           │
    │    • ctx.mcp_server              -> Inspect server settings (03)    │
    │    • ctx.session.client_params   -> Inspect connected client (04)   │
    │    • ctx.debug/info/warning(...) -> Structured client logging (05)  │
    │    • ctx.report_progress(...)    -> Live progress bars (06)         │
    │    • ctx.notify_*_changed()      -> Dynamic list invalidation (04,07│
    │    • notifications/cancelled     -> Handle request cancellation (12)│
    ├─────────────────────────────────────────────────────────────────────┤
    │ 3. USER INPUT VIA `Resolve(...)` (Step 09)                           │
    │    • Elicit[SignupInfo] -> Request interactive user form (09)       │
    ├─────────────────────────────────────────────────────────────────────┤
    │ 4. LOW-LEVEL CURSOR PAGINATION (Step 08 — `--pagination`)           │
    │    • Paginate 1,000 resources in 100-item pages via `next_cursor`   │
    └─────────────────────────────────────────────────────────────────────┘

Run with:
    uv run server.py                  # Unified Chapter 6 MCPServer (Steps 01-07, 09, 12)
    uv run server.py --pagination     # Low-level cursor pagination server (Step 08)
==============================================================================
"""

import argparse
import asyncio
import logging
import sys
from datetime import datetime
from pathlib import Path
from typing import Annotated

import anyio
from mcp.server import Server, ServerRequestContext
from mcp.server.mcpserver import (
    AcceptedElicitation,
    CancelledElicitation,
    Context,
    DeclinedElicitation,
    Elicit,
    ElicitationResult,
    Icon,
    MCPServer,
    Resolve,
)
from mcp.server.stdio import stdio_server
from mcp_types import (
    Completion,
    CompletionArgument,
    CompletionContext,
    ListResourcesResult,
    PaginatedRequestParams,
    PromptReference,
    ReadResourceRequestParams,
    ReadResourceResult,
    Resource,
    ResourceTemplateReference,
    TextResourceContents,
)
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)
SERVER_DIR = Path(__file__).resolve().parent
KNOWLEDGE_BASE_FILENAME = "knowledge.txt"


# ============================================================================
# STEP 02: Server, Tool, Prompt, and Resource Icons
# ============================================================================
#    tool     think             ─► brain.png icon
#    prompt   sloth_prompt      ─► sloth.png icon
#    resource file:///{filename}─► [brain.png, sloth.png]
# ============================================================================
brain_icon = Icon(
    src=str(SERVER_DIR / "brain.png"), mime_type="image/png", sizes=["128x128"]
)
sloth_icon = Icon(
    src=str(SERVER_DIR / "sloth.png"), mime_type="image/png", sizes=["128x128"]
)
icons = [brain_icon, sloth_icon]

mcp = MCPServer(
    "ch6-advanced-server",
    website_url="https://modelcontextprotocol.io",
    icons=icons,
    debug=True,
    log_level="DEBUG",
)


@mcp.tool(icons=[brain_icon])
async def think() -> str:
    """Step 02: A tool decorated with an icon."""
    return "I'm thinking..."


@mcp.prompt(icons=[sloth_icon])
async def sloth_prompt() -> str:
    """Step 02: A prompt decorated with an icon."""
    return "Think very slowly, like a sloth"


# ============================================================================
# STEP 01: Argument Completions (`@mcp.completion()`)
# ============================================================================
#    User types "1" for argument `filename`
#         │ completion/complete
#         ▼
#    @mcp.completion ─► Completion(values=["1.txt"], ...)
# ============================================================================
@mcp.resource(uri="file:///{filename}", icons=icons)
async def resource_template(filename: str) -> str | bytes:
    """Steps 01 & 02: Resource template with icons and argument completion."""
    file_to_load = (SERVER_DIR / filename).resolve()
    if not file_to_load.is_relative_to(SERVER_DIR):
        raise ValueError("Resource path must be within the chapter directory")
    if file_to_load.suffix.lower() == ".txt":
        return file_to_load.read_text(encoding="utf-8")
    return file_to_load.read_bytes()


@mcp.prompt()
async def simple_prompt_input(username: str) -> str:
    """Step 01: Prompt with autocomplete support on `username`."""
    return f"Say hello to the user using their name: {username}"


@mcp.completion()
async def simple_completion(
    ref: PromptReference | ResourceTemplateReference,
    argument: CompletionArgument,
    context: CompletionContext | None,
) -> Completion:
    """Step 01: Provide autocomplete suggestions for prompt and resource arguments."""
    # Resolved context arguments are single values, not suggestion history.
    candidates: list[str] = []
    if (
        isinstance(ref, PromptReference)
        and ref.name == "simple_prompt_input"
        and argument.name == "username"
    ):
        candidates = ["user"]
    elif (
        isinstance(ref, ResourceTemplateReference)
        and ref.uri == "file:///{filename}"
        and argument.name == "filename"
    ):
        candidates = ["1.txt", "2.png"]

    suggested = [s for s in candidates if argument.value.lower() in s.lower()]
    return Completion(values=suggested, total=len(suggested), has_more=False)


# ============================================================================
# STEPS 03 & 04: The `Context` Object (Server Info, Session Info, Resource Update)
# ============================================================================
#    tool(ctx: Context)
#         ├─► ctx.mcp_server           (Step 03: name, settings, icons)
#         ├─► ctx.session.client_params(Step 04: client name & capabilities)
#         └─► ctx.notify_resource_updated(uri)
# ============================================================================
@mcp.tool()
async def get_server_information(ctx: Context) -> dict:
    """Step 03: Inspect server metadata via the injected `Context` object."""
    return {
        "server_name": ctx.mcp_server.name,
        "server_instructions": ctx.mcp_server.instructions,
        "server_website_url": ctx.mcp_server.website_url,
        "server_icon_count": len(ctx.mcp_server.icons),
        "server_debug_mode": ctx.mcp_server.settings.debug,
        "server_log_level": ctx.mcp_server.settings.log_level,
    }


@mcp.tool()
async def get_server_configuration(ctx: Context) -> dict:
    """Step 03: Return the full server settings dictionary."""
    return dict(ctx.mcp_server.settings)


@mcp.resource(uri=f"file://{KNOWLEDGE_BASE_FILENAME}")
async def knowledge_base() -> str:
    """Step 04: Knowledge base resource that notifies clients when updated."""
    knowledge_path = SERVER_DIR / KNOWLEDGE_BASE_FILENAME
    return knowledge_path.read_text(encoding="utf-8")


@mcp.tool()
async def get_client_info(ctx: Context) -> dict:
    """Step 04: Inspect the connected client's parameters via `ctx.session`."""
    return dict(ctx.session.client_params)


@mcp.tool()
async def add_fact_to_knowledge_base(fact: str, ctx: Context) -> None:
    """Step 04: Append a fact to `knowledge.txt` and send `notifications/resources/updated`."""
    knowledge_path = SERVER_DIR / KNOWLEDGE_BASE_FILENAME
    with open(knowledge_path, "a", encoding="utf-8") as f:
        f.write(fact + "\n")
    await ctx.notify_resource_updated(uri=f"file://{KNOWLEDGE_BASE_FILENAME}")


# ============================================================================
# STEP 05: Context Logging (`notifications/message`)
# ============================================================================
#    tool add(a, b, ctx) ──► ctx.debug / ctx.info / ctx.warning ──► Client
# ============================================================================
@mcp.tool()
async def add(a: float, b: float, ctx: Context) -> dict[str, float]:
    """Step 05: Emit structured log messages to the client during execution."""
    await ctx.debug(
        f"{datetime.now()}: Adding {a} and {b} in tool add"
    )
    if a < 0 or b < 0:
        await ctx.warning(
            f"{datetime.now()}: Adding negative numbers {a} and {b}"
        )
    result = a + b
    await ctx.info(f"{datetime.now()}: Result of adding {a} and {b} is {result}")
    return {"augend": a, "addend": b, "sum": result}


# ============================================================================
# STEPS 06 & 12: Progress Notifications & Request Cancellation
# ============================================================================
#    Client ── tools/call slow_operation ────────────► Server
#           ◄── ctx.report_progress(i, length) ───────┤  [####......] 40%
#    Client ── notifications/cancelled (Step 12) ────► Server cleans up & stops
# ============================================================================
# The SDK dispatcher cancels the running request; no custom handler is needed.
@mcp.tool()
async def slow_operation(
    ctx: Context, length: Annotated[int, Field(gt=0)] = 100
) -> str:
    """Steps 06 & 12: Report incremental progress and handle mid-flight cancellation."""
    try:
        for i in range(1, length + 1):
            await anyio.sleep(0.1)
            await ctx.report_progress(
                progress=i,
                total=length,
                message=f"Operation at {i}/{length} steps",
            )
    except anyio.get_cancelled_exc_class():
        logger.info("slow_operation cancelled mid-run, cleaning up")
        raise
    return f"Completed all {length} steps"


# ============================================================================
# STEP 07: Manual List-Changed Notifications (`ctx.notify_prompts_changed`)
# ============================================================================
@mcp.prompt()
async def hello_prompt() -> str:
    return "Hello, world!"


@mcp.prompt()
async def calculate_operation(operation: str) -> str:
    return f"Calculate the result of the following operation: {operation}"


@mcp.tool()
async def remove_prompt(prompt_name: str, ctx: Context) -> None:
    """Step 07: Mutate the server's prompt catalog at runtime and notify the client.

       remove_prompt(name)
            ├─ mcp.remove_prompt(name)
            └─ await ctx.notify_prompts_changed() ──► Client invalidates cache
    """
    try:
        mcp.remove_prompt(prompt_name)
    except ValueError:
        await ctx.error(f"Prompt {prompt_name} not found")
        return
    await ctx.notify_prompts_changed()


# ============================================================================
# STEP 09: Server-Side Elicitation (`Elicit[SignupInfo]` via `Resolve`)
# ============================================================================
#    tool signup_math_facts
#         │ Resolve(request_signup_info) -> Elicit[SignupInfo]
#         ▼
#    Client ──► USER fills the form ──► Accepted | Declined | Cancelled
# ============================================================================
class SignupInfo(BaseModel):
    """Form schema for the signup elicitation request."""

    name: str = Field(
        title="Full Name", description="Your full name", min_length=1
    )
    email: str = Field(
        title="Email Address", description="Your email address"
    )
    age: int | None = Field(
        default=None,
        title="Age",
        description="Your age in years",
        ge=0,
        le=150,
    )


async def request_signup_info() -> Elicit[SignupInfo]:
    """Step 09 Resolver: ask the user for their signup information."""
    return Elicit(
        "Please provide your information to sign up for daily math facts!",
        SignupInfo,
    )


@mcp.tool()
async def signup_math_facts(
    signup: Annotated[
        ElicitationResult[SignupInfo], Resolve(request_signup_info)
    ],
) -> str:
    """Step 09: Elicit structured form input from the user mid-tool call."""
    match signup:
        case AcceptedElicitation(data=user_data):
            response = (
                f"Welcome {user_data.name}! You've successfully signed up "
                f"for daily math facts.\nWe'll send tidbits to {user_data.email}.\n"
            )
            if user_data.age:
                response += f"Thanks for sharing that you're {user_data.age} years old!\n"
            return response
        case DeclinedElicitation():
            return "No problem! You've chosen not to sign up for math facts."
        case CancelledElicitation():
            return "Signup cancelled. Feel free to try again later!"


# ============================================================================
# STEP 08 VARIATION: Low-Level Cursor Pagination (`--pagination`)
# ============================================================================
#    resources/list (cursor=None)  ──► [ r0..r99 ]   + next_cursor="100"
#    resources/list (cursor="100") ──► [ r100..r199] + next_cursor="200"
# ============================================================================
TOTAL_RESOURCES = 1000
PAGE_SIZE = 100
PAGINATED_RESOURCES = [
    Resource(
        uri=f"resource://{i}",
        name=f"Resource {i}",
        description=f"This is resource number {i}",
        mime_type="text/plain",
    )
    for i in range(TOTAL_RESOURCES)
]


async def list_paginated_resources(
    ctx: ServerRequestContext, params: PaginatedRequestParams | None
) -> ListResourcesResult:
    """Step 08: Return 100 resources per page using an opaque string cursor."""
    cursor = params.cursor if params is not None else None
    if cursor is not None and (not cursor.isascii() or not cursor.isdecimal()):
        raise ValueError("Cursor must be a non-negative decimal offset")
    start_index = int(cursor) if cursor is not None else 0
    if start_index > TOTAL_RESOURCES:
        raise ValueError("Cursor exceeds the resource count")
    end_index = min(start_index + PAGE_SIZE, TOTAL_RESOURCES)

    next_cursor = str(end_index) if end_index < TOTAL_RESOURCES else None
    return ListResourcesResult(
        resources=PAGINATED_RESOURCES[start_index:end_index],
        next_cursor=next_cursor,
    )


async def read_paginated_resource(
    ctx: ServerRequestContext, params: ReadResourceRequestParams
) -> ReadResourceResult:
    """Step 08: Read one of the 1,000 synthetic resources by `resource://{n}`."""
    uri = params.uri
    resource_id = uri.removeprefix("resource://")
    if (
        not uri.startswith("resource://")
        or not resource_id.isascii()
        or not resource_id.isdecimal()
    ):
        raise ValueError(f"Invalid resource URI: {uri}")
    resource_num = int(resource_id)
    if resource_num < 0 or resource_num >= TOTAL_RESOURCES:
        raise ValueError(f"Resource not found: {uri}")

    return ReadResourceResult(
        contents=[
            TextResourceContents(
                uri=uri,
                mime_type="text/plain",
                text=PAGINATED_RESOURCES[resource_num].description,
            )
        ]
    )


pagination_server = Server(
    "low-level-pagination-server",
    version="0.1.0",
    on_list_resources=list_paginated_resources,
    on_read_resource=read_paginated_resource,
)


async def run_pagination_server() -> None:
    """Step 08: Run the low-level pagination server over stdio."""
    print("Running pagination server with 1000 resources (Step 08)", file=sys.stderr)
    init_options = pagination_server.create_initialization_options()
    async with stdio_server() as (read_stream, write_stream):
        await pagination_server.run(
            read_stream=read_stream,
            write_stream=write_stream,
            initialization_options=init_options,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Chapter 6 Consolidated Advanced MCP Server"
    )
    parser.add_argument(
        "--pagination",
        action="store_true",
        help="Run the Low-Level Pagination Server (Step 08) instead of MCPServer",
    )
    args = parser.parse_args()

    if args.pagination:
        asyncio.run(run_pagination_server())
    else:
        mcp.run()
