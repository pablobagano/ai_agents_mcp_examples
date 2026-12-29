"""Chapter 7 — Evaluation, OAuth Resource Servers, & Remote Deployment (Steps 01–06)

==============================================================================
         CHAPTER 7: TESTING, SECURING, AND DEPLOYING AN MCP SERVER
==============================================================================

Chapter 7 takes a core Calculator `MCPServer` from local testing all the way to
a containerized web service, with a separate OAuth integration skeleton:

    ┌─────────────────────────────────────────────────────────────────────┐
    │ CORE CALCULATOR SERVER (`mcp = MCPServer("calculator")`)            │
    │   Tools: add, subtract, multiply, divide, power, square_root        │
    └──────────────────────────────────┬──────────────────────────────────┘
                                       │
         ┌─────────────────────────────┼─────────────────────────────┐
         ▼                             ▼                             ▼
  [Step 03: OAuth]         [Step 04: Stateless HTTP]     [Steps 05–06: Starlette]
  `TokenVerifier` +        `mcp.run("streamable-http",   Mount `streamable_http_app`
  `AuthSettings`            stateless_http=True,         inside a Starlette ASGI
  validates Bearer          json_response=True)`         app with `session_manager`
  tokens on every call     for horizontal scaling        lifespan + `Dockerfile`

Run with:
    uv run server.py                       # Step 05-06: Starlette ASGI app on port 3333
    uv run server.py --mode stdio          # Step 01: Local stdio server
    uv run server.py --mode stateless-http # Step 04: Direct stateless Streamable HTTP
    uv run server.py --mode oauth          # Step 03: OAuth 2.1 Resource Server
    uvicorn ch7.server:app --reload        # Step 05-06: Run directly via Uvicorn
==============================================================================
"""

import argparse
import math
import os
from contextlib import asynccontextmanager

import uvicorn
from mcp.server.auth.provider import AccessToken, TokenVerifier
from mcp.server.auth.settings import AuthSettings
from mcp.server.mcpserver import MCPServer
from starlette.applications import Starlette
from starlette.routing import Mount


# ============================================================================
# CORE CALCULATOR SERVER (Used across Steps 01, 04, 05, 06)
# ============================================================================
mcp = MCPServer("calculator")


@mcp.tool()
async def add(a: float, b: float) -> str:
    """Add two numbers together.

    Args:
        a: First number
        b: Second number
    """
    result = a + b
    return f"{a} + {b} = {result}"


@mcp.tool()
async def subtract(a: float, b: float) -> str:
    """Subtract the second number from the first.

    Args:
        a: Number to subtract from
        b: Number to subtract
    """
    result = a - b
    return f"{a} - {b} = {result}"


@mcp.tool()
async def multiply(a: float, b: float) -> str:
    """Multiply two numbers together.

    Args:
        a: First number
        b: Second number
    """
    result = a * b
    return f"{a} × {b} = {result}"


@mcp.tool()
async def divide(a: float, b: float) -> str:
    """Divide the first number by the second.

    Args:
        a: Dividend (number to be divided)
        b: Divisor (number to divide by)
    """
    if b == 0:
        raise ValueError("Division by zero is not allowed")

    result = a / b
    return f"{a} ÷ {b} = {result}"


@mcp.tool()
async def power(base: float, exponent: float) -> str:
    """Raise a number to a power.

    Args:
        base: The base number
        exponent: The power to raise the base to
    """
    try:
        result = math.pow(base, exponent)
        return f"{base}^{exponent} = {result}"
    except (ValueError, OverflowError) as exc:
        raise ValueError(f"Cannot calculate real-valued power: {exc}") from exc


@mcp.tool()
async def square_root(number: float) -> str:
    """Calculate the square root of a number.

    Args:
        number: The number to find the square root of
    """
    if number < 0:
        raise ValueError("Cannot calculate square root of negative number")

    result = math.sqrt(number)
    return f"√{number} = {result}"


# ============================================================================
# STEP 03 VARIATION: OAuth 2.1 Protected Resource Server (`--mode oauth`)
# ============================================================================
#    Client ── Bearer token ──► MCP Server (resource server)
#                                   │ MyTokenVerifier.verify_token(token)
#                                   ▼
#                       AccessToken ✔  or  401 Unauthorized
# ============================================================================
class MyTokenVerifier(TokenVerifier):
    """Step 03: Integration skeleton; rejects every token until implemented."""

    async def verify_token(self, token: str) -> AccessToken | None:
        # Implement JWT signature/issuer/audience/expiry checks or introspection.
        return None


def create_oauth_server(issuer_url: str, resource_url: str) -> MCPServer:
    """Configure OAuth metadata for the actual public MCP endpoint."""
    server = MCPServer(
        "resource-server",
        token_verifier=MyTokenVerifier(),
        auth=AuthSettings(
            issuer_url=issuer_url,
            resource_server_url=resource_url,
            required_scopes=["read", "write"],
        ),
    )

    @server.tool()
    async def example_tool(request: str) -> str:
        """Step 03: Protected tool that requires a valid OAuth Bearer token."""
        return request.upper()

    return server


# ============================================================================
# STEPS 05 & 06 VARIATION: Starlette ASGI Mount + Lifespan (`app`)
# ============================================================================
#    uvicorn ──► Starlette app (lifespan runs mcp.session_manager.run())
#                  └─ Mount("/") ──► mcp.streamable_http_app(
#                                        stateless_http=True,
#                                        json_response=True
#                                    )
# ============================================================================
@asynccontextmanager
async def lifespan(app: Starlette):
    """Steps 05 & 06: Run the MCP session manager for the lifetime of the ASGI app."""
    async with mcp.session_manager.run():
        yield


app = Starlette(
    routes=[
        Mount(
            "/",
            mcp.streamable_http_app(stateless_http=True, json_response=True),
        )
    ],
    lifespan=lifespan,
)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Chapter 7 Evaluation and Deployment Examples"
    )
    parser.add_argument(
        "--mode",
        choices=["starlette", "stateless-http", "oauth", "stdio"],
        default="starlette",
        help=(
            "starlette (Steps 05-06: Starlette ASGI mount on port 3333), "
            "stateless-http (Step 04: mcp.run with stateless_http=True), "
            "oauth (Step 03: OAuth 2.1 Resource Server with TokenVerifier), "
            "stdio (Step 01: local stdio transport)"
        ),
    )
    parser.add_argument("--port", type=int, default=3333)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument(
        "--issuer-url",
        default=os.environ.get("MCP_OAUTH_ISSUER_URL", "https://auth.example.com"),
        help="Authorization server issuer URL for the OAuth integration skeleton",
    )
    parser.add_argument(
        "--resource-url",
        default=os.environ.get("MCP_OAUTH_RESOURCE_URL"),
        help="Public OAuth MCP endpoint URL; defaults to http://localhost:PORT/mcp",
    )
    args = parser.parse_args(argv)
    if not 1 <= args.port <= 65535:
        parser.error("--port must be between 1 and 65535")

    match args.mode:
        case "starlette":
            uvicorn.run(app, host=args.host, port=args.port)
        case "stateless-http":
            # Step 04: Remote deployment prework — each request is independent
            mcp.run(
                transport="streamable-http",
                host=args.host,
                port=args.port,
                stateless_http=True,
                json_response=True,
            )
        case "oauth":
            # Step 03: Run OAuth-protected resource server
            resource_url = args.resource_url or f"http://localhost:{args.port}/mcp"
            oauth_mcp = create_oauth_server(args.issuer_url, resource_url)
            oauth_mcp.run(
                transport="streamable-http", host=args.host, port=args.port
            )
        case "stdio":
            mcp.run()


if __name__ == "__main__":
    main()
