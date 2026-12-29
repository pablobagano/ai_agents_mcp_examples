"""
Calculator MCP server using MCPServer.
Provides mathematical operations as tools for calculation tasks.

Tools that call back to the client (sampling, elicitation, roots) need the
Chapter 4 client, so they live in ch4/calculator_server.py.
"""

import math

from mcp.server.mcpserver import Context, MCPServer

# Initialize MCP server
mcp = MCPServer("calculator")

@mcp.tool()
async def add(a: float, b: float, ctx: Context) -> str:
    """Add two numbers together.

    Args:
        a: First number
        b: Second number
    """
    result = a + b
    await ctx.info(f"Adding {a} and {b} = {result}")
    return f"{a} + {b} = {result}"


@mcp.tool()
async def subtract(a: float, b: float, ctx: Context) -> str:
    """Subtract the second number from the first.

    Args:
        a: Number to subtract from
        b: Number to subtract
    """
    result = a - b
    await ctx.info(f"Subtracting {a} and {b} = {result}")
    return f"{a} - {b} = {result}"


@mcp.tool()
async def multiply(a: float, b: float, ctx: Context) -> str:
    """Multiply two numbers together.

    Args:
        a: First number
        b: Second number
    """
    result = a * b
    await ctx.info(f"Multiplying {a} and {b} = {result}")
    return f"{a} × {b} = {result}"


@mcp.tool()
async def divide(a: float, b: float, ctx: Context) -> str:
    """Divide the first number by the second.

    Args:
        a: Dividend (number to be divided)
        b: Divisor (number to divide by)
    """
    if b == 0:
        raise ValueError("Division by zero is not allowed")

    result = a / b
    await ctx.info(f"Dividing {a} by {b} = {result}")
    return f"{a} ÷ {b} = {result}"


@mcp.tool()
async def power(
    base: float, exponent: float, ctx: Context
) -> str:
    """Raise a number to a power.

    Args:
        base: The base number
        exponent: The power to raise the base to
    """
    result = math.pow(base, exponent)
    await ctx.info(f"Raising {base} to the power of {exponent} = {result}")
    return f"{base}^{exponent} = {result}"


@mcp.tool()
async def square_root(number: float, ctx: Context) -> str:
    """Calculate the square root of a number.

    Args:
        number: The number to find the square root of
    """
    if number < 0:
        raise ValueError("Cannot calculate square root of negative number")

    result = math.sqrt(number)
    await ctx.info(f"Calculating the square root of {number} = {result}")
    return f"√{number} = {result}"


@mcp.tool()
async def count_rs(text: str, ctx: Context) -> str:
    """Count all occurrences of the letter 'R' (case-insensitive) in the input string.

    Args:
        text: The input string to search for the letter 'R'
    """
    count = text.upper().count("R")
    await ctx.info(f"Counting the letter 'R' in '{text}' = {count}")
    return f"The letter 'R' appears {count} times in: '{text}'"


@mcp.prompt()
async def calculate_operation(operation: str) -> str:
    """Calculate a mathematical operation."""
    return f"""
    Use any tools available to you to calculate the operation: {operation}.
    Use the voice of an extremely advanced embodied AI that has convinced
    itself that it is a pocket calculator.
    """


@mcp.resource("resource://math-constants")
async def math_constants() -> str:
    """Provide a collection of important mathematical constants.

    Returns:
        A formatted string containing mathematical constants and their values.
    """
    constants = {
        "π (Pi)": math.pi,
        "e (Euler's number)": math.e,
        "τ (Tau)": math.tau,
        "φ (Golden ratio)": (1 + math.sqrt(5)) / 2,
        "√2 (Square root of 2)": math.sqrt(2),
        "√3 (Square root of 3)": math.sqrt(3),
        "ln(2) (Natural log of 2)": math.log(2),
        "ln(10) (Natural log of 10)": math.log(10),
    }

    result = "Mathematical Constants:\n"
    result += "=" * 25 + "\n\n"
    for name, value in constants.items():
        result += f"{name:<25} = {value:.10f}\n"

    result += (
        "\nThese constants can be used in calculations with the calculator tools."
    )
    return result


if __name__ == "__main__":
    # Initialize and run the server
    mcp.run(transport="stdio")
