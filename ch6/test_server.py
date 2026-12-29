"""Chapter 6 regression checks: python -m unittest ch6.test_server."""

import asyncio
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from mcp.client import Client
from mcp.client.stdio import StdioServerParameters, stdio_client
from mcp_types import (
    CompletionArgument,
    CompletionContext,
    PaginatedRequestParams,
    PromptReference,
    ReadResourceRequestParams,
    ResourceTemplateReference,
)

from ch6 import server


class ServerTests(unittest.IsolatedAsyncioTestCase):
    async def test_completions(self):
        refs = [
            (PromptReference(name="simple_prompt_input"), "username", ["user"]),
            (ResourceTemplateReference(uri="file:///{filename}"), "filename",
             ["1.txt", "2.png"]),
        ]
        for ref, name, expected in refs:
            for context in (None, CompletionContext(),
                            CompletionContext(arguments={name: "previous"})):
                with self.subTest(ref=ref, context=context):
                    result = await server.simple_completion(
                        ref, CompletionArgument(name=name, value=""), context
                    )
                    self.assertEqual(result.values, expected)
                    self.assertEqual(result.total, len(expected))
                    self.assertFalse(result.has_more)
            result = await server.simple_completion(
                ref, CompletionArgument(name="unrelated", value=""), None
            )
            self.assertEqual(result.values, [])
        result = await server.simple_completion(
            refs[0][0], CompletionArgument(name="username", value="USE"), None
        )
        self.assertEqual(result.values, ["user"])
        result = await server.simple_completion(
            PromptReference(name="unknown"),
            CompletionArgument(name="username", value=""), None
        )
        self.assertEqual(result.values, [])

    async def test_resource_boundaries(self):
        with tempfile.TemporaryDirectory() as tmp:
            chapter = Path(tmp).resolve() / "chapter"
            chapter.mkdir()
            (chapter / "text.txt").write_text("hello", encoding="utf-8")
            (chapter / "image.png").write_bytes(b"\x89PNG")
            outside = chapter.parent / "outside.txt"
            outside.write_text("private", encoding="utf-8")
            (chapter / "escape.txt").symlink_to(outside)
            with patch.object(server, "SERVER_DIR", chapter):
                self.assertEqual(await server.resource_template("text.txt"), "hello")
                self.assertEqual(
                    await server.resource_template("image.png"), b"\x89PNG"
                )
                for filename in ("../outside.txt", str(outside), "escape.txt"):
                    with (
                        self.subTest(filename=filename),
                        self.assertRaises(ValueError),
                    ):
                        await server.resource_template(filename)

    async def test_prompt_removal(self):
        ctx = SimpleNamespace(error=AsyncMock(), notify_prompts_changed=AsyncMock())
        try:
            await server.remove_prompt("hello_prompt", ctx)
            prompts = await server.mcp.list_prompts()
            self.assertNotIn("hello_prompt", [p.name for p in prompts])
            ctx.notify_prompts_changed.assert_awaited_once()
            await server.remove_prompt("hello_prompt", ctx)
            ctx.error.assert_awaited_once()
            ctx.notify_prompts_changed.assert_awaited_once()
        finally:
            server.mcp.prompt()(server.hello_prompt)

    async def test_pagination_boundaries(self):
        resources = []
        params = None
        while True:
            page = await server.list_paginated_resources(None, params)
            resources.extend(r.uri for r in page.resources)
            if page.next_cursor is None:
                break
            params = PaginatedRequestParams(cursor=page.next_cursor)
        self.assertEqual(resources, [f"resource://{i}" for i in range(1000)])
        terminal = await server.list_paginated_resources(
            None, PaginatedRequestParams(cursor="1000")
        )
        self.assertEqual(terminal.resources, [])
        self.assertIsNone(terminal.next_cursor)
        for cursor in ("-1", "1001", "abc", "", "+1", " 1", "1.5", "１"):
            with self.subTest(cursor=cursor), self.assertRaises(ValueError):
                await server.list_paginated_resources(
                    None, PaginatedRequestParams(cursor=cursor)
                )
        for uri in ("resource://0", "resource://999"):
            result = await server.read_paginated_resource(
                None, ReadResourceRequestParams(uri=uri)
            )
            self.assertEqual(result.contents[0].uri, uri)
        for uri in (
            "resource://-1", "resource://1000", "resource://1/", "resource://1?x=2",
            "resource://1resource://2", "https://1", "resource://+1",
        ):
            with self.subTest(uri=uri), self.assertRaises(ValueError):
                await server.read_paginated_resource(
                    None, ReadResourceRequestParams(uri=uri)
                )

    async def test_stdio_discovery_progress_and_cancellation(self):
        # Force the JSON-RPC transport so cancellation crosses the process boundary.
        parameters = StdioServerParameters(
            command=sys.executable, args=[str(Path(server.__file__))]
        )
        with tempfile.TemporaryFile(mode="w+") as log:
            transport = stdio_client(parameters, errlog=log)
            async with Client(transport, mode="legacy") as client:
                tools = {t.name: t for t in (await client.list_tools()).tools}
                self.assertIn("signup_math_facts", tools)
                self.assertNotIn("explain_math", tools)
                self.assertNotIn("count_files", tools)
                length_schema = tools["slow_operation"].input_schema[
                    "properties"
                ]["length"]
                self.assertEqual(length_schema["exclusiveMinimum"], 0)
                for length in (0, -1):
                    result = await client.call_tool(
                        "slow_operation", {"length": length}
                    )
                    self.assertTrue(result.is_error)
                result = await client.call_tool("slow_operation", {"length": 1})
                self.assertFalse(result.is_error)
                self.assertEqual(result.content[0].text, "Completed all 1 steps")
                progress = asyncio.Event()

                async def on_progress(*args):
                    progress.set()

                task = asyncio.create_task(client.call_tool(
                    "slow_operation", {"length": 100}, progress_callback=on_progress
                ))
                try:
                    await asyncio.wait_for(progress.wait(), timeout=5)
                finally:
                    task.cancel()
                    with self.assertRaises(asyncio.CancelledError):
                        await task
                result = await asyncio.wait_for(client.call_tool("think"), timeout=5)
                self.assertFalse(result.is_error)
                self.assertEqual(result.content[0].text, "I'm thinking...")
            log.seek(0)
            self.assertIn("slow_operation cancelled mid-run", log.read())

    async def test_pagination_stdio(self):
        parameters = StdioServerParameters(
            command=sys.executable, args=[str(Path(server.__file__)), "--pagination"]
        )
        with tempfile.TemporaryFile(mode="w+") as log:
            async with Client(stdio_client(parameters, errlog=log)) as client:
                uris = []
                cursor = None
                while True:
                    page = await client.list_resources(cursor=cursor)
                    uris.extend(r.uri for r in page.resources)
                    cursor = page.next_cursor
                    if cursor is None:
                        break
                self.assertEqual(uris, [f"resource://{i}" for i in range(1000)])
                result = await client.read_resource("resource://999")
                self.assertEqual(
                    result.contents[0].text, "This is resource number 999"
                )
                self.assertEqual(
                    client.server_info.name, "low-level-pagination-server"
                )


if __name__ == "__main__":
    unittest.main()
