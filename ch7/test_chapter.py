"""Offline regression checks: python -m unittest ch7.test_chapter."""

import io
import os
import unittest
from contextlib import redirect_stdout
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import httpx2
from mcp.client import Client
from mcp.client.streamable_http import streamable_http_client

from ch7 import server
from ch7 import test as benchmark


class CalculatorTests(unittest.IsolatedAsyncioTestCase):
    async def test_tools_and_errors(self):
        async with Client(server.mcp) as client:
            self.assertEqual(len((await client.list_tools()).tools), 6)
            cases = [
                ("add", {"a": 2, "b": 3}, "5.0"),
                ("subtract", {"a": 2, "b": 3}, "-1.0"),
                ("multiply", {"a": 2, "b": 3}, "6.0"),
                ("divide", {"a": 6, "b": 3}, "2.0"),
                ("power", {"base": 2, "exponent": 3}, "8.0"),
                ("square_root", {"number": 4}, "2.0"),
            ]
            for name, arguments, expected in cases:
                with self.subTest(name=name):
                    result = await client.call_tool(name, arguments)
                    self.assertFalse(result.is_error)
                    self.assertTrue(result.content[0].text.endswith(expected))
            for name, arguments in (
                ("divide", {"a": 1, "b": 0}),
                ("square_root", {"number": -1}),
                ("power", {"base": -1, "exponent": 0.5}),
                ("power", {"base": 1e308, "exponent": 2}),
            ):
                with self.subTest(name=name, arguments=arguments):
                    self.assertTrue((await client.call_tool(name, arguments)).is_error)

    async def test_evaluation_schemas(self):
        tools = await benchmark.evaluation_tools()
        self.assertEqual(
            {t["name"] for t in tools}, {"add", "subtract", "multiply", "divide"}
        )
        for tool in tools:
            self.assertEqual(set(tool["input_schema"]["required"]), {"a", "b"})

    async def test_http_protocols_and_smoke_client(self):
        url = "http://localhost:3333/mcp"
        async with server.app.router.lifespan_context(server.app):
            async with httpx2.AsyncClient(
                transport=httpx2.ASGITransport(app=server.app)
            ) as http:
                for mode in ("auto", "legacy"):
                    with self.subTest(mode=mode):
                        transport = streamable_http_client(url, http_client=http)
                        async with Client(transport, mode=mode) as client:
                            self.assertEqual(len((await client.list_tools()).tools), 6)
                            result = await client.call_tool("add", {"a": 2, "b": 2})
                            self.assertFalse(result.is_error)
                            self.assertEqual(result.content[0].text, "2.0 + 2.0 = 4.0")
                # Exercise the user-facing smoke client against the actual ASGI app.
                def connect(endpoint):
                    return Client(streamable_http_client(endpoint, http_client=http))

                with patch.object(benchmark, "Client", side_effect=connect):
                    with redirect_stdout(io.StringIO()) as output:
                        await benchmark.run_container_client(url)
                    self.assertIn("4.0", output.getvalue())

    async def test_oauth_metadata_and_rejection(self):
        oauth = server.create_oauth_server(
            "https://auth.example.com", "http://localhost:4567/mcp"
        )
        app = oauth.streamable_http_app(stateless_http=True, json_response=True)
        async with oauth.session_manager.run():
            async with httpx2.AsyncClient(
                transport=httpx2.ASGITransport(app=app),
                base_url="http://localhost:4567",
            ) as http:
                metadata = await http.get("/.well-known/oauth-protected-resource/mcp")
                self.assertEqual(metadata.status_code, 200)
                self.assertEqual(metadata.json()["resource"], "http://localhost:4567/mcp")
                for headers in ({}, {"Authorization": "Bearer invalid"}):
                    response = await http.post("/mcp", headers=headers, json={})
                    self.assertEqual(response.status_code, 401)
                    self.assertIn("resource_metadata", response.headers["www-authenticate"])


class EntryPointTests(unittest.TestCase):
    def test_host_and_port_all_modes(self):
        for mode in ("starlette", "stateless-http", "oauth", "stdio"):
            with self.subTest(mode=mode):
                with (
                    patch.object(server.uvicorn, "run") as uvicorn_run,
                    patch.object(server.mcp, "run") as mcp_run,
                    patch.object(server, "create_oauth_server") as oauth_factory,
                ):
                    server.main(["--mode", mode, "--host", "127.0.0.1",
                                 "--port", "4567"])
                    if mode == "starlette":
                        uvicorn_run.assert_called_once_with(
                            server.app, host="127.0.0.1", port=4567
                        )
                    elif mode == "stdio":
                        mcp_run.assert_called_once_with()
                    else:
                        run = (oauth_factory.return_value.run
                               if mode == "oauth" else mcp_run)
                        self.assertEqual(run.call_args.kwargs["port"], 4567)
                        self.assertEqual(run.call_args.kwargs["host"], "127.0.0.1")
                        if mode == "oauth":
                            self.assertEqual(oauth_factory.call_args.args[1],
                                             "http://localhost:4567/mcp")

    def test_benchmark_scoring_without_api_calls(self):
        def block(name):
            return SimpleNamespace(type="tool_use", name=name)

        responses = [
            SimpleNamespace(stop_reason="tool_use", content=[block("add")]),
            SimpleNamespace(stop_reason="tool_use", content=[block("add")]),
            SimpleNamespace(stop_reason="end_turn", content=[]),
            SimpleNamespace(stop_reason="tool_use",
                            content=[block("divide"), block("add")]),
        ]
        client = MagicMock()
        client.messages.create.side_effect = responses
        with (
            patch.dict(os.environ, {"ANTHROPIC_API_KEY": "test-only"}),
            patch.object(benchmark, "Anthropic", return_value=client),
            redirect_stdout(io.StringIO()) as output,
        ):
            benchmark.run_evaluation("test-model")
        self.assertIn("25.0%", output.getvalue())
        self.assertEqual(client.messages.create.call_count, 4)
        self.assertEqual(client.messages.create.call_args.kwargs["model"], "test-model")
        client.__exit__.assert_called_once()


if __name__ == "__main__":
    unittest.main()
