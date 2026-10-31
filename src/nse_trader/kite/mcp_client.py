"""Synchronous tool-calling interface over an MCP server.

The engine is synchronous and deterministic; the MCP SDK is async. `McpSession`
hosts the async session on a background thread and exposes `call()`.
`ToolClient` is the seam tests use to inject a fake server.
"""
from __future__ import annotations

import asyncio
import json
import threading
from contextlib import AsyncExitStack
from typing import Any, Protocol


class ToolError(RuntimeError):
    """The server returned an error result for a tool call."""


class ToolClient(Protocol):
    def call(self, tool: str, args: dict[str, Any] | None = None) -> Any:
        """Call a tool and return its JSON-decoded result (or raw text)."""

    def list_tools(self) -> set[str]: ...


RETRY_DELAYS = (0.5, 1.5, 3.0)  # seconds; only used for read-only tools


def is_read_only(tool: str) -> bool:
    """Safe to repeat. Order tools (place/modify/cancel, GTT) are NEVER retried automatically:
    a retry after an ambiguous failure could place the order twice."""
    return tool.startswith("get_") or tool == "search_instruments"


class McpSession:
    """Long-lived MCP connection. Kite ties the login to the MCP session, so keep
    one session for the whole trading day."""

    def __init__(self, url: str | None = None, *, command: str | None = None,
                 args: list[str] | None = None, env: dict[str, str] | None = None,
                 call_timeout: float = 20.0, min_interval: float = 0.15,
                 sleep=None, clock=None):
        if (url is None) == (command is None):
            raise ValueError("pass exactly one of url= or command=")
        self._url, self._command, self._args, self._env = url, command, args or [], env
        self._timeout = call_timeout
        self._min_interval, self._last_call = min_interval, 0.0
        self._sleep = sleep or __import__("time").sleep
        self._clock = clock or __import__("time").monotonic
        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(target=self._loop.run_forever, daemon=True)
        self._thread.start()
        self._session = None
        self._ready = threading.Event()
        self._error: BaseException | None = None
        self._stop: asyncio.Event | None = None
        self._main_future = asyncio.run_coroutine_threadsafe(self._main(), self._loop)
        if not self._ready.wait(60):
            raise TimeoutError("timed out connecting to MCP server")
        if self._error:
            raise self._error

    # -- plumbing -------------------------------------------------------
    def _run(self, coro, timeout: float | None = None):
        return asyncio.run_coroutine_threadsafe(coro, self._loop).result(timeout or self._timeout)

    async def _main(self) -> None:
        """Owns the connection for its whole life. anyio cancel scopes must be
        entered and exited in the same task, so open and close happen here."""
        try:
            from mcp import ClientSession
            self._stop = asyncio.Event()
            async with AsyncExitStack() as stack:
                if self._url:
                    from mcp.client.streamable_http import streamable_http_client
                    streams = await stack.enter_async_context(streamable_http_client(self._url))
                else:
                    from mcp.client.stdio import StdioServerParameters, stdio_client
                    params = StdioServerParameters(command=self._command, args=self._args,
                                                   env=self._env)
                    streams = await stack.enter_async_context(stdio_client(params))
                session = await stack.enter_async_context(ClientSession(streams[0], streams[1]))
                await session.initialize()
                self._session = session
                self._ready.set()
                await self._stop.wait()
        except BaseException as e:  # surface connect failures to __init__
            self._error = e
            self._ready.set()

    # -- ToolClient -----------------------------------------------------
    def _pace(self) -> None:
        """The hosted server returns a generic -32603 when hit in rapid bursts."""
        wait = self._min_interval - (self._clock() - self._last_call)
        if wait > 0:
            self._sleep(wait)
        self._last_call = self._clock()

    def call(self, tool: str, args: dict[str, Any] | None = None) -> Any:
        delays = RETRY_DELAYS if is_read_only(tool) else ()
        for attempt in range(len(delays) + 1):
            self._pace()
            try:
                return self._call_once(tool, args)
            except ToolError as e:
                if attempt < len(delays) and getattr(e, "transient", False):
                    self._sleep(delays[attempt])
                    continue
                raise

    def _call_once(self, tool: str, args: dict[str, Any] | None) -> Any:
        from concurrent.futures import TimeoutError as FutureTimeout

        from mcp.shared.exceptions import MCPError
        try:
            result = self._run(self._session.call_tool(tool, args or {}))
        except MCPError as e:  # protocol-level failure (bad params, server fault)
            err = ToolError(f"{tool}: MCP error {getattr(e, 'code', '?')}: {e} "
                            f"{getattr(e, 'data', '') or ''}".strip())
            err.transient = getattr(e, "code", None) == -32603  # internal server error: worth retrying
            raise err from e
        except (FutureTimeout, TimeoutError) as e:
            err = ToolError(f"{tool}: timed out after {self._timeout:g}s")
            err.transient = True
            raise err from e
        text = "\n".join(getattr(c, "text", "") for c in result.content)
        if result.is_error:
            raise ToolError(f"{tool}: {text}")
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            return text

    def list_tools(self) -> set[str]:
        res = self._run(self._session.list_tools())
        return {t.name for t in res.tools}

    def close(self) -> None:
        if self._stop is not None:
            self._loop.call_soon_threadsafe(self._stop.set)
            try:
                self._main_future.result(10)  # let the owning task close the transport
            except Exception:
                pass
        self._loop.call_soon_threadsafe(self._loop.stop)


def kite_login(tools: ToolClient, wait=input) -> None:
    """Interactive daily login: print the authorization link, wait for approval,
    then confirm the session works."""
    link = tools.call("login")
    print(f"\nOpen this link, log in to Kite and approve:\n{link}\n")
    wait("Press Enter once you have approved... ")
    profile = tools.call("get_profile")
    print(f"Logged in: {profile}")
