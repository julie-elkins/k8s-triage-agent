"""The same four tools reached over MCP stdio, as a second implementation of one interface.

WHY THIS EXISTS, given that `LocalToolbelt` already works and is what the graph uses by default.
A repository that ships an MCP server and an agent, where the agent imports the functions directly,
has not demonstrated the server -- it has demonstrated a library with an unused adapter bolted on,
and the first reviewer question is "why is this an MCP server if your own graph does not use it?".
The honest answer is a belt that goes over the wire and an equivalence test that requires the two
to agree. That test is also the only thing in the repository that can catch a tool whose MCP
signature has drifted from its Python one, because `tests/test_protocol.py` checks the SCHEMA and
this checks the ANSWER.

RE-VALIDATION IS THE POINT, NOT CEREMONY. `call_tool` hands back `structuredContent`, a plain dict.
Feeding that to the graph would work right up until `diagnose` asked for
`logs.supports_health_conclusion`, which exists only on the model -- and the tempting fix at that
moment is to re-derive the property in the caller from `outcome`, which is the precise bug the
contracts exist to prevent. So the dict is validated back into the model here, once, at the seam.

SYNC OVER ASYNC, and why that shape. The MCP client is async; the graph is sync, because a sync
graph is the idiomatic shape and the plan asks for boring. `anyio`'s blocking portal runs one event
loop on a background thread and keeps ONE session open across all four calls. The alternative --
`anyio.run()` per call -- would spawn a subprocess per tool call, and a belt whose performance
characteristics differ that wildly from the local one is not a fair comparison for an equivalence
test.
"""

from __future__ import annotations

import os
import sys
from contextlib import asynccontextmanager
from typing import Any

import anyio.from_thread
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from .contracts import DescribeResult, LogReadResult, MetricsResult, PodListResult

SERVER_MODULE = "k8s_triage.server"


class McpToolbelt:
    """A `Toolbelt` whose four methods are MCP tool calls. Use as a context manager.

    Not usable without `with`: the session, the subprocess and the event-loop thread all need
    tearing down, and a belt that opened them lazily on first call would leave a stray server
    process behind whenever a test failed before its first call.
    """

    def __init__(
        self,
        *,
        command: str | None = None,
        args: list[str] | None = None,
        env: dict[str, str] | None = None,
    ) -> None:
        self._params = StdioServerParameters(
            command=command or sys.executable,
            args=args if args is not None else ["-m", SERVER_MODULE],
            env=env if env is not None else dict(os.environ),
        )
        self._portal_cm: Any = None
        self._portal: Any = None
        self._session_cm: Any = None
        self._session: ClientSession | None = None

    @asynccontextmanager
    async def _open(self):
        async with stdio_client(self._params) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                yield session

    def __enter__(self) -> McpToolbelt:
        self._portal_cm = anyio.from_thread.start_blocking_portal()
        self._portal = self._portal_cm.__enter__()
        self._session_cm = self._portal.wrap_async_context_manager(self._open())
        self._session = self._session_cm.__enter__()
        return self

    def __exit__(self, *exc: Any) -> None:
        try:
            if self._session_cm is not None:
                self._session_cm.__exit__(*exc)
        finally:
            self._session = None
            if self._portal_cm is not None:
                self._portal_cm.__exit__(*exc)
            self._portal_cm = self._portal = self._session_cm = None

    def _call(self, tool: str, arguments: dict[str, Any], model: type) -> Any:
        if self._session is None:
            raise RuntimeError(
                f"McpToolbelt.{tool} called outside a `with` block. The stdio session, the server "
                f"subprocess and the event-loop thread are all opened by __enter__."
            )
        result = self._portal.call(self._session.call_tool, tool, arguments)

        if result.isError:
            # A REFUSAL is not an error: `tools.py` returns refusals as ordinary results with an
            # `error` field, so `isError` here means the protocol itself failed -- an unhandled
            # exception in the server, or a schema the SDK would not serialise. Raising is right,
            # and the fan-out's lateral-failure handler will name the section unavailable.
            text = " ".join(getattr(c, "text", "") for c in (result.content or []))
            raise RuntimeError(f"MCP tool {tool} failed at the protocol level: {text}")

        if result.structuredContent is None:
            raise RuntimeError(
                f"MCP tool {tool} returned no structuredContent. That means the server published "
                f"no output schema for it, so the contract is unavailable over the wire even "
                f"though the in-process function still returns the model."
            )
        return model.model_validate(result.structuredContent)

    # --- the Toolbelt protocol. Argument NAMES must match the published schema, not just order. ---

    def get_pods(self, namespace: str) -> PodListResult:
        return self._call("get_pods", {"namespace": namespace}, PodListResult)

    def describe_pod(self, pod: str, namespace: str) -> DescribeResult:
        return self._call("describe_pod", {"pod": pod, "namespace": namespace}, DescribeResult)

    def get_pod_logs(
        self, pod: str, namespace: str, container: str | None = None
    ) -> LogReadResult:
        arguments: dict[str, Any] = {"pod": pod, "namespace": namespace}
        if container is not None:
            # Omitted rather than sent as null: the tool's default is not None for every parameter,
            # and sending an explicit null would test a path the MCP caller does not normally take.
            arguments["container"] = container
        return self._call("get_pod_logs", arguments, LogReadResult)

    def top_pods(self, namespace: str) -> MetricsResult:
        return self._call("top_pods", {"namespace": namespace}, MetricsResult)
