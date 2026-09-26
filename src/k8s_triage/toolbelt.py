"""The seam between the graph and the tools, and the argument for it being this narrow.

The graph must not import `tools.py` directly, for a reason that is not testability: there are two
real ways to reach these four tools -- in-process, and over MCP stdio -- and the shipped MCP server
is the one a reviewer will ask about. A graph wired only to the in-process functions invites the
obvious question, "why is this an MCP server if your own agent does not use it?", and the honest
answer has to be a second implementation of one interface rather than a paragraph.

WHY `langchain-mcp-adapters` IS NOT USED HERE, since it is the sanctioned seam and its absence
looks like ignorance of it. That adapter converts MCP tools into LangChain `BaseTool`s so a MODEL
can choose among them -- it exists to serve a tool-selection step. This graph has no tool-selection
step: the fan-out is fixed, every branch runs every time, and which tools to call is a property of
the diagram rather than a decision. Adapting to a `BaseTool` would also hand each node a
JSON-shaped payload, which costs the thing the tools are FOR: `PodListResult` carries
`confirms_the_namespace_exists`, and a node branching on a raw dict would have to re-implement it.
Re-implementing a derived property in a caller is precisely the bug the contracts exist to prevent,
so the seam returns the models.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from . import tools
from .cluster import DEFAULT_LOG_BYTE_CAP, Cluster
from .contracts import DescribeResult, LogReadResult, MetricsResult, PodListResult


@runtime_checkable
class Toolbelt(Protocol):
    """Four methods, each returning the same Pydantic model the MCP tool returns.

    `runtime_checkable` is here so a test can assert a belt satisfies the protocol. Note what that
    buys and what it does not: `isinstance` against a runtime-checkable Protocol checks method
    NAMES ONLY, never signatures or return types. It cannot catch a belt whose `get_pods` takes the
    arguments in the wrong order or returns a dict, so there is an equivalence test that calls both
    belts and compares results -- the `isinstance` check alone would pass on a belt that is wrong
    in every way that matters.
    """

    def get_pods(self, namespace: str) -> PodListResult: ...

    def describe_pod(self, pod: str, namespace: str) -> DescribeResult: ...

    def get_pod_logs(
        self, pod: str, namespace: str, container: str | None = None
    ) -> LogReadResult: ...

    def top_pods(self, namespace: str) -> MetricsResult: ...


class LocalToolbelt:
    """In-process. The default, and what the orchestration tests and the incident run use.

    This is a thin pass-through on purpose: every decision about outcomes already happened in
    `tools.py`, and a belt that "helpfully" flattened a refusal into an exception here would undo
    point 6 of the house MCP standard one layer above where it was earned.
    """

    def __init__(self, cluster: Cluster, *, byte_cap: int = DEFAULT_LOG_BYTE_CAP) -> None:
        self._cluster = cluster
        self._byte_cap = byte_cap

    def get_pods(self, namespace: str) -> PodListResult:
        return tools.get_pods(self._cluster, namespace)

    def describe_pod(self, pod: str, namespace: str) -> DescribeResult:
        return tools.describe_pod(self._cluster, pod, namespace)

    def get_pod_logs(
        self, pod: str, namespace: str, container: str | None = None
    ) -> LogReadResult:
        return tools.get_pod_logs(
            self._cluster, pod, namespace, container=container, byte_cap=self._byte_cap
        )

    def top_pods(self, namespace: str) -> MetricsResult:
        return tools.top_pods(self._cluster, namespace)
