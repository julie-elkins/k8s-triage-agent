"""The MCP surface: four read-only tools over a Kubernetes cluster.

WHY THIS IS A SERVER AT ALL. The house rule is that ACCESS value belongs in one code-execution tool
and only CONTRACT value earns a per-operation surface. Four thin wrappers around `kubectl` would
fail that test outright -- they are authenticated reach into an API a script could already call, and
four extra names for a model to choose wrongly among.

What earns the names is `contracts.py`. Every result distinguishes outcomes that the raw call
collapses: a refused log read from a quiet container, an absent namespace from an empty one, an
unmeasured pod from an idle one. Handing an agent raw cluster access gets the same facts with
nothing left to stop it reporting "no errors in the logs" about a pod that never started. The
contract is the product; code execution would discard it and keep the answers.

Run it:
    uv run python -m k8s_triage.server
"""

from __future__ import annotations

import logging
import sys

from typing import Annotated

from mcp.server.fastmcp import FastMCP
from pydantic import Field

from .cluster import DEFAULT_LOG_BYTE_CAP, Cluster
from .contracts import DescribeResult, LogReadResult, MetricsResult, PodListResult
from . import tools as _tools

# stdout IS the MCP transport. Handlers are aimed at stderr explicitly: `stdio_server` does divert
# fd 1, so a buffered print survives, but a FLUSHED write before the diversion corrupts the
# handshake -- and naming stderr also keeps this correct when the module is imported as a library.
logging.basicConfig(stream=sys.stderr, level=logging.INFO)
log = logging.getLogger(__name__)

INSTRUCTIONS = """\
Read-only Kubernetes triage. Four tools, no mutation: nothing here can restart, scale, delete or
patch anything, and the ServiceAccount it runs as is refused those verbs by the API server.

CALL ORDER. `get_pods` first -- it is the only tool that tells you which pod names exist, and a
guessed pod name can resolve to a real and unrelated pod. Then `describe_pod` for a pod that looks
wrong, `get_pod_logs` for what it said, `top_pods` for resource pressure across the namespace.

READ `outcome` ON EVERY RESULT. NEVER branch on an empty list or on empty log text. This is the one
rule that matters here, because the empty values are ambiguous in a way that reads as good news:

  * An empty `pods` list means no pods, OR the namespace does not exist, OR you were refused.
  * Empty log `text` means the container logged nothing, OR it never started, OR you were refused,
    OR the pod is gone. Before treating quiet logs as evidence of health, check
    `supports_health_conclusion`. When it is false, say the logs were unavailable -- do not say the
    container looks fine.
  * An empty `usage` list means nothing was measured, which is not the same as nothing being used.
    Check `supports_resource_health_conclusion`.

Every result carries `diagnostics`. Relay its `warnings` -- they are instructions about how to read
the result, not debug output -- and report `checks_skipped` by name rather than omitting it. An
empty `checks_skipped` is a claim that everything ran.

A refusal arrives as a normal result with `refusal` set, not as a tool error. Follow its `guidance`
instead of retrying the same call.
"""

SERVER_NAME = "k8s-triage"
SERVER_VERSION = "0.0.1"

mcp = FastMCP(name=SERVER_NAME, instructions=INSTRUCTIONS)

# MEASURED against mcp 1.30.0: `FastMCP.__init__` takes no `version`, and the lowlevel Server it
# wraps defaults its own to None -- so an unset version is reported to every client in the
# `initialize` response, next to every other server that did set one. The only route to it from here
# is the private attribute. A protocol test asserts the value arrives over stdio, so if a future
# FastMCP gains a real parameter this line can be replaced with confidence rather than guessed at.
mcp._mcp_server.version = SERVER_VERSION

_cluster: Cluster | None = None


def cluster() -> Cluster:
    """Lazily build the client, so importing this module needs no kubeconfig.

    That matters for the protocol test: it must be able to start the server and exercise a refusal
    in a pipeline with no cluster and no credentials.
    """
    global _cluster
    if _cluster is None:
        _cluster = Cluster()
    return _cluster


READ_ONLY = {"readOnlyHint": True, "openWorldHint": True}
"""Every tool here reads. `openWorldHint` because cluster state changes under us between calls.

`destructiveHint` and `idempotentHint` are deliberately unset: the spec defines them only for the
`readOnlyHint: false` case, so setting them here would be noise a client may or may not ignore.
"""

# PARAMETER PROSE MUST GO IN A `Field`, NOT IN AN `Args:` BLOCK.
#
# MEASURED against mcp 1.30.0: FastMCP does NOT lift a Google-style `Args:` section out of the
# docstring into the published input schema. The whole docstring becomes the tool `description`,
# which reads fine to a human, and every parameter's `description` comes back as the EMPTY STRING.
# An earlier version of this file had careful per-argument guidance that no agent could ever see --
# a silent failure, because the tool list looks well documented and the schema is bare.
#
# `Annotated[T, Field(description=...)]` is what actually reaches the schema. A protocol test pins a
# minimum length on every parameter description so this cannot regress by someone moving the prose
# back into the docstring where it reads more naturally.

Namespace = Annotated[
    str,
    Field(
        description="Kubernetes namespace. A name that does not exist does NOT error: a pod list "
        "returns 200 and an empty list for a missing namespace exactly as it does for an empty one, "
        "so a typo here looks like a healthy quiet namespace unless you read `outcome`. Empty, "
        "whitespace, or over 63 characters is refused rather than truncated."
    ),
]

PodName = Annotated[
    str,
    Field(
        description="Exact pod name, as returned by `get_pods`. Do not guess or construct one from a "
        "Deployment name: a plausible guess can resolve to a real and unrelated pod, and the reply "
        "will look entirely successful. An empty name is refused without an API call."
    ),
]


@mcp.tool(title="List pods", annotations=READ_ONLY)
def get_pods(namespace: Namespace = "default") -> PodListResult:
    """List the pods in a namespace, with each container's state.

    Call this FIRST. It is the only tool that reports which pod names exist, and the other three
    take a pod name.

    Read `outcome`, not `len(pods)`. An empty list has four meanings and only one of them is "this
    namespace is fine": the namespace may be empty, may not exist, may be unreadable, or may be
    empty-or-absent when existence could not be confirmed. `container_states` is where a
    CrashLoopBackOff or ImagePullBackOff is actually visible -- `phase` reports Running for a pod
    whose container is crash-looping.
    """
    return _tools.get_pods(cluster(), namespace=namespace)


@mcp.tool(title="Read pod logs", annotations=READ_ONLY)
def get_pod_logs(
    pod: PodName,
    namespace: Namespace = "default",
    container: Annotated[
        str | None,
        Field(
            description="Container name. Required only for a multi-container pod, where leaving it "
            "unset is an API error rather than a silent pick of the first container. Read the "
            "container names from `get_pods`' container_states."
        ),
    ] = None,
    byte_cap: Annotated[
        int,
        Field(
            description="Maximum bytes of log text to return. A longer log is cut and `truncated` is "
            "set with `truncated_at_bytes` -- never report 'no errors found' from a truncated read. "
            "Raising this to swallow a very large log costs context without improving accuracy; "
            "prefer reading the tail and then describing the pod."
        ),
    ] = DEFAULT_LOG_BYTE_CAP,
) -> LogReadResult:
    """Read the current log of a pod's container.

    BEFORE CONCLUDING ANYTHING FROM QUIET LOGS, READ `supports_health_conclusion`. Empty `text`
    means one of four different things -- the container logged nothing, the container never started,
    the read was refused, or the pod is gone -- and three of them are not evidence of health.
    `outcome` names which.

    This returns the CURRENT container instance only. For a crash-looping pod the useful error is
    usually in the previous instance's log, which this does not reach; use `describe_pod` for the
    restart count and the event tail.
    """
    return _tools.get_pod_logs(
        cluster(), pod=pod, namespace=namespace, container=container, byte_cap=byte_cap
    )


@mcp.tool(title="Describe pod", annotations=READ_ONLY)
def describe_pod(pod: PodName, namespace: Namespace = "default") -> DescribeResult:
    """Read a pod's spec, status and recent events.

    This is the tool for a pod that will not start. For an image that cannot be pulled, the reason
    exists ONLY in the events -- there is no log stream to read.

    Three fields carry the absence distinctions. `fields` holds what was set; `fields_read` names
    what was looked at, so a field missing from `fields` but present in `fields_read` was read and
    genuinely unset; `fields_unavailable` says why anything else could not be read. `events_outcome`
    is separate from `outcome` because events are a separate permission: the pod can describe
    perfectly while the event tail is refused, and then an empty `events` list is a permission fact.
    """
    return _tools.describe_pod(cluster(), pod=pod, namespace=namespace)


@mcp.tool(title="Pod resource usage", annotations=READ_ONLY)
def top_pods(namespace: Namespace = "default") -> MetricsResult:
    """Current CPU and memory per pod, from metrics.k8s.io.

    Needs metrics-server in the cluster. Where it is absent this returns METRICS_SERVER_ABSENT with
    an empty `usage` list, which means usage is UNKNOWN and NOT that usage is zero -- check
    `supports_resource_health_conclusion` before saying resources look fine. A pod younger than the
    scrape interval is missing from the results entirely rather than reported as zero.

    Values are the API's own strings ('12m', '34Mi'), deliberately unparsed: '1m' CPU and '1' CPU
    differ by a factor of a thousand. This does not report requests or limits, so it cannot say
    whether a pod is near its ceiling, and it is a single scrape rather than an average.
    """
    return _tools.top_pods(cluster(), namespace=namespace)


def main() -> None:
    log.info("k8s-triage starting on stdio")
    mcp.run()


if __name__ == "__main__":
    main()
