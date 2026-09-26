"""Exercise the server as a real MCP client would: a subprocess, over stdio, with NO credentials.

Everything that calls into the server in-process shares a process with it, so it can never see the
`initialize` response -- where the name, version and instructions live -- nor a stdout/stderr
mix-up, nor an import that only breaks under `-m`, nor an output schema the SDK refuses. Those are
also the first four failures a colleague hits.

CREDENTIAL-FREE ON PURPOSE. Every tool call below passes an argument that fails its bounds check, and
those refuse before any API call, so this file runs in a pipeline with no cluster. That property is
not free: it is why `Cluster` loads its kubeconfig lazily. See that class's docstring.

To keep it honest there is a test that the environment really has no usable cluster credentials
reachable from the subprocess -- otherwise "it refused without credentials" is unproven, because the
credentials were quietly there.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

REPO = Path(__file__).resolve().parent.parent

EXPECTED_TOOLS = {"get_pods", "get_pod_logs", "describe_pod", "top_pods"}


def _server_params() -> StdioServerParameters:
    """Launch the server the way a client config would: `python -m k8s_triage.server`.

    `-m` matters. A module that imports fine under `python path/to/file.py` can fail under `-m` on a
    relative import, and `-m` is what a real client entry uses.

    KUBECONFIG is pointed at a path that does not exist, and HOME is redirected, so the subprocess
    cannot fall back to ~/.kube/config or to an in-cluster token. Inheriting the parent environment
    would let this pass on a developer's machine and fail in CI for the opposite reason.
    """
    env = {
        k: v
        for k, v in os.environ.items()
        if k in {"PATH", "LANG", "LC_ALL", "SYSTEMROOT", "VIRTUAL_ENV"}
    }
    env["PYTHONPATH"] = str(REPO / "src")
    env["KUBECONFIG"] = str(REPO / "tests" / "no-such-kubeconfig-cf8a1d.yaml")
    env["HOME"] = str(REPO / "tests" / "no-such-home-cf8a1d")
    # Deliberately NOT `python -u`. Unbuffered output is the one setting under which a stray print
    # reaches the transport before stdio_server can divert fd 1, so running buffered here would hide
    # exactly the failure this file is meant to catch on someone else's machine.
    return StdioServerParameters(command=sys.executable, args=["-m", "k8s_triage.server"], env=env)


async def _session():
    return stdio_client(_server_params())


@pytest.mark.anyio
async def test_the_subprocess_really_has_no_cluster_credentials():
    """Proves the negative the rest of this file rests on.

    `get_pods` with a VALID namespace must fail to reach a cluster. If it succeeded, every "refused
    without credentials" assertion below would be meaningless -- the refusals would be correct and
    the credential-free claim would be false.
    """
    async with stdio_client(_server_params()) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            result = await session.call_tool("get_pods", {"namespace": "default"})
    # A missing kubeconfig raises out of the tool, which FastMCP turns into an error result. That is
    # the expected shape here: it is an environment failure, not a refusal the contract models.
    assert result.isError, (
        "the test subprocess reached a real cluster, so this file's credential-free claim is void. "
        "Check that KUBECONFIG and HOME are being overridden in _server_params."
    )


@pytest.mark.anyio
async def test_initialize_reports_name_version_and_instructions():
    """These three live ONLY in the initialize response, so only a real client sees them."""
    async with stdio_client(_server_params()) as (read, write):
        async with ClientSession(read, write) as session:
            init = await session.initialize()

    assert init.serverInfo.name == "k8s-triage"
    assert init.serverInfo.version == "0.0.1", (
        "an unset version reports as a blank next to every other server's. The route to it is a "
        "private attribute on the lowlevel server -- see the comment in server.py."
    )
    assert init.instructions, "instructions are the only text not attached to a tool"


@pytest.mark.anyio
async def test_the_instructions_forbid_the_specific_wrong_inference():
    """Pin the imperative, not the topic.

    An earlier draft of a server elsewhere in the house passed a test that its instructions
    "mention find_person" while telling the caller to guess anyway. Asserting the topic is satisfied
    by prose that says the opposite of what is intended, so assert the instruction.

    Whitespace is normalised first. The instructions are hard-wrapped, so a phrase that happens to
    straddle a line break fails a naive substring check -- which sends you to reflow the prose to
    suit the test instead of the other way round.
    """
    async with stdio_client(_server_params()) as (read, write):
        async with ClientSession(read, write) as session:
            init = await session.initialize()
    text = " ".join(init.instructions.split())

    assert "NEVER branch on an empty list" in text
    assert "supports_health_conclusion" in text
    assert "do not say the container looks fine" in text, (
        "the instructions must forbid the specific wrong sentence, not merely describe the field"
    )
    assert "get_pods` first" in text, "call order has to be stated, not implied by tool order"
    assert "checks_skipped" in text


@pytest.mark.anyio
async def test_the_four_tools_are_published_with_titles_and_readonly_annotations():
    async with stdio_client(_server_params()) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            listed = await session.list_tools()

    by_name = {t.name: t for t in listed.tools}
    assert set(by_name) == EXPECTED_TOOLS

    for name, tool in by_name.items():
        assert tool.title, f"{name} has no title, so a client shows the raw function name"
        assert tool.annotations is not None, f"{name} has no annotations"
        assert tool.annotations.readOnlyHint is True, f"{name} must be marked read-only"
        assert tool.annotations.openWorldHint is True, f"{name}: cluster state changes between calls"
        # The spec defines these two only for readOnlyHint=false. Set here they would be noise.
        assert tool.annotations.destructiveHint is None
        assert tool.annotations.idempotentHint is None


@pytest.mark.anyio
async def test_no_tool_name_is_a_prefix_of_another():
    """Derived from the live surface rather than a hand-kept list, so a new tool is covered the day
    it is added.

    A bare name that prefixes another reads as a dispatcher or a superset covering both cases when it
    is neither, and models fumble the pair. `get_pods` and `get_pod_logs` are close enough to be
    worth checking mechanically: they diverge at the eighth character.
    """
    async with stdio_client(_server_params()) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            listed = await session.list_tools()

    names = sorted(t.name for t in listed.tools)
    offenders = [
        (a, b) for a in names for b in names if a != b and b.startswith(a)
    ]
    assert not offenders, f"tool names where one prefixes another: {offenders}"


@pytest.mark.anyio
async def test_the_published_parameters_are_exactly_the_intended_ones():
    """Pins the surface an agent actually sees, including what is deliberately withheld.

    `top_pods` takes metrics_group/metrics_version in Python so a test can reach the
    absent-metrics-server branch. Those must not reach the MCP surface: an agent has no use for them
    and every extra parameter is one more thing to get wrong. Asserting the exact set is what stops a
    test-only escape hatch from quietly becoming part of the published contract.
    """
    async with stdio_client(_server_params()) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            listed = await session.list_tools()

    params = {t.name: set(t.inputSchema.get("properties", {})) for t in listed.tools}
    assert params == {
        "get_pods": {"namespace"},
        "get_pod_logs": {"pod", "namespace", "container", "byte_cap"},
        "describe_pod": {"pod", "namespace"},
        "top_pods": {"namespace"},
    }


@pytest.mark.anyio
async def test_every_parameter_description_says_what_a_wrong_value_does():
    """The schema is the only thing an agent reads before choosing arguments, so a description that
    restates the type buys nothing. Checked mechanically against a floor rather than by eye.

    THIS TEST CAUGHT A LIVE, SILENT DEFECT and is the only thing standing between the surface and
    its return. MEASURED against mcp 1.30.0: FastMCP does NOT lift a Google-style `Args:` block out
    of the docstring into the schema. server.py had careful per-argument guidance for all eight
    parameters and published EIGHT EMPTY STRINGS -- while `list_tools` still looked well documented,
    because the whole docstring lands in the tool `description`. Only `Field(description=...)`
    reaches a parameter.
    """
    async with stdio_client(_server_params()) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            listed = await session.list_tools()

    for tool in listed.tools:
        for name, spec in tool.inputSchema.get("properties", {}).items():
            described = spec.get("description") or ""
            assert described, (
                f"{tool.name}.{name} has no description in the published schema. If the prose is in "
                f"an `Args:` block it is invisible to every agent -- move it into "
                f"`Annotated[..., Field(description=...)]`."
            )
            assert len(described) > 60, (
                f"{tool.name}.{name} is described in {len(described)} characters, which is not "
                f"enough to say what a wrong value does: {described!r}"
            )


@pytest.mark.anyio
async def test_every_tool_publishes_an_output_schema():
    """An empty output schema forces the agent to call the tool to learn the shape. These are the
    contracts from contracts.py, so publishing them is the whole point."""
    async with stdio_client(_server_params()) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            listed = await session.list_tools()

    for tool in listed.tools:
        assert tool.outputSchema, f"{tool.name} publishes no outputSchema"
        assert tool.description, f"{tool.name} publishes no description"


@pytest.mark.anyio
async def test_a_refusal_crosses_the_wire_as_a_result_not_an_error():
    """The served path is the only one that validates structured output.

    An in-process call produces structured content and never checks it against the published schema,
    so a suite of in-process calls agrees with itself and with nothing else. This asserts that a
    refusal -- a result with most fields at their defaults, which is exactly the shape that trips
    nullability bugs -- survives serialisation and validation on the real transport.
    """
    async with stdio_client(_server_params()) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            result = await session.call_tool("get_pods", {"namespace": ""})

    assert not result.isError, "a refusal is a result; it must not arrive as a protocol error"
    assert result.structuredContent is not None, "the refusal must arrive structured, not as prose"

    payload = result.structuredContent
    assert payload["pods"] == []
    assert payload["refusal"]["error"]
    assert payload["refusal"]["guidance"]
    assert payload["diagnostics"]["what_it_does_not_show"]
    assert payload["diagnostics"]["checks_skipped"], (
        "a refusal that names no skipped check claims everything ran"
    )


@pytest.mark.anyio
@pytest.mark.parametrize(
    "tool,arguments",
    [
        ("get_pods", {"namespace": ""}),
        ("get_pods", {"namespace": "x" * 64}),
        ("top_pods", {"namespace": "   "}),
        ("get_pod_logs", {"pod": "", "namespace": "default"}),
        ("describe_pod", {"pod": "", "namespace": "default"}),
    ],
)
async def test_every_tool_can_refuse_without_credentials(tool, arguments):
    """One bounds refusal per tool, over the wire, with no cluster in reach.

    This is what makes the file runnable in a pipeline, and it is also a real property of the tools:
    arguments are checked before any I/O, so a caller gets a usable correction instead of a
    connection error.
    """
    async with stdio_client(_server_params()) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            result = await session.call_tool(tool, arguments)

    assert not result.isError, f"{tool} errored instead of refusing: {result.content}"
    payload = result.structuredContent
    assert payload["refusal"] is not None, f"{tool} returned no refusal for {arguments}"
    assert payload["refusal"]["guidance"] != payload["refusal"]["error"], (
        "guidance must name the correction, not restate the error"
    )


@pytest.mark.anyio
async def test_stdout_carries_only_protocol_traffic():
    """stdout IS the transport. The whole session succeeding is the assertion: a flushed non-JSON
    write on fd 1 breaks the handshake, and every test above would fail at initialize."""
    async with stdio_client(_server_params()) as (read, write):
        async with ClientSession(read, write) as session:
            init = await session.initialize()
            listed = await session.list_tools()
            called = await session.call_tool("get_pods", {"namespace": ""})

    assert init.serverInfo.name
    assert len(listed.tools) == len(EXPECTED_TOOLS)
    # And the payload really is JSON-serialisable, which a schema check alone does not prove.
    assert json.dumps(called.structuredContent)
