"""Two belts, one interface, one cluster: the in-process tools and the shipped MCP server must agree.

These are `live` tests and they are the only ones that can catch a class of defect nothing else in
the repository sees. `tests/test_protocol.py` asserts the published SCHEMA is right; the
orchestration tests assert the graph handles the result SHAPES; neither calls the real server
against a real cluster and compares its ANSWER to the function's. A tool whose MCP wrapper passed
its arguments in the wrong order, or dropped a default, would satisfy both of those and be wrong
here.

The comparison deliberately excludes `diagnostics.read_at` and nothing else. Two reads a moment
apart legitimately differ in their timestamp; they must not differ in their OUTCOME, and an
equivalence test that compared loosely enough to tolerate a different outcome would be worthless.
`never-starts` is in `ImagePullBackOff`, so the log read returns CONTAINER_NEVER_STARTED on both
paths -- the four-way distinction crossing the wire intact is the single most important assertion in
this file.
"""

from __future__ import annotations

import os
import sys

import pytest

from k8s_triage.contracts import LogReadOutcome, PodListOutcome
from k8s_triage.mcp_toolbelt import McpToolbelt
from k8s_triage.toolbelt import LocalToolbelt, Toolbelt

from .conftest import NAMESPACE

pytestmark = pytest.mark.live

NEVER_STARTS = "never-starts"
QUIET = "quiet-pod"


@pytest.fixture
def mcp_belt(kubeconfig_path):
    """The shipped server as a subprocess, pointed at the same cluster as the local belt.

    `KUBECONFIG` is passed explicitly rather than inherited: the server resolves its own credentials
    and a subprocess that silently fell back to an in-cluster config or to `~/.kube/config` would
    be reading a DIFFERENT cluster, which is the one way this test could report agreement about
    nothing.
    """
    env = {**os.environ, "KUBECONFIG": str(kubeconfig_path), "PYTHONPATH": "src"}
    with McpToolbelt(command=sys.executable, args=["-m", "k8s_triage.server"], env=env) as belt:
        yield belt


@pytest.fixture
def local_belt(cluster):
    return LocalToolbelt(cluster)


def _comparable(model):
    """The model minus its timestamp. Everything else, including every outcome, must match."""
    data = model.model_dump(mode="json")
    data.get("diagnostics", {}).pop("read_at", None)
    return data


def test_both_belts_satisfy_the_protocol(local_belt, mcp_belt):
    assert isinstance(local_belt, Toolbelt)
    assert isinstance(mcp_belt, Toolbelt)


def test_get_pods_agrees_across_the_wire(local_belt, mcp_belt):
    local = local_belt.get_pods(NAMESPACE)
    remote = mcp_belt.get_pods(NAMESPACE)
    assert local.outcome is PodListOutcome.PODS_FOUND, (
        "the fixtures are not applied, so this test would compare two identical empty answers and "
        "prove nothing -- see README.md for the apply block"
    )
    assert _comparable(local) == _comparable(remote)
    assert remote.confirms_the_namespace_exists is local.confirms_the_namespace_exists


def test_the_four_way_log_distinction_survives_the_wire(local_belt, mcp_belt):
    """The project's central claim, checked at the seam where a JSON round trip could flatten it."""
    local = local_belt.get_pod_logs(NEVER_STARTS, NAMESPACE)
    remote = mcp_belt.get_pod_logs(NEVER_STARTS, NAMESPACE)

    assert local.outcome is LogReadOutcome.CONTAINER_NEVER_STARTED
    assert remote.outcome is LogReadOutcome.CONTAINER_NEVER_STARTED
    assert _comparable(local) == _comparable(remote)

    # Both empty strings; both correctly refusing to support a health conclusion.
    assert remote.text == "" == local.text
    assert remote.supports_health_conclusion is False


def test_a_quiet_container_stays_distinguishable_from_one_that_never_started(local_belt, mcp_belt):
    """The control for the test above. Two empty log texts, two different outcomes, over the wire.

    Without this, the previous test would pass on a server that returned CONTAINER_NEVER_STARTED
    for every empty log -- which is the flattening it exists to rule out.
    """
    remote = mcp_belt.get_pod_logs(QUIET, NAMESPACE)
    local = local_belt.get_pod_logs(QUIET, NAMESPACE)
    assert remote.outcome is local.outcome
    assert remote.outcome is not LogReadOutcome.CONTAINER_NEVER_STARTED
    assert remote.text == local.text
    assert remote.supports_health_conclusion is True


def test_describe_pod_agrees_across_the_wire(local_belt, mcp_belt):
    assert _comparable(local_belt.describe_pod(NEVER_STARTS, NAMESPACE)) == _comparable(
        mcp_belt.describe_pod(NEVER_STARTS, NAMESPACE)
    )


def test_top_pods_agrees_across_the_wire(local_belt, mcp_belt):
    local = local_belt.top_pods(NAMESPACE)
    remote = mcp_belt.top_pods(NAMESPACE)
    assert local.outcome is remote.outcome
    assert (
        local.supports_resource_health_conclusion == remote.supports_resource_health_conclusion
    )
    # Usage figures are a live measurement and move between two reads, so compare the NAMES
    # measured rather than the numbers -- which is the distinction that matters anyway: a pod
    # missing from the list is unmeasured, not idle.
    assert {u.name for u in local.usage} == {u.name for u in remote.usage}


def test_the_whole_graph_runs_over_the_mcp_server(mcp_belt):
    """The claim the MCP belt exists to make: the agent can drive its own published surface.

    A graph that only ever ran on `LocalToolbelt` would leave the server as an unused artifact.
    This runs the real diagram -- fan-out, join, gate -- with every cluster read crossing a stdio
    boundary as JSON and being validated back into the contracts.
    """
    from k8s_triage.checkpointing import memory_checkpointer
    from k8s_triage.contracts import HealthVerdict
    from k8s_triage.graph import compile_graph, initial_state

    app = compile_graph(mcp_belt, memory_checkpointer())
    config = {"configurable": {"thread_id": "over-mcp"}}
    app.invoke(initial_state("pod will not start", NAMESPACE, NEVER_STARTS), config)
    state = app.get_state(config)

    assert state.next == ("human_gate",), f"paused at {state.next}"
    findings = state.values["findings"]
    assert findings.target_pod == NEVER_STARTS
    assert findings.verdict is HealthVerdict.BROKEN, (
        f"a pod in ImagePullBackOff read over MCP produced {findings.verdict}: {findings.headline}"
    )
    assert findings.verdict is not HealthVerdict.NO_PROBLEM_FOUND
    assert not findings.may_claim_healthy

    # The headline must name a reason from BROKEN_WAITING_REASONS, not one specific string.
    # An unpullable image cycles through ErrImagePull and ImagePullBackOff as kubelet backs off and
    # retries, so pinning either literal makes this test fail on a coin toss -- and it would fail
    # while the agent was entirely correct. Assert the set membership, which is the property the
    # verdict actually turns on.
    from k8s_triage.graph import BROKEN_WAITING_REASONS

    assert any(reason in findings.headline for reason in BROKEN_WAITING_REASONS), (
        f"the headline names no known fault reason: {findings.headline!r}"
    )
    assert "never-starts" in findings.headline


def test_calling_the_mcp_belt_outside_its_context_manager_refuses_with_the_reason(kubeconfig_path):
    """A refusal, not an `AttributeError` on `None`. The remedy is in the message."""
    belt = McpToolbelt(env={**os.environ, "KUBECONFIG": str(kubeconfig_path)})
    with pytest.raises(RuntimeError, match="outside a `with` block"):
        belt.get_pods(NAMESPACE)
