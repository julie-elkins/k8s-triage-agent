"""The seam between an MCP reply and a contract model, tested without a cluster or a subprocess.

`tests/test_toolbelt_equivalence.py` proves the two belts AGREE against a live cluster. It cannot
prove what happens when the wire reply is malformed, because a working server does not produce a
malformed one on demand -- and the three failure modes below are the ones that would make the belt
hand the graph something that is not a contract:

1. a protocol-level failure (`isError`) read as an ordinary answer;
2. a reply with no `structuredContent`, which is what a tool published without an output schema
   returns, handed on as `None`;
3. a `structuredContent` dict passed through unvalidated, which works right up to the first derived
   property and then fails somewhere else entirely.

All three are silent at the seam and loud later, in a place that does not name the cause. A fake
portal is enough to reach them: `_call` needs only something to call through and a canned result, so
this file starts no server, opens no session and reads no kubeconfig.

Note what this deliberately does NOT do: it does not assert that the real server ever returns these
shapes. Two of the three are, on the current server, unreachable -- which is the point. The belt is
the layer that must keep them unreachable to the graph, and a guard whose failure mode nobody has
exercised is indistinguishable from an absent one.
"""

from __future__ import annotations

import pytest

from k8s_triage.contracts import LogReadOutcome, PodListOutcome, PodListResult
from k8s_triage.mcp_toolbelt import McpToolbelt


class _FakeContent:
    def __init__(self, text: str) -> None:
        self.text = text


class _FakeResult:
    """The shape `ClientSession.call_tool` returns, reduced to the three fields `_call` reads."""

    def __init__(self, *, isError: bool = False, structuredContent=None, content=None) -> None:
        self.isError = isError
        self.structuredContent = structuredContent
        self.content = content or []


class _FakeSession:
    """Only `call_tool` is reached, and only as an attribute -- the fake portal never awaits it."""

    async def call_tool(self, tool: str, arguments: dict):  # pragma: no cover - never awaited
        raise AssertionError("the fake portal returns a canned result; this must not be called")


class _FakePortal:
    """Stands in for the anyio blocking portal: calls the function it is handed, synchronously.

    `_call` does `self._portal.call(self._session.call_tool, tool, arguments)`, so a portal that
    simply returns a canned result exercises every line after that point -- which is all of the
    validation. Recording the arguments also lets the last test below assert what went over the
    wire without a server to receive it.
    """

    def __init__(self, result: _FakeResult) -> None:
        self.result = result
        self.calls: list[tuple] = []

    def call(self, _fn, *args, **kwargs):
        self.calls.append((args, kwargs))
        return self.result


def belt_returning(result: _FakeResult) -> tuple[McpToolbelt, _FakePortal]:
    """A belt wired to a fake portal, bypassing `__enter__`.

    Bypassing it is the only way to keep this file credential-free and subprocess-free, and it is
    safe here because `__enter__` sets exactly these two attributes and `_call` reads nothing else.
    `_session` has to be a stand-in rather than None: the outside-a-`with` refusal is checked in the
    live file, and reproducing it here would test the fake rather than the belt.
    """
    belt = McpToolbelt()
    portal = _FakePortal(result)
    belt._session = _FakeSession()  # type: ignore[assignment]
    belt._portal = portal
    return belt, portal


PODS_PAYLOAD = {
    "outcome": PodListOutcome.PODS_FOUND.value,
    "namespace": "demo",
    "pods": [
        {
            "name": "api-7d9",
            "phase": "Running",
            "ready": "1/1",
            "restarts": 0,
            "node": "n1",
            "container_states": {"app": "running"},
        }
    ],
    "diagnostics": {"source": "fake", "what_it_does_not_show": "nothing was read"},
}

LOGS_PAYLOAD = {
    "outcome": LogReadOutcome.LOGS_RETURNED.value,
    "pod": "api-7d9",
    "namespace": "demo",
    "text": "ready\n",
    "bytes_returned": 6,
    "truncated": False,
    "truncated_at_bytes": None,
    "diagnostics": {"source": "fake", "what_it_does_not_show": "nothing was read"},
}


def test_a_protocol_level_failure_raises_instead_of_being_read_as_an_answer():
    """`isError` is the protocol failing, and it must NOT be confused with a refusal.

    The distinction is the whole reason both exist. A refusal is an ordinary result with an `error`
    field -- the server answering "you may not know that" -- and the graph interprets it. `isError`
    means the server did not answer at all: an unhandled exception, or a payload the SDK refused to
    serialise. Swallowing it would hand the graph a result object with no fields and let the join
    read a missing check as a completed one, which is this repository's one forbidden branch
    arriving through the transport. Raising puts it in the fan-out's lateral-failure handler, which
    names the section unavailable.
    """
    belt, _ = belt_returning(
        _FakeResult(isError=True, content=[_FakeContent("TypeError: not serialisable")])
    )
    with pytest.raises(RuntimeError) as exc:
        belt.get_pods("demo")

    message = str(exc.value)
    assert "protocol level" in message
    assert "get_pods" in message, "the failure must name the tool -- four calls share this code"
    assert "TypeError: not serialisable" in message, (
        "the server's own text must survive into the error, or the section is reported unavailable "
        "with no way to find out why"
    )


def test_a_reply_with_no_structured_content_raises_rather_than_returning_none():
    """The published-schema gap, which the protocol test cannot see from the other side.

    A tool with no output schema returns `structuredContent: None` and `isError: False` -- a
    successful call with no contract in it. Returning that would put `None` into graph state, and
    `None` in a section is the shape `diagnose` reads as "the branch produced no result", so the
    report would name the section unchecked and never say the contract was missing over the wire.
    Correct enough to be useless: the reader would go looking at the cluster instead of the schema.
    """
    belt, _ = belt_returning(_FakeResult(structuredContent=None))
    with pytest.raises(RuntimeError) as exc:
        belt.get_pods("demo")

    message = str(exc.value)
    assert "no structuredContent" in message
    assert "output schema" in message, (
        "the error must name the CAUSE, not the symptom -- the remedy is on the server, and an "
        "agent told only that the content was empty will retry the call instead"
    )


def test_structured_content_comes_back_as_the_model_not_as_a_dict():
    """Re-validation at the seam, asserted through a DERIVED property rather than a type check.

    `isinstance` would pass on a model whose properties were never exercised. The property is what
    the graph actually consumes and what a raw dict silently lacks, so it is what gets asserted --
    the same reason `checkpointing.py`'s tests round-trip models and then read a property off them.
    """
    belt, _ = belt_returning(_FakeResult(structuredContent=PODS_PAYLOAD))
    result = belt.get_pods("demo")

    assert isinstance(result, PodListResult)
    assert result.confirms_the_namespace_exists, (
        "the derived property is the thing a dict cannot carry; if this fails the seam handed the "
        "graph raw JSON"
    )


def test_an_omitted_container_is_absent_from_the_arguments_rather_than_null():
    """What went over the wire, for the one optional parameter on the surface.

    Documented as a by-design equivalence in the mutation harness -- this server treats an absent
    `container` and an explicit `null` identically, so the mutant that sends `null` survives on
    behaviour. It is pinned anyway, at the only level where the two are distinguishable: the
    arguments dict. A server that later grew a required-if-present rule, or a stricter schema,
    would reject the null and the failure would surface here rather than in a live run.
    """
    belt, portal = belt_returning(_FakeResult(structuredContent=LOGS_PAYLOAD))

    belt.get_pod_logs("api-7d9", "demo", container="app")
    assert portal.calls[0][0][1]["container"] == "app"

    belt.get_pod_logs("api-7d9", "demo")
    assert "container" not in portal.calls[1][0][1], (
        "a default container must be OMITTED, not sent as null"
    )
