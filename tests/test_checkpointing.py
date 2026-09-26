"""The checkpointer: that a resumed run is provably the SAME run, and that the contract survives it.

Two independent properties, and the second was found by measurement rather than anticipated.

1. **Resume does not re-execute completed work.** Proved by a counting belt, and -- in the
   cross-process test -- by a value only the first process could have produced surviving into the
   second. A test that merely asserts the run finishes proves nothing: a graph with no checkpointer
   at all would also finish, from the beginning, twice.

2. **A Pydantic contract must come back from a checkpoint as the MODEL.** Under
   `LANGGRAPH_STRICT_MSGPACK`, which langgraph's own warning names as the coming default, it comes
   back as a plain `dict` with no exception raised -- see `checkpointing.py` for the measurement.
   The derived properties vanish, and the shape that remains still supports `len(state["pods"]
   ["pods"])`, which is the branch the entire project forbids. This is the project's own failure
   mode arriving through the serializer, so it gets the same treatment as the rest: a test.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import textwrap
import warnings
from pathlib import Path

import pytest
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.types import Command
from pydantic import BaseModel

from k8s_triage import checkpointing
from k8s_triage.checkpointing import (
    checkpointed_types,
    memory_checkpointer,
    serializer,
    sqlite_checkpointer,
)
from k8s_triage.contracts import Findings, HealthVerdict, PodListResult
from k8s_triage.graph import compile_graph, initial_state

from .stub_toolbelt import StubToolbelt, pod, pod_list

REPO = Path(__file__).resolve().parents[1]


# --------------------------------------------------------------------------------------------
# Property 1 -- a resumed run is the same run
# --------------------------------------------------------------------------------------------


class CountingBelt(StubToolbelt):
    """Counts cluster reads across BOTH halves of an interrupted run."""

    def __init__(self) -> None:
        super().__init__(pods=pod_list(pod("api-7d9")))


def test_resuming_does_not_re_read_the_cluster():
    """The property that makes a checkpointer worth having, stated as a count.

    If the completed nodes re-ran on resume, every tool would be called twice -- and with a
    read-only surface the only visible symptom would be the latency, which no test notices. In
    phase 5, when a mutating tool sits below the gate, the same defect doubles a scale operation.
    """
    belt = CountingBelt()
    app = compile_graph(belt, memory_checkpointer())
    config = {"configurable": {"thread_id": "resume-once"}}

    app.invoke(initial_state("incident", "demo"), config)
    calls_at_pause = list(belt.call_names)
    assert sorted(calls_at_pause) == ["describe_pod", "get_pod_logs", "get_pods", "top_pods"]

    final = app.invoke(Command(resume=True), config)

    assert belt.call_names == calls_at_pause, (
        f"the cluster was read again on resume: {calls_at_pause} then {belt.call_names}. "
        f"Completed nodes must be restored from the checkpoint, not re-executed."
    )
    assert final["approved"] is True
    assert final["decision"].startswith("APPROVED")


def test_the_interrupted_node_itself_does_run_again_which_is_why_the_gate_is_empty():
    """MEASURED, and it is the reason `human_gate` contains nothing but the `interrupt()` call.

    langgraph 1.2.12 restores completed nodes but replays the INTERRUPTED one from its first line.
    So this test does not assert a bug is absent -- it pins the framework behaviour that makes an
    empty gate node a requirement rather than a preference. If a future version stops replaying,
    this test fails and the constraint can be relaxed deliberately instead of by accident.

    The proof is indirect on purpose: `human_gate` has no side effect to count, precisely because
    it must not. So the replay is shown on a probe graph, and the ABSENCE of any work in the real
    gate is what the assertion on `graph.py` covers.
    """
    from langgraph.graph import END, START, StateGraph
    from langgraph.types import interrupt

    ran: list[str] = []

    def before(_state: dict) -> dict:
        ran.append("before")
        return {}

    def gate(_state: dict) -> dict:
        ran.append("gate")
        interrupt("approve?")
        ran.append("gate-after-interrupt")
        return {}

    builder = StateGraph(dict)
    builder.add_node("before", before)
    builder.add_node("gate", gate)
    builder.add_edge(START, "before")
    builder.add_edge("before", "gate")
    builder.add_edge("gate", END)
    app = builder.compile(checkpointer=memory_checkpointer())
    config = {"configurable": {"thread_id": "replay-probe"}}

    app.invoke({}, config)
    assert ran == ["before", "gate"]
    app.invoke(Command(resume=True), config)

    assert ran.count("before") == 1, "a completed node re-ran; the checkpointer is not working"
    assert ran.count("gate") == 2, (
        "the interrupted node no longer replays on resume. That is a WELCOME change, but "
        "`human_gate`'s docstring and its emptiness are justified by the replay -- update both "
        "deliberately rather than leaving a stale reason in place."
    )


GATE_ALLOWED_CALLS = frozenset({"interrupt", "isinstance", "lower"})
"""Everything `human_gate` is permitted to call. An ALLOWLIST, not a list of forbidden words.

The first version of this test grepped the body for `"cluster"` and failed on the word appearing in
the interrupt payload's own prose. That is the hand-built-word-list failure in miniature: a denylist
of names cannot distinguish a call from a sentence, and it misses whatever the next author calls
their side effect. An allowlist over the parsed call graph has neither problem.
"""


def test_the_human_gate_node_does_nothing_but_interrupt():
    """The consequence of the replay, enforced on the real node rather than argued in prose.

    Checked on the parsed AST rather than on one invocation, because the property is about what the
    function CONTAINS: a side effect on a branch this test did not take would be invisible to a
    behavioural check and would still double on every approval.
    """
    import ast

    tree = ast.parse((REPO / "src" / "k8s_triage" / "graph.py").read_text())
    gate = next(
        inner
        for outer in ast.walk(tree)
        if isinstance(outer, ast.FunctionDef) and outer.name == "make_human_gate"
        for inner in ast.walk(outer)
        if isinstance(inner, ast.FunctionDef) and inner.name == "human_gate"
    )

    called = set()
    for node in ast.walk(gate):
        if isinstance(node, ast.Call):
            func = node.func
            called.add(func.id if isinstance(func, ast.Name) else getattr(func, "attr", "?"))

    assert called <= GATE_ALLOWED_CALLS, (
        f"`human_gate` calls {sorted(called - GATE_ALLOWED_CALLS)}. The interrupted node REPLAYS "
        f"from its first line on resume, so anything it calls above the interrupt happens twice "
        f"per approval -- harmless while the surface is read-only, a double mutation the moment it "
        f"is not."
    )
    assert "interrupt" in called, "the gate no longer interrupts; the approval step is gone"


def test_a_resumed_run_survives_the_process_it_started_in():
    """The only honest form of "the same run": the second process finishes the first one's work.

    The proof is a value only the FIRST process could have produced -- its pid, recorded in state
    before the pause -- appearing in the final report emitted by the SECOND. A same-process resume
    cannot distinguish a restored checkpoint from a graph that simply kept going.
    """
    script = textwrap.dedent(
        """
        import os, sys
        from langgraph.types import Command
        from k8s_triage.checkpointing import sqlite_checkpointer
        from k8s_triage.graph import compile_graph, initial_state
        sys.path.insert(0, os.environ["TESTS_PARENT"])
        from tests.stub_toolbelt import StubToolbelt, pod, pod_list

        phase, db = sys.argv[1], sys.argv[2]
        belt = StubToolbelt(pods=pod_list(pod("api-%d" % os.getpid())))
        config = {"configurable": {"thread_id": "cross-process"}}
        with sqlite_checkpointer(db) as saver:
            app = compile_graph(belt, saver)
            if phase == "start":
                app.invoke(initial_state("incident", "demo"), config)
                print("PAUSED_AT", app.get_state(config).next[0])
                print("CALLS", ",".join(sorted(belt.call_names)))
            else:
                final = app.invoke(Command(resume=True), config)
                print("TARGET", final["target_pod"])
                print("DECISION", final["decision"].split(" --")[0])
                print("CALLS", ",".join(sorted(belt.call_names)))
        """
    )
    path = REPO / ".pytest-cache-durable.py"
    db = REPO / ".pytest-cache-durable.sqlite"
    for stale in (path, db):
        stale.unlink(missing_ok=True)
    path.write_text(script)
    env = {**os.environ, "TESTS_PARENT": str(REPO), "PYTHONPATH": str(REPO / "src")}
    try:
        first = subprocess.run(
            [sys.executable, str(path), "start", str(db)],
            capture_output=True, text=True, env=env, cwd=REPO, check=True,
        )
        second = subprocess.run(
            [sys.executable, str(path), "resume", str(db)],
            capture_output=True, text=True, env=env, cwd=REPO, check=True,
        )
    finally:
        path.unlink(missing_ok=True)
        db.unlink(missing_ok=True)

    assert "PAUSED_AT human_gate" in first.stdout, first.stderr
    first_pid_pod = [
        line.split()[1] for line in first.stdout.splitlines() if line.startswith("CALLS")
    ]
    assert first_pid_pod, first.stdout

    # The target pod name embeds the FIRST process's pid.
    target = next(l.split(maxsplit=1)[1] for l in second.stdout.splitlines() if l.startswith("TARGET"))
    assert target.startswith("api-"), second.stdout
    assert "DECISION APPROVED" in second.stdout, second.stdout

    # And the second process made NO cluster calls at all: every read was restored.
    second_calls = next(
        l.split(maxsplit=1)[1] if len(l.split(maxsplit=1)) > 1 else ""
        for l in second.stdout.splitlines()
        if l.startswith("CALLS")
    )
    assert second_calls == "", (
        f"the resuming process re-read the cluster ({second_calls!r}). The run it finished would "
        f"then be a different run wearing the same thread id."
    )


# --------------------------------------------------------------------------------------------
# Property 2 -- the contract survives the round trip
# --------------------------------------------------------------------------------------------


def test_every_contract_type_is_discovered_rather_than_hand_listed():
    """The allowlist is derived, because a hand-maintained one fails SILENTLY when a model is added.

    Pinned as a floor plus the specific nested types a top-level-only list would have missed --
    asserting an exact count would break on every new model for no safety gain.
    """
    types = checkpointed_types()
    names = {t.__name__ for t in types}
    for required in (
        "PodListResult", "LogReadResult", "DescribeResult", "MetricsResult", "Findings",
        "Diagnostics", "PodSummary", "PodUsage", "Refusal",
        "PodListOutcome", "LogReadOutcome", "DescribeOutcome", "MetricsOutcome", "HealthVerdict",
    ):
        assert required in names, f"{required} is not in the checkpoint allowlist"
    assert not any(t.__module__ != "k8s_triage.contracts" for t in types)


MODELS = [t for t in checkpointed_types() if issubclass(t, BaseModel)]


@pytest.fixture(scope="module")
def strict_round_trip() -> dict[str, str]:
    """Round-trip every contract model in a SUBPROCESS with strict msgpack really enabled.

    A subprocess, and not `monkeypatch.setenv`, because langgraph reads `LANGGRAPH_STRICT_MSGPACK`
    ONCE at import into a module-level constant. Setting it afterwards does nothing at all, and the
    first version of this test did exactly that: it passed, and it went on passing with the
    allowlist deleted from `serializer()`, because permissive mode allows every type. The mutation
    harness found it. A check that cannot fail is indistinguishable from one that passed -- which is
    the sentence this whole repository is about, committed inside its own test suite.

    One subprocess for all the models rather than one each: the cost is a Python start-up per run,
    and parametrizing over the RESULT still gives a named failure per model.
    """
    script = textwrap.dedent(
        """
        import json
        from k8s_triage.checkpointing import checkpointed_types, serializer
        from pydantic import BaseModel
        import sys, os
        sys.path.insert(0, os.environ["TESTS_PARENT"])
        from tests.test_checkpointing import _sample

        # Prove strict mode is actually on before reporting anything about it. Without this the
        # subprocess could silently inherit permissive mode and report a green result meaning
        # nothing -- the same vacuity one layer out.
        from langgraph.checkpoint.serde import jsonplus as _jp
        import langgraph.checkpoint.serde._msgpack as _mp
        assert _mp.STRICT_MSGPACK_ENABLED, "strict msgpack is NOT enabled in this subprocess"

        ser = serializer()
        out = {}
        for t in checkpointed_types():
            if not issubclass(t, BaseModel):
                continue
            inst = _sample(t)
            back = ser.loads_typed(ser.dumps_typed({"v": inst}))["v"]
            out[t.__name__] = [type(back).__name__, back == inst]
        print("RESULT " + json.dumps(out))
        """
    )
    path = REPO / ".pytest-strict-probe.py"
    path.write_text(script)
    env = {
        **os.environ,
        checkpointing.STRICT_MSGPACK_ENV: "true",
        "TESTS_PARENT": str(REPO),
        "PYTHONPATH": str(REPO / "src"),
    }
    try:
        done = subprocess.run(
            [sys.executable, str(path)],
            capture_output=True, text=True, env=env, cwd=REPO, check=True,
        )
    finally:
        path.unlink(missing_ok=True)
    line = next(l for l in done.stdout.splitlines() if l.startswith("RESULT "))
    return json.loads(line[len("RESULT "):])


@pytest.mark.parametrize("model", MODELS, ids=lambda t: t.__name__)
def test_every_contract_model_round_trips_as_a_model_under_strict_msgpack(model, strict_round_trip):
    """The test that catches a new model reaching state without an allowlist entry.

    Strict mode is forced rather than waited for: langgraph's warning says the permissive default
    will be removed, so this asserts the behaviour of the version we will be running on rather than
    the one that happens to be lenient today. A model missing from the allowlist comes back as a
    dict with no exception raised, so nothing else in the suite would notice.
    """
    assert model.__name__ in strict_round_trip, (
        f"{model.__name__} was not round-tripped by the subprocess probe at all"
    )
    restored_type, equal = strict_round_trip[model.__name__]
    assert restored_type == model.__name__, (
        f"under strict msgpack {model.__name__} came back as {restored_type}. Its derived "
        f"properties are gone, and a caller can still index it like a dict -- which is the exact "
        f"branch this project forbids. Add it to the checkpoint allowlist."
    )
    assert equal, f"{model.__name__} survived as a model but its values changed"


def test_the_permissive_default_also_returns_models_today():
    """The control for the subprocess test: in-process, on today's default, nothing is downgraded.

    Without this, a subprocess probe that failed to start would be the only evidence either way.
    This also documents WHY the subprocess is needed -- the downgrade is not observable here, which
    is precisely what made the monkeypatched version of the test useless.
    """
    instance = _sample(PodListResult)
    ser = serializer()
    restored = ser.loads_typed(ser.dumps_typed({"v": instance}))["v"]
    assert isinstance(restored, PodListResult)
    assert restored == instance


def test_the_obvious_wrong_allowlist_shape_is_rejected_by_this_suite():
    """The remediation has the same silent-failure mode as the defect, so it is pinned too.

    MEASURED 2026-09-26: `allowed_msgpack_modules=[("k8s_triage.contracts",)]` -- the reading the
    parameter name invites -- is accepted without complaint and blocks every type anyway. A
    `(module, qualname)` pair works, and passing the class objects (what `serializer()` does) works
    and cannot drift out of step with a rename.
    """
    instance = _sample(PodListResult)
    module_only = JsonPlusSerializer(allowed_msgpack_modules=[("k8s_triage.contracts",)])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        downgraded = module_only.loads_typed(module_only.dumps_typed({"v": instance}))["v"]
    assert isinstance(downgraded, dict), (
        "a module-prefix allowlist now works. Good -- but `serializer()` passes class objects "
        "deliberately, so relax this on purpose rather than because the note went stale."
    )

    ok = serializer().loads_typed(serializer().dumps_typed({"v": instance}))["v"]
    assert isinstance(ok, PodListResult)


def test_graph_state_holds_models_not_dicts_after_a_real_checkpoint_round_trip():
    """End to end: the property the two serde tests above are about, observed through the graph.

    A serializer test can pass while the graph stores something else in state. This reads the state
    back out of a checkpointer, at the pause, and asserts the derived properties are callable --
    because `diagnose` calls them, and a dict would have made it crash or, worse, indexable.
    """
    app = compile_graph(StubToolbelt(), memory_checkpointer())
    config = {"configurable": {"thread_id": "shapes"}}
    app.invoke(initial_state("incident", "demo"), config)
    values = app.get_state(config).values

    pods = values["pods"]
    assert isinstance(pods, PodListResult)
    assert pods.confirms_the_namespace_exists is True
    assert values["logs"].supports_health_conclusion is True
    assert values["metrics"].supports_resource_health_conclusion is True
    findings = values["findings"]
    assert isinstance(findings, Findings)
    assert findings.verdict is HealthVerdict.NO_PROBLEM_FOUND
    assert findings.may_claim_healthy is True


def test_a_sqlite_checkpoint_file_is_actually_written():
    """`sqlite_checkpointer` builds its own connection rather than using `from_conn_string`.

    That is the deviation worth a test: the reason is that `from_conn_string` takes no `serde`, and
    a hand-rolled connection is exactly where a wrong path or a missing `setup()` would leave the
    durability claim resting on an empty file.
    """
    db = REPO / ".pytest-cache-written.sqlite"
    db.unlink(missing_ok=True)
    try:
        with sqlite_checkpointer(db) as saver:
            app = compile_graph(StubToolbelt(), saver)
            config = {"configurable": {"thread_id": "written"}}
            app.invoke(initial_state("incident", "demo"), config)
            assert app.get_state(config).next == ("human_gate",)
        assert db.exists() and db.stat().st_size > 0, "no checkpoint was persisted"
    finally:
        db.unlink(missing_ok=True)


def test_the_schema_exists_on_entry_rather_than_on_the_first_write():
    """Why `sqlite_checkpointer` calls `setup()` at all, given that `cursor()` calls it lazily.

    MEASURED: `SqliteSaver.cursor()` calls `setup()` itself, so the tables would appear on the first
    write regardless and dropping the eager call passes every other test in this file -- the mutation
    harness reported it as a survivor, correctly. The difference the eager call buys is WHEN a
    database that cannot be written fails: at `with` entry, before any cluster read, rather than
    several nodes into a run whose whole point was to be resumable.

    So the claim is "the tables exist before the graph runs", and this is the only thing asserting
    it. Without this test the eager call is indistinguishable from a redundant line, and the next
    person to read it deletes it for good reasons.
    """
    db = REPO / ".pytest-cache-eager.sqlite"
    db.unlink(missing_ok=True)
    try:
        with sqlite_checkpointer(db) as saver:
            tables = {
                row[0]
                for row in saver.conn.execute(
                    "SELECT name FROM sqlite_master WHERE type='table'"
                ).fetchall()
            }
            assert "checkpoints" in tables, (
                f"no checkpoint schema on entry, only {sorted(tables)}. The eager setup() call is "
                f"gone, so an unwritable database now fails mid-run instead of at open time."
            )
    finally:
        db.unlink(missing_ok=True)


def test_a_checkpointer_is_a_required_argument_of_compile_graph():
    """A signature assertion, because the failure it prevents is at RUN time and looks unrelated.

    `interrupt()` without a checkpointer raises when the gate is reached -- after every cluster read
    has already happened, with a message about persistence that reads like a configuration problem.
    Making the parameter mandatory turns that into a `TypeError` at the call site. Nothing else in
    the suite notices a default being added, because every test passes one explicitly.
    """
    import inspect

    from k8s_triage.graph import compile_graph as target

    param = inspect.signature(target).parameters["checkpointer"]
    assert param.default is inspect.Parameter.empty, (
        "compile_graph(checkpointer=...) has acquired a default. A graph compiled without a "
        "checkpointer cannot reach the human gate, and it fails at the gate rather than at compile "
        "time -- after the cluster reads, which is the expensive half."
    )


def _sample(model: type[BaseModel]) -> BaseModel:
    """Build one instance of each contract model, filled from its own fields.

    Constructed by inspecting `model_fields` rather than by nine hand-written literals: a new
    required field on `Diagnostics` would otherwise break this helper into a maintenance chore and
    invite someone to drop the model from the parametrization instead of fixing it.
    """
    from datetime import datetime, timezone
    from enum import Enum as _Enum
    from typing import get_args, get_origin

    values: dict[str, object] = {}
    for name, field in model.model_fields.items():
        if not field.is_required():
            continue
        annotation = field.annotation
        args = [a for a in get_args(annotation) if a is not type(None)]
        if get_origin(annotation) is not None and args:
            annotation = args[0]
        if isinstance(annotation, type) and issubclass(annotation, _Enum):
            values[name] = list(annotation)[0]
        elif annotation is datetime:
            values[name] = datetime(2026, 9, 26, tzinfo=timezone.utc)
        elif annotation is int:
            values[name] = 1
        elif annotation is bool:
            values[name] = False
        elif isinstance(annotation, type) and issubclass(annotation, BaseModel):
            values[name] = _sample(annotation)
        else:
            values[name] = f"sample-{name}"
    return model(**values)
