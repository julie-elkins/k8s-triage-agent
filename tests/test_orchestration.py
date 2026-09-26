"""Point 12 of the orchestration standard: test the ORCHESTRATION, not just the workers.

Four properties it names -- right order, data flows between steps, a worker failure is handled, the
final output assembles -- plus the two this project adds because they are the reason it exists: the
graph must never reach `NO_PROBLEM_FOUND` on evidence that could not support it, and it must never
substitute a pod name it was not given.

Every test here runs credential-free against `StubToolbelt`. That is a deliberate division of
labour, not a shortcut: the live suite proves the RESULT SHAPES are real, and these tests prove the
graph handles them. Several of the shapes below -- a log read forbidden while the pod list succeeds,
a branch raising a socket error mid-fan-out -- cannot be produced on demand by any cluster.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest
from langgraph.graph import END, START

from k8s_triage.checkpointing import memory_checkpointer
from k8s_triage.contracts import (
    DescribeOutcome,
    Findings,
    HealthVerdict,
    LogReadOutcome,
    MetricsOutcome,
    PodListOutcome,
)
from k8s_triage.graph import (
    SECTIONS,
    _events_for_report,
    build_graph,
    compile_graph,
    initial_state,
    make_diagnose,
)
from k8s_triage.toolbelt import LocalToolbelt, Toolbelt

from .stub_toolbelt import RAISE, StubToolbelt, described, logs, metrics, pod, pod_list

THREAD = 0


def run(belt: StubToolbelt, *, namespace: str = "demo", pod_hint: str | None = None):
    """Invoke up to the gate and return (state_at_pause, app, config).

    Every test gets a FRESH thread id. A checkpointer keyed on a shared id would let one test's
    completed nodes satisfy the next test's run -- which would look like a pass and would be the
    same class of error as the skipped absence test this project already caught once.
    """
    global THREAD
    THREAD += 1
    app = compile_graph(belt, memory_checkpointer())
    config = {"configurable": {"thread_id": f"test-{THREAD}"}}
    app.invoke(initial_state("incident text", namespace, pod_hint), config)
    return app.get_state(config).values, app, config


# --------------------------------------------------------------------------------------------
# The graph is the drawn diagram -- asserted against the topology, not against the drawing
# --------------------------------------------------------------------------------------------


def test_the_topology_is_the_documented_one():
    """Assert the EDGES, because a diagram in a docstring cannot be wrong loudly.

    This is the test that would have caught the correction made while building: the plan fanned out
    all four tools in parallel, which is impossible because three of them need a pod name that only
    `get_pods` can supply. `get_pods` lives in `resolve_target`, and the fan-out is three-way.
    """
    graph = build_graph(StubToolbelt()).compile(checkpointer=memory_checkpointer()).get_graph()
    edges = {(e.source, e.target) for e in graph.edges}

    assert (START, "intake") in edges
    assert ("intake", "resolve_target") in edges

    fan_out = {"read_description", "read_logs", "read_metrics"}
    for node in fan_out:
        assert ("resolve_target", node) in edges, f"{node} is not downstream of resolve_target"
        assert (node, "diagnose") in edges, f"{node} does not join at diagnose"

    # get_pods must NOT be a peer of its own dependents.
    assert not any(src == "resolve_target" and tgt == "read_pods" for src, tgt in edges)

    assert ("diagnose", "present_findings") in edges
    assert ("present_findings", "human_gate") in edges
    assert ("human_gate", "act_on_decision") in edges
    assert ("act_on_decision", END) in edges

    # The gate sits between the report and everything consequential -- point 9 is about POSITION.
    assert not any(
        src == "present_findings" and tgt == "act_on_decision" for src, tgt in edges
    ), "act_on_decision must be reachable only through human_gate"


def test_sections_covers_every_fan_out_branch():
    """`diagnose` iterates `SECTIONS` to find branches that produced nothing.

    A fourth branch added to the graph but not to `SECTIONS` would go UNREPORTED when it failed --
    the join would simply not look for it, and its absence would read as a clean result. That is
    this project's failure mode inside its own join, so the two are pinned to each other here
    rather than trusted to stay in step.
    """
    graph = build_graph(StubToolbelt()).compile(checkpointer=memory_checkpointer()).get_graph()
    joining = {e.source for e in graph.edges if e.target == "diagnose"}
    assert {f"read_{s}" for s in SECTIONS} == joining, (
        "SECTIONS and the nodes that join at diagnose have drifted apart. Every branch feeding "
        "the join must be named in SECTIONS or the join cannot report it as unavailable."
    )


# --------------------------------------------------------------------------------------------
# Order, and data flow between steps
# --------------------------------------------------------------------------------------------


def test_get_pods_is_called_before_any_tool_that_takes_a_pod_name():
    """The call ORDER, which the final state cannot show.

    Not a style preference: the other three tools take a pod name, and a guessed name can resolve
    to a real and unrelated pod, at which point the reply looks entirely successful. So the
    assertion is positional -- `get_pods` first, always.
    """
    belt = StubToolbelt(pods=pod_list(pod("api-7d9"), pod("worker-2b1")))
    run(belt)
    assert belt.call_names[0] == "get_pods"
    for name in ("describe_pod", "get_pod_logs"):
        assert belt.call_names.index(name) > 0


def test_the_resolved_pod_name_flows_into_every_downstream_call():
    """Data flow. A graph that passed the WRONG name would still produce a plausible report."""
    belt = StubToolbelt(pods=pod_list(pod("api-7d9"), pod("worker-2b1", restarts=4)))
    state, _, _ = run(belt)
    target = state["target_pod"]
    assert target == "worker-2b1", "the restarting pod is the more suspicious one"

    for name, args, _kwargs in belt.calls:
        if name in ("describe_pod", "get_pod_logs"):
            assert args[0] == target, f"{name} was called with {args[0]!r}, not the target"
            assert args[1] == "demo"


def test_target_selection_is_deterministic_so_a_replay_picks_the_same_pod():
    """Point 8. A resumed run that re-resolved onto a DIFFERENT pod is not the same run.

    Asserted by running the same input through two independent graphs rather than by inspecting
    the sort key -- the property under test is the outcome's stability, not the implementation that
    happens to deliver it today.
    """
    def build():
        return StubToolbelt(
            pods=pod_list(
                pod("a-1", restarts=2), pod("b-2", restarts=2), pod("c-3", restarts=2)
            )
        )

    first, _, _ = run(build())
    second, _, _ = run(build())
    assert first["target_pod"] == second["target_pod"]


# --------------------------------------------------------------------------------------------
# Upstream failure STOPS (point 4); lateral failure CONTINUES (point 11)
# --------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "outcome",
    [PodListOutcome.FORBIDDEN, PodListOutcome.NAMESPACE_NOT_FOUND],
    ids=lambda o: o.value,
)
def test_an_unreadable_pod_list_stops_the_run_before_the_fan_out(outcome):
    """Upstream failure. Everything below would compute on garbage, so nothing below runs."""
    belt = StubToolbelt(pods=pod_list(outcome=outcome))
    state, _, _ = run(belt)

    assert state["halted"], "an unreadable pod list must halt the run"
    assert belt.call_names == ["get_pods"], (
        f"the fan-out ran anyway: {belt.call_names}. Every downstream tool needs a pod name."
    )
    assert state["findings"] is None
    assert "RUN HALTED" in state["report"]


def test_an_unconfirmable_empty_namespace_halts_and_names_the_missing_permission():
    """NAMESPACE_EMPTY_OR_ABSENT: we looked, the API answered, the answer is uninterpretable.

    The halt text has to say WHY the question is open, because the reason is a fact about this
    agent's own Role rather than about the cluster -- and a reader who is not told that will assume
    the namespace is fine.
    """
    belt = StubToolbelt(pods=pod_list(outcome=PodListOutcome.NAMESPACE_EMPTY_OR_ABSENT))
    state, _, _ = run(belt)

    halted = state["halted"]
    assert "namespace" in halted.lower()
    assert "Role" in halted or "permit" in halted, (
        "the halt must name the permission ceiling as the reason, not merely report no pods"
    )
    assert "spelling" in halted.lower(), "the caller's cheapest next action is to check the name"
    assert belt.call_names == ["get_pods"]


def test_a_confirmed_empty_namespace_is_a_complete_answer_not_a_failure():
    """The mirror-image mistake, and the one an absence-obsessed design is most likely to make.

    `NAMESPACE_EMPTY` was PROVEN by reading the Namespace. Reporting that as a failed check would
    be overclaiming uncertainty, which is its own kind of wrong answer.
    """
    belt = StubToolbelt(pods=pod_list(outcome=PodListOutcome.NAMESPACE_EMPTY))
    state, _, _ = run(belt)

    halted = state["halted"]
    assert "exists" in halted and "confirmed" in halted
    assert "complete answer" in halted


def test_a_pod_hint_that_does_not_exist_halts_and_refuses_to_substitute_a_near_match():
    """The most dangerous convenience this graph could offer, tested as an absence.

    `api-7d9` exists; the incident says `api-7d8`. A helpful near-match would return a genuine
    record for the wrong pod and the report would look entirely successful.
    """
    belt = StubToolbelt(pods=pod_list(pod("api-7d9"), pod("api-7d8x")))
    state, _, _ = run(belt, pod_hint="api-7d8")

    assert state["halted"], "a non-existent pod hint must halt rather than resolve to a neighbour"
    assert state["target_pod"] is None
    assert "api-7d9" in state["halted"], "the halt must list the pods that DO exist"
    assert belt.call_names == ["get_pods"]


def test_one_failed_fan_out_branch_still_yields_the_other_two_and_is_named():
    """Point 11, graceful degradation -- and the NAMING is the part that matters.

    "Error. Pipeline failed." would be a worse answer than this one. So would a report that
    silently omitted the metrics section, because a reader cannot distinguish an omitted section
    from a section with nothing to say.
    """
    belt = StubToolbelt(metrics_result=RAISE)
    state, _, _ = run(belt)

    findings: Findings = state["findings"]
    assert "metrics" in findings.sections_unavailable
    assert "ConnectionResetError" in findings.sections_unavailable["metrics"]
    assert findings.verdict is HealthVerdict.CANNOT_SAY
    assert any("metrics" in w for w in findings.withheld)

    # The other two branches still ran and still contributed.
    assert state["logs"] is not None
    assert state["description"] is not None
    assert any("get_pod_logs" in e for e in findings.evidence)
    assert "metrics" in state["report"]


def test_every_fan_out_branch_can_fail_alone_without_taking_the_run_down():
    """Each branch, one at a time. A single tested branch proves the pattern for that branch only."""
    for kwarg, section in (
        ("describe_result", "description"),
        ("log_result", "logs"),
        ("metrics_result", "metrics"),
    ):
        belt = StubToolbelt(**{kwarg: RAISE})
        state, _, _ = run(belt)
        findings: Findings = state["findings"]
        assert section in findings.sections_unavailable, f"{section} failure was not reported"
        assert state["report"], f"{section} failure took the report down"
        assert findings.verdict is not HealthVerdict.NO_PROBLEM_FOUND


def test_two_branches_failing_at_once_are_both_named_not_just_one_of_them():
    """The FAN-IN REDUCER, which no single-branch failure can test.

    `test_every_fan_out_branch_can_fail_alone` fails one branch at a time, and with one writer a
    reducer that discards its accumulated left side is indistinguishable from one that merges.
    Two branches failing in the same superstep is the only shape that separates them -- and it is
    the shape a real degraded cluster produces, where one missing permission takes out two reads.

    AND THE KEY SET IS NOT ENOUGH, which cost a measurement. With the reducer mutated to discard
    its accumulated left side, both section names are still present in the final findings and this
    test passed anyway: `diagnose`'s own absence guard notices that the `logs` branch produced no
    result, is not named in `sections_unavailable`, and fills it in with the generic
    "produced no result and did not report a failure" reason. So the second net converts a LOST
    REASON into a plausible one. The report still says the section is unavailable; it has just
    silently replaced `ConnectionResetError` with "treat as unchecked", which sends the reader
    looking for a branch that returned nothing instead of a socket that dropped. Hence the
    assertion is on the REASON TEXT, which only the reducer can carry.
    """
    belt = StubToolbelt(log_result=RAISE, metrics_result=RAISE)
    state, _, _ = run(belt)

    findings: Findings = state["findings"]
    assert set(findings.sections_unavailable) == {"logs", "metrics"}, (
        f"the reducer kept {sorted(findings.sections_unavailable)} of two failed branches"
    )
    for section in ("logs", "metrics"):
        assert "ConnectionResetError" in findings.sections_unavailable[section], (
            f"{section} lost its real reason: {findings.sections_unavailable[section]!r}. Both "
            f"branches raised, so both reasons must survive the fan-in."
        )
        assert any(section in w for w in findings.withheld), f"{section} missing from withheld"
        assert section in state["report"]
    assert findings.verdict is HealthVerdict.CANNOT_SAY
    assert not findings.may_claim_healthy


def test_a_branch_that_returns_nothing_and_reports_no_failure_is_treated_as_unchecked():
    """The join's own absence check, reached by calling the node directly.

    This cannot be provoked through the graph: every fan-out branch either writes its result or
    records its exception, so "no result and no failure" is a state the current wiring never
    produces. That is exactly why the check is worth having and worth pinning -- it is the default
    the join falls back on when a FUTURE branch returns `None` on some path its author thought was
    unreachable. Without this test the guard is dead code that reads as defensive, and deleting it
    breaks nothing visible until the day it was the only thing standing between a silent branch and
    a clean bill of health.
    """
    findings: Findings = make_diagnose()(
        {
            "namespace": "demo",
            "target_pod": "api-7d9",
            "pods": pod_list(pod("api-7d9")),
            "description": described(),
            "metrics": metrics(),
            "logs": None,  # the silent branch: no result, and nothing in sections_unavailable
            "sections_unavailable": {},
        }
    )["findings"]

    assert "logs" in findings.sections_unavailable, (
        "a branch that produced nothing and reported nothing was treated as clean"
    )
    assert "unchecked, not as clean" in findings.sections_unavailable["logs"]
    assert findings.verdict is HealthVerdict.CANNOT_SAY
    assert not findings.may_claim_healthy


# --------------------------------------------------------------------------------------------
# The claim the whole project exists to make
# --------------------------------------------------------------------------------------------


def test_a_describe_pod_that_failed_is_withheld_rather_than_ignored():
    """A failed RESULT, not a raised exception -- the branch ran and returned a refusal outcome.

    The degradation tests above make branches raise, which lands in `sections_unavailable`. This is
    the other half and the easier one to lose: `describe_pod` returning `FORBIDDEN` is a successful
    call whose answer is "you may not know", and a join that only inspects `DESCRIBED` results reads
    it as nothing to report. The pod's spec and events are where an unpullable image's reason lives,
    so treating that refusal as silence is how the agent misses the only evidence there was.
    """
    for outcome in (DescribeOutcome.FORBIDDEN, DescribeOutcome.POD_NOT_FOUND):
        belt = StubToolbelt(describe_result=described(outcome))
        state, _, _ = run(belt)
        findings: Findings = state["findings"]

        assert any(f"describe_pod returned {outcome.value}" in w for w in findings.withheld), (
            f"{outcome.value} from describe_pod produced no withholding at all:\n"
            f"{findings.withheld}"
        )
        assert findings.verdict is HealthVerdict.CANNOT_SAY
        assert not findings.may_claim_healthy
        assert findings.sections_unavailable == {}, (
            "a returned refusal is not a failed branch -- the call succeeded, and conflating the "
            "two would report the branch as never having run"
        )


def test_a_truncated_log_cannot_produce_no_problem_found():
    """A SUCCESSFUL read that is nonetheless partial -- the hardest case in the file to notice.

    Every other withholding here comes from a read that failed or refused. This one comes from a
    read that worked: the outcome is `logs_returned`, the bytes are real, the last line is quotable,
    and `supports_health_conclusion` is True because the log genuinely can support a conclusion
    about what it contains. What it cannot support is a conclusion about what it does NOT contain,
    because the beginning was never read -- and the beginning is where a startup failure is. So the
    evidence and the withholding are both present for the same read, which is why they are separate
    lists rather than a single confidence score.
    """
    belt = StubToolbelt(log_result=logs(text="still serving\n", truncated=True))
    state, _, _ = run(belt)
    findings: Findings = state["findings"]

    assert any("get_pod_logs" in e for e in findings.evidence), (
        "a truncated log is still evidence of what it does contain"
    )
    assert any("truncated" in w for w in findings.withheld), (
        "a truncated log read was treated as a complete one -- the unread beginning is exactly "
        "where a startup failure would be"
    )
    assert any("64000 bytes" in w or "64000" in w for w in findings.withheld), (
        "the withholding must name WHERE the read stopped, or a reader cannot judge how much is "
        "missing"
    )
    assert findings.verdict is HealthVerdict.CANNOT_SAY
    assert not findings.may_claim_healthy
    assert findings.sections_unavailable == {}, "the branch ran; it was not unavailable"


def test_a_single_restart_is_positive_evidence_and_is_not_rounded_away():
    """ONE restart is a fault. The off-by-one here would be invisible and would read as tolerance.

    A `> 1` threshold has an appealing story -- "one restart could be anything" -- and it is wrong
    on this cluster's own evidence: a container that exits non-zero once has already told you
    something killed it, and the pod that will be planted in phase 4 passes through exactly this
    state on its way to CrashLoopBackOff. The verdict must be BROKEN at the first restart.

    It also pins the branch ORDER, which is the more interesting half. This belt is otherwise
    perfectly clean, so `may_claim_healthy` is True -- every check ran and was interpretable -- and
    the verdict is BROKEN anyway. That is the contract: positive evidence of a fault does not
    consult `withheld`, and completeness of evidence is a separate question from health.
    """
    belt = StubToolbelt(pods=pod_list(pod("api-7d9", restarts=1)))
    state, _, _ = run(belt)
    findings: Findings = state["findings"]

    assert findings.verdict is HealthVerdict.BROKEN, (
        f"one restart produced {findings.verdict.value}; a single restart is positive evidence"
    )
    assert "restarted 1 time(s)" in findings.headline
    assert findings.may_claim_healthy, (
        "this belt withholds nothing, so BROKEN here must come from the evidence rather than "
        "from an incomplete check -- if this fails, the verdict order has been reversed"
    )


@pytest.mark.parametrize(
    "outcome",
    [LogReadOutcome.CONTAINER_NEVER_STARTED, LogReadOutcome.FORBIDDEN, LogReadOutcome.POD_NOT_FOUND],
    ids=lambda o: o.value,
)
def test_an_uninterpretable_log_read_can_never_produce_no_problem_found(outcome):
    """THE acceptance test. Every other test here is scaffolding for this one.

    All three of these outcomes hand back `text == ""`, exactly as a genuinely quiet container
    does. An agent that branched on the empty string would report a broken workload as healthy,
    confidently, because there were no errors in the log.

    Note the second assertion is the stronger one: `may_claim_healthy` is False means
    `NO_PROBLEM_FOUND` was STRUCTURALLY unavailable, not merely not chosen. Asserting only the
    verdict would pass on an implementation that arrived at CANNOT_SAY by luck.
    """
    belt = StubToolbelt(log_result=logs(outcome))
    state, _, _ = run(belt)
    findings: Findings = state["findings"]

    assert findings.verdict is not HealthVerdict.NO_PROBLEM_FOUND
    assert not findings.may_claim_healthy
    assert any("health" in w.lower() for w in findings.withheld)
    assert "CANNOT TELL YOU" in state["report"]


def test_a_container_that_never_started_is_reported_as_having_no_log_to_be_clean():
    """The outcome most likely to be misread as healthy silence gets its own sentence.

    CONTAINER_NEVER_STARTED is HTTP 400, not 200: the workload is broken and the API said so. A
    report that hedged it the same way it hedges a 403 would lose the distinction that was
    carried all the way up from the wire.
    """
    belt = StubToolbelt(log_result=logs(LogReadOutcome.CONTAINER_NEVER_STARTED))
    state, _, _ = run(belt)
    withheld = " ".join(state["findings"].withheld)
    assert "never started" in withheld, withheld
    assert "no log stream to be clean" in withheld.lower()


def test_an_absent_metrics_server_is_not_read_as_resource_usage_being_fine():
    """The same trap in a second place: unmeasured usage and zero usage are one empty list."""
    belt = StubToolbelt(metrics_result=metrics(MetricsOutcome.METRICS_SERVER_ABSENT, usage=[]))
    state, _, _ = run(belt)
    findings: Findings = state["findings"]
    assert findings.verdict is not HealthVerdict.NO_PROBLEM_FOUND
    assert any("resource pressure" in w for w in findings.withheld)


def test_refused_events_are_not_read_as_a_pod_with_nothing_wrong():
    """Events are a separate permission from pods, so an empty event list needs its own outcome.

    `fields_unavailable` carries the refusal too, because the real tool populates it that way and an
    earlier version of this stub did not. That gap was not cosmetic: it is how a change to the
    withholding rule could pass here while dropping a refused event read live. A stub that omits a
    key the tool always sets is the stub deciding in advance what the tool returns.
    """
    belt = StubToolbelt(
        describe_result=described(
            events=[],
            events_outcome="forbidden",
            fields_unavailable={"events": "event read failed with 403"},
        )
    )
    state, _, _ = run(belt)
    assert any("events" in w for w in state["findings"].withheld)
    assert state["findings"].verdict is not HealthVerdict.NO_PROBLEM_FOUND


def test_the_report_keeps_warning_events_and_drops_normal_ones():
    """The report holds three events. WHICH three is a decision, and the naive one was wrong.

    `events[-3:]` dropped the single `Warning` on a crash-looping pod, because the three most recent
    events are the current restart's Normals -- measured on a real pod, not hypothesised. Pinned here
    as a pure function on a hand-built list so the ordering does not have to be waited for; the live
    counterpart in test_live_incident.py checks the same property against the real kubelet.
    """
    events = [
        "Warning BackOff: Back-off restarting failed container app",
        "Normal Pulled: image already present",
        "Normal Created: Created container: app",
        "Normal Started: Started container app",
    ]
    shown, warnings_omitted = _events_for_report(events)
    assert events[0] in shown, "the Warning was dropped in favour of three Normal events"
    assert len(shown) == 3
    assert warnings_omitted == 0
    assert shown == [e for e in events if e in shown], "event order was not preserved"
    # The naive version this replaced, spelled out so the test says what it is defending against.
    assert events[0] not in events[-3:]


def test_warnings_that_do_not_fit_the_report_are_counted_rather_than_dropped_quietly():
    """More Warnings than the report holds is the one case where the omission IS withheld on.

    A dropped Normal is not a gap -- every healthy pod has four events, so hedging on that would
    make NO_PROBLEM_FOUND unreachable, which was a real defect once. A dropped Warning is a gap,
    because the ones shown are then not necessarily the ones that matter.
    """
    events = [f"Warning Failed: attempt {i} failed" for i in range(5)]
    shown, warnings_omitted = _events_for_report(events)
    assert len(shown) == 3
    assert warnings_omitted == 2
    assert all(e.startswith("Warning") for e in shown)

    belt = StubToolbelt(describe_result=described(events=events))
    state, _, _ = run(belt)
    findings: Findings = state["findings"]
    assert any("Warning event(s) that did not fit" in w for w in findings.withheld), (
        f"two Warning events did not fit and nothing said so: {findings.withheld}"
    )
    assert not findings.may_claim_healthy


def _no_events_findings(start_time: str | None) -> Findings:
    """Run the join against a pod that recorded no events, started at `start_time`."""
    fields: dict[str, object] = {"image": "stub:1"}
    if start_time is not None:
        fields["start_time"] = start_time
    return make_diagnose()(
        {
            "namespace": "demo",
            "target_pod": "api-7d9",
            "pods": None,
            "description": described(
                events=[],
                events_outcome="no_events_recorded",
                fields=fields,
                fields_read=["image", "start_time"],
            ),
            "logs": None,
            "metrics": None,
            "sections_unavailable": {},
        }
    )["findings"]


def test_an_empty_event_list_is_a_gap_on_a_young_pod_and_expiry_on_an_old_one():
    """Kubernetes EXPIRES events, so "no events" means two different things at two different ages.

    This is the third measured defect of phase 4 and the one with a fuse on it: the join withheld on
    an empty event list unconditionally, which is correct for a pod that should still have its
    Scheduled/Pulled/Created/Started events and wrong for every pod in a real cluster older than the
    retention window -- which is nearly all of them. The suite was green for the first hour after
    each fixture apply and went red at 62 minutes, so what it had was a passing WINDOW, not a
    passing property. Both ages are asserted here because pinning only the old-pod side would pass
    on a join that never withholds at all.
    """
    now = datetime.now(timezone.utc)

    young = _no_events_findings((now - timedelta(minutes=2)).isoformat())
    assert any("younger than the assumed" in w for w in young.withheld), (
        f"a two-minute-old pod recorded no events at all and nothing said so. Expiry cannot account "
        f"for that, so it is a gap: {young.withheld}"
    )
    assert not young.may_claim_healthy

    old = _no_events_findings((now - timedelta(days=3)).isoformat())
    assert not any("event" in w.lower() for w in old.withheld), (
        f"a three-day-old pod was hedged for having no events, which every pod older than the "
        f"retention window has. A hedge that fires on almost every real pod carries no "
        f"information: {old.withheld}"
    )
    # The absence is still DISCLOSED -- it just does not block a conclusion. Not withholding and not
    # mentioning would be the other failure: a report that read no history and does not say so.
    assert any("EXPIRED" in e for e in old.evidence), (
        f"the expired history is neither withheld on nor mentioned, so the report is quietly "
        f"missing the pod's first minutes: {old.evidence}"
    )


def test_a_pod_that_cannot_be_dated_is_withheld_on_rather_than_assumed_old():
    """`start_time` absent is a THIRD answer, and the unsafe default is "old".

    A pod with no `start_time` has not been scheduled, which is exactly the population most likely
    to be broken -- so guessing the branch that permits NO_PROBLEM_FOUND is the wrong guess in the
    one case it gets taken.
    """
    undateable = _no_events_findings(None)
    assert any("without a start time" in w for w in undateable.withheld), (
        f"an undateable pod's empty event list was resolved one way or the other instead of being "
        f"reported as undecidable: {undateable.withheld}"
    )
    assert not undateable.may_claim_healthy


def test_an_unset_field_is_knowledge_and_an_unreadable_one_is_a_gap():
    """`fields_unavailable` holds two different facts, and the join must withhold on only one.

    A field in `fields_read` but absent from `fields` was READ AND FOUND UNSET -- that is an answer.
    A field in neither could not be read at all -- that is a gap. `describe_pod` puts a reason in
    `fields_unavailable` for both, which is deliberate and pinned in the live suite, so the join
    cannot use the presence of a key as the signal.

    Both directions are asserted in ONE test on purpose. Withholding on everything was the real
    defect (`NO_PROBLEM_FOUND` was unreachable against any pod, because `image_pull_secrets` and
    `owner` are unset on every plain pod and the hedge therefore fired unconditionally). But the
    OPPOSITE mistake -- trusting `fields_unavailable` wholesale -- is behaviourally invisible against
    any real plain pod, because the only keys those pods report are ones the correct code already
    skips. MEASURED while mutation-testing this phase: `set(fields_read) - set(fields)` widened to
    `set(fields_unavailable)` SURVIVED the whole live suite. Nothing but a hand-built pair separates
    them, which is the one job a stub does better than a cluster.
    """
    description = described(
        fields={"image": "stub:1"},
        # `owner` was asked for and there was none; `image_pull_secrets` could not be read.
        fields_read=["image", "owner"],
        fields_unavailable={
            "owner": "no ownerReferences on this pod",
            "image_pull_secrets": "spec read was refused",
        },
    )
    findings: Findings = make_diagnose()(
        {
            "namespace": "demo",
            "target_pod": "api-7d9",
            "pods": None,
            "description": description,
            "logs": None,
            "metrics": None,
            "sections_unavailable": {},
        }
    )["findings"]

    withheld = " || ".join(findings.withheld)
    assert "image_pull_secrets" in withheld, (
        f"a field that could not be read produced no withholding, so the report claims more than it "
        f"read: {findings.withheld}"
    )
    assert "owner" not in withheld, (
        f"a field that was read and found unset was withheld on. Every plain pod has an unset "
        f"`owner`, so this hedge fires on all of them and stops meaning anything: {findings.withheld}"
    )


def test_a_crash_looping_container_is_broken_even_when_other_branches_are_unavailable():
    """BROKEN stands on POSITIVE evidence and is not downgraded by incomplete evidence.

    The asymmetry is the point: only the ABSENCE of a fault needs complete evidence. Hedging a
    CrashLoopBackOff that was plainly read, because the metrics branch was refused, would be
    uncertainty theatre.
    """
    belt = StubToolbelt(
        pods=pod_list(pod("api-7d9", phase="Running", ready="0/1",
                          states={"app": "CrashLoopBackOff"})),
        log_result=logs(LogReadOutcome.FORBIDDEN),
        metrics_result=RAISE,
    )
    state, _, _ = run(belt)
    findings: Findings = state["findings"]
    assert findings.verdict is HealthVerdict.BROKEN
    assert "CrashLoopBackOff" in findings.headline
    # Still honest about what it could not see.
    assert findings.withheld
    assert not findings.may_claim_healthy


def test_no_problem_found_is_reachable_when_everything_did_run():
    """The control. Without it, a graph hard-wired to CANNOT_SAY would pass every test above.

    This is the reachability check the repo's CLAUDE.md asks for before trusting an absence test:
    an assertion that a state is never entered is worthless if the state is unreachable.
    """
    belt = StubToolbelt()
    state, _, _ = run(belt)
    findings: Findings = state["findings"]
    assert findings.verdict is HealthVerdict.NO_PROBLEM_FOUND, (
        f"the clean path is unreachable, so every 'never NO_PROBLEM_FOUND' test above is "
        f"vacuous. withheld={findings.withheld} unavailable={findings.sections_unavailable}"
    )
    assert findings.may_claim_healthy
    assert not findings.withheld


# --------------------------------------------------------------------------------------------
# The final output assembles, and the gate sits where it was drawn
# --------------------------------------------------------------------------------------------


def test_the_report_names_what_it_could_not_check_even_on_the_clean_path():
    """A clean run still says what is out of reach. That is the deliverable, not a caveat."""
    state, _, _ = run(StubToolbelt())
    report = state["report"]
    assert "VERDICT:" in report
    assert "WHAT WAS READ" in report
    assert "WHAT THIS REPORT CANNOT TELL YOU" in report
    assert "Out of scope for this tool:" in report
    assert "network-policy" in report, (
        "the clean-path report must still name the evidence classes outside this tool's reach"
    )


def test_the_run_pauses_at_the_gate_and_nothing_downstream_has_executed():
    """Point 9: the gate is BEFORE the consequential step, and the pause is observable."""
    belt = StubToolbelt()
    state, app, config = run(belt)
    snapshot = app.get_state(config)

    assert snapshot.next == ("human_gate",), f"paused at {snapshot.next}, not the gate"
    assert state["decision"] is None, "the post-gate node ran before approval"
    assert state["approved"] is None

    interrupts = [i for task in snapshot.tasks for i in task.interrupts]
    assert len(interrupts) == 1
    payload = interrupts[0].value
    assert "report" in payload and "verdict" in payload
    assert payload["verdict"] == state["findings"].verdict.value, (
        "the gate must show the verdict it is actually gating"
    )


def test_a_halted_run_never_reaches_the_gate():
    """There is nothing to approve. A gate on an empty finding set is a prompt to rubber-stamp."""
    belt = StubToolbelt(pods=pod_list(outcome=PodListOutcome.FORBIDDEN))
    _, app, config = run(belt)
    snapshot = app.get_state(config)
    assert snapshot.next == (), f"a halted run stopped at {snapshot.next} instead of finishing"
    assert snapshot.values["approved"] is None


def test_a_malformed_namespace_is_refused_without_any_cluster_call():
    """Bounds before I/O, at the graph level -- the reason this whole file needs no credentials."""
    belt = StubToolbelt()
    state, _, _ = run(belt, namespace="   ")
    assert belt.call_names == [], "a bounds refusal made a cluster call"
    assert "No namespace was given" in state["halted"]
    assert "no cluster call to retry" in state["halted"], (
        "the refusal must tell the caller not to retry -- there is nothing to retry"
    )


def test_the_trace_records_every_hop_in_both_directions():
    """Point 10, observability. A five-node pipeline that is wrong needs to say which node saw what."""
    state, _, _ = run(StubToolbelt())
    trace = "\n".join(state["trace"])
    for expected in ("intake:", "resolve_target ->", "get_pod_logs(", "describe_pod(",
                     "top_pods(", "diagnose:", "present_findings:"):
        assert expected in trace, f"{expected!r} missing from the trace:\n{trace}"
    assert "supports_health_conclusion=" in trace, (
        "the log hop must record the derived property, not just the outcome -- it is what the "
        "verdict actually turns on"
    )


# --------------------------------------------------------------------------------------------
# The stub is not allowed to be a fiction
# --------------------------------------------------------------------------------------------


def test_the_stub_satisfies_the_same_protocol_as_the_real_belt():
    """Both belts against `Toolbelt`, and an honest statement of what that proves.

    `runtime_checkable` Protocol `isinstance` checks METHOD NAMES ONLY -- not signatures, not
    return types. So this catches a renamed or missing method and nothing else, which is why the
    argument names are compared separately below and why `test_toolbelt_equivalence.py` exists.
    """
    import inspect

    assert isinstance(StubToolbelt(), Toolbelt)

    for name in ("get_pods", "describe_pod", "get_pod_logs", "top_pods"):
        protocol_params = list(inspect.signature(getattr(Toolbelt, name)).parameters)
        stub_params = list(inspect.signature(getattr(StubToolbelt(), name)).parameters)
        local_params = list(inspect.signature(getattr(LocalToolbelt, name)).parameters)
        assert stub_params == protocol_params[1:], f"{name}: stub signature diverged"
        assert local_params == protocol_params, f"{name}: LocalToolbelt signature diverged"
