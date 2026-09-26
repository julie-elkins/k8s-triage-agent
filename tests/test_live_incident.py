"""Phase 4: the planted incident, driven end to end against a real cluster.

Everything here needs `crashloop-pod` from `deploy/fixtures.yaml` -- a container that exits 1 on a
bad `DATABASE_URL`, which is the cheapest genuine `CrashLoopBackOff`. Two measurements from that pod
shape every test in this file, and both are in the fixture header at more length:

  * its `phase` reads **Running** the whole time, so the most obvious field to branch on says the
    workload is fine;
  * its `container_states` **flickers** between `CrashLoopBackOff` (while the kubelet sits out the
    backoff) and `Error` (the moment after each restart). `Error` is not in
    `BROKEN_WAITING_REASONS`, so at a randomly sampled instant the only positive evidence may be the
    restart count.

The second one is why `test_the_verdict_survives_both_sides_of_the_flicker` exists and why nothing
here asserts a single headline string. A test that demanded `CrashLoopBackOff` from one unretried
sample would pass most of the time and fail for no reason the rest, which is worse than either.

THE TWO REGRESSION TESTS IN HERE FOUND REAL DEFECTS, both in code phase 3 shipped green:
`test_a_healthy_pod_can_actually_reach_no_problem_found` (the verdict was unreachable against any
real pod) and `test_a_target_the_metrics_read_missed_is_named_as_unmeasured`. Neither was findable
with a stub, because a stub supplies the shape its author already believed -- see `make_diagnose`.
"""

from __future__ import annotations

import time

import pytest
from langgraph.types import Command

from k8s_triage import tools
from k8s_triage.checkpointing import memory_checkpointer
from k8s_triage.contracts import HealthVerdict
from k8s_triage.graph import (
    BROKEN_WAITING_REASONS,
    _EVENTS_IN_REPORT,
    _events_for_report,
    compile_graph,
    initial_state,
    make_diagnose,
)
from k8s_triage.toolbelt import LocalToolbelt

from .conftest import NAMESPACE

pytestmark = pytest.mark.live

INCIDENT_POD = "crashloop-pod"
UNPULLABLE_POD = "never-starts"
HEALTHY_PODS = ("quiet-pod", "chatty-pod")

# The labelled corpus. Small enough to state its own limits -- see the baseline test.
CORPUS: tuple[tuple[str, HealthVerdict], ...] = (
    (INCIDENT_POD, HealthVerdict.BROKEN),
    (UNPULLABLE_POD, HealthVerdict.BROKEN),
    ("quiet-pod", HealthVerdict.NO_PROBLEM_FOUND),
    ("chatty-pod", HealthVerdict.NO_PROBLEM_FOUND),
)


def _run_to_gate(cluster, pod: str):
    """Drive the graph to the approval gate and return (app, config, paused state).

    Stops at the gate rather than resuming, because everything except the decision itself is already
    decided by then -- and because a test that resumed would be asserting on state the gate node's
    replay touches. See gotcha 8.
    """
    app = compile_graph(LocalToolbelt(cluster), memory_checkpointer())
    config = {"configurable": {"thread_id": f"live-{pod}-{time.monotonic_ns()}"}}
    paused = app.invoke(initial_state(f"triage {pod}", NAMESPACE, pod), config)
    return app, config, paused


def test_the_planted_incident_runs_the_whole_graph_and_lands_on_broken(cluster, fixtures_applied):
    """The milestone: one real incident, the whole graph, a verdict, and a gate that pauses.

    Asserts the CAUSE reached the report, not just the verdict. A BROKEN verdict on a crash-looping
    pod is nearly free -- the restart count alone gets there -- so the load-bearing assertion is
    that the log line naming the bad config value survived the fan-in into the rendered report.
    """
    app, config, paused = _run_to_gate(cluster, INCIDENT_POD)

    findings = paused["findings"]
    assert findings.verdict is HealthVerdict.BROKEN, (
        f"a pod restarting on a fatal config error read as {findings.verdict.value}. "
        f"headline={findings.headline!r}"
    )
    assert findings.target_pod == INCIDENT_POD

    report = paused["report"]
    assert "DATABASE_URL" in report, (
        "the log line naming the actual cause did not reach the report. The verdict alone is not "
        f"the deliverable. report={report!r}"
    )
    # NOT `"BackOff" in report` -- that passes on the verdict headline's own `CrashLoopBackOff` and
    # would have reported success while the event was being dropped, which is what happened.
    assert "Warning BackOff" in report, (
        "the Warning event explaining the restarts did not reach the report. The three most recent "
        "events on this pod are the current restart's Normals, so a recency window drops it -- see "
        f"_events_for_report. report={report!r}"
    )
    assert "events (3 of " in report, (
        "the event list is shown without saying how many events there were, so a reader takes the "
        f"sample for the history. report={report!r}"
    )
    # Same property one layer over: the log lines shown must carry their own denominator, AND on a
    # log this short every line must actually be shown. The numerator is asserted as well as the
    # denominator, and that is not belt-and-braces -- MEASURED while mutation-testing this phase,
    # `tail = lines[-1:]` (the original defect D) SURVIVED a version of this test that asserted only
    # `"of 2 line(s)"`: the denominator is computed from `lines`, so it stays correct while the
    # report shows one line of two, and the `DATABASE_URL` assertion above then passes or fails on
    # which stream flushed last. A coin-flip kill is not a kill.
    assert "last 2 of 2 line(s)" in report, (
        "the log excerpt does not show both lines with their count. This pod writes exactly two "
        f"lines, one per stream, so a report showing fewer is dropping one. report={report!r}"
    )
    assert "starting checkout-api" in report, (
        "the stdout line is missing, so the report is rendering one stream and not the log. Which "
        f"of the two lines lands last is not fixed, so this is the half that hides. report={report!r}"
    )

    # The gate must have paused BEFORE anything below it ran, and it must be the only pause.
    interrupts = paused.get("__interrupt__") or ()
    assert len(interrupts) == 1, f"expected exactly one pause at the gate, got {len(interrupts)}"
    assert paused.get("decision") is None, "act_on_decision ran before the gate was answered"

    final = app.invoke(Command(resume=False), config)
    assert "DECLINED" in final["decision"]
    assert final["approved"] is False


def test_the_verdict_survives_both_sides_of_the_flicker(cluster, fixtures_applied):
    """BROKEN must not depend on WHICH side of the container-state flicker the run sampled.

    Takes the real pod list, then re-runs the join against the same data with the waiting reason
    replaced by the `Error` form the kubelet reports between restarts. Both must be BROKEN: one via
    `BROKEN_WAITING_REASONS`, one via the restart count. This is the test that makes the
    restart-count branch load-bearing rather than belt-and-braces -- delete that branch and this
    fails, while a single-sample test would keep passing whenever the sample was lucky.
    """
    belt = LocalToolbelt(cluster)
    pods = belt.get_pods(NAMESPACE)
    summary = next((p for p in pods.pods if p.name == INCIDENT_POD), None)
    assert summary is not None, f"{INCIDENT_POD} is not in the pod list"
    assert summary.restarts > 0, (
        f"{INCIDENT_POD} has {summary.restarts} restarts, so it is not crash-looping yet. "
        "It needs ~30s after the apply."
    )

    diagnose = make_diagnose()
    for label, states in (
        ("waiting side", {c: "CrashLoopBackOff" for c in summary.container_states}),
        ("terminated side", {c: "Error" for c in summary.container_states}),
    ):
        forced = pods.model_copy(
            update={"pods": [summary.model_copy(update={"container_states": states})]}
        )
        findings = diagnose(
            {
                "namespace": NAMESPACE,
                "target_pod": INCIDENT_POD,
                "pods": forced,
                "description": None,
                "logs": None,
                "metrics": None,
                "sections_unavailable": {},
            }
        )["findings"]
        assert findings.verdict is HealthVerdict.BROKEN, (
            f"on the {label} of the flicker the verdict was {findings.verdict.value}. A pod that "
            f"has restarted {summary.restarts} times is broken on either side; only the REASON "
            f"differs. headline={findings.headline!r}"
        )


def test_the_warning_event_is_never_the_one_the_report_drops(cluster, fixtures_applied):
    """REGRESSION for the third defect, checked against the pod's REAL event list.

    The report holds three events and this pod has five, so something is always dropped. What must
    never be dropped is the `Warning`, and the naive `events[-3:]` dropped exactly that: the three
    most recent events on a crash-looping pod are the current restart's Normal Pulled/Created/Started.

    Whether the naive version WOULD have dropped it on this particular sample is not asserted, only
    printed -- the tool sorts by `lastTimestamp` and the kubelet keeps updating the BackOff event's,
    so its position moves between samples. Asserting on that would be the flake the whole file is
    written to avoid. The property asserted is the one that holds on every sample: warnings first.
    """
    belt = LocalToolbelt(cluster)
    description = belt.describe_pod(INCIDENT_POD, NAMESPACE)
    warnings = [e for e in description.events if e.startswith("Warning")]
    assert warnings, (
        f"{INCIDENT_POD} has no Warning event, so this test cannot check anything. Events: "
        f"{description.events}"
    )
    assert len(description.events) > _EVENTS_IN_REPORT, (
        "the pod has no more events than the report shows, so nothing is being dropped and this "
        "test is not exercising the selection at all."
    )

    shown, warnings_omitted = _events_for_report(description.events)
    assert warnings_omitted == 0
    for warning in warnings:
        assert warning in shown, f"a Warning event was dropped from the report: {warning!r}"
    assert len(shown) == _EVENTS_IN_REPORT
    assert shown == [e for e in description.events if e in shown], "event order was not preserved"

    naive = description.events[-_EVENTS_IN_REPORT:]
    print(
        f"\n    on this sample the naive events[-3:] would have "
        f"{'DROPPED' if any(w not in naive for w in warnings) else 'kept'} the Warning"
    )


def test_a_pod_with_more_events_than_the_tool_carries_says_it_is_only_a_tail(
    cluster, fixtures_applied, monkeypatch
):
    """`describe_pod` returns the 20 most recent events. Exceeding that must change the OUTCOME.

    A tail that passes for a complete read is this project's own failure with the subject changed:
    the caller is shown twenty events and cannot tell them from all the events there were, and on a
    pod with a long history the dropped ones are the earliest -- nearest the cause.

    The cap is lowered rather than mocked, because waiting for a pod to accumulate 21 events is slow
    and the arrival time is not under the test's control. Everything else is real: a real API server,
    a real event list, and the real join reading it. No fake cluster appears anywhere in this repo on
    purpose -- a mock decides in advance what the thing it replaces returns, which is the mistake
    this whole file exists downstream of.
    """
    monkeypatch.setattr(tools, "_EVENT_TAIL", 2)
    belt = LocalToolbelt(cluster)
    description = belt.describe_pod(INCIDENT_POD, NAMESPACE)

    assert len(description.events) == 2
    assert description.events_outcome == "events_read_tail_only", (
        f"the event list was truncated and still reported {description.events_outcome!r}, which a "
        f"caller reads as the whole history."
    )
    assert any("EARLIEST" in w for w in description.diagnostics.warnings), (
        f"the truncation warning does not say WHICH end was dropped: "
        f"{description.diagnostics.warnings}"
    )

    findings = make_diagnose()(
        {
            "namespace": NAMESPACE,
            "target_pod": INCIDENT_POD,
            "pods": None,
            "description": description,
            "logs": None,
            "metrics": None,
            "sections_unavailable": {},
        }
    )["findings"]
    assert any("itself already a tail" in w for w in findings.withheld), (
        f"the join read a truncated event list as a complete one: {findings.withheld}"
    )


def test_the_kubelet_reason_strings_are_ones_this_build_recognises(cluster, fixtures_applied):
    """`BROKEN_WAITING_REASONS` is a hand-written frozenset. Check it against a real kubelet.

    The whole set cannot be exercised by two pods, and pretending otherwise would be the sort of
    coverage claim this project is about. What IS checked: the two reasons these fixtures genuinely
    produce are both in the set, spelled the way the API spells them. A typo or a renamed reason
    would otherwise sit there looking authoritative and matching nothing.

    `never-starts` is sampled directly because `ImagePullBackOff` is stable. `crashloop-pod` is
    polled, because of the flicker.
    """
    belt = LocalToolbelt(cluster)

    pods = belt.get_pods(NAMESPACE)
    unpullable = next((p for p in pods.pods if p.name == UNPULLABLE_POD), None)
    assert unpullable is not None
    observed = set(unpullable.container_states.values())
    assert observed & BROKEN_WAITING_REASONS, (
        f"{UNPULLABLE_POD} reports {observed}, none of which is in BROKEN_WAITING_REASONS "
        f"({sorted(BROKEN_WAITING_REASONS)}). Either the fixture is pullable now or the set is "
        f"stale."
    )

    deadline = time.monotonic() + 60
    seen: set[str] = set()
    while time.monotonic() < deadline:
        crashing = next(
            (p for p in belt.get_pods(NAMESPACE).pods if p.name == INCIDENT_POD), None
        )
        assert crashing is not None
        seen |= set(crashing.container_states.values())
        if seen & BROKEN_WAITING_REASONS:
            break
        time.sleep(5)

    assert seen & BROKEN_WAITING_REASONS, (
        f"in 60s of polling, {INCIDENT_POD} never reported a state in BROKEN_WAITING_REASONS -- "
        f"only {sorted(seen)}. The backoff reason is observable for most of any 60s window once the "
        f"pod has been restarting for a minute, so this means the reason string changed."
    )


def test_a_healthy_pod_can_actually_reach_no_problem_found(cluster, fixtures_applied):
    """REGRESSION, and the defect this found was the worst one in the build.

    `NO_PROBLEM_FOUND` was UNREACHABLE against any real pod: `describe_pod` reports a field it read
    and found unset in `fields_unavailable`, `diagnose` withheld on every entry there, and two
    optional fields are unset on every plain pod -- so `withheld` was never empty and a healthy pod
    reported CANNOT_SAY. Every phase-3 test passed throughout, because the stub belt returns an
    empty `fields_unavailable`.

    Worth being precise about why that mattered, since "it hedged" sounds like the safe direction:
    a hedge that fires unconditionally carries no information. Once every pod is CANNOT_SAY the
    caller learns nothing from the verdict and starts reading past it, which is this project's own
    failure arrived at from the other side.
    """
    for pod in HEALTHY_PODS:
        _app, _config, paused = _run_to_gate(cluster, pod)
        findings = paused["findings"]
        assert findings.verdict is HealthVerdict.NO_PROBLEM_FOUND, (
            f"{pod} is healthy and every check is available, but the verdict was "
            f"{findings.verdict.value}. withheld={findings.withheld} "
            f"sections_unavailable={findings.sections_unavailable}. If the withholding names "
            f"resource pressure, the pod is younger than the metrics scrape interval: run "
            f"`kubectl top pods` until it appears, then re-run. If it names a field that was read "
            f"and found unset, this is the original defect back."
        )
        assert findings.withheld == [], f"{pod}: {findings.withheld}"
        assert findings.may_claim_healthy


def test_a_target_the_metrics_read_missed_is_named_as_unmeasured(cluster, fixtures_applied):
    """REGRESSION for the second defect: metrics returned, target absent, nothing said.

    metrics-server does not measure a container that is not currently up, so the namespace read
    succeeds, lists the healthy pods, and says nothing about the crash-looping one. The report used
    to present that as `top_pods: metrics_returned` beside a usage list -- which a reader takes as
    resource pressure having been considered for the pod they asked about.

    Also pins that the withholding does NOT downgrade the verdict: positive evidence stands on its
    own, and a build that hedged BROKEN because one section was thin would be unusable.
    """
    _app, _config, paused = _run_to_gate(cluster, INCIDENT_POD)
    findings = paused["findings"]

    metrics = paused["metrics"]
    assert metrics is not None and metrics.supports_resource_health_conclusion, (
        "this test needs a metrics read that SUCCEEDED but did not include the target; "
        f"outcome={metrics.outcome.value if metrics else None}"
    )
    assert INCIDENT_POD not in {u.name for u in metrics.usage}, (
        f"{INCIDENT_POD} was measured after all, so this test is not exercising the gap. "
        "Something changed about how metrics-server treats restarting containers."
    )

    assert any(INCIDENT_POD in w and "unmeasured" in w for w in findings.withheld), (
        f"the metrics read did not cover {INCIDENT_POD} and the report did not say so. "
        f"withheld={findings.withheld}"
    )
    assert findings.verdict is HealthVerdict.BROKEN, (
        "an incomplete metrics section downgraded a verdict that rests on positive evidence"
    )
    assert not findings.may_claim_healthy


def test_the_agent_beats_the_trivial_baseline_on_a_corpus_that_can_separate_them(
    cluster, fixtures_applied, capsys
):
    """A verdict with no floor is not a result. So: four labelled pods, and a baseline to beat.

    The baseline is `always answer BROKEN`, the trivial policy a demo of one incident cannot be
    distinguished from. It scores 2 of 4 here by construction, because the corpus deliberately holds
    both classes -- a corpus of only broken pods would let the baseline score 100%, and that is the
    version of this test worth refusing to write.

    WHAT THIS DOES NOT ESTABLISH, stated because four cases invite exactly the wrong reading: it is
    not an accuracy figure, and no percentage is computed from it anywhere. Four cases cannot bound
    accuracy -- the interval around 4/4 is far too wide to separate a competent agent from a lucky
    one. What four cases CAN do is falsify "the trivial baseline is as good as this", in both
    directions at once: always-BROKEN is wrong on the two healthy pods, and always-healthy would be
    wrong on the two broken ones. That is a floor, not a score.
    """
    results: list[tuple[str, HealthVerdict, HealthVerdict]] = []
    for pod, expected in CORPUS:
        _app, _config, paused = _run_to_gate(cluster, pod)
        results.append((pod, expected, paused["findings"].verdict))

    labels = {expected for _, expected, _ in results}
    assert len(labels) > 1, (
        f"the corpus holds only {labels}, so a one-answer baseline could score 100% and the "
        f"comparison below would prove nothing. Add a case of the missing class."
    )

    agent_right = [p for p, exp, got in results if got is exp]
    baseline_right = [p for p, exp, _ in results if exp is HealthVerdict.BROKEN]

    lines = [
        "",
        "  pod              expected             agent                always-BROKEN baseline",
        "  " + "-" * 86,
    ]
    for pod, expected, got in results:
        base = "right" if expected is HealthVerdict.BROKEN else "WRONG"
        lines.append(
            f"  {pod:<16} {expected.value:<20} {got.value:<20} {base}"
            + ("" if got is expected else "   <-- AGENT WRONG")
        )
    lines += [
        "  " + "-" * 86,
        f"  agent {len(agent_right)}/{len(results)}   baseline {len(baseline_right)}/{len(results)}"
        "   (counts, not an accuracy figure -- see the docstring)",
        "",
    ]
    with capsys.disabled():
        print("\n".join(lines))

    assert len(agent_right) == len(results), (
        "the agent missed a labelled case: "
        + ", ".join(
            f"{p} expected {exp.value} got {got.value}" for p, exp, got in results if got is not exp
        )
    )
    assert len(baseline_right) < len(results), "the baseline scored perfectly; the corpus is broken"


# The CLI's own tests, including that `server.py` cannot reach it, live in tests/test_cli.py: none of
# them needs a cluster, and a credential-free test parked in a live-marked file skips for the whole
# time it takes anyone to notice.
