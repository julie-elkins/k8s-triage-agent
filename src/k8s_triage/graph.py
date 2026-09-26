"""The graph. Deliberately the least interesting file in the repository.

Novelty in a framework layer costs recognition: a reviewer who knows LangGraph should be able to
read this in one pass and spend their attention on `contracts.py`, which is where the actual claim
lives. So everything here is the documented shape -- `StateGraph`, a `TypedDict` state with
reducers on the fan-in keys, `add_conditional_edges` for the halt, `interrupt()` for the gate,
`InMemorySaver`/`SqliteSaver` for the checkpoint. Where a choice was between idiomatic and clever,
it went to idiomatic.

ONE CORRECTION TO THE DRAWN DIAGRAM, because implementing it literally would have been wrong. The
plan fans out all FOUR tools in parallel off `resolve_target`. They cannot be peers:
`describe_pod` and `get_pod_logs` both take a POD NAME, and `get_pods` is the only tool that
reports which pod names exist. A four-way fan-out would let a branch describe a pod before
anything had established it was real -- and a guessed-but-resolving pod name is this project's
loudest documented trap, because the reply looks entirely successful. The diagram had fanned out
the TOOL INVENTORY rather than the dependency graph. So `get_pods` IS `resolve_target`, the
fan-out is three-way, and the upstream-stops / lateral-continues split is unchanged.

`top_pods` is namespace-scoped and could in principle run beside `resolve_target` rather than
after it. It stays in the fan-out: if the namespace turns out to be a typo, a measurement of it is
not a partial result worth keeping, and hoisting it would put a cluster read upstream of the check
that decides whether reading the cluster makes sense.
"""

from __future__ import annotations

import logging
import operator
from typing import Annotated, Any, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt

from .contracts import (
    DescribeOutcome,
    Diagnostics,
    Findings,
    HealthVerdict,
    LogReadOutcome,
    MetricsOutcome,
    PodListOutcome,
    PodListResult,
    PodSummary,
)
from .toolbelt import Toolbelt

log = logging.getLogger(__name__)

SECTIONS = ("description", "logs", "metrics")
"""The fan-out branches, by the state key each one writes.

Named once so `diagnose` can iterate rather than mention each branch, which is the difference
between a join that reports a missing section and one that reports the sections its author
remembered. Adding a fourth branch without adding it here is caught by a test.
"""

BROKEN_WAITING_REASONS = frozenset(
    {
        "CrashLoopBackOff",
        "ImagePullBackOff",
        "ErrImagePull",
        "CreateContainerConfigError",
        "CreateContainerError",
        "InvalidImageName",
        "RunContainerError",
    }
)
"""Container waiting reasons that are positive evidence of a fault.

BASIS: design decision, not a measurement -- these are the `reason` strings kubelet sets that a
human on-call treats as "this will not start on its own". `ContainerCreating` and `PodInitializing`
are deliberately ABSENT: they are transient and indistinguishable from a young pod, so treating
them as faults would manufacture a BROKEN verdict on a healthy deploy. The cost of that asymmetry
is that a pod stuck in `ContainerCreating` forever reads as CANNOT_SAY rather than BROKEN, which is
the right way round -- it names an unresolved state instead of guessing at its cause.
"""


def _merge_reasons(left: dict[str, str], right: dict[str, str]) -> dict[str, str]:
    """Reducer for `sections_unavailable`, which THREE parallel nodes may write.

    A state key written by more than one node in a single superstep needs a reducer; without one
    LangGraph raises `InvalidUpdateError` rather than silently keeping the last write, which is the
    good failure. `dict |` is enough because the keys are section names and each branch owns
    exactly one, so two branches can never disagree about the same key.
    """
    return {**left, **right}


class TriageState(TypedDict, total=False):
    """Typed state IS the worker contract -- point 3 of the orchestration standard, with teeth.

    The values are the Pydantic models from `contracts.py`, not dicts flattened out of them. That
    is the whole reason `checkpointing.py` exists: the models carry the derived properties
    (`supports_health_conclusion` and friends), a checkpoint round-trip can silently return plain
    dicts instead, and `diagnose` reading a dict would have to re-implement the property it was
    handed. See that module's docstring for the measurement.

    `total=False` because nodes return PARTIAL updates, which is how LangGraph state works -- a
    node returns only the keys it wrote.
    """

    # --- intake: the run's inputs, after bounds checking and before any I/O ---
    incident: str
    namespace: str
    pod_hint: str | None

    # --- resolve_target: upstream, and the only node that may halt the run ---
    pods: PodListResult | None
    target_pod: str | None
    halted: str | None

    # --- the fan-out: one key each, so these three need no reducer ---
    description: Any
    logs: Any
    metrics: Any

    # --- written by several nodes in one superstep, so these two DO need reducers ---
    sections_unavailable: Annotated[dict[str, str], _merge_reasons]
    trace: Annotated[list[str], operator.add]

    # --- the join, the report, and the gate ---
    findings: Findings | None
    report: str | None
    approved: bool | None
    decision: str | None


def _diagnostics(what_it_does_not_show: str) -> Diagnostics:
    """`read_at` is left to the model's own `default_factory` rather than passed in here.

    Two clocks for one field is how a timestamp drifts from the thing it timestamps, and it would
    also import a private helper across modules to duplicate behaviour the field already has.
    """
    return Diagnostics(
        source="k8s-triage graph",
        what_it_does_not_show=what_it_does_not_show,
    )


def _suspicion(pod: PodSummary) -> tuple[int, int, int]:
    """Rank a pod for triage. Deterministic, because point 8 requires idempotent nodes.

    Sorting by anything with a tie-break on dict order or wall-clock would make `resolve_target`
    pick differently on a replay, and a checkpointed run that resumes onto a DIFFERENT target pod
    is not the same run however green the tests are.
    """
    broken = 1 if any(r in BROKEN_WAITING_REASONS for r in pod.container_states.values()) else 0
    not_running = 0 if pod.phase == "Running" else 1
    return (broken, not_running, pod.restarts)


# --------------------------------------------------------------------------------------------
# Nodes
# --------------------------------------------------------------------------------------------


def make_intake() -> Any:
    """Normalise the incident. THE ONLY NODE FORBIDDEN TO TOUCH THE CLUSTER.

    That restriction is the graph-level echo of "bounds checks run before any I/O", which is what
    lets the stdio protocol test refuse without credentials. Here it buys the same thing one layer
    up: a malformed namespace is rejected by a run that never opened a connection, so the refusal
    is reachable in a test with no cluster at all.
    """

    def intake(state: TriageState) -> dict[str, Any]:
        namespace = (state.get("namespace") or "").strip()
        hint = state.get("pod_hint")
        hint = hint.strip() if isinstance(hint, str) else None
        if not namespace:
            return {
                "namespace": namespace,
                "pod_hint": hint or None,
                "halted": "No namespace was given. Nothing was read; there is no cluster call to "
                "retry. Supply a namespace from the incident report.",
                "trace": ["intake: refused, no namespace (no cluster call made)"],
            }
        return {
            "namespace": namespace,
            "pod_hint": hint or None,
            "trace": [f"intake: namespace={namespace!r} pod_hint={hint!r}"],
        }

    return intake


def make_resolve_target(belt: Toolbelt) -> Any:
    """Call `get_pods` and decide whether the run may continue. UPSTREAM: failure STOPS.

    Five of the six halts here are not errors, and conflating them would lose the project's point:

    * FORBIDDEN and NAMESPACE_NOT_FOUND -- `is_empty_because_we_could_not_look`. We learned nothing.
    * NAMESPACE_EMPTY_OR_ABSENT -- we looked, the API answered, and the answer is uninterpretable
      because a cluster-scoped Namespace read is outside this agent's Role. The halt text names the
      missing permission, because the reason the question is open is a fact about the tool.
    * NAMESPACE_EMPTY (confirmed) -- a CORRECT and complete answer. The namespace exists and holds
      no pods. Reporting this as a failure would be the mirror-image mistake to reporting an
      unreadable log as health.
    * a `pod_hint` that does not appear in the list -- halt, and name the pods that DO exist. Do
      NOT substitute a similar name. A plausible guess that resolves returns a genuine record
      belonging to something else and the reply looks entirely successful, so near-miss matching is
      the single most dangerous convenience this node could offer.
    """

    def resolve_target(state: TriageState) -> dict[str, Any]:
        namespace = state["namespace"]
        result = belt.get_pods(namespace)
        trace = [f"resolve_target -> get_pods(namespace={namespace!r}) -> {result.outcome.value}"]
        update: dict[str, Any] = {"pods": result, "trace": trace}

        if result.is_empty_because_we_could_not_look:
            update["halted"] = (
                f"Cannot establish which pods exist in {namespace!r}: get_pods returned "
                f"{result.outcome.value}. Every remaining step needs a pod name, so nothing below "
                f"was attempted and no part of this report describes the workload."
            )
            return update

        if result.outcome is PodListOutcome.NAMESPACE_EMPTY_OR_ABSENT:
            update["halted"] = (
                f"Found no pods in {namespace!r}, and could not determine whether that namespace "
                f"exists. A pod list returns 200 and an empty list for a missing namespace exactly "
                f"as it does for an empty one; separating them needs a cluster-scoped Namespace "
                f"read, which this agent's Role does not permit. Check the namespace spelling in "
                f"the incident report, or grant `get namespaces` to see this answered."
            )
            return update

        if result.outcome is PodListOutcome.NAMESPACE_EMPTY:
            update["halted"] = (
                f"The namespace {namespace!r} exists -- confirmed by reading it -- and holds no "
                f"pods. This is a complete answer, not a failed check: there is no workload here "
                f"to triage."
            )
            return update

        hint = state.get("pod_hint")
        names = [p.name for p in result.pods]
        if hint and hint not in names:
            update["halted"] = (
                f"The incident named pod {hint!r}, which does not exist in {namespace!r}. Pods "
                f"that do exist: {', '.join(sorted(names))}. Deliberately not substituting the "
                f"closest match -- a pod name that resolves to the wrong pod produces a report "
                f"that looks entirely successful."
            )
            return update

        target = hint or max(result.pods, key=_suspicion).name
        update["target_pod"] = target
        trace.append(
            f"resolve_target: target={target!r} "
            f"({'named in the incident' if hint else 'most suspicious of ' + str(len(names))})"
        )
        return update

    return resolve_target


def make_read_description(belt: Toolbelt) -> Any:
    """Fan-out branch. LATERAL: failure names this section unavailable and the run continues."""

    def read_description(state: TriageState) -> dict[str, Any]:
        pod, namespace = state["target_pod"], state["namespace"]
        try:
            result = belt.describe_pod(pod, namespace)
        except Exception as exc:  # noqa: BLE001 -- see _lateral_failure
            return _lateral_failure("description", exc)
        return {
            "description": result,
            "trace": [f"describe_pod({pod!r}) -> {result.outcome.value}"],
        }

    return read_description


def make_read_logs(belt: Toolbelt) -> Any:
    """Fan-out branch. The one whose four look-alike empty results the project exists for."""

    def read_logs(state: TriageState) -> dict[str, Any]:
        pod, namespace = state["target_pod"], state["namespace"]
        try:
            result = belt.get_pod_logs(pod, namespace)
        except Exception as exc:  # noqa: BLE001
            return _lateral_failure("logs", exc)
        return {
            "logs": result,
            "trace": [
                f"get_pod_logs({pod!r}) -> {result.outcome.value} "
                f"(supports_health_conclusion={result.supports_health_conclusion})"
            ],
        }

    return read_logs


def make_read_metrics(belt: Toolbelt) -> Any:
    """Fan-out branch. Absent metrics-server is the COMMON case on a fresh cluster, not an edge."""

    def read_metrics(state: TriageState) -> dict[str, Any]:
        namespace = state["namespace"]
        try:
            result = belt.top_pods(namespace)
        except Exception as exc:  # noqa: BLE001
            return _lateral_failure("metrics", exc)
        return {
            "metrics": result,
            "trace": [f"top_pods({namespace!r}) -> {result.outcome.value}"],
        }

    return read_metrics


def _lateral_failure(section: str, exc: Exception) -> dict[str, Any]:
    """A branch that raised. Point 11: keep the other branches' value, name this one by section.

    The bare `except Exception` is deliberate and is the one place in this package that catches
    broadly. Its justification is positional rather than general: a lateral branch that raises must
    not take the run down, and a narrower clause would let an unanticipated exception type do
    exactly that. What it must NOT do is swallow the failure, so the section is recorded by name
    and `diagnose` withholds its conclusions -- the section is never defaulted to a clean result.
    The exception type is included because "an exception" and "a 500 from the API server" send a
    reader to different places.
    """
    log.warning("section %s failed: %s", section, exc, exc_info=True)
    return {
        "sections_unavailable": {section: f"{type(exc).__name__}: {exc}"},
        "trace": [f"{section}: FAILED ({type(exc).__name__}) -- section marked unavailable"],
    }


def make_diagnose() -> Any:
    """THE JOIN, and the only node that is allowed to reach a conclusion.

    Its whole job is to not overclaim. The rule it enforces, which is the acceptance test of the
    entire build: `NO_PROBLEM_FOUND` is reachable only when every evidence source that could have
    revealed a fault both RAN and was interpretable. A refused log read, a container that never
    started, an absent metrics-server or a crashed branch each append to `withheld` and force
    `CANNOT_SAY`.

    Note that BROKEN is decided on POSITIVE evidence only -- a waiting reason in
    `BROKEN_WAITING_REASONS`, or a non-zero restart count. It is never inferred from a missing
    check, because "I could not read the log" is not evidence of a fault any more than it is
    evidence of health.
    """

    def diagnose(state: TriageState) -> dict[str, Any]:
        pods: PodListResult | None = state.get("pods")
        target = state.get("target_pod")
        namespace = state["namespace"]
        unavailable = dict(state.get("sections_unavailable") or {})
        evidence: list[str] = []
        withheld: list[str] = []

        for section in SECTIONS:
            if state.get(section) is None and section not in unavailable:
                unavailable[section] = (
                    "the branch produced no result and did not report a failure -- treat as "
                    "unchecked, not as clean"
                )

        # --- the pod list, which resolve_target already proved usable to get here ---
        if pods is not None and pods.pods:
            summary = next((p for p in pods.pods if p.name == target), None)
            if summary is not None:
                evidence.append(
                    f"get_pods: {summary.name} phase={summary.phase} ready={summary.ready} "
                    f"restarts={summary.restarts} containers={summary.container_states}"
                )

        broken_reasons = _broken_reasons(pods, target)
        if broken_reasons:
            evidence.append(
                "get_pods: container waiting reason(s) "
                + ", ".join(sorted(broken_reasons))
                + " -- positive evidence of a fault"
            )

        # --- logs ---
        logs = state.get("logs")
        if logs is not None:
            if logs.supports_health_conclusion:
                shown = logs.text.strip()
                evidence.append(
                    f"get_pod_logs: {logs.outcome.value}, {logs.bytes_returned} bytes"
                    + (f", last line {shown.splitlines()[-1]!r}" if shown else ", no output")
                )
                if logs.truncated:
                    withheld.append(
                        f"Whether anything earlier in the log matters: it was truncated at "
                        f"{logs.truncated_at_bytes} bytes, so the beginning was not read."
                    )
            else:
                withheld.append(
                    f"Whether the container is healthy: get_pod_logs returned "
                    f"{logs.outcome.value}, which cannot support a health conclusion. "
                    + (
                        "There is no log stream to be clean -- the container never started."
                        if logs.outcome is LogReadOutcome.CONTAINER_NEVER_STARTED
                        else "The log may contain the answer; it was not read."
                    )
                )

        # --- description ---
        description = state.get("description")
        if description is not None:
            if description.outcome is DescribeOutcome.DESCRIBED:
                if description.events:
                    evidence.append(
                        "describe_pod events: " + " | ".join(description.events[-3:])
                    )
                elif description.events_outcome != "events_read":
                    withheld.append(
                        f"Whether the pod's events explain the state: events_outcome is "
                        f"{description.events_outcome!r}, so an empty event list here is not "
                        f"evidence there were no events."
                    )
                for field, why in description.fields_unavailable.items():
                    withheld.append(f"Anything depending on {field}: {why}")
            else:
                withheld.append(
                    f"Anything from the pod's own spec and events: describe_pod returned "
                    f"{description.outcome.value}."
                )

        # --- metrics ---
        metrics = state.get("metrics")
        if metrics is not None:
            if metrics.supports_resource_health_conclusion:
                evidence.append(
                    f"top_pods: {metrics.outcome.value}, "
                    + (
                        ", ".join(f"{u.name} cpu={u.cpu} mem={u.memory}" for u in metrics.usage)
                        or "no pods measured"
                    )
                )
            else:
                withheld.append(
                    f"Whether resource pressure is involved: top_pods returned "
                    f"{metrics.outcome.value}. Unmeasured usage and zero usage are the same empty "
                    f"list and opposite facts."
                )

        for section, why in unavailable.items():
            withheld.append(f"Everything the {section} branch would have shown: {why}")

        verdict, headline = _verdict(broken_reasons, pods, target, withheld, namespace)

        findings = Findings(
            verdict=verdict,
            headline=headline,
            namespace=namespace,
            target_pod=target,
            evidence=evidence,
            withheld=withheld,
            sections_unavailable=unavailable,
            diagnostics=_diagnostics(
                "Only the namespace given. No node, cluster-event, admission-controller or "
                "network-policy evidence was read, so a fault outside the pod's own state is out "
                "of this report's reach entirely."
            ),
        )
        return {
            "findings": findings,
            "trace": [
                f"diagnose: verdict={verdict.value} evidence={len(evidence)} "
                f"withheld={len(withheld)} unavailable={sorted(unavailable)}"
            ],
        }

    return diagnose


def _broken_reasons(pods: PodListResult | None, target: str | None) -> set[str]:
    if pods is None or target is None:
        return set()
    summary = next((p for p in pods.pods if p.name == target), None)
    if summary is None:
        return set()
    return {r for r in summary.container_states.values() if r in BROKEN_WAITING_REASONS}


def _verdict(
    broken_reasons: set[str],
    pods: PodListResult | None,
    target: str | None,
    withheld: list[str],
    namespace: str,
) -> tuple[HealthVerdict, str]:
    """Choose the verdict. The ORDER of these three branches is the contract.

    BROKEN is tested FIRST and does not consult `withheld`: positive evidence of a fault stands on
    its own, and downgrading a seen CrashLoopBackOff to CANNOT_SAY because the metrics branch was
    unavailable would be absurd. Only the ABSENCE of a fault needs complete evidence, which is why
    `NO_PROBLEM_FOUND` is guarded by `withheld` being empty and `BROKEN` is not.
    """
    summary = (
        next((p for p in (pods.pods if pods else []) if p.name == target), None)
        if target
        else None
    )
    if broken_reasons:
        return (
            HealthVerdict.BROKEN,
            f"{target} in {namespace} is not running: "
            + ", ".join(sorted(broken_reasons))
            + ".",
        )
    if summary is not None and summary.restarts > 0:
        return (
            HealthVerdict.BROKEN,
            f"{target} in {namespace} has restarted {summary.restarts} time(s); something is "
            f"killing the container.",
        )
    if withheld:
        return (
            HealthVerdict.CANNOT_SAY,
            f"Cannot say whether {target} in {namespace} is healthy: "
            f"{len(withheld)} check(s) could not support a conclusion.",
        )
    return (
        HealthVerdict.NO_PROBLEM_FOUND,
        f"No problem found with {target} in {namespace}. Every check ran and was interpretable.",
    )


def make_present_findings() -> Any:
    """Render the report. Reads state only -- no cluster access past this point in the graph.

    `withheld` is rendered as its own headed section rather than as a trailing caveat, because a
    caveat appended to a confident paragraph is read as boilerplate. A reader who stops after the
    verdict line must still have been told the verdict was hedged, which is why the count appears
    in the headline rather than only in the list.
    """

    def present_findings(state: TriageState) -> dict[str, Any]:
        halted = state.get("halted")
        if halted:
            report = "\n".join(["RUN HALTED BEFORE ANY DIAGNOSIS", "", halted])
            return {"report": report, "trace": ["present_findings: halted run rendered"]}

        findings: Findings = state["findings"]
        lines = [
            f"VERDICT: {findings.verdict.value.upper()}",
            findings.headline,
            "",
            f"Namespace: {findings.namespace}   Target pod: {findings.target_pod}",
            "",
            "WHAT WAS READ",
        ]
        lines += [f"  - {e}" for e in findings.evidence] or ["  (nothing)"]
        lines += ["", "WHAT THIS REPORT CANNOT TELL YOU"]
        lines += [f"  - {w}" for w in findings.withheld] or [
            "  (nothing -- every check ran and was interpretable)"
        ]
        if findings.sections_unavailable:
            lines += ["", "SECTIONS UNAVAILABLE"]
            lines += [f"  - {k}: {v}" for k, v in sorted(findings.sections_unavailable.items())]
        lines += ["", f"Out of scope for this tool: {findings.diagnostics.what_it_does_not_show}"]
        return {
            "report": "\n".join(lines),
            "trace": [f"present_findings: {len(lines)} lines"],
        }

    return present_findings


def make_human_gate() -> Any:
    """The approval gate. CONTAINS NOTHING BUT THE INTERRUPT, and that is a measured requirement.

    MEASURED 2026-09-26 against langgraph 1.2.12: when a run resumes with `Command(resume=...)`,
    nodes that completed before the interrupt are NOT re-executed -- but **the interrupted node
    itself runs again from its first line.** A counter incremented in a three-node graph read
    `['a', 'gate']` at the pause and `['a', 'gate', 'gate', 'after']` after the resume.

    So any work placed above `interrupt()` in this function happens TWICE, once per approval
    round-trip. With a read-only surface that is merely wasteful. The moment phase 5 adds a
    mutating tool it becomes a double-scale, and the bug would be invisible in a single-run test,
    which only ever executes the node once. That is point 8 -- idempotent nodes -- turning out to
    be load-bearing for the checkpointer rather than a tidiness rule: this node is trivially
    idempotent because it does nothing, and the remediation node below the gate is where the
    guarantee has to be argued rather than assumed.
    """

    def human_gate(state: TriageState) -> dict[str, Any]:
        decision = interrupt(
            {
                "question": "Approve remediation for this incident?",
                "verdict": state["findings"].verdict.value,
                "report": state["report"],
                "note": "Nothing below this gate can mutate the cluster in this phase.",
            }
        )
        approved = decision is True or (isinstance(decision, str) and decision.lower() == "approve")
        return {
            "approved": approved,
            "trace": [f"human_gate: resumed, approved={approved}"],
        }

    return human_gate


def make_act_on_decision() -> Any:
    """Where remediation WOULD go. There is no mutating tool, and that is the phase boundary.

    Kept as a real node rather than left out, so the gate has something below it to gate and the
    graph's shape is the shipped shape. When phase 5 puts a scaling tool here it goes behind a
    flag and behind a test asserting the flag is off on the published surface -- the gate existing
    is the precondition for that tool existing at all.
    """

    def act_on_decision(state: TriageState) -> dict[str, Any]:
        if state.get("approved"):
            decision = (
                "APPROVED -- no remediation was performed. This build has no mutating tool: the "
                "write path arrives only after the read path can prove what it failed to read."
            )
        else:
            decision = "DECLINED -- no action taken. The findings above stand as the deliverable."
        return {"decision": decision, "trace": [f"act_on_decision: {decision.split(' --')[0]}"]}

    return act_on_decision


# --------------------------------------------------------------------------------------------
# Wiring
# --------------------------------------------------------------------------------------------


def _after_intake(state: TriageState) -> str:
    return "present_findings" if state.get("halted") else "resolve_target"


def _after_resolve(state: TriageState) -> list[str] | str:
    """Either stop, or fan out. Returning a LIST is how LangGraph fans out from a router.

    The halted branch goes to `present_findings` rather than to `END`: a run that stopped still
    owes the caller a report saying why, and routing it straight to `END` would make a halt
    indistinguishable from a crash at the API boundary.
    """
    if state.get("halted"):
        return "present_findings"
    return ["read_description", "read_logs", "read_metrics"]


def _after_present(state: TriageState) -> str:
    """A halted run does not reach the gate. There is nothing to approve."""
    return END if state.get("halted") else "human_gate"


def build_graph(belt: Toolbelt) -> StateGraph:
    """The diagram, uncompiled. Separate from `compile` so a test can inspect the topology.

    The dependency graph is not a comment here -- `graph.get_graph()` on the compiled result
    returns it, so the acceptance test asserts the edges rather than trusting the drawing.
    """
    builder = StateGraph(TriageState)

    builder.add_node("intake", make_intake())
    builder.add_node("resolve_target", make_resolve_target(belt))
    builder.add_node("read_description", make_read_description(belt))
    builder.add_node("read_logs", make_read_logs(belt))
    builder.add_node("read_metrics", make_read_metrics(belt))
    builder.add_node("diagnose", make_diagnose())
    builder.add_node("present_findings", make_present_findings())
    builder.add_node("human_gate", make_human_gate())
    builder.add_node("act_on_decision", make_act_on_decision())

    builder.add_edge(START, "intake")
    builder.add_conditional_edges(
        "intake", _after_intake, ["resolve_target", "present_findings"]
    )
    builder.add_conditional_edges(
        "resolve_target",
        _after_resolve,
        ["read_description", "read_logs", "read_metrics", "present_findings"],
    )
    # The JOIN. Three edges into one node means `diagnose` runs once, after all three finish --
    # that is LangGraph's superstep semantics, not a barrier this code has to build.
    for section_node in ("read_description", "read_logs", "read_metrics"):
        builder.add_edge(section_node, "diagnose")
    builder.add_edge("diagnose", "present_findings")
    builder.add_conditional_edges("present_findings", _after_present, ["human_gate", END])
    builder.add_edge("human_gate", "act_on_decision")
    builder.add_edge("act_on_decision", END)
    return builder


def compile_graph(belt: Toolbelt, checkpointer: Any) -> Any:
    """Compile with a checkpointer. There is no default: an unsaved run cannot reach the gate.

    `checkpointer` is required rather than defaulted to `None` because `interrupt()` needs one --
    without a checkpointer there is nowhere to record the pause, and the failure is at run time
    rather than at compile time. Making the parameter mandatory converts that into a signature.
    """
    return build_graph(belt).compile(checkpointer=checkpointer)


def initial_state(incident: str, namespace: str, pod_hint: str | None = None) -> TriageState:
    """The input. Explicit empties matter: a reducer key absent from the input is a TypeError."""
    return {
        "incident": incident,
        "namespace": namespace,
        "pod_hint": pod_hint,
        "pods": None,
        "target_pod": None,
        "halted": None,
        "description": None,
        "logs": None,
        "metrics": None,
        "sections_unavailable": {},
        "trace": [],
        "findings": None,
        "report": None,
        "approved": None,
        "decision": None,
    }
