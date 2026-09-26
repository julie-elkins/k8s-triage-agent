"""The four read-only tools. Each maps an API outcome onto a contract that cannot collapse it.

These are plain functions over a `Cluster`, not MCP handlers, so they can be tested against a real
cluster or a fake one without a server process. `server.py` is the thin MCP wrapper.
"""

from __future__ import annotations

import logging

from .cluster import (
    ApiFailure,
    Cluster,
    DEFAULT_LOG_BYTE_CAP,
    METRICS_GROUP,
    METRICS_VERSION,
)
from .contracts import (
    DescribeOutcome,
    DescribeResult,
    Diagnostics,
    LogReadOutcome,
    LogReadResult,
    MetricsOutcome,
    MetricsResult,
    PodListOutcome,
    PodListResult,
    PodSummary,
    PodUsage,
    Refusal,
)

log = logging.getLogger(__name__)

MAX_TAIL_LINES = 2_000


def _validate_namespace(namespace: str) -> str | None:
    """Bounds-check before any I/O, so the refusal needs no credentials to reach."""
    if not namespace or not namespace.strip():
        return "namespace was empty or whitespace"
    if len(namespace) > 63:
        return f"namespace is {len(namespace)} characters; the Kubernetes limit is 63"
    return None


# --------------------------------------------------------------------------------------------


def get_pods(cluster: Cluster, namespace: str = "default") -> PodListResult:
    """List pods, distinguishing three different empty lists."""
    if (problem := _validate_namespace(namespace)) is not None:
        return PodListResult(
            outcome=PodListOutcome.NAMESPACE_NOT_FOUND,
            namespace=namespace,
            diagnostics=Diagnostics(
                source="no API call was made",
                what_it_does_not_show="Nothing was read. This is an argument error, not a cluster "
                "state.",
                checks_skipped=["list_namespaced_pod"],
            ),
            refusal=Refusal(
                error=f"invalid namespace: {problem}",
                guidance="Pass a namespace name such as 'default'. If you do not know it, the "
                "incident report usually names it; do not guess.",
            ),
        )

    result = cluster.list_pods(namespace)

    if isinstance(result, ApiFailure):
        if result.is_forbidden:
            return PodListResult(
                outcome=PodListOutcome.FORBIDDEN,
                namespace=namespace,
                diagnostics=Diagnostics(
                    source=f"list pods in {namespace} -> 403",
                    what_it_does_not_show="Whether any pods exist. The empty list below is a "
                    "permission fact, NOT a statement about the namespace's contents.",
                    warnings=[
                        "Do not report this namespace as empty or healthy. We were refused.",
                    ],
                    checks_skipped=["pod inventory"],
                ),
                refusal=Refusal(
                    error=f"forbidden: cannot list pods in namespace '{namespace}'",
                    guidance="The agent's Role grants pods:list in its own namespace only. Either "
                    "target that namespace or have a human widen the Role deliberately.",
                ),
            )
        if result.is_not_found:
            # Not reachable on k3s v1.34.1 -- a LIST in an absent namespace returns 200 and an empty
            # list, handled in _empty_namespace_result. Kept because a 404 here would be a perfectly
            # reasonable API behaviour to meet on another distribution or a future version, and
            # falling through to the unclassified branch would label it an API error.
            return PodListResult(
                outcome=PodListOutcome.NAMESPACE_NOT_FOUND,
                namespace=namespace,
                diagnostics=Diagnostics(
                    source=f"list pods in {namespace} -> 404",
                    what_it_does_not_show="Anything about the cluster. The namespace itself is "
                    "absent, so there is no state to report.",
                    warnings=["The namespace does not exist -- check the name before diagnosing."],
                ),
                refusal=Refusal(
                    error=f"namespace '{namespace}' does not exist",
                    guidance="Check the spelling against the incident report. A missing namespace "
                    "is usually a typo, not an outage.",
                ),
            )
        return PodListResult(
            outcome=PodListOutcome.FORBIDDEN,
            namespace=namespace,
            diagnostics=Diagnostics(
                source=f"list pods in {namespace} -> {result.status}",
                what_it_does_not_show="Whether any pods exist; the read did not complete.",
                warnings=["Unclassified API failure. Treat the pod inventory as UNKNOWN."],
                checks_skipped=["pod inventory"],
            ),
            refusal=Refusal(
                error=f"API error {result.status}: {result.message}",
                guidance="Retry once; if it persists, check cluster reachability before drawing "
                "any conclusion about the workload.",
            ),
        )

    pods = [_summarise(p) for p in result.items]

    if pods:
        return PodListResult(
            outcome=PodListOutcome.PODS_FOUND,
            namespace=namespace,
            pods=pods,
            diagnostics=Diagnostics(
                source=f"list pods in {namespace} -> 200, {len(pods)} pod(s)",
                what_it_does_not_show="Why any pod is in its current state. `phase` says Running "
                "for a pod whose container is crash-looping; read container_states for that.",
            ),
        )

    # Zero pods. The LIST cannot say whether the namespace exists -- MEASURED, it returns 200 and an
    # empty list either way -- so narrow it with a Namespace read and report honestly if that is
    # refused. See Cluster.read_namespace.
    return _empty_namespace_result(cluster, namespace)


def _empty_namespace_result(cluster: Cluster, namespace: str) -> PodListResult:
    probe = cluster.read_namespace(namespace)

    if isinstance(probe, ApiFailure) and probe.is_not_found:
        return PodListResult(
            outcome=PodListOutcome.NAMESPACE_NOT_FOUND,
            namespace=namespace,
            diagnostics=Diagnostics(
                source=f"list pods in {namespace} -> 200, 0 pods; read namespace -> 404",
                what_it_does_not_show="Anything about the cluster. The namespace does not exist.",
                warnings=[
                    f"The namespace '{namespace}' does not exist. The empty pod list is a "
                    "consequence of that, not a statement about a workload.",
                ],
            ),
            refusal=Refusal(
                error=f"namespace '{namespace}' does not exist",
                guidance="Check the spelling against the incident report. Note that listing pods "
                "here returned 200 and an empty list, so nothing about the pod read revealed this.",
            ),
        )

    if isinstance(probe, ApiFailure):
        # 403 is the EXPECTED case for this project: the Role is namespaced and Namespace is
        # cluster-scoped, so the agent running under its own RBAC always lands here. It is not a
        # misconfiguration, and the honest answer is that the question stayed open.
        return PodListResult(
            outcome=PodListOutcome.NAMESPACE_EMPTY_OR_ABSENT,
            namespace=namespace,
            diagnostics=Diagnostics(
                source=f"list pods in {namespace} -> 200, 0 pods; "
                f"read namespace -> {probe.status}",
                what_it_does_not_show="Whether this namespace exists at all. A pod LIST returns 200 "
                "and an empty list for a namespace that is absent AND for one that is merely empty; "
                "only a cluster-scoped Namespace read separates them, and that read was not "
                "available.",
                warnings=[
                    f"Zero pods in '{namespace}', and it could NOT be confirmed that the namespace "
                    "exists. Report both possibilities; do not pick one.",
                    "A misspelled namespace produces exactly this result. Check the name before "
                    "escalating an empty namespace as an outage.",
                ],
                checks_skipped=["namespace existence (needs cluster-scoped namespaces:get)"],
            ),
        )

    return PodListResult(
        outcome=PodListOutcome.NAMESPACE_EMPTY,
        namespace=namespace,
        diagnostics=Diagnostics(
            source=f"list pods in {namespace} -> 200, 0 pods; read namespace -> 200",
            what_it_does_not_show="Why the namespace is empty -- whether a workload was deleted, "
            "never deployed, or scaled to zero. Pods are the only thing looked at; a Deployment "
            "with zero replicas leaves no pod behind.",
            warnings=[
                f"The namespace '{namespace}' really is empty -- it EXISTS (confirmed by reading "
                "the Namespace) and holds zero pods. That is different from a refused or missing "
                "namespace; see `outcome`.",
            ],
        ),
    )


def _summarise(pod) -> PodSummary:
    statuses = pod.status.container_statuses or []
    ready = sum(1 for c in statuses if c.ready)
    states: dict[str, str] = {}
    for c in statuses:
        if c.state and c.state.waiting:
            states[c.name] = c.state.waiting.reason or "Waiting"
        elif c.state and c.state.running:
            states[c.name] = "running"
        elif c.state and c.state.terminated:
            states[c.name] = c.state.terminated.reason or "Terminated"
        else:
            states[c.name] = "unknown"
    return PodSummary(
        name=pod.metadata.name,
        phase=pod.status.phase or "Unknown",
        ready=f"{ready}/{len(statuses)}" if statuses else "0/0",
        restarts=sum(c.restart_count or 0 for c in statuses),
        node=pod.spec.node_name if pod.spec else None,
        container_states=states,
    )


# --------------------------------------------------------------------------------------------


def get_pod_logs(
    cluster: Cluster,
    pod: str,
    namespace: str = "default",
    container: str | None = None,
    byte_cap: int = DEFAULT_LOG_BYTE_CAP,
) -> LogReadResult:
    """Read a pod's logs, keeping four look-alike outcomes apart.

    THE ONE RULE FOR CALLERS: branch on `outcome`, and consult
    `supports_health_conclusion` before treating quiet logs as good news. `text == ""` is true for
    a genuinely quiet container, for a container that never started, and for a refused read.
    """
    if (problem := _validate_namespace(namespace)) is not None:
        return _log_refusal(
            pod, namespace, container, LogReadOutcome.POD_NOT_FOUND,
            error=f"invalid namespace: {problem}",
            guidance="Pass a namespace name such as 'default'.",
            does_not_show="Nothing was read; this is an argument error.",
        )
    if not pod or not pod.strip():
        return _log_refusal(
            pod, namespace, container, LogReadOutcome.POD_NOT_FOUND,
            error="pod name was empty",
            guidance="Call get_pods first and use a name it returned. Do not guess a pod name -- "
            "a plausible guess can resolve to a real and unrelated pod.",
            does_not_show="Nothing was read; this is an argument error.",
        )

    raw = cluster.read_pod_log(pod, namespace, container=container, byte_cap=byte_cap)

    if isinstance(raw, ApiFailure):
        if raw.is_forbidden:
            return _log_refusal(
                pod, namespace, container, LogReadOutcome.FORBIDDEN,
                error=f"forbidden: cannot read logs for pod '{pod}'",
                guidance="The Role needs `pods/log` as a SEPARATE rule -- granting `pods` does not "
                "grant it. Probe with `kubectl auth can-i get pods --subresource=log`, never "
                "`pods/log`, which asks about a pod NAMED log and answers yes for anyone with "
                "pods:get.",
                does_not_show="The log contents. We did not see them. The log may contain exactly "
                "the error being looked for.",
                warnings=[
                    "DO NOT conclude the container is healthy. This is a refused read, not a "
                    "quiet log. supports_health_conclusion is False.",
                ],
            )
        if raw.is_container_not_started:
            return _log_refusal(
                pod, namespace, container, LogReadOutcome.CONTAINER_NEVER_STARTED,
                error=f"container in pod '{pod}' has not started: {raw.message}",
                guidance="There is no log stream yet. Read container_states from get_pods and the "
                "event tail from describe_pod -- for an image that cannot be pulled, the reason is "
                "in the events, never in the logs.",
                does_not_show="Any log content, because none exists yet. This is NOT a quiet "
                "container; it is a broken one.",
                warnings=[
                    "The workload is failing to start. An absence of log errors here is the "
                    "absence of a log, not the absence of errors.",
                ],
            )
        if raw.is_not_found:
            return _log_refusal(
                pod, namespace, container, LogReadOutcome.POD_NOT_FOUND,
                error=f"pod '{pod}' not found in namespace '{namespace}'",
                guidance="Call get_pods to list the names that exist in this namespace.",
                does_not_show="Anything about the workload; the named pod is absent.",
            )
        return _log_refusal(
            pod, namespace, container, LogReadOutcome.FORBIDDEN,
            error=f"API error {raw.status}: {raw.message}",
            guidance="Retry once, then treat the log as UNREAD rather than empty.",
            does_not_show="The log contents; the read did not complete.",
            warnings=["Unclassified failure. Treat the log as unread."],
        )

    # raw is bytes here -- see Cluster.read_pod_log for why it must not be a str.
    truncated = len(raw) > byte_cap
    body = raw[:byte_cap] if truncated else raw
    text = body.decode("utf-8", errors="replace")

    if len(raw) == 0:
        return LogReadResult(
            outcome=LogReadOutcome.CONTAINER_LOGGED_NOTHING,
            pod=pod,
            namespace=namespace,
            container=container,
            text="",
            bytes_returned=0,
            diagnostics=Diagnostics(
                source=f"read pods/log for {pod} -> 200, 0 bytes",
                what_it_does_not_show="Whether the container is doing useful work. It is running "
                "and has written nothing to stdout/stderr, which may be normal for this workload.",
                warnings=[
                    "This is a REAL empty log (HTTP 200, zero bytes), not a failed read. "
                    "Distinguish it from container_never_started and forbidden before concluding "
                    "anything.",
                ],
            ),
        )

    return LogReadResult(
        outcome=LogReadOutcome.LOGS_RETURNED,
        pod=pod,
        namespace=namespace,
        container=container,
        text=text,
        bytes_returned=len(body),
        truncated=truncated,
        truncated_at_bytes=byte_cap if truncated else None,
        diagnostics=Diagnostics(
            source=f"read pods/log for {pod} -> 200, {len(body)} bytes",
            what_it_does_not_show="Anything before the byte cap if truncated, and anything from "
            "previous container instances -- this is the CURRENT instance only. A crash-looping "
            "pod's useful error is often in the PREVIOUS instance's log.",
            warnings=(
                [
                    f"TRUNCATED at {byte_cap} bytes. The log is longer than this. Do not report "
                    f"'no errors found' from a truncated read.",
                ]
                if truncated
                else []
            ),
        ),
    )


def _log_refusal(pod, namespace, container, outcome, *, error, guidance, does_not_show,
                 warnings=None) -> LogReadResult:
    return LogReadResult(
        outcome=outcome,
        pod=pod,
        namespace=namespace,
        container=container,
        text="",
        bytes_returned=0,
        diagnostics=Diagnostics(
            source=f"read pods/log for {pod!r}",
            what_it_does_not_show=does_not_show,
            warnings=warnings or [],
            checks_skipped=["log inspection"],
        ),
        refusal=Refusal(error=error, guidance=guidance),
    )


# --------------------------------------------------------------------------------------------


_DESCRIBE_FIELDS = [
    "phase", "node", "start_time", "restart_policy", "service_account",
    "containers", "container_states", "conditions", "image_pull_secrets", "owner",
]

# How many of a pod's events to carry back. DESIGN DECISION, not a measurement: a pod being triaged
# has tens of events and the payload is read by a model, so the whole history is neither affordable
# nor useful. 20 is enough to hold a scheduling attempt plus several restarts. The number matters
# less than the fact that exceeding it changes `events_outcome`, so the truncation is never silent.
_EVENT_TAIL = 20


def describe_pod(cluster: Cluster, pod: str, namespace: str = "default") -> DescribeResult:
    """Read a pod's spec/status plus its event tail, recording which fields were READ.

    `fields_read` vs `fields` vs `fields_unavailable` is the whole contract: a field missing from
    `fields` but listed in `fields_read` was read and genuinely unset, which is a different fact
    from a field nobody asked for.
    """
    if not pod or not pod.strip():
        return DescribeResult(
            outcome=DescribeOutcome.POD_NOT_FOUND, pod=pod, namespace=namespace,
            diagnostics=Diagnostics(
                source="no API call was made",
                what_it_does_not_show="Nothing was read; this is an argument error.",
                checks_skipped=["pod description", "event tail"],
            ),
            refusal=Refusal(error="pod name was empty",
                            guidance="Call get_pods and use a name it returned."),
        )

    obj = cluster.read_pod(pod, namespace)
    if isinstance(obj, ApiFailure):
        outcome = (
            DescribeOutcome.FORBIDDEN if obj.is_forbidden else DescribeOutcome.POD_NOT_FOUND
        )
        return DescribeResult(
            outcome=outcome, pod=pod, namespace=namespace,
            fields_unavailable={f: f"pod read failed with {obj.status}" for f in _DESCRIBE_FIELDS},
            events_outcome="not_attempted",
            diagnostics=Diagnostics(
                source=f"read pod {pod} -> {obj.status}",
                what_it_does_not_show="Every field listed in fields_unavailable. None was read.",
                warnings=["No field of this pod was read. Do not infer any field's value."],
                checks_skipped=["pod description", "event tail"],
            ),
            refusal=Refusal(
                error=f"cannot describe pod '{pod}': API returned {obj.status}",
                guidance=("The Role needs pods:get." if obj.is_forbidden
                          else "Call get_pods to list pods that exist."),
            ),
        )

    fields: dict[str, object] = {}
    fields["phase"] = obj.status.phase
    if obj.spec and obj.spec.node_name:
        fields["node"] = obj.spec.node_name
    if obj.status.start_time:
        fields["start_time"] = obj.status.start_time.isoformat()
    if obj.spec:
        fields["restart_policy"] = obj.spec.restart_policy
        fields["service_account"] = obj.spec.service_account_name
        fields["containers"] = [c.name for c in (obj.spec.containers or [])]
        fields["images"] = [c.image for c in (obj.spec.containers or [])]
    states = {}
    for c in obj.status.container_statuses or []:
        if c.state and c.state.waiting:
            states[c.name] = {"state": "waiting", "reason": c.state.waiting.reason,
                              "message": c.state.waiting.message}
        elif c.state and c.state.running:
            states[c.name] = {"state": "running",
                              "started_at": c.state.running.started_at.isoformat()
                              if c.state.running.started_at else None}
        elif c.state and c.state.terminated:
            states[c.name] = {"state": "terminated", "reason": c.state.terminated.reason,
                              "exit_code": c.state.terminated.exit_code}
    if states:
        fields["container_states"] = states
    if obj.status.conditions:
        fields["conditions"] = {c.type: c.status for c in obj.status.conditions}
    if obj.metadata.owner_references:
        fields["owner"] = [f"{o.kind}/{o.name}" for o in obj.metadata.owner_references]

    unavailable: dict[str, str] = {}
    unset = [f for f in _DESCRIBE_FIELDS if f not in fields]
    for f in unset:
        unavailable[f] = "read from the pod object and genuinely unset"

    # Events are a separate permission. A refused event read must not look like a clean pod.
    events_result = cluster.list_events(pod, namespace)
    if isinstance(events_result, ApiFailure):
        events = []
        events_outcome = "forbidden" if events_result.is_forbidden else f"error_{events_result.status}"
        unavailable["events"] = f"event read failed with {events_result.status}"
    else:
        ordered = [
            f"{e.type} {e.reason}: {e.message}" for e in
            sorted(events_result.items, key=lambda e: e.last_timestamp or e.event_time or 0)
        ]
        events = ordered[-_EVENT_TAIL:]
        # A TAIL IS A TRUNCATION, and it needs its own outcome rather than passing for a complete
        # read. Otherwise a caller shown 20 events cannot tell them from all the events there were,
        # and on a pod with a long history the earliest -- the ones nearest the cause -- are the ones
        # dropped. Same shape as `LogReadResult.truncated`, which is where the idea comes from.
        if not events:
            events_outcome = "no_events_recorded"
        elif len(ordered) > len(events):
            events_outcome = "events_read_tail_only"
        else:
            events_outcome = "events_read"

    warnings = []
    if events_outcome == "forbidden":
        warnings.append(
            "The EVENT TAIL was refused while the pod itself read fine. An empty event list here "
            "is a permission fact. For a pod that cannot pull its image the reason lives ONLY in "
            "the events, so this result cannot rule that out."
        )
    if events_outcome == "events_read_tail_only":
        warnings.append(
            f"Only the {_EVENT_TAIL} most recent events are here; the pod has "
            f"{len(events_result.items)}. The EARLIEST events were dropped, and on a pod with a long "
            f"history those are the ones nearest the cause. Do not read this list as the whole "
            f"history."
        )
    if events_outcome == "no_events_recorded":
        warnings.append(
            "No events recorded. Kubernetes expires events (default ~1h), so an older incident's "
            "events may simply be gone -- this is not evidence that nothing happened."
        )

    return DescribeResult(
        outcome=DescribeOutcome.DESCRIBED, pod=pod, namespace=namespace,
        fields=fields, fields_read=list(_DESCRIBE_FIELDS), fields_unavailable=unavailable,
        events=events, events_outcome=events_outcome,
        diagnostics=Diagnostics(
            source=f"read pod {pod} -> 200; events -> {events_outcome}",
            what_it_does_not_show="Log contents, resource usage, and anything about other pods. "
            "Fields NOT in fields_read were never requested and their absence means nothing.",
            warnings=warnings,
            checks_skipped=[] if events_outcome == "events_read" else ["event tail"],
        ),
    )


# --------------------------------------------------------------------------------------------


def top_pods(
    cluster: Cluster,
    namespace: str = "default",
    metrics_group: str = METRICS_GROUP,
    metrics_version: str = METRICS_VERSION,
) -> MetricsResult:
    """Per-pod CPU and memory, keeping "not measured" apart from "measured zero".

    `metrics_group` and `metrics_version` exist only so a test can reach the
    METRICS_SERVER_ABSENT branch on a cluster that HAS metrics-server -- see
    Cluster.list_pod_metrics. They are deliberately NOT published on the MCP surface: an agent has no
    use for them and every extra parameter is another thing to get wrong. A protocol test asserts
    this tool publishes `namespace` and nothing else.
    """
    if (problem := _validate_namespace(namespace)) is not None:
        return MetricsResult(
            outcome=MetricsOutcome.FORBIDDEN, namespace=namespace,
            diagnostics=Diagnostics(
                source="no API call was made",
                what_it_does_not_show="Nothing was read; this is an argument error.",
                checks_skipped=["resource usage"],
            ),
            refusal=Refusal(error=f"invalid namespace: {problem}",
                            guidance="Pass a namespace name such as 'default'."),
        )

    result = cluster.list_pod_metrics(namespace, group=metrics_group, version=metrics_version)

    if isinstance(result, ApiFailure):
        if result.is_not_found:
            return MetricsResult(
                outcome=MetricsOutcome.METRICS_SERVER_ABSENT, namespace=namespace,
                diagnostics=Diagnostics(
                    source=f"metrics.k8s.io for {namespace} -> 404",
                    what_it_does_not_show="Any resource usage at all. Usage is UNKNOWN. This is "
                    "NOT a measurement of zero.",
                    warnings=[
                        "metrics.k8s.io is not served by this cluster (no metrics-server). Do not "
                        "report resource usage as fine, low, or zero -- it was never measured. "
                        "supports_resource_health_conclusion is False.",
                    ],
                    checks_skipped=["cpu usage", "memory usage"],
                ),
                refusal=Refusal(
                    error="metrics-server is not installed in this cluster",
                    guidance="Diagnose from pod state, events and logs instead, and say in the "
                    "report that resource usage was unavailable rather than healthy.",
                ),
            )
        if result.is_forbidden:
            return MetricsResult(
                outcome=MetricsOutcome.FORBIDDEN, namespace=namespace,
                diagnostics=Diagnostics(
                    source=f"metrics.k8s.io for {namespace} -> 403",
                    what_it_does_not_show="Any resource usage. We were refused.",
                    warnings=["Refused, not idle. Do not report usage as low or zero."],
                    checks_skipped=["cpu usage", "memory usage"],
                ),
                refusal=Refusal(
                    error=f"forbidden: cannot read pod metrics in '{namespace}'",
                    guidance="The Role needs metrics.k8s.io/pods:list as its own rule.",
                ),
            )
        return MetricsResult(
            outcome=MetricsOutcome.FORBIDDEN, namespace=namespace,
            diagnostics=Diagnostics(
                source=f"metrics.k8s.io for {namespace} -> {result.status}",
                what_it_does_not_show="Any resource usage; the read did not complete.",
                warnings=["Unclassified failure. Treat usage as UNMEASURED."],
                checks_skipped=["cpu usage", "memory usage"],
            ),
            refusal=Refusal(error=f"API error {result.status}: {result.message}",
                            guidance="Retry once, then report usage as unavailable."),
        )

    items = result.get("items", []) if isinstance(result, dict) else []
    usage = [
        PodUsage(
            name=item["metadata"]["name"],
            cpu=_sum_container(item, "cpu"),
            memory=_sum_container(item, "memory"),
        )
        for item in items
    ]
    outcome = MetricsOutcome.METRICS_RETURNED if usage else MetricsOutcome.NO_PODS_MEASURED
    return MetricsResult(
        outcome=outcome, namespace=namespace, usage=usage,
        diagnostics=Diagnostics(
            source=f"metrics.k8s.io for {namespace} -> 200, {len(usage)} pod(s) measured",
            what_it_does_not_show="Requests and limits, so this cannot say whether a pod is near "
            "its ceiling. Values are a single scrape, not an average, and a pod younger than the "
            "scrape interval will be missing entirely rather than reported as zero.",
            warnings=(
                []
                if usage
                else [
                    "metrics-server answered but measured no pods in this namespace. Most often a "
                    "pod too young to have been scraped -- NOT a pod using no resources.",
                ]
            ),
        ),
    )


def _sum_container(item: dict, key: str) -> str:
    """Return the first container's raw value, or a joined list for multi-container pods.

    Deliberately NOT parsed into a number. '1m' CPU and '1' CPU differ by a thousand, and unit
    parsing is exactly the kind of quiet arithmetic error that turns an idle pod into an alarm.
    Hand the caller the API's own string.
    """
    values = [c.get("usage", {}).get(key, "?") for c in item.get("containers", [])]
    return values[0] if len(values) == 1 else ", ".join(values) if values else "?"
