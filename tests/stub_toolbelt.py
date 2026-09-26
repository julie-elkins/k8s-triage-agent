"""A scriptable `Toolbelt` for the orchestration tests. Not a fixture file -- a fixture LIBRARY.

Why a stub belt rather than the live cluster for these tests: the orchestration properties under
test are about the GRAPH, and several of them are unreachable against a healthy cluster. There is
no way to make a real API server return FORBIDDEN for the log read and 200 for everything else
without the four degraded ServiceAccounts, and even those cannot make a branch raise
`ConnectionResetError` on demand. A stub reaches every branch, deterministically, with no
credentials.

The danger of a stub is that it agrees with the graph and with nothing else, which is the exact
failure mode `tests/test_protocol.py` exists to prevent one layer down. Two things hold it honest:
`test_the_stub_satisfies_the_same_protocol_as_the_real_belt` in the orchestration tests, and
`tests/test_toolbelt_equivalence.py`, which runs the LIVE belt and the MCP belt against a real
cluster and requires them to agree. The stub tests prove the graph handles a shape; the live tests
prove the shape is real.
"""

from __future__ import annotations

from k8s_triage.contracts import (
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

RAISE = object()
"""Sentinel: a scripted result of `RAISE` makes that method raise instead of return.

A sentinel rather than a separate `raise_on={"logs"}` argument, so the failing case is scripted in
the same place and the same way as every other case -- a test that configures failure through a
different channel than success tends to drift from how the graph is really wired.
"""


def _diag(source: str) -> Diagnostics:
    return Diagnostics(source=source, what_it_does_not_show="stub data; no cluster was read")


def pod(
    name: str,
    *,
    phase: str = "Running",
    ready: str = "1/1",
    restarts: int = 0,
    states: dict[str, str] | None = None,
) -> PodSummary:
    return PodSummary(
        name=name,
        phase=phase,
        ready=ready,
        restarts=restarts,
        node="stub-node",
        container_states=states if states is not None else {"app": "running"},
    )


def pod_list(*pods: PodSummary, outcome: PodListOutcome = PodListOutcome.PODS_FOUND,
             namespace: str = "demo") -> PodListResult:
    return PodListResult(
        outcome=outcome,
        namespace=namespace,
        pods=list(pods),
        diagnostics=_diag("stub get_pods"),
        refusal=(
            Refusal(error=outcome.value, guidance="stub refusal")
            if outcome is PodListOutcome.FORBIDDEN
            else None
        ),
    )


def logs(
    outcome: LogReadOutcome = LogReadOutcome.LOGS_RETURNED,
    *,
    text: str = "ready\n",
    pod_name: str = "api-7d9",
    namespace: str = "demo",
    truncated: bool = False,
) -> LogReadResult:
    body = text if outcome is LogReadOutcome.LOGS_RETURNED else ""
    return LogReadResult(
        outcome=outcome,
        pod=pod_name,
        namespace=namespace,
        text=body,
        bytes_returned=len(body.encode()),
        truncated=truncated,
        truncated_at_bytes=64_000 if truncated else None,
        diagnostics=_diag("stub get_pod_logs"),
    )


def described(
    outcome: DescribeOutcome = DescribeOutcome.DESCRIBED,
    *,
    events: list[str] | None = None,
    events_outcome: str = "events_read",
    fields_unavailable: dict[str, str] | None = None,
    # `fields` and `fields_read` are overridable because the difference BETWEEN them is a contract
    # distinction with its own branch in the join: a name in `fields_read` but not in `fields` was
    # read and found UNSET, which is knowledge, while a name in neither was never readable at all.
    # A stub that always supplies the same pair cannot express the second case.
    fields: dict[str, object] | None = None,
    fields_read: list[str] | None = None,
    pod_name: str = "api-7d9",
    namespace: str = "demo",
) -> DescribeResult:
    return DescribeResult(
        outcome=outcome,
        pod=pod_name,
        namespace=namespace,
        fields={"image": "stub:1"} if fields is None else fields,
        fields_read=["image"] if fields_read is None else fields_read,
        fields_unavailable=fields_unavailable or {},
        events=events or [],
        events_outcome=events_outcome,
        diagnostics=_diag("stub describe_pod"),
    )


def metrics(
    outcome: MetricsOutcome = MetricsOutcome.METRICS_RETURNED,
    *,
    usage: list[PodUsage] | None = None,
    namespace: str = "demo",
) -> MetricsResult:
    return MetricsResult(
        outcome=outcome,
        namespace=namespace,
        usage=usage if usage is not None else [PodUsage(name="api-7d9", cpu="3m", memory="18Mi")],
        diagnostics=_diag("stub top_pods"),
    )


class StubToolbelt:
    """Returns scripted results and RECORDS EVERY CALL, which is half the point.

    `calls` is what makes the ordering and data-flow assertions possible: point 12 asks for a test
    that the orchestrator calls workers in the right order and that data flows between them, and
    neither is observable from the final state alone. A graph that called `get_pod_logs` with the
    wrong pod name would still produce a plausible report.
    """

    def __init__(
        self,
        *,
        pods: PodListResult | object | None = None,
        log_result: LogReadResult | object | None = None,
        describe_result: DescribeResult | object | None = None,
        metrics_result: MetricsResult | object | None = None,
    ) -> None:
        self._pods = pods if pods is not None else pod_list(pod("api-7d9"))
        self._logs = log_result if log_result is not None else logs()
        self._describe = describe_result if describe_result is not None else described()
        self._metrics = metrics_result if metrics_result is not None else metrics()
        self.calls: list[tuple[str, tuple, dict]] = []

    def _record(self, name: str, scripted: object, *args, **kwargs):
        self.calls.append((name, args, kwargs))
        if scripted is RAISE:
            raise ConnectionResetError(f"stub: {name} was scripted to fail")
        return scripted

    @property
    def call_names(self) -> list[str]:
        return [c[0] for c in self.calls]

    def get_pods(self, namespace: str):
        return self._record("get_pods", self._pods, namespace)

    def describe_pod(self, pod: str, namespace: str):
        return self._record("describe_pod", self._describe, pod, namespace)

    def get_pod_logs(self, pod: str, namespace: str, container: str | None = None):
        return self._record("get_pod_logs", self._logs, pod, namespace, container=container)

    def top_pods(self, namespace: str):
        return self._record("top_pods", self._metrics, namespace)
