"""Absence-vs-zero for the other three tools, against a real API server.

`get_pod_logs` gets its own file because it has four look-alike outcomes. The other three have the
same disease in a milder form: one empty collection standing for several different facts.

    get_pods      []  =  no pods here / namespace absent / refused
    describe_pod  []  =  no events recorded / events refused / pod never read
    top_pods      []  =  measured nothing / metrics-server absent / refused

In each case the dangerous branch is the middle one, because it is the one a reasonable person
reports as "nothing wrong".
"""

from __future__ import annotations

import pytest

from k8s_triage.contracts import (
    DescribeOutcome,
    MetricsOutcome,
    PodListOutcome,
)
from k8s_triage.tools import describe_pod, get_pods, top_pods

from .conftest import NAMESPACE

pytestmark = pytest.mark.live

ABSENT_NAMESPACE = "no-such-namespace-cf8a1d"
ABSENT_POD = "no-such-pod-cf8a1d"


# ---------------------------------------------------------------------------------------------
# get_pods
# ---------------------------------------------------------------------------------------------


def test_get_pods_separates_populated_from_absent_from_refused(cluster, nolog_cluster,
                                                               fixtures_applied):
    """Four outcomes, of which three carry an empty list."""
    populated = get_pods(cluster, NAMESPACE)
    assert populated.outcome is PodListOutcome.PODS_FOUND
    assert {p.name for p in populated.pods} >= set(fixtures_applied)

    empty = get_pods(cluster, "kube-node-lease")
    absent = get_pods(cluster, ABSENT_NAMESPACE)
    refused = get_pods(nolog_cluster, "kube-system")

    assert empty.pods == [] and absent.pods == [] and refused.pods == []
    assert empty.outcome is PodListOutcome.NAMESPACE_EMPTY
    assert absent.outcome is PodListOutcome.NAMESPACE_NOT_FOUND
    assert refused.outcome is PodListOutcome.FORBIDDEN

    assert empty.is_empty_because_we_could_not_look is False
    assert absent.is_empty_because_we_could_not_look is True
    assert refused.is_empty_because_we_could_not_look is True
    assert populated.is_empty_because_we_could_not_look is False


def test_a_genuinely_empty_namespace_is_not_an_error(cluster):
    """`kube-node-lease` exists on every cluster and holds no pods, so it must come back as
    NAMESPACE_EMPTY with existence CONFIRMED -- distinct from refused, from absent, and from
    unconfirmed."""
    result = get_pods(cluster, "kube-node-lease")
    assert result.outcome is PodListOutcome.NAMESPACE_EMPTY
    assert result.pods == []
    assert result.is_empty_because_we_could_not_look is False
    assert result.confirms_the_namespace_exists is True
    assert result.refusal is None
    assert any("really is empty" in w for w in result.diagnostics.warnings)
    assert result.diagnostics.checks_skipped == []


# ---------------------------------------------------------------------------------------------
# The finding that cost the most to establish: a pod LIST cannot see a missing namespace
# ---------------------------------------------------------------------------------------------


def test_a_pod_list_alone_cannot_tell_empty_from_absent(cluster):
    """MEASURED 2026-09-26 on k3s v1.34.1. The reason the extra Namespace read exists at all.

    A LIST against a namespace that does not exist returns HTTP 200 and an empty list -- exactly
    what a real empty namespace returns. This asserts the raw API behaviour, so the wrapper's extra
    call is justified by a measurement rather than by caution.
    """
    real_but_empty = cluster.list_pods("kube-node-lease")
    nonexistent = cluster.list_pods(ABSENT_NAMESPACE)

    assert hasattr(real_but_empty, "items") and real_but_empty.items == []
    assert hasattr(nonexistent, "items") and nonexistent.items == [], (
        "a LIST in an absent namespace now errors instead of returning 200/empty. Re-measure: "
        "_empty_namespace_result's extra Namespace read may no longer be needed."
    )


def test_an_unconfirmable_empty_namespace_says_so_instead_of_guessing(nonamespaces_cluster):
    """A subject that can list pods in a namespace and cannot prove the namespace exists.

    `triage-agent-nonamespaces` gets 200/zero-pods on the list and 403 on the Namespace probe, so it
    must report NAMESPACE_EMPTY_OR_ABSENT rather than picking whichever of the two reads better.

    It takes a cluster-wide pod reader to reach this, which is worth noticing: the project's own
    namespaced subject gets 403 on the LIST for any namespace but its own, so it never reaches the
    zero-pods branch elsewhere at all. Widening pod access does not narrow this question, because
    `namespaces` is a different resource.
    """
    result = get_pods(nonamespaces_cluster, ABSENT_NAMESPACE)
    assert result.outcome is PodListOutcome.NAMESPACE_EMPTY_OR_ABSENT
    assert result.pods == []
    assert result.confirms_the_namespace_exists is False

    # Not a refusal: the pod read succeeded. Calling it one would send the caller into a retry loop
    # over a call that is working correctly.
    assert result.refusal is None
    assert result.is_empty_because_we_could_not_look is False

    assert result.diagnostics.checks_skipped == [
        "namespace existence (needs cluster-scoped namespaces:get)"
    ]
    assert any("do not pick one" in w for w in result.diagnostics.warnings)
    assert any("misspelled" in w for w in result.diagnostics.warnings), (
        "the likeliest real cause is a typo, and the warning has to name it"
    )


def test_the_unconfirmed_outcome_is_indistinguishable_from_the_confirmed_one_by_shape(
    cluster, nonamespaces_cluster
):
    """Confirmed-empty and unconfirmed-empty differ ONLY in `outcome` and the diagnostics.

    Stated as an assertion because it is the argument for the enum: no amount of inspecting `pods`
    recovers the difference, so a caller that branches on the list cannot be rescued by reading
    more carefully.
    """
    confirmed = get_pods(cluster, "kube-node-lease")
    unconfirmed = get_pods(nonamespaces_cluster, ABSENT_NAMESPACE)

    assert confirmed.pods == unconfirmed.pods == []
    assert confirmed.outcome is not unconfirmed.outcome
    assert confirmed.confirms_the_namespace_exists is not unconfirmed.confirms_the_namespace_exists


def test_the_refused_list_warns_against_calling_it_empty(cluster, nolog_cluster):
    result = get_pods(nolog_cluster, "kube-system")
    assert result.refusal is not None
    assert result.diagnostics.checks_skipped == ["pod inventory"]
    assert any("empty or healthy" in w for w in result.diagnostics.warnings), (
        "the warning has to forbid the specific wrong sentence, not describe the 403"
    )


def test_crashloop_is_visible_in_container_states_not_in_phase(cluster, fixtures_applied):
    """`phase` is the field everyone reads and the one that hides this.

    `never-starts` is a broken pod. Its phase is Pending, which is at least not reassuring -- but
    the REASON only exists in container_states. This test pins that the summary carries it.
    """
    result = get_pods(cluster, NAMESPACE)
    broken = next(p for p in result.pods if p.name == "never-starts")
    assert broken.ready == "0/1"
    assert broken.container_states == {"never-starts": "ImagePullBackOff"}

    healthy = next(p for p in result.pods if p.name == "quiet-pod")
    assert healthy.phase == "Running"
    assert healthy.container_states == {"quiet": "running"}


# ---------------------------------------------------------------------------------------------
# describe_pod -- where "unset" and "not asked" and "refused" are three different facts
# ---------------------------------------------------------------------------------------------


def test_describe_records_which_fields_it_read(cluster, fixtures_applied):
    result = describe_pod(cluster, "quiet-pod", NAMESPACE)
    assert result.outcome is DescribeOutcome.DESCRIBED
    assert result.fields["phase"] == "Running"
    assert result.fields["containers"] == ["quiet"]
    assert "fields" in result.model_dump()

    # fields_read is the claim that makes an absence meaningful. Every name in fields_unavailable
    # must be one we actually tried to read, or the distinction it advertises is fiction.
    assert set(result.fields_unavailable) - {"events"} <= set(result.fields_read)


def test_a_field_read_and_unset_is_not_a_field_nobody_asked_for(cluster, fixtures_applied):
    """`image_pull_secrets` is unset on these fixtures. It must appear in fields_unavailable with a
    reason saying it was READ, not omitted -- otherwise its absence from `fields` is unreadable."""
    result = describe_pod(cluster, "quiet-pod", NAMESPACE)
    assert "image_pull_secrets" not in result.fields
    assert "image_pull_secrets" in result.fields_unavailable
    assert "unset" in result.fields_unavailable["image_pull_secrets"]


def test_describe_reports_the_event_read_separately_from_the_pod_read(cluster, fixtures_applied):
    """Events are their own permission. The outcome field exists so a refused event read cannot
    hide inside a successfully described pod."""
    result = describe_pod(cluster, "never-starts", NAMESPACE)
    assert result.outcome is DescribeOutcome.DESCRIBED
    assert result.events_outcome == "events_read"
    assert result.events, "an ImagePullBackOff pod always has events; the fixture may be too new"
    assert any("Failed" in e or "Pull" in e or "pull" in e for e in result.events), (
        f"expected a pull failure in the event tail, got: {result.events}"
    )


def test_a_refused_event_read_does_not_look_like_a_clean_pod(noevents_cluster, fixtures_applied):
    """`triage-agent-noevents` has pods:get but NOT events -- so the pod describes fine and the
    event tail is refused. That combination is the whole reason events_outcome is a separate field:
    an empty `events` list here is a permission fact, and for an unpullable image the cause lives
    ONLY in the events.

    This assertion is why deploy/rbac-noevents.yaml exists as a third subject. Against
    `nolog_cluster` -- which deliberately keeps its events rule -- the branch was unreachable and
    the test SKIPPED, which is this project's own failure mode inside its own suite.
    """
    result = describe_pod(noevents_cluster, "never-starts", NAMESPACE)
    assert result.outcome is DescribeOutcome.DESCRIBED, "the pod itself must still describe"
    assert result.events == []
    assert result.events_outcome == "forbidden"
    assert "events" in result.fields_unavailable
    assert any("EVENT TAIL was refused" in w for w in result.diagnostics.warnings)
    assert "event tail" in result.diagnostics.checks_skipped


def test_describing_an_absent_pod_marks_every_field_unavailable(cluster):
    """Not one field was read, so not one field's absence means anything. The contract has to say
    so field by field rather than returning an empty `fields` dict that reads like a bare pod."""
    result = describe_pod(cluster, ABSENT_POD, NAMESPACE)
    assert result.outcome is DescribeOutcome.POD_NOT_FOUND
    assert result.fields == {}
    assert result.fields_read == []
    assert len(result.fields_unavailable) >= 10
    assert result.events_outcome == "not_attempted"
    assert result.refusal is not None


# ---------------------------------------------------------------------------------------------
# top_pods -- "not measured" and "measured zero" are the same empty list and opposite facts
# ---------------------------------------------------------------------------------------------


def test_top_pods_returns_measurements_where_metrics_server_exists(cluster, metrics_available,
                                                                  fixtures_applied):
    if not metrics_available:
        pytest.skip("metrics.k8s.io is not served here; k3s bundles metrics-server, minikube does "
                    "not. test_metrics_absence_is_not_zero_usage covers the other branch.")
    result = top_pods(cluster, NAMESPACE)
    assert result.outcome is MetricsOutcome.METRICS_RETURNED
    assert result.usage, "metrics-server answered 200 but measured nothing; see NO_PODS_MEASURED"
    assert result.supports_resource_health_conclusion is True

    # Values stay as the API's own strings. Parsing '1m' as 1 overstates CPU by a thousand.
    sample = result.usage[0]
    assert isinstance(sample.cpu, str) and isinstance(sample.memory, str)
    assert any(c.isdigit() for c in sample.cpu)


def test_unmeasured_never_reads_as_healthy(cluster, nolog_cluster):
    """`supports_resource_health_conclusion` must be False for every outcome where no measurement
    happened. This is the property, so assert it over the enum rather than over one instance --
    a new outcome added later is then forced through this decision."""
    refused = top_pods(nolog_cluster, "kube-system")
    assert refused.usage == []
    assert refused.outcome in {MetricsOutcome.FORBIDDEN, MetricsOutcome.METRICS_SERVER_ABSENT}
    assert refused.supports_resource_health_conclusion is False
    assert refused.refusal is not None
    assert refused.diagnostics.checks_skipped == ["cpu usage", "memory usage"]


def test_an_absent_metrics_api_is_not_a_measurement_of_zero(cluster):
    """The branch the mutation run found nothing covering, and the worst collapse of the four.

    k3s bundles metrics-server, so pointing at the real API group here can only ever take the success
    path -- which left METRICS_SERVER_ABSENT untested and a mutant that reported it as
    NO_PODS_MEASURED surviving. An unregistered API group produces a REAL 404 from the real API
    server for the real reason: the aggregated API is not registered, exactly as when metrics-server
    is missing. See Cluster.list_pod_metrics for why the group is a parameter.
    """
    result = top_pods(cluster, NAMESPACE, metrics_group="metrics.example.invalid")

    assert result.outcome is MetricsOutcome.METRICS_SERVER_ABSENT
    assert result.usage == []
    assert result.supports_resource_health_conclusion is False
    assert result.refusal is not None
    assert "metrics-server" in result.refusal.error
    assert result.diagnostics.checks_skipped == ["cpu usage", "memory usage"]
    assert any("never measured" in w for w in result.diagnostics.warnings), (
        "the warning must say usage was never measured, not that it was low or zero"
    )
    assert any("zero" in w for w in result.diagnostics.warnings)


def test_metrics_for_an_absent_namespace_is_200_and_empty_not_a_404(cluster):
    """Second instance of the same disease, in the metrics API this time.

    MEASURED 2026-09-26: metrics.k8s.io returns 200 with zero items for a namespace that does not
    exist -- so NO_PODS_MEASURED covers "absent namespace" too, and it must not be reported as pods
    sitting idle. Asserted so the distinction between this and METRICS_SERVER_ABSENT is pinned rather
    than assumed from the enum names.
    """
    result = top_pods(cluster, ABSENT_NAMESPACE)
    assert result.outcome is MetricsOutcome.NO_PODS_MEASURED
    assert result.usage == []
    assert result.refusal is None
    assert any("NOT a pod using no resources" in w for w in result.diagnostics.warnings)


def test_the_two_unmeasured_outcomes_are_both_unsafe():
    """Pinned against the enum itself, with no cluster, so it also documents the intent.

    Stated as an exact set comparison: adding an outcome and forgetting to classify it then fails
    here instead of silently defaulting to "safe to conclude health from".
    """
    from k8s_triage.contracts import MetricsResult, Diagnostics

    def supports(outcome):
        return MetricsResult(
            outcome=outcome,
            namespace="default",
            diagnostics=Diagnostics(source="test", what_it_does_not_show="test"),
        ).supports_resource_health_conclusion

    safe = {o for o in MetricsOutcome if supports(o)}
    assert safe == {MetricsOutcome.METRICS_RETURNED, MetricsOutcome.NO_PODS_MEASURED}
    assert supports(MetricsOutcome.METRICS_SERVER_ABSENT) is False
    assert supports(MetricsOutcome.FORBIDDEN) is False


# ---------------------------------------------------------------------------------------------
# Bounds checks refuse before any I/O, so these need no cluster
# ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize("bad", ["", "   ", "x" * 64])
def test_a_bad_namespace_refuses_without_touching_the_api(bad):
    """No `cluster` fixture on purpose: passing None proves no API call is attempted, because any
    call would raise AttributeError rather than return a refusal."""
    listed = get_pods(None, bad)
    assert listed.refusal is not None
    assert listed.pods == []

    measured = top_pods(None, bad)
    assert measured.refusal is not None
    assert measured.supports_resource_health_conclusion is False
