"""The spine of the project, asserted against a real API server.

Four different things present as "the log is empty": a container that genuinely logged nothing, a
container that never started, a refused read, and a pod that does not exist. A wrapper that returns
`str` collapses all four to `""`, and a caller that branches on `if not logs:` then reports a
crash-looping workload as quiet.

Every assertion here is against a live cluster on purpose. A mock would have to decide in advance
what a 403 or an unstarted container looks like, which is precisely the thing that was wrong in the
project plan before it was measured (the plan said all three were empty strings; they are four
distinct HTTP responses).

Run with:
    export KUBECONFIG=~/.kube/k3s-finch.yaml
    kubectl apply -f deploy/rbac.yaml -f deploy/rbac-nolog.yaml -f deploy/fixtures.yaml
    uv run --extra dev pytest tests/ -ra
"""

from __future__ import annotations

import pytest

from k8s_triage.contracts import LogReadOutcome
from k8s_triage.tools import get_pod_logs

from .conftest import NAMESPACE, read_log_status

pytestmark = pytest.mark.live

ABSENT_POD = "no-such-pod-cf8a1d"
"""A name no fixture creates. Suffixed so it cannot collide with something a human left behind."""


# ---------------------------------------------------------------------------------------------
# THE CENTRAL CLAIM
# ---------------------------------------------------------------------------------------------


def test_the_four_lookalike_outcomes_are_four_different_values(cluster, nolog_cluster,
                                                               fixtures_applied):
    """One assertion, and it is the whole reason this package exists.

    Deliberately a set comparison rather than four separate asserts: four passing asserts would
    also pass if two outcomes happened to be equal, and "they are all distinct" is the property.
    """
    outcomes = {
        "logged nothing": get_pod_logs(cluster, "quiet-pod", NAMESPACE).outcome,
        "never started": get_pod_logs(cluster, "never-starts", NAMESPACE).outcome,
        "refused": get_pod_logs(nolog_cluster, "chatty-pod", NAMESPACE).outcome,
        "absent pod": get_pod_logs(cluster, ABSENT_POD, NAMESPACE).outcome,
    }
    assert outcomes == {
        "logged nothing": LogReadOutcome.CONTAINER_LOGGED_NOTHING,
        "never started": LogReadOutcome.CONTAINER_NEVER_STARTED,
        "refused": LogReadOutcome.FORBIDDEN,
        "absent pod": LogReadOutcome.POD_NOT_FOUND,
    }
    assert len(set(outcomes.values())) == 4, "two look-alike cases collapsed onto one outcome"


def test_emptiness_cannot_tell_them_apart(cluster, nolog_cluster, fixtures_applied):
    """The counterfactual: shows what a caller checking `text` would have concluded.

    If this test ever fails because one of the three grew non-empty text, the contract stopped
    being necessary -- which would be worth knowing, and is not what will happen.
    """
    three = [
        get_pod_logs(cluster, "quiet-pod", NAMESPACE),
        get_pod_logs(cluster, "never-starts", NAMESPACE),
        get_pod_logs(nolog_cluster, "chatty-pod", NAMESPACE),
    ]
    assert [r.text for r in three] == ["", "", ""]
    assert [r.bytes_returned for r in three] == [0, 0, 0]
    # ...and yet:
    assert len({r.outcome for r in three}) == 3


def test_only_two_outcomes_support_a_health_conclusion(cluster, nolog_cluster, fixtures_applied):
    """`supports_health_conclusion` is the property the diagnose node is forbidden to ignore."""
    assert get_pod_logs(cluster, "chatty-pod", NAMESPACE).supports_health_conclusion is True
    assert get_pod_logs(cluster, "quiet-pod", NAMESPACE).supports_health_conclusion is True

    assert get_pod_logs(cluster, "never-starts", NAMESPACE).supports_health_conclusion is False
    assert get_pod_logs(nolog_cluster, "chatty-pod", NAMESPACE).supports_health_conclusion is False
    assert get_pod_logs(cluster, ABSENT_POD, NAMESPACE).supports_health_conclusion is False


# ---------------------------------------------------------------------------------------------
# THE API-LEVEL FACTS THE CONTRACT RESTS ON
# ---------------------------------------------------------------------------------------------


def test_the_api_itself_distinguishes_them(cluster, nolog_cluster, fixtures_applied):
    """Pins the measurement, not our belief about it.

    If a Kubernetes upgrade changed the unstarted-container response from 400 to something else,
    `is_container_not_started` would quietly start classifying it as an unclassified failure and the
    contract test above would fail with no indication of why. This one names the cause.
    """
    assert read_log_status(cluster, "quiet-pod") == 200
    assert read_log_status(cluster, "chatty-pod") == 200
    assert read_log_status(cluster, "never-starts") == 400
    assert read_log_status(cluster, ABSENT_POD) == 404
    assert read_log_status(nolog_cluster, "chatty-pod") == 403


def test_the_python_client_default_path_still_lies(cluster, fixtures_applied):
    """Pins the library bug that `_preload_content=False` exists to dodge.

    MEASURED 2026-09-26, kubernetes 36.0.3: the default deserialiser takes `repr()` of a
    text/plain body, so an empty log arrives as the THREE-CHARACTER STRING "b''" -- truthy. This
    test asserts the bug is still present, which is the opposite of the usual direction and is the
    point: if it is ever fixed, this test fails, and whoever sees the failure learns that
    `_preload_content=False` can be reconsidered. Without it, a future reader deletes the flag
    because nothing explains it and the suite stays green until an empty log is reported as content.
    """
    raw = cluster.core.read_namespaced_pod_log(name="quiet-pod", namespace=NAMESPACE)
    assert raw == "b''", (
        "the kubernetes client's default log path no longer returns repr(bytes). Re-measure "
        "before touching Cluster.read_pod_log -- see its docstring."
    )
    assert bool(raw) is True, "an empty log is TRUTHY on the default path; this is the trap"

    # And the containment: our accessor returns real bytes.
    assert cluster.read_pod_log("quiet-pod", NAMESPACE) == b""


def test_real_log_content_survives_the_boundary(cluster, fixtures_applied):
    """A newline must still be a newline. On the default path it arrives as a literal backslash-n,
    which silently stops any multi-line pattern from matching."""
    result = get_pod_logs(cluster, "chatty-pod", NAMESPACE)
    assert result.outcome is LogReadOutcome.LOGS_RETURNED
    assert result.text == "hello from the container\n"
    assert "\\n" not in result.text
    assert result.bytes_returned == len(b"hello from the container\n")
    assert result.truncated is False


# ---------------------------------------------------------------------------------------------
# TRUNCATION -- a capped read reported as a complete one is the same class of bug
# ---------------------------------------------------------------------------------------------


def test_a_capped_read_says_so_and_names_the_cap(cluster, fixtures_applied):
    result = get_pod_logs(cluster, "chatty-pod", NAMESPACE, byte_cap=5)
    assert result.outcome is LogReadOutcome.LOGS_RETURNED
    assert result.truncated is True
    assert result.truncated_at_bytes == 5
    assert result.bytes_returned == 5
    assert result.text == "hello"
    assert any("TRUNCATED" in w for w in result.diagnostics.warnings), (
        "a truncated read must warn in words, not only in a boolean -- the caller relaying this "
        "result is often a model reading prose"
    )


def test_a_log_exactly_at_the_cap_is_not_called_truncated(cluster, fixtures_applied):
    """Off-by-one on the cap would mark every full-length read truncated.

    `hello from the container\\n` is 25 bytes, so a cap of exactly 25 must come back complete.
    Cluster.read_pod_log asks the API for cap+1 bytes precisely so this case is decidable.
    """
    result = get_pod_logs(cluster, "chatty-pod", NAMESPACE, byte_cap=25)
    assert result.bytes_returned == 25
    assert result.truncated is False
    assert result.truncated_at_bytes is None


# ---------------------------------------------------------------------------------------------
# REFUSALS CARRY A CORRECTION, NOT A RESTATEMENT
# ---------------------------------------------------------------------------------------------


def test_the_forbidden_refusal_names_the_slash_form_trap(cluster, nolog_cluster, fixtures_applied):
    """The 403 guidance has to warn about the probe, because the obvious probe returns `yes`.

    `kubectl auth can-i get pods/log` asks about a pod NAMED log and answers yes for any subject  TRAP-DEMO
    with pods:get -- MEASURED against this same nolog subject. A refusal that says "the Role needs
    pods/log" sends the reader to a probe that will confirm they already have it.
    """
    result = get_pod_logs(nolog_cluster, "chatty-pod", NAMESPACE)
    assert result.refusal is not None
    guidance = result.refusal.guidance
    assert "--subresource=log" in guidance
    assert "pods/log" in guidance, "must name the wrong form in order to warn against it"
    assert result.diagnostics.checks_skipped == ["log inspection"]
    assert any("healthy" in w for w in result.diagnostics.warnings)


def test_the_unstarted_refusal_points_at_events_not_logs(cluster, fixtures_applied):
    """For an unpullable image the reason exists ONLY in the events. Guidance that says "check the
    logs again" sends the caller back to a stream that will never exist."""
    result = get_pod_logs(cluster, "never-starts", NAMESPACE)
    assert result.refusal is not None
    assert "event" in result.refusal.guidance.lower()
    assert result.refusal.error != ""
    # The API's own message is worth relaying -- it names the actual cause.
    assert "waiting to start" in result.refusal.error


def test_an_empty_pod_name_refuses_without_calling_the_api(cluster):
    """Bounds checks run BEFORE I/O, so this refusal is reachable with no credentials at all --
    which is what lets the protocol test exercise a refusal in a pipeline."""
    result = get_pod_logs(cluster, "", NAMESPACE)
    assert result.outcome is LogReadOutcome.POD_NOT_FOUND
    assert result.refusal is not None
    assert "get_pods" in result.refusal.guidance
    assert "no API call" not in result.refusal.error  # the error says what failed, not what we did
