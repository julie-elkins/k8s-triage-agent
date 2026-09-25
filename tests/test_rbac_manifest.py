"""Static assertions about the RBAC manifests. No cluster required, so these run in CI.

deploy/verify-rbac.sh proves the ceiling against a live API server; it needs a cluster and
therefore cannot gate a commit. These tests gate the commit. They are not redundant with each
other: the script catches a cluster that disagrees with the manifests, these catch a manifest
edit that widens the ceiling before it is ever applied.
"""

from pathlib import Path

import pytest
import yaml

DEPLOY = Path(__file__).resolve().parent.parent / "deploy"

READ_VERBS = {"get", "list", "watch"}
WRITE_VERBS = {
    "create",
    "update",
    "patch",
    "delete",
    "deletecollection",
    "impersonate",
    "escalate",
    "bind",
}


def _docs(name):
    return [d for d in yaml.safe_load_all((DEPLOY / name).read_text()) if d]


def _roles(name):
    return [d for d in _docs(name) if d["kind"] == "Role"]


@pytest.mark.parametrize("manifest", ["rbac.yaml", "rbac-nolog.yaml"])
def test_no_write_verb_anywhere(manifest):
    """The read-only ceiling, asserted against the verb list rather than described in a comment."""
    for role in _roles(manifest):
        for rule in role["rules"]:
            granted = set(rule["verbs"])
            assert not granted & WRITE_VERBS, (
                f"{manifest}: Role {role['metadata']['name']} grants "
                f"{sorted(granted & WRITE_VERBS)} on {rule['resources']}"
            )
            assert granted <= READ_VERBS, (
                f"{manifest}: Role {role['metadata']['name']} grants unrecognised verbs "
                f"{sorted(granted - READ_VERBS)} -- if this is deliberate, widen READ_VERBS "
                f"explicitly so the decision is reviewable"
            )


@pytest.mark.parametrize("manifest", ["rbac.yaml", "rbac-nolog.yaml"])
def test_no_wildcards(manifest):
    """A wildcard would satisfy every other test here while granting everything."""
    for role in _roles(manifest):
        for rule in role["rules"]:
            for field in ("verbs", "resources", "apiGroups"):
                assert "*" not in rule.get(field, []), (
                    f"{manifest}: wildcard in {field} of Role {role['metadata']['name']}"
                )


@pytest.mark.parametrize("manifest", ["rbac.yaml", "rbac-nolog.yaml"])
def test_roles_are_namespaced_not_cluster_wide(manifest):
    """A ClusterRole with these same rules would read every namespace's pods."""
    kinds = {d["kind"] for d in _docs(manifest)}
    assert "ClusterRole" not in kinds, f"{manifest}: ClusterRole escapes the namespace boundary"
    assert "ClusterRoleBinding" not in kinds, f"{manifest}: ClusterRoleBinding does too"
    for doc in _docs(manifest):
        if doc["kind"] in {"Role", "RoleBinding", "ServiceAccount"}:
            assert doc["metadata"].get("namespace") == "default", (
                f"{manifest}: {doc['kind']} {doc['metadata']['name']} has no explicit namespace; "
                f"it would land wherever kubectl's current context points"
            )


def _log_rules(manifest):
    return [
        rule
        for role in _roles(manifest)
        for rule in role["rules"]
        if "pods/log" in rule["resources"]
    ]


def test_production_subject_can_read_logs():
    assert _log_rules("rbac.yaml"), (
        "rbac.yaml must grant pods/log -- get_pod_logs is one of the four tools"
    )


def test_degraded_subject_CANNOT_read_logs():
    """THE OMISSION IS THE FIXTURE. Assert it, so a well-meaning 'fix' fails loudly.

    rbac-nolog.yaml exists to produce a caller that sees a pod and cannot read its log -- the
    third cause of an empty log read. Someone tidying the manifests will eventually notice the
    two files differ by one rule and 'correct' it. Without this test that edit is silent, and the
    absence-vs-zero tests downstream start passing for the wrong reason: not because the code
    distinguishes refusal from silence, but because refusal has stopped happening.
    """
    assert not _log_rules("rbac-nolog.yaml"), (
        "rbac-nolog.yaml must NOT grant pods/log. Its whole purpose is to lack that permission; "
        "see the comment at the top of the file before changing it."
    )


def test_the_two_subjects_differ_by_exactly_the_log_rule():
    """Pin the fixture's validity, not just its existence.

    If the degraded subject also lost, say, pods-get, it would fail log reads for a second reason
    and the test using it would no longer isolate the refusal case.
    """

    def rule_set(manifest):
        return {
            (tuple(sorted(r["resources"])), tuple(sorted(r["verbs"])))
            for role in _roles(manifest)
            for r in role["rules"]
        }

    only_in_full = rule_set("rbac.yaml") - rule_set("rbac-nolog.yaml")
    only_in_nolog = rule_set("rbac-nolog.yaml") - rule_set("rbac.yaml")
    assert only_in_nolog == set(), f"degraded subject has rules the real one lacks: {only_in_nolog}"
    assert only_in_full == {(("pods/log",), ("get",))}, (
        f"the two subjects must differ by exactly the pods/log rule, but differ by: {only_in_full}"
    )
