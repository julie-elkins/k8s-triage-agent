"""Static assertions about the RBAC manifests. No cluster required, so these run in CI.

deploy/verify-rbac.sh proves the ceiling against a live API server; it needs a cluster and
therefore cannot gate a commit. These tests gate the commit. They are not redundant with each
other: the script catches a cluster that disagrees with the manifests, these catch a manifest
edit that widens the ceiling before it is ever applied.

MANIFESTS ARE DISCOVERED, NOT LISTED. An earlier version parametrized over a hand-written pair of
filenames, and adding a third and fourth fixture subject left both of them entirely unchecked while
the suite stayed green -- including the only file in the directory containing a ClusterRole, which
is precisely the file the ceiling tests exist for. A hand-maintained list of things to check is a
list that silently stops covering the thing you just added.
"""

from pathlib import Path

import pytest
import yaml

DEPLOY = Path(__file__).resolve().parent.parent / "deploy"

MANIFESTS = sorted(p.name for p in DEPLOY.glob("rbac*.yaml"))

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

SHIPPED = "rbac.yaml"
"""The only manifest describing what the agent actually runs as. The rest are test fixtures."""

CLUSTER_SCOPED_BY_DESIGN = {"rbac-nonamespaces.yaml"}
"""Fixtures allowed to use a ClusterRole, each for a reason written at the top of its own file.

An allowlist rather than a loosened assertion: a new manifest reaching for cluster scope has to be
added here deliberately, and test_the_cluster_scope_exemption_is_still_justified checks that every
name in it exists and is still a fixture.
"""


def _docs(name):
    return [d for d in yaml.safe_load_all((DEPLOY / name).read_text()) if d]


def _roles(name):
    """Every Role AND ClusterRole. A ceiling test that skipped ClusterRoles would pass on the one
    manifest where a write verb would do the most damage."""
    return [d for d in _docs(name) if d["kind"] in {"Role", "ClusterRole"}]


def test_the_manifests_were_actually_discovered():
    """Guards the discovery itself. A glob that matches nothing makes every parametrized test below
    collect zero cases and report as a pass."""
    assert len(MANIFESTS) >= 2, f"expected the rbac manifests in {DEPLOY}, found {MANIFESTS}"
    assert SHIPPED in MANIFESTS


@pytest.mark.parametrize("manifest", MANIFESTS)
def test_no_write_verb_anywhere(manifest):
    """The read-only ceiling, asserted against the verb list rather than described in a comment."""
    roles = _roles(manifest)
    assert roles, f"{manifest}: no Role or ClusterRole found, so this test checked nothing"
    for role in roles:
        for rule in role["rules"]:
            granted = set(rule["verbs"])
            assert not granted & WRITE_VERBS, (
                f"{manifest}: {role['kind']} {role['metadata']['name']} grants "
                f"{sorted(granted & WRITE_VERBS)} on {rule['resources']}"
            )
            assert granted <= READ_VERBS, (
                f"{manifest}: {role['kind']} {role['metadata']['name']} grants unrecognised verbs "
                f"{sorted(granted - READ_VERBS)} -- if this is deliberate, widen READ_VERBS "
                f"explicitly so the decision is reviewable"
            )


@pytest.mark.parametrize("manifest", MANIFESTS)
def test_no_wildcards(manifest):
    """A wildcard would satisfy every other test here while granting everything."""
    for role in _roles(manifest):
        for rule in role["rules"]:
            for field in ("verbs", "resources", "apiGroups"):
                assert "*" not in rule.get(field, []), (
                    f"{manifest}: wildcard in {field} of {role['kind']} {role['metadata']['name']}"
                )


@pytest.mark.parametrize("manifest", MANIFESTS)
def test_roles_are_namespaced_not_cluster_wide(manifest):
    """A ClusterRole with these same rules would read every namespace's pods."""
    kinds = {d["kind"] for d in _docs(manifest)}
    if manifest in CLUSTER_SCOPED_BY_DESIGN:
        assert "ClusterRole" in kinds, (
            f"{manifest} is on the cluster-scope allowlist but has no ClusterRole. Remove it from "
            f"CLUSTER_SCOPED_BY_DESIGN -- a stale exemption silently excuses the next edit."
        )
    else:
        assert "ClusterRole" not in kinds, f"{manifest}: ClusterRole escapes the namespace boundary"
        assert "ClusterRoleBinding" not in kinds, f"{manifest}: ClusterRoleBinding does too"

    for doc in _docs(manifest):
        if doc["kind"] in {"Role", "RoleBinding", "ServiceAccount"}:
            assert doc["metadata"].get("namespace") == "default", (
                f"{manifest}: {doc['kind']} {doc['metadata']['name']} has no explicit namespace; "
                f"it would land wherever kubectl's current context points"
            )


def test_the_shipped_manifest_is_never_cluster_scoped():
    """Stated separately from the parametrized test above so it cannot be silenced by an allowlist
    edit. rbac.yaml is the containment boundary for the whole project; it is not a fixture and no
    exemption applies to it."""
    assert SHIPPED not in CLUSTER_SCOPED_BY_DESIGN
    kinds = {d["kind"] for d in _docs(SHIPPED)}
    assert "ClusterRole" not in kinds and "ClusterRoleBinding" not in kinds


def test_the_cluster_scope_exemption_is_still_justified():
    """Every exempted name must exist and must not be the shipped manifest."""
    for name in CLUSTER_SCOPED_BY_DESIGN:
        assert name in MANIFESTS, f"{name} is exempted but no longer exists"
        assert name != SHIPPED


# ---------------------------------------------------------------------------------------------
# THE OMISSIONS ARE THE FIXTURES. Each degraded subject lacks exactly one rule.
# ---------------------------------------------------------------------------------------------


def _resource_rules(manifest, resource):
    return [
        rule
        for role in _roles(manifest)
        for rule in role["rules"]
        if resource in rule["resources"]
    ]


def test_production_subject_can_read_logs():
    assert _resource_rules(SHIPPED, "pods/log"), (
        "rbac.yaml must grant pods/log -- get_pod_logs is one of the four tools"
    )


@pytest.mark.parametrize(
    "manifest,missing_resource",
    [
        ("rbac-nolog.yaml", "pods/log"),
        ("rbac-noevents.yaml", "events"),
        ("rbac-nonamespaces.yaml", "namespaces"),
    ],
)
def test_each_degraded_subject_still_lacks_its_one_rule(manifest, missing_resource):
    """THE OMISSION IS THE FIXTURE. Assert it, so a well-meaning 'fix' fails loudly.

    Each of these files exists to produce one refusal that is otherwise unreachable. Someone tidying
    the manifests will eventually notice a fixture differs from rbac.yaml by one rule and 'correct'
    it. Without this test that edit is silent, and the absence tests downstream start passing for
    the wrong reason: not because the code distinguishes refusal from silence, but because the
    refusal has stopped happening.
    """
    assert manifest in MANIFESTS, f"{manifest} is missing; the fixture it provides is unreachable"
    assert not _resource_rules(manifest, missing_resource), (
        f"{manifest} must NOT grant {missing_resource}. Its whole purpose is to lack that "
        f"permission; read the comment at the top of the file before changing it."
    )


@pytest.mark.parametrize(
    "manifest,present_resource",
    [
        # Each degraded subject must keep everything else, or its refusal stops isolating one rule.
        ("rbac-nolog.yaml", "pods"),
        ("rbac-nolog.yaml", "events"),
        ("rbac-noevents.yaml", "pods"),
        ("rbac-noevents.yaml", "pods/log"),
        ("rbac-nonamespaces.yaml", "pods"),
        ("rbac-nonamespaces.yaml", "events"),
    ],
)
def test_each_degraded_subject_keeps_everything_else(manifest, present_resource):
    """Pin the fixture's validity, not just its existence.

    If the no-log subject also lost pods-get, it would fail log reads for a second reason and the
    test using it would no longer isolate the refusal case -- it would prove only that a subject
    with no access gets a 403, which is true of any resource.
    """
    assert _resource_rules(manifest, present_resource), (
        f"{manifest} lost its {present_resource} rule, so its 403 no longer isolates one omission"
    )


def test_nolog_differs_from_the_shipped_subject_by_exactly_the_log_rule():
    """The strongest form of the above, available only for the namespaced fixture whose rule set is
    otherwise identical to the shipped Role."""

    def rule_set(manifest):
        return {
            (tuple(sorted(r["resources"])), tuple(sorted(r["verbs"])))
            for role in _roles(manifest)
            for r in role["rules"]
        }

    only_in_full = rule_set(SHIPPED) - rule_set("rbac-nolog.yaml")
    only_in_nolog = rule_set("rbac-nolog.yaml") - rule_set(SHIPPED)
    assert only_in_nolog == set(), f"degraded subject has rules the real one lacks: {only_in_nolog}"
    assert only_in_full == {(("pods/log",), ("get",))}, (
        f"the two subjects must differ by exactly the pods/log rule, but differ by: {only_in_full}"
    )
