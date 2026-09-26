"""Fixtures for the tests that need a real API server.

Three clusters are handed out, and the two degraded ones are the point of the file. `nolog_cluster`
may list pods but may not read logs; `noevents_cluster` may read logs but may not list events. A
refusal is one of the outcomes that presents as "nothing to report", and it cannot be produced by a
mock without the mock deciding in advance what a refusal looks like.

Each degraded subject omits EXACTLY ONE rule, so its 403 can only have one cause. A single subject
missing both would produce the same 403 on either read and isolate neither.

Skips are LOUD on purpose: `addopts = -ra` in pyproject.toml prints every skip reason in the
summary, because a live suite that silently skipped is indistinguishable from one that passed.
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest
from kubernetes import client, config
from kubernetes.client.rest import ApiException

from k8s_triage.cluster import Cluster

NAMESPACE = "default"
FIXTURE_PODS = ("quiet-pod", "chatty-pod", "never-starts", "crashloop-pod")
NOLOG_SERVICE_ACCOUNT = "triage-agent-nolog"
NOEVENTS_SERVICE_ACCOUNT = "triage-agent-noevents"
NONAMESPACES_SERVICE_ACCOUNT = "triage-agent-nonamespaces"

# The hint is two BARE lines rather than one `&&` chain so it can be pasted straight into a shell
# that does not accept chaining. Only the two pods that can ever be Ready are waited on:
# `never-starts` is unpullable by design and `crashloop-pod` is restarting by design, so naming
# either here would be a 60-second pause ending in a failure that reads like a broken fixture.
APPLY_HINT = (
    "kubectl apply -f deploy/fixtures.yaml\n"
    "    kubectl wait --for=condition=Ready pod/quiet-pod pod/chatty-pod --timeout=60s"
)


# The `live` marker is declared in pyproject.toml, not by a pytest_configure hook here: pytest
# matches hook arguments BY NAME, so the hook must take a parameter called `config`, which shadows
# the `kubernetes.config` import above. Declaring it in `[tool.pytest.ini_options] markers` avoids
# the collision entirely and keeps it visible to `--strict-markers`.


@pytest.fixture(scope="session")
def anyio_backend():
    """Pin anyio's pytest plugin to asyncio only.

    Left unset it parametrizes over every installed backend, so the protocol tests would each run
    twice -- once under trio, where `stdio_client` is supported but exercises a code path nothing
    here ships against. Doubling the subprocess launches to test a backend we do not use is cost
    without coverage.
    """
    return "asyncio"


@pytest.fixture(scope="session")
def admin_configuration() -> client.Configuration:
    """The kubeconfig's own identity. Skips, rather than fails, when there is no cluster."""
    cfg = client.Configuration()
    try:
        config.load_kube_config(client_configuration=cfg)
    except Exception as exc:  # noqa: BLE001 -- config errors are a skip, not a failure
        pytest.skip(f"no usable kubeconfig ({exc}); set KUBECONFIG to a local test cluster")
    try:
        client.CoreV1Api(client.ApiClient(cfg)).list_namespaced_pod(NAMESPACE, limit=1)
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"API server at {cfg.host} unreachable ({exc})")
    return cfg


@pytest.fixture(scope="session")
def cluster(admin_configuration) -> Cluster:
    api = client.ApiClient(admin_configuration)
    return Cluster(core=client.CoreV1Api(api), custom=client.CustomObjectsApi(api))


@pytest.fixture(scope="session")
def fixtures_applied(cluster):
    """Assert the four fixture pods exist, and say how to create them if they do not.

    Checked once per session rather than per test, so a missing fixture produces one clear skip
    naming the command instead of a dozen identical ones.
    """
    listed = cluster.list_pods(NAMESPACE)
    if not hasattr(listed, "items"):
        pytest.skip(f"could not list pods in {NAMESPACE}: {listed}")
    names = {p.metadata.name for p in listed.items}
    missing = [p for p in FIXTURE_PODS if p not in names]
    if missing:
        pytest.skip(f"fixture pods missing: {', '.join(missing)}. Run: {APPLY_HINT}")
    return names


def _cluster_as(admin_configuration, service_account: str, manifest: str) -> Cluster:
    """Build a Cluster authenticated as a named ServiceAccount.

    The token is minted with `kubectl create token` rather than read from a Secret: since 1.24 a
    ServiceAccount has no auto-created token Secret, so looking for one finds nothing and reads as
    "the service account is broken".

    Host and CA come from the admin Configuration -- only the credential differs. Copying them keeps
    both clients pointed at the SAME API server, which matters because a test that accidentally
    talks to a different cluster gets a 403 for the wrong reason and still passes.
    """
    try:
        token = subprocess.run(
            ["kubectl", "create", "token", service_account, "--duration=10m"],
            capture_output=True,
            text=True,
            check=True,
            timeout=30,
        ).stdout.strip()
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired, FileNotFoundError) as exc:
        detail = getattr(exc, "stderr", "") or str(exc)
        pytest.skip(
            f"could not mint a token for {service_account} ({detail.strip()}). "
            f"Run: kubectl apply -f {manifest}"
        )

    cfg = client.Configuration()
    cfg.host = admin_configuration.host
    cfg.ssl_ca_cert = admin_configuration.ssl_ca_cert
    cfg.verify_ssl = admin_configuration.verify_ssl
    cfg.api_key = {"authorization": "Bearer " + token}
    api = client.ApiClient(cfg)
    degraded = Cluster(core=client.CoreV1Api(api), custom=client.CustomObjectsApi(api))

    # Every degraded subject must still be able to LIST pods. If it cannot, its 403 on the one
    # resource under test would pass for the wrong reason -- a subject with NO access also gets 403
    # on logs and on events, and the test then proves nothing about the specific missing rule.
    probe = degraded.list_pods(NAMESPACE)
    if not hasattr(probe, "items"):
        pytest.skip(
            f"{service_account} cannot list pods ({probe}), so its 403 would not isolate the one "
            f"omitted rule. Check {manifest} is applied."
        )
    return degraded


@pytest.fixture(scope="session")
def nolog_cluster(admin_configuration) -> Cluster:
    """Can list pods and read events. CANNOT read logs. See deploy/rbac-nolog.yaml."""
    return _cluster_as(admin_configuration, NOLOG_SERVICE_ACCOUNT, "deploy/rbac-nolog.yaml")


@pytest.fixture(scope="session")
def noevents_cluster(admin_configuration) -> Cluster:
    """Can list pods and read logs. CANNOT list events. See deploy/rbac-noevents.yaml."""
    return _cluster_as(admin_configuration, NOEVENTS_SERVICE_ACCOUNT, "deploy/rbac-noevents.yaml")


@pytest.fixture(scope="session")
def nonamespaces_cluster(admin_configuration) -> Cluster:
    """Can list pods in ANY namespace. CANNOT read a Namespace object.

    The only subject that reaches PodListOutcome.NAMESPACE_EMPTY_OR_ABSENT: it can list pods in a
    namespace it cannot prove exists. See deploy/rbac-nonamespaces.yaml for why that needs cluster
    scope, and why that is not a widening of the project's own ceiling.
    """
    return _cluster_as(
        admin_configuration, NONAMESPACES_SERVICE_ACCOUNT, "deploy/rbac-nonamespaces.yaml"
    )


@pytest.fixture(scope="session")
def metrics_available(cluster) -> bool:
    """Whether metrics.k8s.io is served here. k3s bundles metrics-server; minikube does not."""
    result = cluster.list_pod_metrics(NAMESPACE)
    return isinstance(result, dict)


def read_log_status(cluster: Cluster, pod: str) -> int | None:
    """Raw HTTP status for a log read, for tests that assert on the API rather than the contract."""
    try:
        cluster.core.read_namespaced_pod_log(
            name=pod, namespace=NAMESPACE, _preload_content=False
        )
    except ApiException as exc:
        return exc.status
    return 200


@pytest.fixture(scope="session")
def kubeconfig_path(admin_configuration) -> str:
    """The kubeconfig file the MCP server subprocess must be pointed at.

    Depends on `admin_configuration` so a missing cluster produces that fixture's one clear skip
    rather than a second, differently-worded one. Resolved EXPLICITLY rather than left to the
    subprocess's own default: a server that silently fell back to `~/.kube/config`, or to an
    in-cluster config, would answer about a DIFFERENT cluster, and the equivalence test would then
    report agreement about nothing. `KUBECONFIG` may legitimately hold several
    colon-separated paths, and the client merges them, so the variable is passed through whole
    rather than split -- picking the first entry would quietly change which cluster is meant.
    """
    explicit = os.environ.get("KUBECONFIG")
    if explicit:
        return explicit
    default = Path.home() / ".kube" / "config"
    if not default.exists():
        pytest.skip(
            "KUBECONFIG is unset and ~/.kube/config does not exist, so the server subprocess "
            "cannot be pointed at the same cluster as the in-process client."
        )
    return str(default)
