"""The only module that talks to the Kubernetes API.

Everything else consumes `contracts.py` models. Keeping the client in one place is what makes the
tools testable without a cluster, and it is also the containment point for the log-read trap below,
which is the kind of thing that gets reintroduced the moment two modules call the same API.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass

from kubernetes import client, config
from kubernetes.client.rest import ApiException

# stdout IS the MCP transport. Never print here.
log = logging.getLogger(__name__)

DEFAULT_LOG_BYTE_CAP = 64_000

METRICS_GROUP = "metrics.k8s.io"
METRICS_VERSION = "v1beta1"
"""The aggregated metrics API. Served by metrics-server, which k3s bundles and minikube does not."""


@dataclass(frozen=True)
class ApiFailure:
    """An API error reduced to the two things the contracts branch on."""

    status: int
    message: str

    @property
    def is_forbidden(self) -> bool:
        return self.status == 403

    @property
    def is_not_found(self) -> bool:
        return self.status == 404

    @property
    def is_container_not_started(self) -> bool:
        """HTTP 400 from a log read means the container has no stream yet.

        MEASURED 2026-09-26 against k3s v1.34.1 -- an ImagePullBackOff pod returns
        400 Bad Request with message 'container "x" in pod "y" is waiting to start:
        image can't be pulled'. The status alone is enough to classify it; the message is matched
        only to keep an unrelated 400 from being labelled as a container state.
        """
        return self.status == 400 and "waiting to start" in self.message


def api_failure(exc: ApiException) -> ApiFailure:
    """Pull the human message out of an ApiException body.

    The `.reason` attribute is the HTTP reason phrase ("Bad Request"), not the Kubernetes message,
    so it cannot distinguish a container-not-started 400 from any other 400.
    """
    message = ""
    if exc.body:
        try:
            message = json.loads(exc.body).get("message", "")
        except (ValueError, AttributeError):
            message = str(exc.body)
    return ApiFailure(status=exc.status or 0, message=message)


class Cluster:
    """Thin, read-only accessors. Each returns either a value or an ApiFailure.

    CONSTRUCTION TOUCHES NOTHING. `load_kube_config` runs on first API use, not in `__init__`, and
    that is load-bearing rather than tidiness: the tool layer validates its arguments before it makes
    any call, so a bounds refusal must be reachable with no kubeconfig and no credentials at all.
    Loading config eagerly here would make the server's own protocol test require a live cluster --
    and a protocol test that cannot run in a pipeline is one that stops running.
    """

    def __init__(
        self,
        core: client.CoreV1Api | None = None,
        custom: client.CustomObjectsApi | None = None,
    ):
        self._core = core
        self._custom = custom
        self._configured = core is not None and custom is not None

    def _configure(self) -> None:
        if not self._configured:
            config.load_kube_config()
            self._configured = True

    @property
    def core(self) -> client.CoreV1Api:
        self._configure()
        if self._core is None:
            self._core = client.CoreV1Api()
        return self._core

    @property
    def custom(self) -> client.CustomObjectsApi:
        self._configure()
        if self._custom is None:
            self._custom = client.CustomObjectsApi()
        return self._custom

    # -- pods ---------------------------------------------------------------------------------

    def list_pods(self, namespace: str):
        try:
            return self.core.list_namespaced_pod(namespace=namespace)
        except ApiException as exc:
            return api_failure(exc)

    def read_namespace(self, name: str):
        """Read the Namespace object, to tell an EMPTY namespace from an ABSENT one.

        MEASURED 2026-09-26 against k3s v1.34.1: `list_namespaced_pod` on a namespace that does not
        exist returns **HTTP 200 with an empty item list**, not 404. `kubectl get pods -n nope`
        prints "No resources found in nope namespace" and exits 0, exactly as it does for a real
        empty namespace. The API itself conflates the two on a LIST; only this GET separates them.

        This call is CLUSTER-SCOPED, so the project's own namespaced Role cannot make it --
        `kubectl auth can-i get namespaces --as=...:triage-agent` answers `no` by design. Callers
        must therefore treat a 403 here as "the distinction was unavailable", NOT as an answer.
        """
        try:
            return self.core.read_namespace(name=name)
        except ApiException as exc:
            return api_failure(exc)

    def read_pod(self, name: str, namespace: str):
        try:
            return self.core.read_namespaced_pod(name=name, namespace=namespace)
        except ApiException as exc:
            return api_failure(exc)

    def list_events(self, name: str, namespace: str):
        try:
            return self.core.list_namespaced_event(
                namespace=namespace, field_selector=f"involvedObject.name={name}"
            )
        except ApiException as exc:
            return api_failure(exc)

    # -- logs ---------------------------------------------------------------------------------

    def read_pod_log(self, name: str, namespace: str, container: str | None = None,
                     byte_cap: int = DEFAULT_LOG_BYTE_CAP):
        """Return raw log BYTES, or an ApiFailure. Never a str.

        `_preload_content=False` IS LOAD-BEARING AND MUST NOT BE REMOVED. MEASURED 2026-09-26,
        kubernetes-client 36.0.3 against k3s v1.34.1:

            v1.read_namespaced_pod_log("quiet-pod", "default")
                -> the 3-character STRING  "b''"    len 3, TRUTHY
            v1.read_namespaced_pod_log(..., _preload_content=False).data
                -> b''                              len 0, falsy

        The default path deserialises a text/plain body by taking `repr()` of the bytes, so an
        EMPTY LOG COMES BACK AS THE THREE-CHARACTER STRING b'' -- and `if not logs:` is therefore
        **False for an empty log**. A truthiness check reports an empty log as log content. It also
        corrupts real logs: "hello\\n" arrives as the literal 25 characters b'hello\\n', so every
        newline becomes a backslash-n and any grep for a stack trace silently stops matching.

        Returning bytes rather than str keeps the fix at the boundary: a caller that gets bytes
        cannot accidentally re-enter the default path, and `len(b"") == 0` is honest.
        """
        try:
            response = self.core.read_namespaced_pod_log(
                name=name,
                namespace=namespace,
                container=container,
                limit_bytes=byte_cap + 1,  # +1 so a log exactly at the cap is not called truncated
                _preload_content=False,
            )
            return response.data
        except ApiException as exc:
            return api_failure(exc)

    # -- metrics ------------------------------------------------------------------------------

    def list_pod_metrics(
        self, namespace: str, group: str = METRICS_GROUP, version: str = METRICS_VERSION
    ):
        """Read metrics.k8s.io. A 404 here means metrics-server is ABSENT, not that pods are idle.

        `group` and `version` are parameters for ONE reason: they make the absent-metrics-server
        branch reachable on a cluster that has metrics-server. k3s bundles it, so pointing at the
        real group can only ever produce the success path there, and the 404 branch -- which carries
        the most dangerous of this project's collapses, unmeasured reported as idle -- was covered by
        nothing. A test passes an unregistered group and gets a REAL 404 from the real API server,
        for the real reason: the aggregated API is not registered. That is the same response and the
        same cause as a missing metrics-server, not a stand-in for it.

        Callers in `tools.py` never pass them. If you find yourself wanting to, you are reaching for
        a different metrics API and should add a method rather than re-point this one.
        """
        try:
            return self.custom.list_namespaced_custom_object(
                group=group, version=version, namespace=namespace, plural="pods"
            )
        except ApiException as exc:
            return api_failure(exc)
