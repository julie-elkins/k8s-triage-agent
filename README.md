# k8s-triage-agent

A read-only Kubernetes triage agent built on LangGraph, whose design goal is **reporting what it
could not check**.

> **Status: in progress.** RBAC and its proofs are done (phase 1 of 6). The tools and the graph are
> not built yet. Nothing here has run in production, and the README will say so until it has.

## The problem it is actually about

Reading a pod's logs can return an empty string for at least three different reasons:

1. the container ran and logged nothing,
2. the container never started, so there is nothing to log,
3. the read was **refused** by RBAC, and the log may be full of the answer.

All three hand back the same empty string. An agent that cannot distinguish them reports a broken
workload as healthy — confidently, because there were no errors. So every tool here has to make
*"I did not check this"* a distinguishable result from *"I checked, and it was clean"*, and the
tests have to prove the distinction against a real API server rather than a mocked 403.

That is also why `deploy/rbac-nolog.yaml` exists: a second, deliberately crippled ServiceAccount
that can see a pod and cannot read its log, so case 3 can be produced for real.

## Why RBAC comes first

The permission boundary is the only part of an agent that a model cannot argue with. Prompts and
tool descriptions are advisory; a `delete` that is not in the Role fails at the API server whatever
the graph decided. So the ceiling is built and proved before anything that could call it exists.

`deploy/verify-rbac.sh` asserts that ceiling against a live cluster — it exits non-zero if the
cluster disagrees with the manifests. `tests/` asserts the same properties statically, so a manifest
edit that widens the ceiling fails before it is ever applied.

## One finding worth the whole phase

Measured against kubectl v1.34.12 and Kubernetes v1.34.1, on a subject granted `pods: [get, list]`
and **not** `pods/log`:

| probe | answer | exit |
|---|---|---|
| `kubectl auth can-i get pods/log` | `yes` | 0 |
| `kubectl auth can-i get pods --subresource=log` | `no` | 1 |

`kubectl auth can-i` takes `VERB [TYPE \| TYPE/NAME]`, so the slash form asks *"may I get a pod
**named** `log`"* — the name slot, not a subresource. `get pods/totalnonsense-xyzzy` also returns
`yes`, which is the proof; `get secrets/log` returns `no`, which is the control.

Any subject with pods-get therefore answers `yes` to every slash form. A log-permission preflight
written the obvious way reports access as available when it is not — and **the wrong answer is the
reassuring one**, so nothing looks broken until an empty log gets reported as a healthy container.
Exactly the failure the project exists to prevent, sitting inside the check meant to prevent it.

`tests/test_no_slash_form.py` pins this as a repo-wide literal, because a comment saying "use the
subresource form" does not survive the next edit.

## Reproducing the cluster

Needs a container runtime — [Finch](https://github.com/runfinch/finch) or Docker. Substitute
`docker` for `finch` throughout if that is what you have.

```sh
finch vm start
finch pull rancher/k3s:v1.34.1-k3s1
finch run -d --name k3s --privileged \
  -p 6443:6443 --tmpfs /run --tmpfs /var/run \
  rancher/k3s:v1.34.1-k3s1 server --disable traefik --tls-san 127.0.0.1 --tls-san localhost
finch exec k3s cat /etc/rancher/k3s/k3s.yaml > ~/.kube/k3s-finch.yaml
export KUBECONFIG=~/.kube/k3s-finch.yaml
```

`--tls-san 127.0.0.1` is the one flag people lose an hour to: the API server's certificate has to
contain the address you dial it by, and without it the rejection reads like an auth failure.

Keep kubectl within one minor version of the server — 1.34 here. A wider skew is unsupported and
kubectl will say so.

Then:

```sh
kubectl apply -f deploy/rbac.yaml
kubectl apply -f deploy/rbac-nolog.yaml
./deploy/verify-rbac.sh
```

## Tests

```sh
uv venv
uv pip install -e '.[dev]'
pytest
```

The suite needs no cluster. The live proofs are `deploy/verify-rbac.sh`, which does.

## Scope, honestly

This runs one graph over one incident on a local single-node cluster. It is not a fleet
controller, it has no multi-cluster story, and it does not remediate anything yet — a write path
only arrives after the read path can prove what it failed to read. Things a real engagement would
add, and the reasons they are omitted here, are listed at the end of the writeup (phase 6).
