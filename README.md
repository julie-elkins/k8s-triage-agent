# k8s-triage-agent

A read-only Kubernetes triage agent built on LangGraph, whose design goal is **reporting what it
could not check**.

> **Status: in progress.** The RBAC ceiling and the four read-only tools are done, with their
> absence tests and a stdio protocol test (phases 1–2 of 6). The graph is not built yet. Nothing
> here has run in production, and the README will say so until it has.

## The problem it is actually about

Reading a pod's logs can return an empty string for four different reasons:

1. the container ran and logged nothing,
2. the container never started, so there is nothing to log,
3. the read was **refused** by RBAC, and the log may be full of the answer,
4. the pod is gone, and you are reading about something that no longer exists.

All four hand back the same empty string. An agent that cannot distinguish them reports a broken
workload as healthy — confidently, because there were no errors. So every tool here has to make
*"I did not check this"* a distinguishable result from *"I checked, and it was clean"*, and the
tests have to prove the distinction against a real API server rather than a mocked 403.

**The collapse is not inherited from Kubernetes.** Measured against k3s v1.34.1, the four cases are
four different HTTP responses:

| case | response |
|---|---|
| logged nothing | `200`, zero bytes |
| never started | `400`, *container … is waiting to start* |
| refused | `403` |
| pod absent | `404` |

The API server distinguishes all four. Every layer above it throws the distinction away — `kubectl
logs` prints nothing for the first and an error to stderr for the rest, and the Python client
collapses them further still. So the four `LogReadOutcome` values are not an abstraction invented
here; they are what the wire already said, carried up instead of discarded.

That is also why there are **four** ServiceAccounts in `deploy/`. Each degraded one is missing
exactly one rule, so a 403 it produces can only have one cause — a subject missing two rules would
produce the same 403 either way and isolate neither.

| manifest | subject | missing |
|---|---|---|
| `rbac.yaml` | `triage-agent` | nothing — this is the shipped ceiling |
| `rbac-nolog.yaml` | `triage-agent-nolog` | `pods/log` |
| `rbac-noevents.yaml` | `triage-agent-noevents` | `events` |
| `rbac-nonamespaces.yaml` | `triage-agent-nonamespaces` | `namespaces` (and cluster-scoped by design — see its header) |

## Why RBAC comes first

The permission boundary is the only part of an agent that a model cannot argue with. Prompts and
tool descriptions are advisory; a `delete` that is not in the Role fails at the API server whatever
the graph decided. So the ceiling is built and proved before anything that could call it exists.

`deploy/verify-rbac.sh` asserts that ceiling against a live cluster — it exits non-zero if the
cluster disagrees with the manifests. `tests/` asserts the same properties statically, so a manifest
edit that widens the ceiling fails before it is ever applied.

## Findings that changed the code

Each of these was measured, and each one moved a line. They are here rather than in a commit message
because every one of them is a trap the next person walks into, and in all four cases **the wrong
answer is the reassuring one**.

### `kubectl auth can-i get pods/log` answers `yes` to a subject that cannot read logs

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

### An empty log arrives from the Python client as the three-character string `b''`

Measured with kubernetes-client 36.0.3 against k3s v1.34.1:

```python
v1.read_namespaced_pod_log("quiet-pod", "default")
# -> "b''"   <- a str of length 3, and therefore TRUTHY
v1.read_namespaced_pod_log("quiet-pod", "default", _preload_content=False).data
# -> b''     <- length 0, falsy
```

The default path deserialises a `text/plain` body by taking `repr()` of the bytes. So `if not logs:`
is **False for an empty log**, and a truthiness check reports an empty log as log content. It also
corrupts real logs: `hello\n` arrives as the literal characters `b'hello\n'`, so every newline
becomes a backslash and an `n`, and a grep for a stack trace silently stops matching.

`Cluster.read_pod_log` passes `_preload_content=False` and returns **bytes, never `str`**, which
keeps the fix at the boundary. A test asserts the bug is still present on the default path, so the
day the client fixes it we find out by that test failing rather than by never looking again.

### A pod list cannot see a missing namespace

Measured 2026-09-26 against k3s v1.34.1. `list_namespaced_pod` on a namespace that does not exist
returns **HTTP 200 with an empty list** — byte-identical in shape to a real empty namespace.
`kubectl get pods -n does-not-exist` prints *No resources found* and exits 0, exactly as it does for
an empty one.

Only a **cluster-scoped** `Namespace` GET separates them, and the triage agent's Role is namespaced
on purpose, so it cannot make that call: `kubectl auth can-i get namespaces
--as=system:serviceaccount:default:triage-agent` answers `no` by design.

The honest result is therefore a third outcome, `NAMESPACE_EMPTY_OR_ABSENT`, which says the
distinction was unavailable and names the missing permission in `checks_skipped`. It is deliberately
**not** reported as a refusal: the pod read succeeded, and calling it a refusal would send a caller
into a retry loop over a call that is working correctly. Widening pod access does not help — the
project's own permission ceiling is why the question stays open, and that belongs in the answer.

### FastMCP does not publish an `Args:` block, and takes no `version`

Measured against mcp 1.30.0. Two silent ones, both caught by `tests/test_protocol.py` rather than by
reading:

- A Google-style `Args:` section in a tool docstring **does not reach the input schema.** The whole
  docstring becomes the tool `description`, which reads well to a human, and every parameter's
  `description` comes back as the empty string. An earlier draft of `server.py` had careful
  per-argument guidance for all eight parameters and published eight empty strings. Only
  `Annotated[T, Field(description=...)]` reaches a parameter.
- `FastMCP.__init__` takes no `version`, and the lowlevel server it wraps defaults its own to
  `None`, so an unset version is reported blank to every client at `initialize`. The only route is
  the private `mcp._mcp_server.version`.

One more, from the test dependencies: **`pytest-anyio` on PyPI is a placeholder at version 0.0.0**
that installs no plugin, so `@pytest.mark.anyio` tests are collected and silently never run. anyio
ships its own pytest plugin; depend on `anyio` and define an `anyio_backend` fixture.

## The four tools

Read-only, and read `outcome` on every one of them. The MCP surface is `src/k8s_triage/server.py`;
the contracts it publishes are `src/k8s_triage/contracts.py`, which is the actual product — four
thin wrappers around `kubectl` would be four extra names for a model to choose wrongly among, and
the reason these earn their names is that each result distinguishes outcomes the raw call collapses.

| tool | answers | the empty value that is not good news |
|---|---|---|
| `get_pods` | what exists here, and each container's state | `[]` — empty, absent, refused, or unconfirmable |
| `get_pod_logs` | what the container said | `""` — quiet, never started, refused, or gone |
| `describe_pod` | why it will not start, including the event tail | `[]` events — none recorded, or refused |
| `top_pods` | CPU and memory per pod | `[]` — measured nothing, or nothing was measurable |

Call `get_pods` first. It is the only tool that reports which pod names exist, and the other three
take a pod name — a guessed name can resolve to a real and unrelated pod, and the reply looks
entirely successful.

```sh
uv run python -m k8s_triage.server   # stdio; stdout IS the transport
```

### Real calls, real replies

Against the fixtures in `deploy/fixtures.yaml` on the k3s cluster below. `quiet-pod` runs and logs
nothing; `never-starts` cannot pull its image.

`get_pods(namespace="default")` — note that `phase` says `Running` for a healthy pod and `Pending`
for the broken one, but the *reason* exists only in `container_states`:

```json
{
  "outcome": "pods_found",
  "namespace": "default",
  "pods": [
    {"name": "quiet-pod", "phase": "Running", "ready": "1/1", "restarts": 0,
     "container_states": {"quiet": "running"}},
    {"name": "never-starts", "phase": "Pending", "ready": "0/1", "restarts": 0,
     "container_states": {"never-starts": "ImagePullBackOff"}}
  ],
  "diagnostics": {
    "source": "list pods in default -> 200, 3 pod(s)",
    "what_it_does_not_show": "Why any pod is in its current state. `phase` says Running for a pod whose container is crash-looping; read container_states for that.",
    "warnings": [],
    "checks_skipped": []
  },
  "refusal": null
}
```

`get_pod_logs(pod="quiet-pod")` and `get_pod_logs(pod="never-starts")` return the **same empty
text** and different outcomes. This is the whole project in two replies:

```json
{
  "outcome": "container_logged_nothing",
  "text": "", "bytes_returned": 0,
  "diagnostics": {
    "source": "read pods/log for quiet-pod -> 200, 0 bytes",
    "warnings": ["This is a REAL empty log (HTTP 200, zero bytes), not a failed read. Distinguish it from container_never_started and forbidden before concluding anything."],
    "checks_skipped": []
  },
  "refusal": null
}
```

```json
{
  "outcome": "container_never_started",
  "text": "", "bytes_returned": 0,
  "diagnostics": {
    "source": "read pods/log for 'never-starts'",
    "what_it_does_not_show": "Any log content, because none exists yet. This is NOT a quiet container; it is a broken one.",
    "warnings": ["The workload is failing to start. An absence of log errors here is the absence of a log, not the absence of errors."],
    "checks_skipped": ["log inspection"]
  },
  "refusal": {
    "error": "container in pod 'never-starts' has not started: container \"never-starts\" in pod \"never-starts\" is waiting to start: trying and failing to pull image",
    "guidance": "There is no log stream yet. Read container_states from get_pods and the event tail from describe_pod -- for an image that cannot be pulled, the reason is in the events, never in the logs."
  }
}
```

`top_pods(namespace="default")` on the same three pods returns **two** measurements. `never-starts`
is absent from the list rather than reported at zero, which is the correct answer and the one most
easily misread:

```json
{
  "outcome": "metrics_returned",
  "usage": [
    {"name": "chatty-pod", "cpu": "0", "memory": "368Ki"},
    {"name": "quiet-pod", "cpu": "0", "memory": "364Ki"}
  ],
  "diagnostics": {
    "source": "metrics.k8s.io for default -> 200, 2 pod(s) measured",
    "what_it_does_not_show": "Requests and limits, so this cannot say whether a pod is near its ceiling. Values are a single scrape, not an average, and a pod younger than the scrape interval will be missing entirely rather than reported as zero."
  }
}
```

`cpu: "0"` is the API server's own string, kept unparsed on purpose: `1m` CPU and `1` CPU differ by
a factor of a thousand, and a parser is one more place to lose that.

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
kubectl apply -f deploy/rbac-noevents.yaml
kubectl apply -f deploy/rbac-nonamespaces.yaml
kubectl apply -f deploy/fixtures.yaml
./deploy/verify-rbac.sh
```

Apply the fixtures from that file rather than with `kubectl run`, which names the container after
the pod: the tests assert container names, and hand-made pods drift from the committed manifest
silently. Do not `kubectl wait` on `never-starts` — it is *supposed* never to become ready.

## Tests

```sh
uv sync --extra dev
./scripts/run-tests.sh            # needs a cluster; 80 tests, 0 skipped
./scripts/run-tests.sh --offline  # no cluster; 53 run, 27 skip with reasons
```

**Run the script, not bare `pytest`.** A green `pytest` here can mean the absence tests never ran:
they need a live API server, and a skip is exactly what a missing cluster, a missing fixture pod or a
deleted ServiceAccount produces. The script fails a run that reports skips when it should not, which
is the difference between "the distinctions hold" and "nothing checked them" — the project's own
failure mode, committed inside its own test suite.

The offline mode is not a lesser version of the same thing. Every test in it refuses **before** any
I/O, which is a real property of the tools rather than a testing convenience, and it is why
`Cluster` loads its kubeconfig lazily: `tests/test_protocol.py` starts the server as a real
subprocess over stdio with `KUBECONFIG` and `HOME` pointed at paths that do not exist, and asserts
that it cannot reach a cluster before asserting that it refuses anyway.

Mutation coverage is a harness outside the repo (26 mutants at the time of writing, each one
collapsing a single absence distinction). It is not committed here because it rewrites `src/` in
place; what *is* committed is that the tree must be clean when it finishes.

## Scope, honestly

This runs one graph over one incident on a local single-node cluster. It is not a fleet
controller, it has no multi-cluster story, and it does not remediate anything yet — a write path
only arrives after the read path can prove what it failed to read. Things a real engagement would
add, and the reasons they are omitted here, are listed at the end of the writeup (phase 6).
