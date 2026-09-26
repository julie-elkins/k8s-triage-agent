# k8s-triage-agent

A read-only Kubernetes triage agent built on LangGraph, whose design goal is **reporting what it
could not check**.

> **Status: in progress.** The RBAC ceiling, the four read-only tools, the LangGraph graph and one
> planted incident driven end to end are done, with their absence tests, a stdio protocol test, a
> checkpointer and a human approval gate (phases 1–4 of 6). **Its accuracy has a floor, not a
> score:** four labelled pods, on which it is right four times and the trivial always-broken
> baseline is right twice. Four cases cannot bound a hit rate and no percentage is computed from
> them anywhere — what they rule out is that the trivial policy would have done as well. Nothing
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
because every one of them is a trap the next person walks into, and in every case **the wrong answer
is the reassuring one**.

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

### A checkpoint turns a Pydantic contract back into a plain dict, and says nothing

Measured 2026-09-26 against langgraph 1.2.12. Under `LANGGRAPH_STRICT_MSGPACK=true` — which
langgraph's own deprecation warning names as the coming default — a model written into graph state
comes back from the checkpointer as a `dict`:

```python
restored = serde.loads_typed(serde.dumps_typed({"v": pod_list_result}))["v"]
type(restored)                       # -> dict, not PodListResult
restored.confirms_the_namespace_exists   # AttributeError
len(restored["pods"])                # works fine -- and is the branch this project forbids
```

No exception, no warning at the point of use. The derived properties this entire design rests on —
`supports_health_conclusion`, `confirms_the_namespace_exists` — simply cease to exist, and what is
left behind is a shape that supports exactly the length check the contracts were built to make
impossible. **The project's own failure mode, arriving through the framework rather than through
the code.** It is silent, and it only appears on the resumed half of a run, so a single-pass test
never sees it.

The fix is `JsonPlusSerializer(allowed_msgpack_modules=...)`, and **the fix has the same silent
failure mode as the defect**, which is the part worth writing down. `[("k8s_triage.contracts",)]`
— the reading the parameter name invites — is accepted without complaint and blocks every type
anyway. What works is `(module, qualname)` pairs, or the class objects themselves, which is what
`checkpointing.py` passes: a class cannot drift out of step with its own name. The allowlist is
*discovered* from the module rather than hand-listed, because a hand-listed one fails silently the
first time a model is added, and there is a test asserting the wrong shape is still wrong.

### The interrupted node runs again from its first line

Measured 2026-09-26 against langgraph 1.2.12. On `Command(resume=...)`, nodes that completed before
the interrupt are restored and **not** re-executed — but the node that interrupted replays from the
top. A counter in a three-node probe graph read `['a', 'gate']` at the pause and
`['a', 'gate', 'gate', 'after']` after the resume; partial reducer writes from the first attempt are
discarded.

So anything above `interrupt()` happens twice per approval. On a read-only surface that is merely
wasteful. The moment phase 5 puts a mutating tool below the gate it is a double-scale — and a
single-run test cannot see it, because it executes the node once. `human_gate` therefore contains
nothing but the `interrupt()` call, which is enforced by a test over the parsed AST rather than
argued in a comment. An earlier version of that test grepped the function body for `"cluster"` and
failed on the word appearing in the interrupt payload's own prose; a denylist of names cannot tell a
call from a sentence, so it is an allowlist over `ast.Call` nodes.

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

## The graph

```
        START
          │
        intake ──────────────────── halted ──┐   no cluster call is made before this point
          │                                  │
    resolve_target  (get_pods) ── halted ────┤   UPSTREAM: if this fails, the run STOPS
          │                                  │
    ┌─────┼─────┐                            │   LATERAL: a branch that fails names its
    │     │     │                            │   section unavailable; the others still report
describe logs  top_pods                      │
    │     │     │                            │
    └─────┼─────┘                            │
       diagnose   ← the JOIN, and the only node allowed to reach a conclusion
          │                                  │
   present_findings ◄────────────────────────┘
          │
      human_gate   ← interrupt(); a halted run never reaches it
          │
    act_on_decision   ← where remediation WOULD go. There is no mutating tool yet.
          │
         END
```

`src/k8s_triage/graph.py` is deliberately the least interesting file here — the documented shapes,
nothing clever, so a reviewer who knows LangGraph can read it in one pass and spend their attention
on `contracts.py`. The topology above is asserted from `compiled.get_graph()` in
`tests/test_orchestration.py`, not trusted from this drawing.

**Three things in it are decisions rather than plumbing.**

*The fan-out is three-way, not four.* The four tools are not peers: `describe_pod` and
`get_pod_logs` take a pod name, and `get_pods` is the only tool that reports which pod names exist.
Fanning all four out would let a branch describe a pod before anything had established it was real —
and a guessed-but-resolving pod name returns a genuine record belonging to something else, so the
reply looks entirely successful. `get_pods` **is** the resolve step. `top_pods` is namespace-scoped
and could technically run alongside it; it stays in the fan-out, because if the namespace turns out
to be a typo then a measurement of it is not a partial result worth keeping.

*Upstream stops, lateral continues* — and which one a failure is, is decided by position in the
graph rather than by severity. An unreadable pod list halts the run and says so, because every
remaining step needs a pod name. A crashed metrics branch is reported by name in
`sections_unavailable` and the other two branches still deliver. A pipeline that cannot tell those
apart has not mapped its dependency graph.

*The verdict is three-valued, and the default is the middle one.*

| verdict | reachable when |
|---|---|
| `broken` | positive evidence of a fault was **read** — a waiting reason, or a non-zero restart count |
| `cannot_say` | **the default.** Some check did not run, or ran and could not be interpreted |
| `no_problem_found` | **only** when every evidence source both ran and supported a conclusion |

`broken` is tested first and does not consult the withheld list: a seen `CrashLoopBackOff` is not
downgraded because the metrics branch was unavailable. Only the *absence* of a fault needs complete
evidence. And `cannot_say` is not an error — a run that reports it has succeeded at the thing this
project is about.

`Findings` carries a `may_claim_healthy` property that says whether `no_problem_found` was even
*available*, independently of what was chosen. The acceptance test asserts both: a test that only
checks the chosen verdict passes on an implementation that got there by luck.

### Running it

The graph takes a `Toolbelt`, and there are two implementations of that one interface.
`LocalToolbelt` calls the functions in-process. `McpToolbelt` calls **the shipped MCP server** over
stdio, re-validating each `structuredContent` dict back into its model at the seam — because handing
the graph a raw dict works right up until `diagnose` asks for `supports_health_conclusion`, and the
tempting fix at that moment is to re-derive the property in the caller, which is the exact bug the
contracts exist to prevent.

`tests/test_toolbelt_equivalence.py` requires the two to agree, which is the only test in the
repository that can catch a tool whose MCP wrapper drifted from its Python signature —
`test_protocol.py` checks the published *schema*, and this checks the *answer*. Without it the
server would be an artifact the project's own agent does not use, which is the first thing a
reviewer should ask about.

```python
from k8s_triage.checkpointing import sqlite_checkpointer
from k8s_triage.graph import compile_graph, initial_state
from k8s_triage.toolbelt import LocalToolbelt
from k8s_triage.cluster import Cluster
from langgraph.types import Command

config = {"configurable": {"thread_id": "incident-4417"}}
with sqlite_checkpointer("runs.sqlite") as saver:
    app = compile_graph(LocalToolbelt(Cluster()), saver)
    app.invoke(initial_state("pod will not start", "default"), config)
    print(app.get_state(config).values["report"])   # paused at human_gate
    app.invoke(Command(resume=True), config)        # or resume="decline"
```

The checkpointer is a required argument with no default: `interrupt()` needs one, and without it the
failure is at run time rather than at compile time. Making it mandatory converts that into a
signature. With `sqlite_checkpointer` the resume can happen in a **different process** — there is a
test that proves it by recording the first process's pid in state and finding it in the report the
second process emits, which is the only honest form of "provably the same run". A same-process
resume cannot distinguish a restored checkpoint from a graph that simply kept going.

## One real incident, end to end

The milestone the build exists to reach: a genuine `CrashLoopBackOff`, planted in
`deploy/fixtures.yaml` rather than conjured with `kubectl run`, driven through the whole graph to the
approval gate. `crashloop-pod` runs a container that echoes one line to stdout, one to stderr, and
exits 1 on an unresolvable `DATABASE_URL`. It is the only fixture with `restartPolicy: Always` —
under `Never` a container exiting 1 goes to phase `Failed` with `restartCount` 0 and there is no
crash loop to find at all.

```sh
export KUBECONFIG=~/.kube/k3s-finch.yaml
python -m k8s_triage.cli --pod crashloop-pod --decline
```

```
VERDICT: BROKEN
crashloop-pod in default is not running: CrashLoopBackOff.

Namespace: default   Target pod: crashloop-pod

WHAT WAS READ
  - get_pods: crashloop-pod phase=Running ready=0/1 restarts=15 containers={'checkout-api': 'CrashLoopBackOff'}
  - get_pods: container waiting reason(s) CrashLoopBackOff -- positive evidence of a fault
  - get_pod_logs: logs_returned, 126 bytes, last 2 of 2 line(s): 'starting checkout-api' / 'FATAL: cannot resolve database host from DATABASE_URL=postgres://nonexistent-host.invalid:5432/checkout'
  - describe_pod events (3 of 5 shown): Normal Created: Created container: checkout-api | Normal Pulled: Container image "busybox:1.36" already present on machine | Warning BackOff: Back-off restarting failed container checkout-api in pod crashloop-pod_default(9cfacaa4-...)
  - top_pods: metrics_returned, chatty-pod cpu=38774n mem=360Ki, quiet-pod cpu=49079n mem=368Ki

WHAT THIS REPORT CANNOT TELL YOU
  - Whether resource pressure is involved for crashloop-pod specifically: the namespace metrics read succeeded and returned 2 pod(s), but crashloop-pod was NOT among them. A pod whose container is not currently running is unmeasured, which is not the same as measured at zero.

================================================================================================
PAUSED AT THE APPROVAL GATE. The graph is checkpointed; nothing below this point has run.
================================================================================================

Decision: DECLINE (from the --decline flag, not typed by a human)

DECLINED -- no action taken. The findings above stand as the deliverable.
```

Four things in that output are there because driving a real incident found them missing, and all four
shipped green through phase 3. Each is now a named regression test.

**`last 2 of 2 line(s)`, not the last line.** The report rendered `splitlines()[-1]`. The container
writes to both streams, they interleave by flush order, and the `FATAL` line naming the cause was the
last one on roughly half of all runs — so the deliverable was nondeterministically missing its
answer, with the verdict still correct and still `BROKEN`.

**`(3 of 5 shown)`, and the `Warning` is one of the three.** The report showed `events[-3:]`, which on
a pod mid-restart is three `Normal`s: the one `Warning` explaining the restarts fell off the end. The
fix selects Warnings first and by **index** rather than by value, because two events can carry
byte-identical text and a value filter collapses them.

**The metrics withholding.** `top_pods` succeeded, returned two pods, and did not include the one
under investigation — metrics-server does not measure a container that is not currently up. A
successful read that missed its target had been reported as evidence about the target. Every
crash-looping pod and every young pod lands in that case, which is to say exactly the pods anyone is
triaging.

**`NO_PROBLEM_FOUND` was unreachable.** Not "rare" — *unreachable*, against any real pod, in two
separate ways. `describe_pod` reports a field it read and found unset in `fields_unavailable`, and
the join withheld on every entry there, so the two optional fields that are unset on every plain pod
kept `withheld` non-empty forever. And an empty event list was withheld on unconditionally, while
Kubernetes **expires** events after `--event-ttl` (default 1h) — so the hedge also fired on every pod
older than an hour, which in a real cluster is nearly all of them.

That second one is the phase's most useful finding, because of how it surfaced. The suite was green
for the first hour after every fixture apply and went red at 62 minutes. What it had was a passing
*window*, not a passing property, and no amount of re-running inside the window would have shown it.
The fix dates the pod: expiry explains silence on an old pod, nothing explains it on a young one, and
an undateable pod is a third answer rather than a default.

```
VERDICT: NO_PROBLEM_FOUND
No problem found with quiet-pod in default. Every check ran and was interpretable.
...
  - describe_pod events: none recorded, and the pod is 4590s old against an assumed 3600s retention window, so its early history has EXPIRED rather than been read as empty. Nothing from the first minutes of this pod's life is in reach of this report.

WHAT THIS REPORT CANNOT TELL YOU
  (nothing -- every check ran and was interpretable)
```

The expired history is still **disclosed** — it just no longer blocks a conclusion. Withholding on it
and not mentioning it are two different failures, and the second one is a report that read no history
and does not say so.

### Its accuracy has a floor, not a score

Four labelled pods, and the agent is right on four of them:

| pod | label | what makes it that |
|---|---|---|
| `crashloop-pod` | BROKEN | container exits 1; `CrashLoopBackOff` and a climbing restart count |
| `never-starts` | BROKEN | unpullable image; the reason is **only** in the events |
| `quiet-pod` | NO_PROBLEM_FOUND | running, ready, and it has never written to stdout |
| `chatty-pod` | NO_PROBLEM_FOUND | running, ready, and noisy |

**Four cases cannot bound a hit rate, and no percentage is computed from them anywhere.** What the
corpus can do is falsify one specific claim in both directions, which is why the baseline is in the
test: an "always answer BROKEN" agent scores 2 of 4 here *by construction*, so 4 of 4 is not a
restatement of "the labels were easy". `quiet-pod` and `chatty-pod` are both NO_PROBLEM_FOUND on
purpose — a corpus where every healthy pod looks identical cannot separate an agent from a coin.

The honest reading is that this is a floor under a demonstration, not a measured accuracy. A real
evaluation needs a corpus where the labels are contested, and phase 5's two-arm null run is the first
step towards one.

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
silently. Do not `kubectl wait` on `never-starts` or on `crashloop-pod` — the first is *supposed*
never to become ready, and the second is supposed never to stay up.

**Then wait for the first metrics scrape before running the suite.** A pod younger than
metrics-server's scrape interval is absent from `top_pods` entirely rather than reported at zero,
which is correct behaviour and is exactly what `NO_PODS_MEASURED` documents — so running the suite
immediately after the apply above fails one live test for a reason that is not a defect:

```sh
kubectl top pods   # repeat until quiet-pod and chatty-pod both appear (~60s on this cluster)
```

**That wait is documented rather than fixed, and the distinction is worth stating.** A pod is young
immediately after any apply, whatever it then runs, so no change to the manifest can remove it; the
only fixes available are waiting or lowering metrics-server's resolution, and the second one would
mean tuning the cluster so that a test never observes the behaviour the project exists to report.
The absence is the fixture here.

**A previous version of the fixtures also had a shelf life, and that one WAS a defect.** Both
running pods used to `sleep 3600` under `restartPolicy: Never`, so about an hour after the apply they
were `Completed` and four live tests went red — three log-outcome assertions plus the `top_pods` one,
which requires non-empty usage. The failures named the pod and read as a code regression, with the
pod age as the only distinguishing evidence. It was first documented as a known hazard on the
grounds that a long-lived fixture might weaken the absence proofs; that reasoning was wrong.
`NO_PODS_MEASURED` is proved against an **absent namespace**, not against a young or terminated pod,
and nothing in the suite asserts a terminated pod at all — so the shelf life was pure cost. The pods
now block forever on `tail -f /dev/null` and the re-apply step is gone. Do not reintroduce a bounded
`sleep`; `deploy/fixtures.yaml` says so at more length, including why it is not `sleep infinity`.

**A pod's EVENTS have a shelf life that no manifest can change, and that one belongs in the code.**
Kubernetes expires events after the API server's `--event-ttl`, default one hour, so an hour after
the apply `quiet-pod` and `chatty-pod` have none at all. That used to make `NO_PROBLEM_FOUND`
unreachable for them, which is documented above as the phase-4 defect with a fuse on it. It is fixed
in `diagnose` rather than worked around here: expiry accounts for an old pod's silence and nothing
accounts for a young one's. So there is no re-apply step and no age ceiling on a live run — but if a
report ever hedges on a missing event list for a pod that is plainly old, that is the defect back,
not a fixture problem.

Pod ages are still the first thing to read on a red live run, since a deleted or evicted fixture
produces the same shape:

```sh
kubectl get pods
```

## Tests

```sh
uv sync --extra dev
./scripts/run-tests.sh            # needs a cluster; 163 tests, 0 skipped
./scripts/run-tests.sh --offline  # no cluster; 120 run, 43 skip with reasons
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

Mutation coverage is three harnesses outside the repo (26 mutants for the tools, 37 for the graph and
the checkpointer, 22 for the incident, the report's sampling and the CLI — 85, all killed). They are
not committed here because they rewrite `src/` in place; what each one checks at the end is that
`src/` is byte-identical to where it started. They are deliberately separate, because each set
collapses a distinction at a different level. The tool mutants collapse one *inside* a single call.
The graph mutants collapse one in the **join** — a section that was never read reported as a section
that was read and found clean, which is invisible to every per-tool test because every tool involved
returned exactly what it was asked for. The incident mutants collapse a **sample into a census**: an
event list shown without saying how many events there were, a log excerpt without its line count, a
namespace-wide metrics read presented as a measurement of one pod.

Two results from that third run are worth stating because they are the argument for bothering. Six
of its twenty-two mutants are killed by exactly one test each, all six written this phase. And on
its first run two mutants survived — one of them the original defect, re-inserted: a test asserting
`"of 2 line(s)"` appeared in the report passed while the report showed one line of two, because the
denominator is computed from the log and stays right when the numerator is wrong. The test was
passing on a coin flip. That is the failure the harness is for; the suite could not have told me.

## Scope, honestly

This runs one graph over one incident on a local single-node cluster. It is not a fleet
controller, it has no multi-cluster story, and it does not remediate anything yet — a write path
only arrives after the read path can prove what it failed to read. Things a real engagement would
add, and the reasons they are omitted here, are listed at the end of the writeup (phase 6).
