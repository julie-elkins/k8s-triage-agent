# Working in this repo

A read-only Kubernetes triage agent. Four MCP tools over a cluster, plus (from phase 3) a LangGraph
graph that calls them. The design goal is not "diagnose the incident" — it is **report what it could
not check**, so that a gap in the evidence never arrives as a clean bill of health.

Read `src/k8s_triage/contracts.py` before changing anything. It is the product; the rest of the
package is plumbing that fills it in.

## The one rule

**Every result is an outcome enum. Never branch on an empty collection.**

```python
# WRONG, in every case, including the ones that look safe
if not result.logs: ...
if len(result.pods) == 0: ...

# RIGHT
if result.outcome is LogReadOutcome.CONTAINER_LOGGED_NOTHING: ...
if not result.supports_health_conclusion: ...
```

An empty value here has three or four different causes, and only one of them is good news. The
dangerous branch is never the loud failure — it is the middle one, the case a reasonable person
reports as "nothing wrong". A 403 and a genuinely quiet container hand back the same empty string,
and the agent that cannot tell them apart declares a broken workload healthy, *confidently*, because
there were no errors.

Three derived properties exist so callers do not have to know the enum by heart. Prefer them:

- `PodListResult.confirms_the_namespace_exists` — true only when existence was **proven**
- `LogReadResult.supports_health_conclusion`
- `MetricsResult.supports_resource_health_conclusion`

## The tools, and the order to call them in

| tool | when |
|---|---|
| `get_pods` | **first, always** — the only tool that reports which pod names exist |
| `describe_pod` | a pod that will not start; for an unpullable image the reason is ONLY in the events |
| `get_pod_logs` | what a running container said |
| `top_pods` | resource pressure across the namespace |

`get_pods` first is not a style preference. The other three take a pod name, and a guessed name can
resolve to a real and unrelated pod — the reply then looks entirely successful.

## The graph

`intake → resolve_target → (describe ‖ logs ‖ metrics) → diagnose → present_findings → human_gate →
act_on_decision`. The README draws it; `tests/test_orchestration.py` asserts it from
`compiled.get_graph()`, so change the wiring and the topology test tells you.

Four rules, and each one is a decision somebody will otherwise "simplify":

1. **The fan-out is three-way and `get_pods` is the resolve step.** Do not make the four tools peers.
   Three of them take a pod name and only `get_pods` proves which names exist.
2. **Upstream stops, lateral continues, and position decides which.** `resolve_target` failing halts
   the run — everything below needs a pod name. A fan-out branch failing records its section in
   `sections_unavailable` by name and the run continues. Never let a lateral failure take the run
   down, and never let an upstream one through.
3. **`CANNOT_SAY` is the default and is not an error.** `NO_PROBLEM_FOUND` is reachable only when
   `withheld` is empty; `BROKEN` is tested first and does not consult `withheld`, because positive
   evidence of a fault stands on its own. Assert `may_claim_healthy` as well as the verdict — a test
   on the chosen value alone passes on an implementation that got there by luck.
4. **`human_gate` contains nothing but `interrupt()`.** Not a tidiness rule — see gotcha 8.
5. **`diagnose` has two nets under a fan-out branch, and the second one can forge the first one's
   report.** A branch that raises lands in `sections_unavailable` via the reducer; a branch that
   returns nothing without raising is caught by the join's own absence check. MEASURED while
   mutation-testing the reducer: with the merge broken so one of two simultaneous failures is
   dropped, the absence check silently refills the lost section with its generic "produced no result
   and did not report a failure" reason — so the section list is still complete and the
   `ConnectionResetError` is gone. **Assert the reason text, never just the section names.** A test
   on the keys alone passes over a fan-in that loses every reason it was given.

`intake` is the only node forbidden to touch the cluster, which is the graph-level echo of "bounds
checks run before any I/O": it makes the malformed-input refusal reachable with no cluster at all.

`SECTIONS` names the fan-out branches once so `diagnose` iterates rather than mentioning each by
hand. That is the difference between a join that reports a missing section and one that reports the
sections its author remembered. A fourth branch not added there is caught by a test.

The graph takes a `Toolbelt` — `LocalToolbelt` in-process, `McpToolbelt` over stdio to the shipped
server. Both must satisfy the same protocol and agree on the same cluster; that equivalence test is
the only thing that catches an MCP wrapper whose signature drifted from its Python one. Note that
`runtime_checkable` `isinstance` compares **method names only**, not signatures, which is why there
is a separate signature comparison and a live equivalence test rather than one protocol check.

## Gotchas, in the order they will bite

1. **`Cluster.read_pod_log` must keep `_preload_content=False` and must keep returning `bytes`.**
   Without it the client returns `repr(bytes)` as a `str`, so an empty log is the truthy
   three-character string `"b''"` and real newlines become a literal backslash and `n`. There is a
   test asserting the bug is still present on the default path; if it fails, the client fixed it.
2. **A pod list cannot see a missing namespace.** It returns 200 and an empty list either way. Only a
   cluster-scoped `Namespace` GET separates them, which the agent's Role cannot make on purpose,
   which is why `NAMESPACE_EMPTY_OR_ABSENT` exists. Do not widen the Role to "fix" it, and do not
   turn it into a refusal — the pod read succeeded, and a refusal would send a caller into a retry
   loop over a working call.
3. **Bounds checks run before any I/O.** Keep it that way. It is what makes the stdio protocol test
   runnable with no credentials, and it is why `Cluster` loads its kubeconfig lazily rather than in
   `__init__`.
4. **Parameter prose goes in `Annotated[..., Field(description=...)]`, never in an `Args:` block.**
   FastMCP does not lift `Args:` into the input schema; it publishes the empty string, and the tool
   list still looks well documented. Moving prose back into the docstring because it reads better
   there is a silent regression, and there is a test that catches it.
5. **stdout IS the MCP transport.** `logging` to stderr only; never `print`.
6. **`kubectl auth can-i get pods/log` lies.** The slash form asks about a pod *named* `log` and
   answers `yes` to anyone with pods-get. Probe with `--subresource=log`. `test_no_slash_form.py`
   forbids the slash form alongside `can-i` in every code and config file (not in Markdown); a line
   that has to quote it carries the marker `TRAP-DEMO`, and the fix is the marker, not a reword.
   Note that `pods/log` on its own is the *correct* spelling inside an RBAC rule — the test requires
   `can-i` on the same line, which is why `deploy/rbac.yaml` does not trip it.
7. **`kubectl` flag precedence is last-occurrence-wins**, and `--all` in an empty namespace never
   consults the authorizer at all — so a permission probe written that way passes without asking.
8. **The interrupted node REPLAYS from its first line on resume.** MEASURED against langgraph
   1.2.12: completed nodes are restored, the interrupted one runs again, and partial reducer writes
   from the first attempt are discarded. So anything above `interrupt()` happens twice per approval —
   wasteful now, a double mutation the moment phase 5 adds a write tool, and invisible to any
   single-run test. `human_gate` is empty for that reason and a test over the parsed AST enforces
   it with an **allowlist** of permitted calls. Do not replace that with a grep for forbidden words:
   the first version did, and matched `"cluster"` inside the interrupt payload's own prose.
9. **A checkpoint round-trip silently downgrades a Pydantic model to a `dict`.** MEASURED under
   `LANGGRAPH_STRICT_MSGPACK=true`, which langgraph's own warning names as the coming default: no
   exception, no warning, derived properties gone, and `len(state["pods"]["pods"])` still works —
   this project's own forbidden branch, arriving through the framework. `checkpointing.py` fixes it
   with an allowlist **discovered** from `contracts.py` rather than hand-listed, because a
   hand-listed one fails silently the first time a model is added. The fix has the same silent
   failure mode as the defect: `allowed_msgpack_modules=[("k8s_triage.contracts",)]` is accepted and
   blocks everything anyway. Pass class objects or `(module, qualname)` pairs. Also:
   `SqliteSaver.from_conn_string` takes no `serde`, which is why the connection is built by hand.
10. **Pin langgraph by reading the installed version, not from memory.** The first pass here wrote
    `langgraph>=0.6,<0.7` and resolved a whole major behind without any error; 1.2.12 is current and
    pairs with `langgraph-checkpoint-sqlite` **3.x**, a separately versioned distribution.
11. **`phase` says `Running` for the whole life of a container that has never once stayed up**, and
    `container_states` **flickers**: `CrashLoopBackOff` while the kubelet sits out the backoff,
    `Error` for the moment after each restart. `Error` is not in `BROKEN_WAITING_REASONS`, so at a
    randomly sampled instant the only positive evidence may be the restart count — which is why that
    branch is load-bearing and why no test here asserts a single sampled reason string. MEASURED on
    `crashloop-pod`, k3s 1.34, 2026-09-26.
12. **`crashloop-pod` is the one fixture with `restartPolicy: Always`, and that is not incidental.**
    Under `Never` a container exiting 1 goes to phase `Failed` with `restartCount` 0 — no crash loop,
    no `CrashLoopBackOff`, nothing for the incident tests to find.
13. **A SAMPLE PRESENTED WITHOUT ITS DENOMINATOR IS A CLAIM ABOUT THE WHOLE.** This is the same
    absence-vs-zero rule one level up, and phase 4 found it four times: the report showed
    `events[-3:]` (dropping the one `Warning` on a restarting pod), `splitlines()[-1]` of the log
    (dropping the `FATAL` line on about half of all runs, since stdout and stderr interleave by flush
    order), a namespace-wide `top_pods` result as evidence about one pod that was not in it, and —
    in the test gate itself — a pass count from `grep -c PASSED` that a printing test silently
    undercounts. Every sample rendered anywhere now carries `N of M`, and the numerator is asserted
    as well as the denominator. Choosing which items to keep goes **by index, never by value**: two
    events can carry byte-identical text and a value filter collapses them.
14. **Kubernetes EXPIRES events (`--event-ttl`, default 1h), so "no events" means two things.** An
    empty event list was withheld on unconditionally, which made `NO_PROBLEM_FOUND` unreachable for
    every pod older than an hour — nearly all of them in a real cluster. It surfaced only because the
    fixtures happened to be 62 minutes old: the suite was green for the first hour after every apply,
    so what it had was a passing **window**, not a passing property. `diagnose` now dates the pod from
    `fields["start_time"]`; expiry explains an old pod's silence, nothing explains a young one's, and
    an undateable pod is a **third answer** rather than a default. The TTL is an assumption, not a
    measurement — the flag is on the control plane and this agent's Role is namespaced — so both
    branches print the figure they used.
15. **A hedge that fires on every pod carries no information.** `NO_PROBLEM_FOUND` was unreachable
    twice over, once via gotcha 14 and once because `describe_pod` lists a field it read and found
    UNSET in `fields_unavailable` (deliberate; a live test pins it) while the join withheld on every
    entry — and `image_pull_secrets` and `owner` are unset on every plain pod. Derive the distinction
    from the contract's own structure, `set(fields_read) - set(fields)`, never by matching the reason
    prose. Note that the opposite mistake — trusting `fields_unavailable` wholesale — is
    behaviourally invisible against any real pod and survived the entire live suite; only a
    hand-built stub pair separates them.
16. **`cli.py` prints freely and `server.py` must never be able to reach it**, directly or
    transitively, because stdout IS the MCP transport (gotcha 5). Pinned by a subprocess test against
    `sys.modules` rather than by reading import lines — the hazard is a shared helper pulled in two
    levels down, which an AST check on `server.py` passes happily.

## Tests

```sh
./scripts/run-tests.sh            # needs the cluster in README.md
./scripts/run-tests.sh --offline  # no cluster
```

**Never report a bare `pytest` run as green.** Most of the absence proofs need a live API server, so
a missing cluster, a deleted fixture pod or a missing ServiceAccount turns them into skips — and a
skipped absence test is this project's own failure mode, committed inside its own test suite. The
script refuses a run whose skip count is wrong for the mode, and it is the only thing that does.

Four ServiceAccounts, each degraded one missing exactly **one** rule (`pods/log`, `events`,
`namespaces`). Keep it to one omission per subject: a subject missing two produces the same 403
either way and isolates neither. `rbac-nonamespaces.yaml` is a ClusterRole by deliberate exception,
with an allowlist entry and a test that the exemption is still justified — do not bind the real
ServiceAccount to it and do not copy it into a deployment.

When adding a test that asserts an absence, check it is actually **reachable** first. The event-refusal
branch was unreachable against the log-degraded subject and the test silently skipped for as long as
it took to notice.

**A red live run is the fixtures, not the code, when a pod is too YOUNG.** A pod younger than
metrics-server's scrape interval is absent from `top_pods` altogether, which is what
`NO_PODS_MEASURED` documents; `kubectl top pods` until both running fixtures appear. That one cannot
be fixed in the manifest — a pod is young right after any apply — so it is documented and waited on.

There used to be a second way, a fixture **shelf life**, and it is worth knowing why it is gone
rather than just that it is. The two running pods ran `sleep 3600` under `restartPolicy: Never`, so an
hour after the apply they had `Completed` and four live tests went red naming the pod, indistinguishable
from a regression except by age. It was documented as a hazard first, on the reasoning that a
never-exiting fixture would cost an absence proof. That was wrong, and checking took one grep:
`NO_PODS_MEASURED` is proved against an **absent namespace** (`tests/test_live_absence.py`), every
`quiet-pod`/`chatty-pod` test needs them `Running`, one of them asserts `result.usage` is non-empty,
and nothing depended on the value `3600`. The exit behaviour and the scrape interval had been
conflated. Both pods now block on `tail -f /dev/null`. **The general shape: before documenting a
defect as a hazard to live with, check what actually depends on the thing you think you would lose** —
the documentation is the more expensive option when the fix turns out to be one word.

The phase 3 files: `tests/test_orchestration.py` (topology, ordering, halts, degradation, the
verdict acceptance test), `tests/test_checkpointing.py` (resume identity, the replay, the serde
downgrade), `tests/test_toolbelt_equivalence.py` (live; both belts must agree), and
`tests/test_mcp_seam.py` (credential-free; the three malformed-wire-reply cases a working server
cannot produce on demand, via a fake portal). `tests/stub_toolbelt.py` is the scripted belt the
graph tests share — its `RAISE` sentinel is how a branch is made to fail.

The phase 4 files: `tests/test_live_incident.py` (the planted incident end to end, the flicker, the
kubelet reason strings, the event tail, the two verdict regressions, and the labelled corpus with its
trivial baseline) and `tests/test_cli.py` (credential-free; the gate's absent default, decision
provenance, and the server-must-not-import-the-CLI subprocess check).

The floors in `run-tests.sh` are a **collection check, not a coverage target**: 151 live and 110
offline against a measured 163 and 120. Raise them when a phase lands, not per test — a floor pinned
to the exact count trains the next person to bump the number without reading why it is there.

**Both counts come from pytest's own summary line, and that is a fix rather than a preference.** The
gate used to count `^tests/.* PASSED` result lines and undercounted by exactly one, because a test
that writes to the real stdout (the corpus table, via `capsys.disabled()`) pushes its own ` PASSED`
onto a line that no longer starts with the nodeid. Undercounting passes fails CLOSED and is merely
confusing; **the identical bug on the skip grep fails OPEN**, and "0 skipped" over a suite whose
absence proofs did not run is the one result this script exists to refuse. Never count `-v` lines here.

## Things not to do here

- Do not add a mutating tool. There is no interrupt gate yet; the write path arrives only after the
  read path can prove what it failed to read.
- Do not add a per-operation tool for reach alone. A surface earns its names by publishing a
  contract — a refusal channel, `checks_skipped`, `what_it_does_not_show`. If the value is only
  authenticated access to an API a script could call, it belongs in one tool, not four.
- Do not name internal or private repositories in this repo. Cite the doctrine, not the codebase.
- Stage by path. Never `git add -A`, `git add .`, or `git commit -a`.
