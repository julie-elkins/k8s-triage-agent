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

## Things not to do here

- Do not add a mutating tool. There is no interrupt gate yet; the write path arrives only after the
  read path can prove what it failed to read.
- Do not add a per-operation tool for reach alone. A surface earns its names by publishing a
  contract — a refusal channel, `checks_skipped`, `what_it_does_not_show`. If the value is only
  authenticated access to an API a script could call, it belongs in one tool, not four.
- Do not name internal or private repositories in this repo. Cite the doctrine, not the codebase.
- Stage by path. Never `git add -A`, `git add .`, or `git commit -a`.
