#!/usr/bin/env bash
# Assert the agent's permission ceiling against a live API server.
#
# This is not documentation of intent -- it FAILS if the cluster disagrees with the manifests.
# Run it after applying deploy/rbac.yaml and deploy/rbac-nolog.yaml. Paste its output into the PR.
#
# ONE TRAP, MEASURED, WORTH MORE THAN THE REST OF THIS FILE:
#
#   kubectl auth can-i get pods/log          -> yes   (WRONG, exit 0)   TRAP-DEMO
#   kubectl auth can-i get pods --subresource=log -> no  (CORRECT, exit 1)
#
# `kubectl auth can-i` takes VERB [TYPE | TYPE/NAME], so the slash form asks "may I get a pod
# *named* log" -- a name, not a subresource. Proof it is the name slot: `get pods/totalnonsense-xyzzy`
# also returns yes. Any Role granting pods-get answers yes to every slash form, so a preflight
# written the natural way reports log access as available when it is not, and the WRONG answer is
# the reassuring one. Always --subresource. tests/test_no_slash_form.py pins this.

set -u -o pipefail

: "${KUBECONFIG:?set KUBECONFIG first, e.g. export KUBECONFIG=~/.kube/k3s-finch.yaml}"

NS=default
SA=system:serviceaccount:${NS}:triage-agent
SA_NOLOG=system:serviceaccount:${NS}:triage-agent-nolog

fail=0

# check <expected yes|no> <label> <kubectl auth can-i args...>
#
# The default `-n $NS` goes BEFORE "$@", never after. In kubectl the LAST occurrence of a flag
# wins, so a trailing default silently overrides a caller's `-n kube-system` and the
# cross-namespace check passes against the wrong namespace -- it read `yes` on first run for
# exactly that reason. A harness default must be overridable by the thing it is testing.
check() {
  local expected=$1 label=$2 ; shift 2
  local got
  got=$(kubectl auth can-i -n "$NS" "$@" 2>/dev/null)
  if [[ "$got" == "$expected" ]]; then
    printf '  ok    %-44s %s\n' "$label" "$got"
  else
    printf '  FAIL  %-44s got=%-4s want=%s\n' "$label" "${got:-<empty>}" "$expected"
    fail=1
  fi
}

echo "=== ALLOWED: exactly what the four read tools need ==="
check yes "get_pods        -> list pods"        list pods              --as="$SA"
check yes "describe_pod    -> get pods"         get  pods              --as="$SA"
check yes "describe_pod    -> list events"      list events            --as="$SA"
check yes "get_pod_logs    -> get pods/log"     get  pods --subresource=log --as="$SA"
check yes "top_pods        -> list podmetrics"  list pods.metrics.k8s.io    --as="$SA"

echo
echo "=== DENIED: the read-only ceiling. These are the proofs that matter. ==="
check no  "delete pods"                         delete pods            --as="$SA"
check no  "create pods"                         create pods            --as="$SA"
check no  "patch pods"                          patch  pods            --as="$SA"
check no  "delete pods (collection)"            deletecollection pods  --as="$SA"
check no  "exec into a pod"                     create pods --subresource=exec --as="$SA"
check no  "read secrets"                        get    secrets         --as="$SA"
check no  "escape the namespace (kube-system)"  list pods -n kube-system --as="$SA"

echo
echo "=== THE DEGRADED SUBJECT: sees the pod, cannot read the log ==="
check yes "nolog: get pods"                     get pods               --as="$SA_NOLOG"
check no  "nolog: get pods/log"                 get pods --subresource=log --as="$SA_NOLOG"

echo
echo "=== THE SLASH-FORM TRAP, demonstrated so nobody re-derives it ==="
slash=$(kubectl auth can-i get pods/log -n "$NS" --as="$SA_NOLOG" 2>/dev/null)  # TRAP-DEMO
sub=$(kubectl auth can-i get pods --subresource=log -n "$NS" --as="$SA_NOLOG" 2>/dev/null)
printf '  pods/log (slash, WRONG)   : %s\n' "$slash"
printf '  --subresource=log (RIGHT) : %s\n' "$sub"
if [[ "$slash" == "yes" && "$sub" == "no" ]]; then
  echo "  ok    trap reproduced: the slash form contradicts the truth on the same subject"
else
  echo "  FAIL  trap did NOT reproduce -- kubectl parsing may have changed. Re-read the comment"
  echo "        at the top of this file before trusting any log-permission preflight."
  fail=1
fi

echo
echo "=== GROUND TRUTH: stop asking, actually try it ==="
# `auth can-i` is a SelfSubjectAccessReview -- it asks the authorizer a question, and the slash-form
# trap above is proof that the QUESTION can be malformed while the answer looks fine. An attempted
# read cannot be malformed in that way. One of these is worth all the can-i checks combined.
if kubectl get pods -n kube-system --as="$SA" >/dev/null 2>&1; then
  echo "  FAIL  the read-only agent actually LISTED kube-system pods"
  fail=1
else
  echo "  ok    real read of kube-system pods was refused by the API server"
fi
# Two deliberate choices here, both of which this script got WRONG on an earlier run:
#
#   --dry-run=server, not a live delete. Authorization is checked identically for a dry run (the
#   authorizer does not know the request is a dry run), so the refusal is still proven, while a bare
#   `kubectl delete` would destroy real pods on any cluster where the check FAILED. A test whose
#   failure mode is "did the damage, then reported it" is not a safety test.
#
#   A NAMED, NONEXISTENT pod, not `--all`. `delete pod --all` in an empty namespace prints
#   "No resources found" and exits 0 WITHOUT consulting the authorizer -- so the check passed
#   vacuously and read as "authorized". That is this project's own absence-vs-zero bug, committed
#   inside its own safety test. MEASURED: authorization runs BEFORE the existence check, so a named
#   pod that does not exist returns Forbidden rather than NotFound. It therefore needs no fixture
#   and has no empty-set escape hatch.
# And it must assert on "forbidden" SPECIFICALLY, never on the exit code. Both outcomes exit 1:
# unauthorized gives Forbidden, authorized gives NotFound (because the pod really is absent). An
# exit-code test therefore reports "refused" in both cases and is strongest exactly when the
# permission it guards has been granted -- the inverted test this project is built to avoid.
del_out=$(kubectl delete pod triage-rbac-canary-does-not-exist -n "$NS" --as="$SA" \
            --dry-run=server 2>&1)
case "$del_out" in
  *[Ff]orbidden*)
    echo "  ok    real delete path refused by the API server (dry-run, nothing destroyed)" ;;
  *[Nn]ot[Ff]ound*|*"not found"*)
    echo "  FAIL  delete was AUTHORIZED -- got NotFound, which means authz let the request through"
    fail=1 ;;
  *)
    echo "  FAIL  delete probe inconclusive, neither Forbidden nor NotFound: ${del_out}"
    fail=1 ;;
esac

echo
if (( fail )); then echo "RESULT: FAIL"; exit 1; fi
echo "RESULT: PASS -- read-only ceiling holds, and the degraded subject is available as a fixture"
