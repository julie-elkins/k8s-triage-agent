#!/usr/bin/env bash
# Run the suite and REFUSE a green result that contains skips.
#
# Why this script exists rather than a line in the README. With no cluster reachable, `pytest`
# reports "51 passed, 25 skipped" and exits 0. That is a green headline over a suite in which every
# assertion about refused reads, absent namespaces and unmeasured resources did not run -- this
# project's own failure mode, absence read as cleanliness, committed inside its own test suite.
#
# Two modes:
#   ./scripts/run-tests.sh           every test must run; any skip is a failure
#   ./scripts/run-tests.sh --offline only the credential-free tests; live ones are EXPECTED to skip
#
# The offline mode still asserts a floor on how many tests ran, because "--offline passed" would
# otherwise also be true of a collection error that quietly ran nothing.
#
# THE FLOORS ARE A COLLECTION CHECK, NOT A COVERAGE TARGET. Measured 2026-09-26 at the end of phase
# 3: 143 live / 108 offline. They sit a little under that -- 135 and 100 -- deliberately. Pinned to
# the exact count they would fail on every commit that adds a test, which trains the next person to
# raise the number without reading it; far below, they stop catching the failure they exist for,
# which is a bad import taking out a whole file while the remaining files still report green. Raise
# them when a phase lands, not per test.
set -uo pipefail
cd "$(dirname "$0")/.."

OFFLINE=0
[[ "${1:-}" == "--offline" ]] && OFFLINE=1 && shift

# CPython invalidates bytecode on (mtime-in-seconds, size), so a same-size edit applied within a
# second of the last run loads stale bytecode. Cheap here, and it removes a whole class of confusing
# result from every run rather than only from mutation runs.
find . -name '__pycache__' -type d -exec rm -rf {} + 2>/dev/null

OUT=$(mktemp)
trap 'rm -f "$OUT"' EXIT

if [[ $OFFLINE -eq 1 ]]; then
  # A path that cannot resolve, so nothing falls back to ~/.kube/config.
  export KUBECONFIG=/nonexistent/offline-run.yaml
else
  : "${KUBECONFIG:?set KUBECONFIG to a local test cluster, or pass --offline}"
fi

# -p no:cacheprovider so a previous run's cache cannot influence selection.
uv run --extra dev pytest tests/ -ra -v -p no:cacheprovider "$@" 2>&1 | tee "$OUT"
STATUS=${PIPESTATUS[0]}

echo
echo "--- gate ---"

if [[ $STATUS -ne 0 ]]; then
  echo "FAIL: pytest exited $STATUS"
  exit "$STATUS"
fi

# Colour codes would break these greps, and pytest colourises when it thinks it has a tty. `tee`
# means it does not here -- but assert the output really is plain rather than trusting that.
if grep -q $'\033\[' "$OUT"; then
  echo "FAIL: output is colourised, so the counts below cannot be trusted. Pass --color=no."
  exit 1
fi

PASSED=$(grep -c '^tests/.* PASSED' "$OUT" || true)
SKIPPED=$(grep -c '^tests/.* SKIPPED' "$OUT" || true)
echo "ran: $PASSED passed, $SKIPPED skipped"

if [[ $OFFLINE -eq 1 ]]; then
  if [[ $PASSED -lt 100 ]]; then
    echo "FAIL: only $PASSED tests ran offline; expected at least 100. Collection may have broken."
    exit 1
  fi
  if [[ $SKIPPED -eq 0 ]]; then
    echo "FAIL: nothing skipped in an offline run, so the live tests reached a cluster anyway."
    exit 1
  fi
  echo "PASS (offline): $PASSED credential-free tests ran; $SKIPPED live tests skipped as expected."
  exit 0
fi

if [[ $SKIPPED -ne 0 ]]; then
  echo "FAIL: $SKIPPED test(s) skipped in a full run. A skipped absence test is not a passing one."
  grep '^tests/.* SKIPPED' "$OUT" | sed 's/^/  /'
  echo
  echo "Reasons are printed in the -ra summary above. Usually: apply the deploy/ manifests."
  exit 1
fi

if [[ $PASSED -lt 135 ]]; then
  echo "FAIL: only $PASSED tests ran; expected at least 135. Collection may have broken."
  exit 1
fi

echo "PASS: $PASSED tests ran, none skipped."
