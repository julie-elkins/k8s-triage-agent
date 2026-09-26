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
# 4: 163 live / 120 offline, against 143 / 108 at the end of phase 3. They sit a little under that --
# 151 and 110 -- deliberately. Pinned to the exact count they would fail on every commit that adds a
# test, which trains the next person to raise the number without reading it; far below, they stop
# catching the failure they exist for,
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

# Both counts come from pytest's own SUMMARY LINE, not from counting `-v` result lines. MEASURED
# 2026-09-26: the per-line version read `^tests/.* PASSED` and undercounted by exactly one, because a
# test that writes to the real stdout (the baseline table in test_live_incident.py, via
# `capsys.disabled()`) pushes its own ` PASSED` onto a line that no longer begins with the nodeid.
# Undercounting passes fails CLOSED against the floor and is merely confusing. The same bug on the
# skip grep fails OPEN: a skipped test that had printed would be invisible, and "0 skipped" over a
# suite whose absence proofs did not run is precisely the result this script exists to refuse. The
# colourisation guard above is what makes parsing this line safe.
SUMMARY=$(grep -E '^=+ .*(passed|failed|no tests ran)' "$OUT" | tail -1)
PASSED=$(printf '%s' "$SUMMARY" | grep -oE '[0-9]+ passed' | grep -oE '[0-9]+' || true)
SKIPPED=$(printf '%s' "$SUMMARY" | grep -oE '[0-9]+ skipped' | grep -oE '[0-9]+' || true)
PASSED=${PASSED:-0}
SKIPPED=${SKIPPED:-0}
echo "ran: $PASSED passed, $SKIPPED skipped   (from: ${SUMMARY:-<no summary line found>})"

# A missing summary line would leave both counts at 0 and read as "collection broke", which is the
# right direction, but say so rather than letting the floor message explain it wrongly.
if [[ -z "$SUMMARY" ]]; then
  echo "FAIL: pytest printed no summary line, so neither count could be read."
  exit 1
fi

if [[ $OFFLINE -eq 1 ]]; then
  if [[ $PASSED -lt 110 ]]; then
    echo "FAIL: only $PASSED tests ran offline; expected at least 110. Collection may have broken."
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
  # From the -ra summary block, which carries the REASON, and which a printing test cannot push
  # off its own line the way it can the inline `-v` result.
  grep -E '^SKIPPED \[' "$OUT" | sed 's/^/  /'
  echo
  echo "Reasons are printed in the -ra summary above. Usually: apply the deploy/ manifests."
  exit 1
fi

if [[ $PASSED -lt 151 ]]; then
  echo "FAIL: only $PASSED tests ran; expected at least 151. Collection may have broken."
  exit 1
fi

echo "PASS: $PASSED tests ran, none skipped."
