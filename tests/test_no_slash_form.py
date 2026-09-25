"""Pin the `pods/log` permission-probe trap as a literal, repo-wide.

MEASURED 2026-09-25 against kubectl v1.34.12 / k3s v1.34.1+k3s1, on a subject granted
`pods: [get, list]` and NOT `pods/log`:

    kubectl auth can-i get pods/log                 -> yes   (exit 0)
    kubectl auth can-i get pods --subresource=log    -> no    (exit 1)

`kubectl auth can-i` takes `VERB [TYPE | TYPE/NAME]`, so the slash form asks "may I get a pod
*named* log" -- the NAME slot, not a subresource. Proof it is the name slot and not a
misparsed subresource: `get pods/totalnonsense-xyzzy` and `get pods/exec` also return yes, while
the control `get secrets/log` returns no (the TYPE half is still honoured).

Any Role granting pods-get therefore answers `yes` to every slash form. A log-permission
preflight written the obvious way reports access as available when it is not -- and the WRONG
answer is the REASSURING one, so nothing downstream looks broken until a log read comes back
empty and gets reported as a healthy container.

WHY A GREP TEST AND NOT A COMMENT: a comment saying "use the subresource form" does not survive
the next edit, and a test asserting the codebase "uses --subresource" would pass on a file that
used both. Assert the ABSENCE of the literal, which is the property that actually matters.
"""

import re
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent

# Where a permission probe could plausibly be written. Not the whole tree: this file and the
# plan-level docs quote the bad form on purpose in order to explain it.
SEARCHED_SUFFIXES = {".py", ".sh", ".bash", ".yaml", ".yml", ".toml", ".mk", ".just"}
SKIPPED_DIRS = {".git", ".venv", "venv", "__pycache__", ".pytest_cache", ".ruff_cache", "node_modules"}

# The one deliberate demonstration in deploy/verify-rbac.sh carries this marker. Anything else
# pairing can-i with the slash form is the bug this test exists to catch.
TRAP_DEMO_MARKER = "TRAP-DEMO"

SLASH_PROBE = re.compile(r"can-i\b[^\n]*\bpods/log\b")


def _searchable_files():
    for path in REPO.rglob("*"):
        if not path.is_file() or path.suffix not in SEARCHED_SUFFIXES:
            continue
        if SKIPPED_DIRS & set(path.relative_to(REPO).parts):
            continue
        if path.resolve() == Path(__file__).resolve():
            continue
        yield path


def test_no_unmarked_slash_form_permission_probe():
    offenders = []
    for path in _searchable_files():
        for lineno, line in enumerate(path.read_text(errors="replace").splitlines(), start=1):
            if SLASH_PROBE.search(line) and TRAP_DEMO_MARKER not in line:
                offenders.append(f"{path.relative_to(REPO)}:{lineno}: {line.strip()}")
    assert not offenders, (
        "`kubectl auth can-i ... pods/log` asks whether you may get a pod NAMED log, and returns "
        "yes for any subject with pods-get. Use `--subresource=log`. Offending lines:\n  "
        + "\n  ".join(offenders)
    )


def test_the_trap_demo_marker_is_actually_in_use():
    """Guard against the guard being vacuous.

    test_no_unmarked_slash_form_permission_probe passes trivially if nothing in the repo contains
    the pattern at all -- including after the verify script is deleted or rewritten. This asserts
    the allowlisted demonstration still exists, so the exemption cannot quietly become the only
    reason the first test is green.
    """
    script = REPO / "deploy" / "verify-rbac.sh"
    assert script.exists(), "deploy/verify-rbac.sh is gone; the live RBAC proofs went with it"
    marked = [
        line
        for line in script.read_text().splitlines()
        if SLASH_PROBE.search(line) and TRAP_DEMO_MARKER in line
    ]
    # Some marked lines are prose quoting the bad form in the file header. At least one must be a
    # real invocation -- a suite where every exemption is a comment proves nothing about the
    # runtime behaviour, and the live script would have stopped demonstrating the trap.
    executable = [line for line in marked if not line.lstrip().startswith("#")]
    assert executable, (
        f"verify-rbac.sh has {len(marked)} marked line(s) but none is a live invocation, so the "
        f"script no longer demonstrates the trap against a real cluster"
    )


@pytest.mark.parametrize(
    "line, should_flag",
    [
        ('kubectl auth can-i get pods/log --as=$SA', True),
        ('kubectl auth can-i get pods/log --as=$SA  # TRAP-DEMO', False),
        ('kubectl auth can-i get pods --subresource=log --as=$SA', False),
        ('check yes "logs" get pods --subresource=log', False),
        ('# pods/log is a subresource and needs its own rule', False),  # prose, no can-i
        ('  - resources: ["pods/log"]', False),  # a Role RULE must say pods/log
    ],
)
def test_the_matcher_discriminates(line, should_flag):
    """An inverted test would pass on everything. Pin what the pattern does and does not catch.

    Note the last two cases: `pods/log` is the CORRECT spelling inside an RBAC rule and in prose.
    A naive repo-wide grep for the bare string would flag deploy/rbac.yaml, which is why the
    pattern requires `can-i` on the same line.
    """
    assert bool(SLASH_PROBE.search(line) and TRAP_DEMO_MARKER not in line) is should_flag
