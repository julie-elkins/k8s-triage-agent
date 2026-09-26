"""The human entry point. Credential-free: nothing here reaches a cluster.

Two properties are worth more than the rest. **The gate must not have a default** -- a run that
reaches the approval gate with nobody to ask has to stop, because picking either answer makes the
gate decorative, and picking "decline" is the same defect wearing a safe-looking hat. And **the
decision's provenance has to travel with it**, so a pasted transcript cannot read as a human
approving something a flag approved.

The third property is structural: `server.py` must not be able to reach this module, because stdout
is the MCP transport there and everything here prints. That one is checked in a subprocess -- see
its own test.
"""

from __future__ import annotations

import subprocess
import sys

import pytest

from k8s_triage import cli


def test_the_gate_has_no_default_when_there_is_nobody_to_ask(monkeypatch):
    """No flag and no terminal must raise, and the message must name the way out.

    Not `False`. A silent decline looks responsible and is the same failure: the gate stops being a
    decision anybody made, and the run reports a refusal nobody chose.
    """
    monkeypatch.setattr(sys.stdin, "isatty", lambda: False)
    args = cli._parse_args(["--pod", "api-7d9"])
    assert args.approve is False and args.decline is False

    with pytest.raises(SystemExit) as raised:
        cli._decide(args)

    message = str(raised.value)
    assert "--approve" in message and "--decline" in message, (
        f"the refusal does not name the flags that resolve it: {message!r}"
    )
    assert "gate that does not gate" in message, (
        "the refusal does not say WHY there is no default, so the next person adds one: "
        f"{message!r}"
    )


@pytest.mark.parametrize(
    ("argv", "approved"),
    [(["--approve"], True), (["--decline"], False)],
)
def test_a_flagged_decision_says_it_came_from_a_flag(argv, approved):
    """The provenance string is the point, not the boolean."""
    decided, how = cli._decide(cli._parse_args(argv))
    assert decided is approved
    assert "flag" in how and "not typed by a human" in how, (
        f"a scripted decision described itself as {how!r}, which a pasted transcript reads as a "
        f"person having approved it"
    )


def test_a_typed_decision_is_only_an_approval_on_the_exact_word(monkeypatch):
    """Anything other than `approve` is a decline. A gate that accepts `y` accepts a slip."""
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True)
    args = cli._parse_args([])
    for answer, expected in [("approve", True), ("APPROVE ", True), ("y", False), ("", False)]:
        monkeypatch.setattr("builtins.input", lambda _prompt, a=answer: a)
        decided, how = cli._decide(args)
        assert decided is expected, f"{answer!r} was read as {'approval' if decided else 'refusal'}"
        assert how == "typed at the prompt"


def test_the_flags_cannot_both_be_passed():
    """Mutually exclusive, so an ambiguous invocation fails at the parser rather than picking one."""
    with pytest.raises(SystemExit):
        cli._parse_args(["--approve", "--decline"])


def test_no_pod_is_a_valid_invocation_and_does_not_become_a_guessed_name():
    """`--pod` omitted must stay `None` all the way into the graph.

    The graph picks the most suspicious pod from a list it read and says which. A CLI default of
    something plausible -- the namespace name, `app`, the first argument -- would be a guessed pod
    name, and a guessed name that resolves returns a genuine record about something else.
    """
    assert cli._parse_args([]).pod is None
    assert cli._parse_args(["--namespace", "payments"]).namespace == "payments"
    assert cli._parse_args([]).namespace == "default"


def test_the_cli_is_not_reachable_from_the_mcp_server():
    """`cli.py` prints. `server.py` must never import it, directly or transitively.

    stdout IS the MCP transport (gotcha 5), so a formatting helper shared between the two entry
    points is how a `print` ends up corrupting the handshake. Checked in a SUBPROCESS against
    `sys.modules` rather than by reading import lines, because the hazard is the transitive case: an
    AST check on server.py passes happily while a module it imports pulls the CLI in.
    """
    probe = (
        "import sys; import k8s_triage.server; "
        "bad = [m for m in sys.modules if m.endswith('k8s_triage.cli')]; "
        "print('LEAKED ' + ','.join(bad) if bad else 'CLEAN')"
    )
    out = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True, timeout=60)
    assert out.returncode == 0, f"importing the server failed: {out.stderr}"
    assert out.stdout.strip() == "CLEAN", (
        f"importing k8s_triage.server pulled in the CLI ({out.stdout.strip()}), which prints to "
        f"stdout. stdout is the MCP transport; find the shared import and break it."
    )
