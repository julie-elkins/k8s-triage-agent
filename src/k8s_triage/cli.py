"""Drive one triage run end to end, from a terminal, against a real cluster.

This is the human entry point. `server.py` is the OTHER entry point, and the two must not be
confused: that one speaks MCP over stdio, where stdout is the transport and a stray `print` corrupts
the handshake. Here stdout is the product, so this module prints freely -- which is safe only because
nothing in `server.py` imports it. A test asserts that separation, because the natural "cleanup" is
to share a formatting helper between them and that is how the print gets into the server.

The run pauses at the approval gate for real. The decision can arrive two ways:

  * typed at the prompt, when stdin is a terminal -- the honest interactive case;
  * passed as `--approve` / `--decline`, for a scripted or pasted-into-a-README run.

The second prints a line saying the decision came from a flag. A pasted transcript that looks like a
human approved something when a flag did is a small lie that costs the whole artifact's credibility,
and it is free to avoid.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from langgraph.types import Command

from .checkpointing import sqlite_checkpointer
from .cluster import Cluster
from .graph import compile_graph, initial_state
from .toolbelt import LocalToolbelt

DEFAULT_DB = ".triage-checkpoints.sqlite"


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="python -m k8s_triage.cli",
        description="Read-only Kubernetes triage. Reports what it could not check.",
    )
    parser.add_argument("--namespace", default="default", help="namespace to triage (default: %(default)s)")
    parser.add_argument(
        "--pod",
        default=None,
        help="pod name to target. Omitted, the graph picks the most suspicious pod it can see and "
        "says so -- it never guesses a name that is not in the pod list.",
    )
    parser.add_argument(
        "--incident",
        default="unspecified -- triage whatever looks wrong",
        help="free-text incident description, recorded in the run and otherwise unused",
    )
    decision = parser.add_mutually_exclusive_group()
    decision.add_argument(
        "--approve", action="store_true", help="resume the gate with an approval, without prompting"
    )
    decision.add_argument(
        "--decline", action="store_true", help="resume the gate with a refusal, without prompting"
    )
    parser.add_argument(
        "--db",
        default=DEFAULT_DB,
        help="sqlite checkpoint file (default: %(default)s). Deleting it loses resumability, "
        "nothing else.",
    )
    parser.add_argument("--thread", default="cli", help="checkpoint thread id (default: %(default)s)")
    parser.add_argument("--verbose", action="store_true", help="log every node to stderr")
    return parser.parse_args(argv)


def _decide(args: argparse.Namespace) -> tuple[bool, str]:
    """Return (approved, how it was decided). See the module docstring on why `how` is printed."""
    if args.approve:
        return True, "from the --approve flag, not typed by a human"
    if args.decline:
        return False, "from the --decline flag, not typed by a human"
    if not sys.stdin.isatty():
        raise SystemExit(
            "The run reached the approval gate with no way to ask anybody.\n"
            "stdin is not a terminal, so pass --approve or --decline explicitly.\n"
            "Refusing to pick one for you: a default here would be a gate that does not gate."
        )
    answer = input("\nApprove remediation? [approve/decline]: ").strip().lower()
    return answer == "approve", "typed at the prompt"


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        stream=sys.stderr,
        format="%(levelname)s %(name)s %(message)s",
    )

    belt = LocalToolbelt(Cluster())
    config = {"configurable": {"thread_id": args.thread}}

    with sqlite_checkpointer(Path(args.db)) as saver:
        app = compile_graph(belt, saver)
        state = initial_state(args.incident, args.namespace, args.pod)

        paused = app.invoke(state, config)

        interrupts = paused.get("__interrupt__") or ()
        if not interrupts:
            # A run that halted upstream never reaches the gate, and that is correct: there is
            # nothing to approve. It still owes a report, which present_findings wrote.
            print(paused.get("report") or "(no report was produced)")
            print("\n--- the run halted before the approval gate; nothing to decide ---")
            return 1

        print(paused["report"])
        print("\n" + "=" * 96)
        print("PAUSED AT THE APPROVAL GATE. The graph is checkpointed; nothing below this point has run.")
        payload = interrupts[0].value
        print(f"  question: {payload['question']}")
        print(f"  verdict:  {payload['verdict']}")
        print(f"  note:     {payload['note']}")
        print("=" * 96)

        approved, how = _decide(args)
        print(f"\nDecision: {'APPROVE' if approved else 'DECLINE'} ({how})")

        final = app.invoke(Command(resume=approved), config)

    print(f"\n{final['decision']}")
    if args.verbose:
        print("\nTRACE")
        for line in final.get("trace", []):
            print(f"  {line}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
