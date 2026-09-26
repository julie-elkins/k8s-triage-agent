"""Checkpointer construction, and the silent downgrade it exists to stop.

MEASURED 2026-09-26 against langgraph 1.2.12 / langgraph-checkpoint 4.2.0. Put a `PodListResult`
into graph state, let a checkpoint round-trip it, and on the DEFAULT serializer you get the model
back with its properties intact -- plus this on stderr:

    Deserializing unregistered type k8s_triage.contracts.PodListResult from checkpoint.
    This will be blocked in a future version.

Set `LANGGRAPH_STRICT_MSGPACK=true`, which the warning names as the coming default, and the same
round-trip returns a **plain `dict`**. It does not raise. `isinstance(pods, PodListResult)` is
False, `pods.confirms_the_namespace_exists` is gone, and any node that consulted it now reads a
`KeyError` or -- far worse -- reaches for `len(state["pods"]["pods"])` because that still works.

**THE ENVIRONMENT VARIABLE IS READ ONCE, AT IMPORT.** langgraph resolves it into a module-level
`STRICT_MSGPACK_ENABLED` constant, so setting it after the import has no effect whatsoever and a
test that does so runs in permissive mode -- where the serializer allows every type and the
allowlist below is never exercised. That is not a hypothetical: the first version of
`test_every_contract_model_round_trips_as_a_model` monkeypatched the variable, passed, and went on
passing with the allowlist deleted. The mutation harness caught it. Real strict mode needs a
SUBPROCESS with the variable set before Python starts, which is what the test does now, and the
lesson is the project's own: a check that cannot fail is indistinguishable from one that passed.

Note also that the "Deserializing unregistered type" notice is a LOG RECORD, not a `warnings`
warning, so `warnings.simplefilter("error")` cannot promote it and no test can catch the downgrade
that way either.

**That is this project's own failure mode arriving through the framework:** a distinction that was
carefully carried up from an HTTP status code, silently discarded by a serializer, leaving a shape
that still looks usable. So the allowlist is not hardening, it is the contract surviving a resume.

Two traps in the fix itself, both of which cost a measurement here:

1. **The allowlist key is a `(module, qualname)` PAIR, not a module prefix.** Passing
   `[("k8s_triage.contracts",)]` -- the obvious reading, and what the phrase "allowed msgpack
   MODULES" suggests -- is accepted without complaint and blocks everything anyway, so the
   remediation fails exactly as silently as the defect. Passing the CLASS OBJECTS works, and is
   what this module does: a class cannot drift out of step with its own name.
2. **A model missing from the list is silent.** There is no error, just a `dict`. A hand-maintained
   list is therefore a defect waiting for the next model, which is why `checkpointed_types()`
   DISCOVERS them instead -- the same lesson the RBAC manifest test learned when a hand-listed
   glob silently stopped covering two files. `tests/test_checkpointing.py` round-trips every
   discovered type under strict mode and asserts the model comes back as the model.
"""

from __future__ import annotations

import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from enum import Enum
from pathlib import Path

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.checkpoint.sqlite import SqliteSaver
from pydantic import BaseModel

from . import contracts

STRICT_MSGPACK_ENV = "LANGGRAPH_STRICT_MSGPACK"
"""Named here so the test can put it in a SUBPROCESS environment rather than spelling it twice.

It cannot usefully be set in-process -- see the module docstring. There is deliberately no
`strict_msgpack_enabled()` helper reading it at call time: an earlier one existed, its docstring
claimed "a test can flip it inside one process", and that claim was false.
"""


def checkpointed_types() -> tuple[type, ...]:
    """Every contract type that can appear in graph state, discovered rather than listed.

    Discovery is by module identity, not by a name pattern: anything defined in `contracts` that is
    a Pydantic model or an Enum can reach a checkpoint, because the models nest -- `PodListResult`
    drags `Diagnostics`, `PodSummary` and `PodListOutcome` in with it, and a list naming only the
    top-level results would pass review and still lose the enums.
    """
    found: list[type] = []
    for obj in vars(contracts).values():
        if not isinstance(obj, type):
            continue
        if obj.__module__ != contracts.__name__:
            continue
        if issubclass(obj, (BaseModel, Enum)):
            found.append(obj)
    return tuple(found)


def serializer() -> JsonPlusSerializer:
    """A serializer that will still return models when strict msgpack becomes the default."""
    return JsonPlusSerializer(allowed_msgpack_modules=list(checkpointed_types()))


def memory_checkpointer() -> InMemorySaver:
    """For a single-process run. Proves nodes are not re-executed; proves nothing about durability.

    It gets the explicit serializer too. In-memory saving still goes through serde, so omitting it
    here would leave the strict-mode downgrade reachable in exactly the configuration the tests use
    most -- a gap that would make the suite agree with itself and with no deployment.
    """
    return InMemorySaver(serde=serializer())


@contextmanager
def sqlite_checkpointer(path: str | Path) -> Iterator[SqliteSaver]:
    """For a run that must survive the process, which is the only honest form of "same run".

    Not `SqliteSaver.from_conn_string`, despite that being the documented entry point: it takes no
    `serde`, so using it would mean assigning the serializer onto the instance afterwards and
    trusting that nothing read it during construction. Connecting directly is three lines and puts
    the allowlist where it belongs. `check_same_thread=False` is copied from `from_conn_string` and
    is load-bearing -- the graph can touch the saver from a worker thread.

    `setup()` is called EAGERLY, and the reason is not that it is otherwise skipped -- MEASURED:
    `SqliteSaver.cursor()` calls it lazily, so the schema would appear anyway on first write. The
    reason is WHEN it happens. Eagerly, a database that cannot be written fails at `with` entry,
    before a single cluster read; lazily, it fails several nodes in, after the run has already done
    the work it was supposed to be able to resume. A test asserts the tables exist on entry, because
    without one this line looks exactly like the redundant call it nearly is.

    This is a context manager rather than a factory because the connection must be closed, and a
    factory handing back a live saver would leave that to the caller.
    """
    conn = sqlite3.connect(str(path), check_same_thread=False)
    try:
        saver = SqliteSaver(conn, serde=serializer())
        saver.setup()
        yield saver
    finally:
        conn.close()
