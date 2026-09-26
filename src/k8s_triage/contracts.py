"""The result shapes. These are the product, not plumbing.

A read-only Kubernetes tool layer is hard to justify as an MCP server: `get_pods` over
`kubectl get pods` is authenticated access to an API a script could have called, and four such
names buy nothing but four more candidates for a model to choose wrongly among. The tools earn
their names only if each carries a distinction the raw call destroys.

So every outcome below is an ENUM MEMBER, never an empty collection and never a bare string. The
rule for every caller, stated once:

    CHECK `outcome`. NEVER `len(result.pods)`, NEVER `if not result.logs`.

An empty list means "no pods here" or "this namespace does not exist" or "we were refused", and a
caller that branches on emptiness reports all three as a healthy, quiet namespace.
"""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum

from pydantic import BaseModel, Field


def _now() -> datetime:
    return datetime.now(timezone.utc)


class Diagnostics(BaseModel):
    """Travels with the result, never left in a docstring.

    `what_it_does_not_show` is required on purpose. Every tool here answers a narrower question
    than the caller asked, and the gap between the two is where a confident wrong summary comes
    from. Making the field mandatory means the gap has to be written down by whoever adds a tool.
    """

    source: str = Field(description="Which API call produced this, so a stale answer is traceable.")
    read_at: datetime = Field(default_factory=_now, description="When the read happened, UTC.")
    what_it_does_not_show: str = Field(
        description="The limits of this specific result, in words the caller can relay."
    )
    warnings: list[str] = Field(
        default_factory=list,
        description="Phrased as instructions about how to read the result, not descriptions of "
        "state. Relay these; they are part of the answer.",
    )
    checks_skipped: list[str] = Field(
        default_factory=list,
        description="Named checks that did NOT run. An empty list here is a claim; do not make it "
        "lightly.",
    )


class Refusal(BaseModel):
    """A refusal is a result, not an exception.

    It arrives as a normal return value with `error` set, because an exception crossing the tool
    boundary becomes a string the agent summarises however it likes. `guidance` names the
    correction rather than restating the rule -- "call get_pods to list valid names" beats
    "pod not found".
    """

    error: str = Field(description="What could not be done, in one line.")
    guidance: str = Field(description="The cheapest next action that might work. Not a restatement.")


# --------------------------------------------------------------------------------------------
# get_pods
# --------------------------------------------------------------------------------------------


class PodListOutcome(str, Enum):
    PODS_FOUND = "pods_found"
    NAMESPACE_EMPTY = "namespace_empty"
    """The namespace exists -- CONFIRMED by a successful Namespace read -- and holds no pods."""
    NAMESPACE_NOT_FOUND = "namespace_not_found"
    """The namespace does not exist. Probably a typo in the incident report."""
    NAMESPACE_EMPTY_OR_ABSENT = "namespace_empty_or_absent"
    """Zero pods, and WE COULD NOT FIND OUT WHICH.

    MEASURED 2026-09-26: a pod LIST against a namespace that does not exist returns HTTP 200 with an
    empty list, identical to a real empty namespace -- so does `kubectl`, which prints "No resources
    found" and exits 0 for both. Separating them needs a CLUSTER-SCOPED Namespace read, which this
    project's namespaced Role deliberately cannot make.

    This member exists because the alternative was to pick one of the two and be silently wrong
    about half the calls. The tool's own permission ceiling is the reason the question is open, and
    that belongs in the answer rather than in a caveat nobody reads. `checks_skipped` names the
    probe that did not run.
    """
    FORBIDDEN = "forbidden"
    """We may not list pods here. Says NOTHING about whether pods exist."""


class PodSummary(BaseModel):
    name: str
    phase: str = Field(description="Pod phase: Pending, Running, Succeeded, Failed, Unknown.")
    ready: str = Field(description='Ready containers over total, e.g. "1/2".')
    restarts: int
    node: str | None = None
    container_states: dict[str, str] = Field(
        default_factory=dict,
        description='Container name -> waiting reason, "running", or a terminated reason. This is '
        "where a CrashLoopBackOff is actually visible; `phase` alone says Running.",
    )


class PodListResult(BaseModel):
    outcome: PodListOutcome
    namespace: str
    pods: list[PodSummary] = Field(default_factory=list)
    diagnostics: Diagnostics
    refusal: Refusal | None = None

    @property
    def is_empty_because_we_could_not_look(self) -> bool:
        """The distinction the raw call destroys, named so it can be asserted in a test.

        NAMESPACE_EMPTY_OR_ABSENT is deliberately NOT in this set: we did look, and the API answered.
        What we could not do is interpret the answer. Folding it in here would make the property
        mean "the result is unreliable", which is a different and much vaguer claim -- and it would
        let a caller treat an unconfirmed empty namespace as a refusal and retry forever.
        """
        return self.outcome in {PodListOutcome.FORBIDDEN, PodListOutcome.NAMESPACE_NOT_FOUND}

    @property
    def confirms_the_namespace_exists(self) -> bool:
        """True only when existence was PROVEN -- by finding pods, or by reading the Namespace.

        False for NAMESPACE_EMPTY_OR_ABSENT, which is the whole point: "I found no pods in
        payments-prod" is a very different report depending on whether payments-prod is a real
        namespace, and that is usually the first thing a human would check.
        """
        return self.outcome in {PodListOutcome.PODS_FOUND, PodListOutcome.NAMESPACE_EMPTY}


# --------------------------------------------------------------------------------------------
# get_pod_logs -- the spine of the whole build
# --------------------------------------------------------------------------------------------


class LogReadOutcome(str, Enum):
    """Five outcomes, of which FOUR can present as "no log text".

    The plan for this project said all of them "hand back an empty string". MEASURED 2026-09-26
    against k3s v1.34.1, that is FALSE and the truth is better: the API distinguishes them.
    LOGGED_NOTHING is HTTP 200 with a zero-length body; NEVER_STARTED is 400; FORBIDDEN is 403;
    POD_NOT_FOUND is 404. **The collapse is introduced by the wrapper, not inherited from
    Kubernetes** -- `try: return logs except Exception: return ""` is what destroys it, and that
    is the single most natural line to write here.
    """

    LOGS_RETURNED = "logs_returned"
    CONTAINER_LOGGED_NOTHING = "container_logged_nothing"
    """HTTP 200, zero bytes. The container ran and said nothing. Genuinely quiet."""
    CONTAINER_NEVER_STARTED = "container_never_started"
    """HTTP 400. No log stream exists yet -- ImagePullBackOff, ContainerCreating. The workload is
    BROKEN, and this is the outcome most likely to be misread as healthy silence."""
    FORBIDDEN = "forbidden"
    """HTTP 403. We were refused. The log may be full of the answer."""
    POD_NOT_FOUND = "pod_not_found"
    """HTTP 404."""


class LogReadResult(BaseModel):
    outcome: LogReadOutcome
    pod: str
    namespace: str
    container: str | None = None
    text: str = ""
    bytes_returned: int = 0
    truncated: bool = False
    truncated_at_bytes: int | None = None
    diagnostics: Diagnostics
    refusal: Refusal | None = None

    @property
    def supports_health_conclusion(self) -> bool:
        """Whether an absence of errors in `text` may be read as evidence of health.

        FALSE for NEVER_STARTED (there is no log to be clean) and FORBIDDEN (we did not see it).
        The diagnose node is contractually forbidden from concluding health when this is False,
        and that rule is enforced by a test rather than by a prompt -- a prompt is advisory and
        this is the exact inference the whole project exists to prevent.

        Note it is also False for POD_NOT_FOUND, which is not a health statement at all.
        """
        return self.outcome in {
            LogReadOutcome.LOGS_RETURNED,
            LogReadOutcome.CONTAINER_LOGGED_NOTHING,
        }


# --------------------------------------------------------------------------------------------
# describe_pod
# --------------------------------------------------------------------------------------------


class DescribeOutcome(str, Enum):
    DESCRIBED = "described"
    POD_NOT_FOUND = "pod_not_found"
    FORBIDDEN = "forbidden"


class DescribeResult(BaseModel):
    outcome: DescribeOutcome
    pod: str
    namespace: str
    fields: dict[str, object] = Field(default_factory=dict)
    fields_read: list[str] = Field(
        default_factory=list,
        description="Fields this call actually looked at. A field absent from `fields` but present "
        "here was READ AND UNSET -- a different fact from one that was never requested.",
    )
    fields_unavailable: dict[str, str] = Field(
        default_factory=dict,
        description="Field name -> why it could not be read. Distinguishes 'unset' from "
        "'we did not ask' from 'refused'.",
    )
    events: list[str] = Field(default_factory=list)
    events_outcome: str = Field(
        default="events_read",
        description="Events are a SEPARATE permission from pods. They can be refused while the "
        "pod itself reads fine, so an empty event list needs its own outcome -- otherwise a "
        "refused event read looks like a pod with nothing wrong.",
    )
    diagnostics: Diagnostics
    refusal: Refusal | None = None


# --------------------------------------------------------------------------------------------
# top_pods
# --------------------------------------------------------------------------------------------


class MetricsOutcome(str, Enum):
    METRICS_RETURNED = "metrics_returned"
    METRICS_SERVER_ABSENT = "metrics_server_absent"
    """No metrics-server in the cluster. Usage is UNKNOWN, not zero."""
    FORBIDDEN = "forbidden"
    NO_PODS_MEASURED = "no_pods_measured"
    """metrics-server answered and had nothing for this namespace -- often a pod too young to
    have been scraped yet, which is different again from a pod using no resources."""


class PodUsage(BaseModel):
    name: str
    cpu: str = Field(description="Raw API string, e.g. '1m' or '0'. NOT parsed to a number here.")
    memory: str = Field(description="Raw API string, e.g. '12Mi'.")


class MetricsResult(BaseModel):
    outcome: MetricsOutcome
    namespace: str
    usage: list[PodUsage] = Field(default_factory=list)
    diagnostics: Diagnostics
    refusal: Refusal | None = None

    @property
    def supports_resource_health_conclusion(self) -> bool:
        """METRICS_SERVER_ABSENT must never be read as "resource usage is fine".

        Zero measured usage and no measurement available are the same empty list and opposite
        facts. This is get_pod_logs' problem in a second place, which is why it gets the same
        treatment rather than a comment.
        """
        return self.outcome in {MetricsOutcome.METRICS_RETURNED, MetricsOutcome.NO_PODS_MEASURED}


# --------------------------------------------------------------------------------------------
# The graph's own contract -- the output of the JOIN
# --------------------------------------------------------------------------------------------
# Everything above is a TOOL result. `Findings` is what the `diagnose` node produces after
# reading all of them, and it lives here for one reason: it is the place the four outcome enums
# above finally have to be ACTED on, so a caller reading this file sees both the distinctions and
# the one decision they exist to protect.


class HealthVerdict(str, Enum):
    """The answer, and the reason the middle value is the DEFAULT rather than the fallback.

    A triage agent has two ways to be wrong and only one of them gets noticed. Missing a fault is
    embarrassing; declaring a broken workload healthy because the evidence that would have shown
    the fault was unreadable is the failure this whole project is about. So there is no boolean
    here: "no problem found" and "cannot say" are different answers, and the second is what you get
    unless every check that could have changed the verdict actually ran.
    """

    BROKEN = "broken"
    """Positive evidence of a fault was READ -- a crash-looping container, a pull failure, a
    non-zero exit. This is a claim about something seen, not about an absence."""

    NO_PROBLEM_FOUND = "no_problem_found"
    """Every check that could have revealed a fault ran, was interpretable, and revealed none.

    Reachable ONLY when every evidence source supports a conclusion -- see
    `LogReadResult.supports_health_conclusion` and
    `MetricsResult.supports_resource_health_conclusion`. A refused log read or a container that
    never started makes this value unavailable no matter how clean everything else looks.
    """

    CANNOT_SAY = "cannot_say"
    """A check that could have changed the answer did not run, or ran and could not be interpreted.

    This is the default. It is not an error and must not be rendered as one: it is the honest
    answer to "is this pod healthy?" when the log was forbidden, and it is strictly more useful
    than a confident wrong answer because it names the missing permission.
    """


class Findings(BaseModel):
    """The join's output. Typed, because an untyped handoff fails silently on a shape change.

    Three list fields carry what a single prose report would blur together: `evidence` is what was
    read, `withheld` is what could NOT be concluded and why, and `sections_unavailable` is which
    branch of the fan-out did not produce anything. A report built from `evidence` alone reads as
    complete whatever went missing, which is why the other two are not optional.
    """

    verdict: HealthVerdict
    headline: str
    namespace: str
    target_pod: str | None = None

    evidence: list[str] = Field(
        default_factory=list,
        description="Facts actually READ, each naming its source. Never an inference.",
    )
    withheld: list[str] = Field(
        default_factory=list,
        description="Conclusions deliberately NOT drawn, each with the reason the evidence could "
        "not support it. An empty list here is a claim that nothing was withheld, so a node that "
        "cannot check something must append rather than stay silent.",
    )
    sections_unavailable: dict[str, str] = Field(
        default_factory=dict,
        description="Fan-out section name -> why it produced nothing. A failed lateral branch is "
        "named here and its conclusions withheld; it is never defaulted to a clean result.",
    )
    diagnostics: Diagnostics

    @property
    def may_claim_healthy(self) -> bool:
        """Whether `NO_PROBLEM_FOUND` was even available, independent of what was chosen.

        Kept separate from `verdict` so a test can assert the STRONGER property: not merely that
        the agent said `CANNOT_SAY`, but that saying `NO_PROBLEM_FOUND` was structurally
        impossible. Asserting only the chosen value passes on an implementation that got there by
        luck.
        """
        return not self.withheld and not self.sections_unavailable
