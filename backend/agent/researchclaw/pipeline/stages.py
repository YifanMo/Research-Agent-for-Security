"""Security-journal ResearchClaw pipeline state machine.

Defines the stage sequence, status transitions, gate logic, and rollback rules.

The active sequence is tuned for TDSC/TIFS-style submissions:
  - threat/system scope and venue fit before experiments
  - leakage-safe security experiment design
  - reproducibility/artifact packaging before writing
  - journal review, blocking quality gate, citation verification, then export
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum, IntEnum
from typing import Iterable


class Stage(IntEnum):
    """22-stage security journal submission pipeline.

    Deprecated aliases are retained for older callers, but ``STAGE_SEQUENCE``
    contains only the active security-journal path.
    """

    # Phase A: Research Scoping
    TOPIC_INIT = 1
    PROBLEM_DECOMPOSE = 2

    # Phase B: Literature Discovery
    SEARCH_STRATEGY = 3
    LITERATURE_COLLECT = 4
    LITERATURE_SCREEN = 5  # GATE
    KNOWLEDGE_EXTRACT = 6

    # Phase C: Knowledge Synthesis
    SYNTHESIS = 7
    HYPOTHESIS_GEN = 8

    # Phase D: Experiment Design
    EXPERIMENT_DESIGN = 9  # GATE
    ARTIFACT_DATASET_SEARCH = 10
    CODE_GENERATION = 11
    SANITY_CHECK = 12      # Quick smoke/leakage check before full runs

    # Phase E: Experiment Execution
    EXPERIMENT_RUN = 13

    # Phase F: Analysis & Decision
    SECURITY_RESULT_ANALYSIS = 14
    REPRODUCIBILITY_PACKAGE = 15

    # Phase G: Paper Writing
    PAPER_OUTLINE = 16
    PAPER_DRAFT = 17
    JOURNAL_REVIEW = 18
    PAPER_REVISION = 19

    # Phase H: Finalization
    QUALITY_GATE = 20  # GATE
    CITATION_VERIFY = 21
    EXPORT_PUBLISH = 22

    # Backward-compatible aliases for legacy code/tests/config.
    CODEBASE_SEARCH = ARTIFACT_DATASET_SEARCH
    RESOURCE_PLANNING = SANITY_CHECK
    ITERATIVE_REFINE = EXPERIMENT_RUN
    RESULT_ANALYSIS = SECURITY_RESULT_ANALYSIS
    RESEARCH_DECISION = SECURITY_RESULT_ANALYSIS
    KNOWLEDGE_SUMMARY = REPRODUCIBILITY_PACKAGE
    PEER_REVIEW = JOURNAL_REVIEW
    KNOWLEDGE_ARCHIVE = REPRODUCIBILITY_PACKAGE


class StageStatus(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    BLOCKED_APPROVAL = "blocked_approval"
    APPROVED = "approved"
    REJECTED = "rejected"
    PAUSED = "paused"
    RETRYING = "retrying"
    FAILED = "failed"
    DONE = "done"


class TransitionEvent(str, Enum):
    START = "start"
    SUCCEED = "succeed"
    APPROVE = "approve"
    REJECT = "reject"
    TIMEOUT = "timeout"
    FAIL = "fail"
    RETRY = "retry"
    RESUME = "resume"
    PAUSE = "pause"


# ---------------------------------------------------------------------------
# Stage navigation
# ---------------------------------------------------------------------------

STAGE_SEQUENCE: tuple[Stage, ...] = (
    Stage.TOPIC_INIT,
    Stage.PROBLEM_DECOMPOSE,
    Stage.SEARCH_STRATEGY,
    Stage.LITERATURE_COLLECT,
    Stage.LITERATURE_SCREEN,
    Stage.KNOWLEDGE_EXTRACT,
    Stage.SYNTHESIS,
    Stage.HYPOTHESIS_GEN,
    Stage.EXPERIMENT_DESIGN,
    Stage.ARTIFACT_DATASET_SEARCH,
    Stage.CODE_GENERATION,
    Stage.SANITY_CHECK,
    Stage.EXPERIMENT_RUN,
    Stage.SECURITY_RESULT_ANALYSIS,
    Stage.REPRODUCIBILITY_PACKAGE,
    Stage.PAPER_OUTLINE,
    Stage.PAPER_DRAFT,
    Stage.JOURNAL_REVIEW,
    Stage.PAPER_REVISION,
    Stage.QUALITY_GATE,
    Stage.CITATION_VERIFY,
    Stage.EXPORT_PUBLISH,
)

NEXT_STAGE: dict[Stage, Stage | None] = {
    stage: STAGE_SEQUENCE[idx + 1] if idx + 1 < len(STAGE_SEQUENCE) else None
    for idx, stage in enumerate(STAGE_SEQUENCE)
}

PREVIOUS_STAGE: dict[Stage, Stage | None] = {
    stage: STAGE_SEQUENCE[idx - 1] if idx > 0 else None
    for idx, stage in enumerate(STAGE_SEQUENCE)
}

# ---------------------------------------------------------------------------
# Gate stages — require approval before proceeding
# ---------------------------------------------------------------------------

GATE_STAGES: frozenset[Stage] = frozenset(
    {
        Stage.LITERATURE_SCREEN,
        Stage.EXPERIMENT_DESIGN,
        Stage.QUALITY_GATE,
    }
)

# Gate rollback targets: when a gate rejects, where to roll back
GATE_ROLLBACK: dict[Stage, Stage] = {
    Stage.LITERATURE_SCREEN: Stage.LITERATURE_COLLECT,  # reject → re-collect
    Stage.EXPERIMENT_DESIGN: Stage.HYPOTHESIS_GEN,  # reject → re-hypothesize
    Stage.QUALITY_GATE: Stage.PAPER_OUTLINE,  # reject → rewrite paper
}

# ---------------------------------------------------------------------------
# Research decision rollback targets.
# Security-journal mode has no active pivot stage; keep the symbol for callers.
# ---------------------------------------------------------------------------

DECISION_ROLLBACK: dict[str, Stage] = {}

MAX_DECISION_PIVOTS: int = 0  # Disable pivot/refine loops

# ---------------------------------------------------------------------------
# Noncritical stages — can be skipped on failure without aborting pipeline
# ---------------------------------------------------------------------------

NONCRITICAL_STAGES: frozenset[Stage] = frozenset()

# ---------------------------------------------------------------------------
# Phase groupings (for UI and reporting)
# ---------------------------------------------------------------------------

PHASE_MAP: dict[str, tuple[Stage, ...]] = {
    "A: Research Scoping": (Stage.TOPIC_INIT, Stage.PROBLEM_DECOMPOSE),
    "B: Literature Discovery": (
        Stage.SEARCH_STRATEGY,
        Stage.LITERATURE_COLLECT,
        Stage.LITERATURE_SCREEN,
        Stage.KNOWLEDGE_EXTRACT,
    ),
    "C: Knowledge Synthesis": (Stage.SYNTHESIS, Stage.HYPOTHESIS_GEN),
    "D: Experiment Design": (
        Stage.EXPERIMENT_DESIGN,
        Stage.ARTIFACT_DATASET_SEARCH,
        Stage.CODE_GENERATION,
        Stage.SANITY_CHECK,
    ),
    "E: Experiment Execution": (Stage.EXPERIMENT_RUN,),
    "F: Security Analysis & Reproducibility": (
        Stage.SECURITY_RESULT_ANALYSIS,
        Stage.REPRODUCIBILITY_PACKAGE,
    ),
    "G: Paper Writing": (
        Stage.PAPER_OUTLINE,
        Stage.PAPER_DRAFT,
        Stage.JOURNAL_REVIEW,
        Stage.PAPER_REVISION,
    ),
    "H: Finalization": (
        Stage.QUALITY_GATE,
        Stage.CITATION_VERIFY,
        Stage.EXPORT_PUBLISH,
    ),
}


# ---------------------------------------------------------------------------
# Transition logic
# ---------------------------------------------------------------------------

TRANSITION_MAP: dict[StageStatus, frozenset[StageStatus]] = {
    StageStatus.PENDING: frozenset({StageStatus.RUNNING}),
    StageStatus.RUNNING: frozenset(
        {StageStatus.DONE, StageStatus.BLOCKED_APPROVAL, StageStatus.FAILED}
    ),
    StageStatus.BLOCKED_APPROVAL: frozenset(
        {StageStatus.APPROVED, StageStatus.REJECTED, StageStatus.PAUSED}
    ),
    StageStatus.APPROVED: frozenset({StageStatus.DONE}),
    StageStatus.REJECTED: frozenset({StageStatus.PENDING}),
    StageStatus.PAUSED: frozenset({StageStatus.RUNNING}),
    StageStatus.RETRYING: frozenset({StageStatus.RUNNING}),
    StageStatus.FAILED: frozenset({StageStatus.RETRYING, StageStatus.PAUSED}),
    StageStatus.DONE: frozenset(),
}


@dataclass(frozen=True)
class TransitionOutcome:
    stage: Stage
    status: StageStatus
    next_stage: Stage | None
    rollback_stage: Stage | None = None
    checkpoint_required: bool = False
    decision: str = "proceed"


def gate_required(
    stage: Stage,
    hitl_required_stages: Iterable[int] | None = None,
) -> bool:
    """Check whether a stage requires human-in-the-loop approval."""
    if stage not in GATE_STAGES:
        return False
    if hitl_required_stages is not None:
        return int(stage) in frozenset(hitl_required_stages)
    return True  # Default: all gate stages require approval


def default_rollback_stage(stage: Stage) -> Stage:
    """Return the configured rollback target, or the previous stage."""
    return GATE_ROLLBACK.get(stage) or PREVIOUS_STAGE.get(stage) or stage


def advance(
    stage: Stage,
    status: StageStatus,
    event: TransitionEvent | str,
    *,
    hitl_required_stages: Iterable[int] | None = None,
    rollback_stage: Stage | None = None,
) -> TransitionOutcome:
    """Compute the next state given current stage, status, and event.

    Raises ValueError on unsupported transitions.
    """
    event = TransitionEvent(event)
    target_rollback = rollback_stage or default_rollback_stage(stage)

    # START → RUNNING
    if event is TransitionEvent.START and status in {
        StageStatus.PENDING,
        StageStatus.RETRYING,
        StageStatus.PAUSED,
    }:
        return TransitionOutcome(
            stage=stage, status=StageStatus.RUNNING, next_stage=stage
        )

    # SUCCEED while RUNNING
    if event is TransitionEvent.SUCCEED and status is StageStatus.RUNNING:
        if gate_required(stage, hitl_required_stages):
            return TransitionOutcome(
                stage=stage,
                status=StageStatus.BLOCKED_APPROVAL,
                next_stage=stage,
                checkpoint_required=False,
                decision="block",
            )
        return TransitionOutcome(
            stage=stage,
            status=StageStatus.DONE,
            next_stage=NEXT_STAGE[stage],
            checkpoint_required=True,
        )

    # APPROVE while BLOCKED
    if event is TransitionEvent.APPROVE and status is StageStatus.BLOCKED_APPROVAL:
        return TransitionOutcome(
            stage=stage,
            status=StageStatus.DONE,
            next_stage=NEXT_STAGE[stage],
            checkpoint_required=True,
        )

    # REJECT while BLOCKED → rollback
    if event is TransitionEvent.REJECT and status is StageStatus.BLOCKED_APPROVAL:
        return TransitionOutcome(
            stage=target_rollback,
            status=StageStatus.PENDING,
            next_stage=target_rollback,
            rollback_stage=target_rollback,
            checkpoint_required=True,
            decision="pivot",
        )

    # TIMEOUT while BLOCKED → pause
    if event is TransitionEvent.TIMEOUT and status is StageStatus.BLOCKED_APPROVAL:
        return TransitionOutcome(
            stage=stage,
            status=StageStatus.PAUSED,
            next_stage=stage,
            checkpoint_required=True,
            decision="block",
        )

    # FAIL while RUNNING
    if event is TransitionEvent.FAIL and status is StageStatus.RUNNING:
        return TransitionOutcome(
            stage=stage,
            status=StageStatus.FAILED,
            next_stage=stage,
            checkpoint_required=True,
            decision="retry",
        )

    # RETRY while FAILED
    if event is TransitionEvent.RETRY and status is StageStatus.FAILED:
        return TransitionOutcome(
            stage=stage,
            status=StageStatus.RETRYING,
            next_stage=stage,
            decision="retry",
        )

    # RESUME while PAUSED
    if event is TransitionEvent.RESUME and status is StageStatus.PAUSED:
        return TransitionOutcome(
            stage=stage, status=StageStatus.RUNNING, next_stage=stage
        )

    # PAUSE while FAILED
    if event is TransitionEvent.PAUSE and status is StageStatus.FAILED:
        return TransitionOutcome(
            stage=stage,
            status=StageStatus.PAUSED,
            next_stage=stage,
            checkpoint_required=True,
            decision="block",
        )

    raise ValueError(
        f"Unsupported transition: {status.value} + {event.value} for stage {int(stage)}"
    )
