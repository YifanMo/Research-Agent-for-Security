"""Stage I/O contracts for the security-journal ResearchClaw pipeline.

Each StageContract declares:
  - input_files: artifacts this stage reads (produced by prior stages)
  - output_files: artifacts this stage must produce
  - dod: Definition of Done, a human-readable acceptance criterion
  - error_code: unique error identifier for diagnostics
  - max_retries: how many times the stage may be retried on failure
"""

from __future__ import annotations

from dataclasses import dataclass

from researchclaw.pipeline.stages import Stage


@dataclass(frozen=True)
class StageContract:
    stage: Stage
    input_files: tuple[str, ...]
    output_files: tuple[str, ...]
    dod: str
    error_code: str
    max_retries: int = 1


CONTRACTS: dict[Stage, StageContract] = {
    # Phase A: Research Scoping
    Stage.TOPIC_INIT: StageContract(
        stage=Stage.TOPIC_INIT,
        input_files=(),
        output_files=("goal.md", "hardware_profile.json"),
        dod="SMART security-journal goal with topic, scope, venue target, and constraints",
        error_code="E01_INVALID_GOAL",
        max_retries=0,
    ),
    Stage.PROBLEM_DECOMPOSE: StageContract(
        stage=Stage.PROBLEM_DECOMPOSE,
        input_files=("goal.md",),
        output_files=("problem_tree.md",),
        dod="Threat model, system boundary, and >=3 prioritized research questions identified",
        error_code="E02_DECOMP_FAIL",
    ),
    # Phase B: Literature Discovery
    Stage.SEARCH_STRATEGY: StageContract(
        stage=Stage.SEARCH_STRATEGY,
        input_files=("problem_tree.md",),
        output_files=("search_plan.yaml", "sources.json", "queries.json"),
        dod="Security-venue search plan defined with TDSC/TIFS-adjacent sources and query audit trail",
        error_code="E03_STRATEGY_BAD",
    ),
    Stage.LITERATURE_COLLECT: StageContract(
        stage=Stage.LITERATURE_COLLECT,
        input_files=("search_plan.yaml",),
        output_files=("candidates.jsonl",),
        dod="Candidate papers collected from specified security, systems, and privacy venues",
        error_code="E04_COLLECT_EMPTY",
        max_retries=2,
    ),
    Stage.LITERATURE_SCREEN: StageContract(
        stage=Stage.LITERATURE_SCREEN,
        input_files=("candidates.jsonl",),
        output_files=("shortlist.jsonl",),
        dod="Relevance, venue quality, novelty distance, and threat-model fit screening completed",
        error_code="E05_GATE_REJECT",
        max_retries=0,
    ),
    Stage.KNOWLEDGE_EXTRACT: StageContract(
        stage=Stage.KNOWLEDGE_EXTRACT,
        input_files=("shortlist.jsonl",),
        output_files=("cards/",),
        dod="Structured knowledge card per shortlisted paper with claims, assumptions, data, and metrics",
        error_code="E06_EXTRACT_FAIL",
    ),
    # Phase C: Knowledge Synthesis
    Stage.SYNTHESIS: StageContract(
        stage=Stage.SYNTHESIS,
        input_files=("cards/",),
        output_files=("synthesis.md",),
        dod="Security taxonomy, method comparison, and >=2 defensible research gaps identified",
        error_code="E07_SYNTHESIS_WEAK",
    ),
    Stage.HYPOTHESIS_GEN: StageContract(
        stage=Stage.HYPOTHESIS_GEN,
        input_files=("synthesis.md",),
        output_files=("hypotheses.md",),
        dod="Falsifiable hypotheses tied to adversary capability, security property, and measurable effect",
        error_code="E08_HYP_INVALID",
    ),
    # Phase D: Experiment Design and Build
    Stage.EXPERIMENT_DESIGN: StageContract(
        stage=Stage.EXPERIMENT_DESIGN,
        input_files=("hypotheses.md",),
        output_files=("exp_plan.yaml",),
        dod="Leakage-safe experiment plan with datasets, baselines, ablations, metrics, and ethics constraints",
        error_code="E09_GATE_REJECT",
        max_retries=0,
    ),
    Stage.ARTIFACT_DATASET_SEARCH: StageContract(
        stage=Stage.ARTIFACT_DATASET_SEARCH,
        input_files=("exp_plan.yaml",),
        output_files=("codebase_candidates.json",),
        dod="Reusable datasets, codebases, benchmarks, and license constraints recorded or explicitly ruled out",
        error_code="E10_ARTIFACT_SEARCH_FAIL",
        max_retries=1,
    ),
    Stage.CODE_GENERATION: StageContract(
        stage=Stage.CODE_GENERATION,
        input_files=("exp_plan.yaml", "codebase_candidates.json"),
        output_files=("experiment/", "experiment_spec.md"),
        dod="Experiment project and spec implement the planned protocol without hidden data assumptions",
        error_code="E11_CODEGEN_FAIL",
        max_retries=2,
    ),
    Stage.SANITY_CHECK: StageContract(
        stage=Stage.SANITY_CHECK,
        input_files=("experiment/",),
        output_files=("sanity_report.json",),
        dod="Import, smoke, determinism, and data-leakage checks complete before full experiment runs",
        error_code="E12_SANITY_FAIL",
        max_retries=2,
    ),
    # Phase E: Experiment Execution
    Stage.EXPERIMENT_RUN: StageContract(
        stage=Stage.EXPERIMENT_RUN,
        input_files=("experiment/", "sanity_report.json"),
        output_files=("runs/",),
        dod="Planned experiment runs completed with raw logs, metrics, seeds, and failure notes",
        error_code="E13_RUN_FAIL",
        max_retries=2,
    ),
    # Phase F: Security Analysis and Reproducibility
    Stage.SECURITY_RESULT_ANALYSIS: StageContract(
        stage=Stage.SECURITY_RESULT_ANALYSIS,
        input_files=("runs/",),
        output_files=("analysis.md", "experiment_summary.json", "charts/"),
        dod="Security-relevant metrics, statistical validity, threats to validity, and negative results analyzed",
        error_code="E14_ANALYSIS_ERR",
    ),
    Stage.REPRODUCIBILITY_PACKAGE: StageContract(
        stage=Stage.REPRODUCIBILITY_PACKAGE,
        input_files=("analysis.md", "experiment_summary.json", "exp_plan.yaml"),
        output_files=("reproducibility_package.md", "artifact_manifest.json"),
        dod="Artifact manifest, reproduction steps, data policy, and safe-release notes prepared",
        error_code="E15_REPRO_PACKAGE_FAIL",
    ),
    # Phase G: Journal Paper Writing
    Stage.PAPER_OUTLINE: StageContract(
        stage=Stage.PAPER_OUTLINE,
        input_files=("analysis.md", "reproducibility_package.md"),
        output_files=("outline.md",),
        dod="TDSC/TIFS-oriented outline with contribution, threat model, experiments, and limitations",
        error_code="E16_OUTLINE_FAIL",
    ),
    Stage.PAPER_DRAFT: StageContract(
        stage=Stage.PAPER_DRAFT,
        input_files=("outline.md",),
        output_files=("paper_draft.md",),
        dod="Full journal draft with related work, methodology, experiments, limitations, and ethics",
        error_code="E17_DRAFT_FAIL",
    ),
    Stage.JOURNAL_REVIEW: StageContract(
        stage=Stage.JOURNAL_REVIEW,
        input_files=("paper_draft.md",),
        output_files=("reviews.md",),
        dod="Simulated TDSC/TIFS reviewer feedback covering novelty, rigor, reproducibility, and security claims",
        error_code="E18_REVIEW_FAIL",
    ),
    Stage.PAPER_REVISION: StageContract(
        stage=Stage.PAPER_REVISION,
        input_files=("paper_draft.md", "reviews.md"),
        output_files=("paper_revised.md",),
        dod="Review comments addressed with strengthened claims, experiments, and limitations",
        error_code="E19_REVISION_FAIL",
    ),
    # Phase H: Submission Finalization
    Stage.QUALITY_GATE: StageContract(
        stage=Stage.QUALITY_GATE,
        input_files=("paper_revised.md",),
        output_files=("quality_report.json", "fabrication_flags.json"),
        dod="Journal submission quality threshold met; unsupported claims and fabricated data blocked",
        error_code="E20_GATE_REJECT",
        max_retries=0,
    ),
    Stage.CITATION_VERIFY: StageContract(
        stage=Stage.CITATION_VERIFY,
        input_files=("paper_revised.md",),  # references.bib is optional and may be generated earlier.
        output_files=("verification_report.json", "references_verified.bib", "paper_revised_verified.md"),
        dod="All citations verified against real bibliographic sources before export",
        error_code="E21_VERIFY_FAIL",
    ),
    Stage.EXPORT_PUBLISH: StageContract(
        stage=Stage.EXPORT_PUBLISH,
        input_files=("paper_revised_verified.md",),
        output_files=("paper_final.md", "paper.tex", "references.bib", "code/"),
        dod="Final TDSC/TIFS submission package exported with paper, bibliography, figures, and artifact bundle",
        error_code="E22_EXPORT_FAIL",
    ),
}
