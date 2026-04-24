"""Security journal domain prompt adapter."""

from __future__ import annotations

from typing import Any

from researchclaw.domains.prompt_adapter import PromptAdapter, PromptBlocks


class SecurityPromptAdapter(PromptAdapter):
    """Adapter for TDSC/TIFS-oriented security and forensics domains."""

    def get_code_generation_blocks(self, context: dict[str, Any]) -> PromptBlocks:
        domain = self.domain
        if domain.domain_id == "security_program_analysis":
            return PromptBlocks(
                dataset_guidance=domain.dataset_guidance,
                code_generation_hints=domain.code_generation_hints,
                output_format_guidance=(
                    "Output program-analysis evidence to results.json:\n"
                    '{"findings": [{"id": "F1", "claim": "unchecked external call", '
                    '"program": "Contract.sol", "location": "Contract.sol:42", '
                    '"evidence_type": "taint_path", "trace": ["source", "call", "sink"], '
                    '"oracle": "patched_version_or_test", "triage": "confirmed"}], '
                    '"summary": {"confirmed": 1, "false_positive": 0, '
                    '"missed_oracle_cases": 0, "timeouts": 0}}'
                ),
            )
        return PromptBlocks(
            dataset_guidance=domain.dataset_guidance or (
                "Security journal dataset guidance:\n"
                "- Prefer configured local/public real-world datasets for the target threat model\n"
                "- If no real dataset is available, generate synthetic data only as a labeled stress test\n"
                "- Use leakage-safe time/host/session/family/campaign splits where appropriate\n"
                "- Preserve class imbalance and report dataset statistics, licensing, and redaction limits"
            ),
            code_generation_hints=domain.code_generation_hints or (
                "TDSC/TIFS-style security experiment code:\n"
                "1. Define the threat/system model in configuration comments or metadata\n"
                "2. Load local/public data when configured; otherwise create synthetic stress-test data\n"
                "3. Enforce leakage-safe splits before preprocessing or threshold selection\n"
                "4. Train baselines and proposed methods on identical splits\n"
                "5. Evaluate FPR, FNR, precision, recall, F1, ROC-AUC/PR-AUC, confusion matrix, "
                "latency, resource overhead, and threshold sensitivity\n"
                "6. Add robustness/evasion or distribution-shift checks when the threat model needs them\n"
                "7. Output results to results.json with enough metadata for reproducibility\n"
            ),
            output_format_guidance=(
                "Output results to results.json:\n"
                '{"conditions": {"detector": {"FPR": 0.02, "FNR": 0.08, '
                '"precision": 0.94, "recall": 0.92, "F1": 0.93, '
                '"roc_auc": 0.97, "latency_ms": 3.5, "overhead_pct": 4.2}}}'
            ),
        )

    def get_experiment_design_blocks(self, context: dict[str, Any]) -> PromptBlocks:
        if self.domain.domain_id == "security_program_analysis":
            return PromptBlocks(
                experiment_design_context=(
                    "This is a **program-analysis security journal** experiment.\n"
                    "Start from a security claim and program semantics, not a metric leaderboard. "
                    "Define the vulnerability class, attacker capability, relevant program states, "
                    "sources/sinks or safety property, and the oracle that can confirm or refute findings.\n"
                    "Prefer static, dynamic, or hybrid program analysis methods: CFG/ICFG, call graph, "
                    "data-flow, taint, alias/points-to, typestate, symbolic execution, abstract interpretation, "
                    "patch-differential analysis, fuzzing-assisted validation, or semantic rules.\n"
                    "Counts such as confirmed findings, false positives, misses, timeouts, and runtime are "
                    "evidence descriptors; do not combine them into a single security score.\n"
                ),
            )
        return PromptBlocks(
            experiment_design_context=(
                "This is a **TDSC/TIFS-style security journal** experiment.\n"
                "Start from a threat/system model: assets, attacker capability, defender observations, "
                "trust boundaries, assumptions, and non-goals.\n"
                "Key: leakage-safe splits, class imbalance, low false positive rate, low false negative "
                "rate, latency, overhead, and robustness/evasion behavior are central claims.\n"
                "Compare all methods on identical splits and thresholds selected only from validation data.\n"
            ),
        )

    def get_result_analysis_blocks(self, context: dict[str, Any]) -> PromptBlocks:
        if self.domain.domain_id == "security_program_analysis":
            return PromptBlocks(
                result_analysis_hints=(
                    "Program-analysis security result analysis: tie every claim to a concrete artifact "
                    "(trace, slice, constraint, CFG/DFG path, patch diff, exploit/test, benchmark label, "
                    "or manual triage note). Separate confirmed vulnerabilities from warnings, false "
                    "positives, missed oracle cases, and untriaged alerts. Explain semantic root causes "
                    "such as aliasing, path feasibility, sanitization modeling, call graph precision, "
                    "transaction ordering, or unsupported language features. Do not summarize the study "
                    "with a composite score."
                ),
            )
        return PromptBlocks(
            result_analysis_hints=(
                "Security analysis: report FPR and FNR alongside precision/recall/F1 and ROC/PR curves. "
                "Inspect per-class or per-attack-family behavior, threshold sensitivity, and alert volume. "
                "Discuss whether gains survive leakage-safe splits, class imbalance, adaptive/evasion "
                "settings, latency/overhead constraints, and privacy or responsible-disclosure limits."
            ),
        )
