# ResearchAgentTDSC

ResearchAgentTDSC is an autonomous research pipeline tuned for security journal submissions, especially IEEE TDSC and IEEE TIFS.  The current default direction is program-analysis-driven security research: it starts from a security claim and program semantics, then builds evidence through static/dynamic/hybrid analysis, validation oracles, and reproducible artifacts.

This repository is no longer configured as a generic AI-conference paper generator.  The default process is intended to produce archival security manuscripts with explicit threat models, program-analysis logic, evidence artifacts, reproducibility details, and IEEE-style export packages.

## Research Focus

The agent is optimized for research like:

- Static analysis for vulnerability detection
- Taint and data-flow analysis
- CFG, ICFG, call graph, slicing, and code property graph analysis
- Alias / points-to analysis and typestate checking
- Symbolic execution and abstract interpretation
- Patch-differential vulnerability analysis
- Smart contract security analysis
- Program-analysis-assisted exploit, oracle, or triage validation

The core rule is: do not design experiments as a pile of metrics and rank methods by a composite score.  Security research should be grounded in hard logic and evidence: vulnerable paths, taint flows, constraints, patches, exploit-triggering tests, benchmark labels, manual triage, false-positive root causes, and explicit unsoundness boundaries.

## Target Venues

The default export target is TDSC:

```yaml
export:
  target_journal: "tdsc"
```

Use TIFS when the work is closer to information forensics, authentication, biometrics, surveillance, or signal/data-driven security:

```yaml
export:
  target_journal: "tifs"
```

The LaTeX export uses IEEE-style journal formatting through the local publication template system.

## Pipeline Overview

The current pipeline runs through research scoping, literature discovery, synthesis, experiment design, implementation, execution, analysis, writing, review, revision, quality checks, export, and citation verification.

Key phases:

1. Research scoping: topic, TDSC/TIFS fit, threat/system model, program-analysis core
2. Literature discovery: search, collection, screening, knowledge extraction
3. Synthesis: research gap and falsifiable security claims
4. Experiment design: program corpus, analysis method, oracle, evidence plan, comparators, ablations
5. Implementation: parser/frontend, IR/facts, analysis logic, validation, evidence export
6. Execution and analysis: confirmed findings, false positives, missed oracle cases, traces, timeouts, scalability
7. Writing: journal outline, full draft, simulated review, revision
8. Finalization: quality gate, export package, citation verification

Important quality gates:

- Literature screening should keep only work genuinely relevant to the target security problem.
- Experiment design should not pass unless the threat model, program corpus, analysis logic, oracle, and evidence plan are clear.
- Final quality checks should reject unsupported claims, weak oracle evidence, missing reproducibility details, and unsafe artifact-release plans.

## Evidence Model

For program-analysis security work, `results.json` should preserve evidence, not only numbers.  A useful finding record looks like:

```json
{
  "findings": [
    {
      "id": "F1",
      "claim": "unchecked external call",
      "program": "Contract.sol",
      "location": "Contract.sol:42",
      "evidence_type": "taint_path",
      "trace": ["source", "call", "sink"],
      "oracle": "patched_version_or_test",
      "triage": "confirmed"
    }
  ],
  "summary": {
    "confirmed": 1,
    "false_positive": 0,
    "missed_oracle_cases": 0,
    "timeouts": 0
  }
}
```

Counts such as confirmed findings, false positives, missed oracle cases, untriaged alerts, timeouts, runtime, and memory are useful, but they should support the security argument rather than replace it.

## Quick Start

### 1. Configure the project

Edit [examples/config_template.yaml](examples/config_template.yaml).  The important fields are:

```yaml
research:
  topic: "Your program-analysis security topic"
  domains:
    - "program-analysis-security"
    - "software-security"
    - "smart-contract-security"

llm:
  provider: "openai-compatible"
  base_url: "your-api-endpoint"
  api_key: "your-api-key"
  api_key_env: "RESEARCHCLAW_API_KEY"
  primary_model: "gpt-5.4"
  coding_model: "gpt-5.4"

experiment:
  metric_key: "evidence_supported"
  metric_direction: "maximize"
  datasets_dir: ""
  codebases_dir: ""

export:
  target_journal: "tdsc"
```

`metric_key` is kept for parser compatibility.  For this security workflow it should be treated as an evidence field, not a composite ranking objective.

### 2. Run from CLI

From the repository root:

```bash
cd backend/agent
python -m researchclaw validate -c ../../examples/config_template.yaml --no-check-paths
python -m researchclaw run -c ../../examples/config_template.yaml \
  -t "Static taint analysis for access-control bugs in smart contracts"
```

Useful CLI commands:

```bash
python -m researchclaw init
python -m researchclaw doctor -c ../../examples/config_template.yaml
python -m researchclaw report --run-dir artifacts/<run-id>
```

### 3. Run the web stack

From the repository root:

```bash
./start.sh
```

The script starts the local backend/frontend services and uses `examples/config_template.yaml` plus generated project configs under `backend/runs`.

## Outputs

A completed run writes stage artifacts under the selected run directory, normally `backend/agent/artifacts/<run-id>` or `backend/runs/...` depending on the entry point.

Expected final outputs include:

- `paper_final.md`
- `paper.tex`
- `references.bib`
- `verification_report.json`
- `latex_package.zip`
- experiment code and evidence artifacts
- generated charts and figures when available
- deliverables bundle under `deliverables/`

## Program-Analysis Experiment Checklist

Before accepting an experiment plan, check:

- Security claim: what exact vulnerability class or safety property is being studied?
- Threat model: what can the attacker do, and what is out of scope?
- Program corpus: real programs, benchmark suite, vulnerable/fixed pairs, CVEs, smart contracts, or local audited code?
- Analysis method: static, dynamic, hybrid, taint, symbolic, abstract interpretation, slicing, patch diff, or semantic rules?
- Oracle: benchmark label, patch, exploit/test, advisory, manual audit, or fixed/vulnerable pair?
- Evidence artifact: trace, slice, CFG/DFG path, symbolic constraint, SARIF/JSON finding, patch diff, exploit-triggering test?
- Comparators: relevant analyzers, rules, manual audits, or published methods?
- Ablations: semantic components such as path sensitivity, context sensitivity, alias precision, sanitizer modeling, transaction-sequence modeling?
- Failure modes: unsupported language features, library models, native code, reflection/dynamic dispatch, solver timeout, path explosion?
- Reproducibility: tool versions, corpus metadata, triage protocol, scripts, seeds only when randomness is actually used?

## Repository Layout

```text
backend/agent/researchclaw/
  cli.py                         # CLI entry point
  config.py                      # Configuration model and validation
  prompts.py                     # Default stage prompts
  domains/
    detector.py                  # Domain detection
    profiles/
      security_program_analysis.yaml
      security_detection.yaml
    adapters/
      security.py                # Security-specific prompt injection
  pipeline/
    stages.py                    # Stage definitions
    executor.py                  # Stage implementations
    runner.py                    # Pipeline runner and deliverables packaging
  templates/
    conference.py                # TDSC/TIFS and conference LaTeX templates
    converter.py                 # Markdown-to-LaTeX conversion

backend/agent/
  prompts.default.yaml           # External prompt override defaults

examples/
  config_template.yaml           # Default config template

frontend/
  src/i18n/                      # UI text
```

## Development Checks

Run targeted checks after prompt or domain-profile changes:

```bash
python -m compileall backend/agent/researchclaw
pytest backend/agent/tests/test_domain_detector.py \
       backend/agent/tests/test_prompt_adapter.py \
       backend/agent/tests/test_rc_templates.py -q
```

Run a broader smoke set:

```bash
pytest backend/agent/tests/test_rc_templates.py \
       backend/agent/tests/test_domain_detector.py \
       backend/agent/tests/test_prompt_adapter.py \
       backend/agent/tests/test_rc_executor.py::TestSecurityJournalWritingQuality \
       backend/agent/tests/test_rc_runner.py::test_package_deliverables_includes_style_files -q
```

## Notes

- Network access may be limited in local/sandboxed runs. Prefer local corpora, local codebases, and explicit dataset paths.
- Synthetic programs are acceptable as minimal witnesses or controlled stress tests, but should not be the only evidence for TDSC/TIFS claims.
- For dual-use vulnerability artifacts, include redaction and responsible-disclosure decisions in the paper and artifact plan.
- If a tool or comparator cannot be run locally, describe it as literature context rather than fabricating results.
