"""Security-journal writing knowledge base.

Structured tips for TDSC/TIFS-style archival security journal manuscripts,
reviewer feedback analysis, and accepted paper patterns. Can be loaded and injected into
prompts at runtime, allowing updates without modifying prompt YAML.
"""

from __future__ import annotations

CONFERENCE_WRITING_TIPS: dict[str, list[str]] = {
    "title": [
        "Signal the concrete security problem and technical contribution",
        "Be specific and concrete, usually under 18 words",
        "Acronyms are optional; define them only when they clarify the contribution",
        "Prefer precise scopes: system class, attacker model, data modality, or deployment setting",
        "Avoid unsupported universal claims such as 'secure', 'robust', or 'practical' unless proven",
    ],
    "abstract": [
        "5-part structure: (1) security problem, (2) threat/program-semantics gap, "
        "(3) program-analysis approach and novelty, (4) key evidence claims, (5) implications and limits",
        "150-250 words for IEEE Transactions-style abstracts",
        "Include attack/defense setting, program corpus or oracle, and 2-3 specific evidence claims",
    ],
    "figure_1": [
        "Use Figure 1 to convey the system/threat model or end-to-end pipeline",
        "Show attacker capabilities, defender observations, trust boundaries, and evaluation flow",
        "Keep labels precise enough for reviewers to validate assumptions",
    ],
    "introduction": [
        "State scope, adversary assumptions, and contributions clearly",
        "Explain why the problem matters for dependable/secure systems or information forensics",
        "Separate claims about security guarantees from empirical observations",
    ],
    "experiments": [
        "Start from the security claim and oracle, not from a metric leaderboard",
        "Use real programs, vulnerable/fixed pairs, benchmark labels, CVE patches, exploit tests, or manual triage where possible",
        "Report confirmed findings, false positives, missed oracle cases, untriaged alerts, representative traces, timeouts, and scalability",
        "Compare against relevant analyzers, rules, patches, or manual audits without collapsing evidence into a composite score",
        "Include ablations for semantic components such as path sensitivity, context sensitivity, alias precision, sanitizer modeling, or transaction-sequence modeling",
        "Reproducibility: include corpus metadata, parser/frontend, IR/facts, tool versions, oracle validation, triage protocol, code/data availability, and sanitization constraints",
    ],
    "common_rejections": [
        "Unclear or unrealistic threat model",
        "Raw alert counts without oracle validation or manual triage",
        "Weak, outdated, or unfair comparator analyzers",
        "Overclaiming security properties beyond the evidence",
        "Missing false-positive, missed-case, timeout, or semantic-unsoundness analysis",
        "Poor reproducibility or unsafe release plan",
    ],
    "revision": [
        "Answer reviewer concerns with additional evidence or precise scope corrections",
        "Update threat model, limitations, and ethics sections when assumptions change",
        "Prefer new evidence artifacts, semantic ablations, or oracle validation over argumentative prose",
        "Keep claims aligned with confirmed findings, traces, patches, tests, and triage evidence",
    ],
}


def format_writing_tips(categories: list[str] | None = None) -> str:
    """Format writing tips as a prompt-injectable string.

    Parameters
    ----------
    categories:
        Subset of tip categories to include. If *None*, include all.

    Returns
    -------
    str
        Formatted markdown-style tips block.
    """
    lines: list[str] = ["## Security Journal Writing Best Practices"]
    cats = categories or list(CONFERENCE_WRITING_TIPS.keys())
    for cat in cats:
        tips = CONFERENCE_WRITING_TIPS.get(cat, [])
        if not tips:
            continue
        lines.append(f"\n### {cat.replace('_', ' ').title()}")
        for tip in tips:
            lines.append(f"- {tip}")
    return "\n".join(lines)
