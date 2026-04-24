"""Maps AutoResearchClaw pipeline stages to MetaClaw skill categories.

Each stage maps to:
- task_type: MetaClaw's task category for skill retrieval
- skills: Preferred research-specific skills to inject
- top_k: Number of skills to inject at this stage
"""

from __future__ import annotations

from typing import Any

STAGE_SKILL_MAP: dict[str, dict[str, Any]] = {
    "topic_init": {
        "task_type": "research",
        "skills": ["literature-search-strategy"],
        "top_k": 4,
    },
    "problem_decompose": {
        "task_type": "research",
        "skills": ["research-gap-identification"],
        "top_k": 4,
    },
    "search_strategy": {
        "task_type": "research",
        "skills": ["literature-search-strategy"],
        "top_k": 6,
    },
    "literature_collect": {
        "task_type": "research",
        "skills": ["literature-search-strategy"],
        "top_k": 4,
    },
    "literature_screen": {
        "task_type": "research",
        "skills": ["paper-relevance-screening"],
        "top_k": 6,
    },
    "knowledge_extract": {
        "task_type": "research",
        "skills": ["knowledge-card-extraction"],
        "top_k": 4,
    },
    "synthesis": {
        "task_type": "research",
        "skills": ["research-gap-identification"],
        "top_k": 6,
    },
    "hypothesis_gen": {
        "task_type": "research",
        "skills": ["hypothesis-formulation"],
        "top_k": 6,
    },
    "experiment_design": {
        "task_type": "research",
        "skills": ["experiment-design-rigor"],
        "top_k": 6,
    },
    "artifact_dataset_search": {
        "task_type": "research",
        "skills": ["artifact-evaluation", "dataset-selection"],
        "top_k": 5,
    },
    "code_generation": {
        "task_type": "coding",
        "skills": ["hardware-aware-coding", "experiment-reproducibility"],
        "top_k": 6,
    },
    "sanity_check": {
        "task_type": "coding",
        "skills": ["experiment-debugging", "data-leakage-checks"],
        "top_k": 4,
    },
    "experiment_run": {
        "task_type": "automation",
        "skills": ["experiment-debugging"],
        "top_k": 4,
    },
    "security_result_analysis": {
        "task_type": "data_analysis",
        "skills": ["statistical-analysis", "threat-modeling"],
        "top_k": 6,
    },
    "reproducibility_package": {
        "task_type": "automation",
        "skills": ["experiment-reproducibility", "artifact-evaluation"],
        "top_k": 4,
    },
    "paper_outline": {
        "task_type": "communication",
        "skills": ["academic-writing-structure"],
        "top_k": 4,
    },
    "paper_draft": {
        "task_type": "communication",
        "skills": ["academic-writing-structure"],
        "top_k": 6,
    },
    "journal_review": {
        "task_type": "communication",
        "skills": ["peer-review-methodology"],
        "top_k": 6,
    },
    "paper_revision": {
        "task_type": "communication",
        "skills": ["academic-writing-structure", "peer-review-methodology"],
        "top_k": 6,
    },
    "quality_gate": {
        "task_type": "research",
        "skills": ["peer-review-methodology"],
        "top_k": 4,
    },
    "export_publish": {
        "task_type": "automation",
        "skills": [],
        "top_k": 2,
    },
    "citation_verify": {
        "task_type": "research",
        "skills": ["citation-integrity"],
        "top_k": 4,
    },
}

# Mapping from AutoResearchClaw lesson categories to MetaClaw skill categories.
LESSON_CATEGORY_TO_SKILL_CATEGORY: dict[str, str] = {
    "system": "automation",
    "experiment": "coding",
    "writing": "communication",
    "analysis": "data_analysis",
    "literature": "research",
    "pipeline": "automation",
}


def get_stage_config(stage_name: str) -> dict[str, Any]:
    """Return the MetaClaw skill config for a given pipeline stage.

    Falls back to a generic research config if the stage is unknown.
    """
    return STAGE_SKILL_MAP.get(
        stage_name,
        {"task_type": "research", "skills": [], "top_k": 4},
    )
