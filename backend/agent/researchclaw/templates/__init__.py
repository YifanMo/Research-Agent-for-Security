"""Publication-aware LaTeX template system.

Supports automatic template switching for TDSC/TIFS journals and ML conferences.
Given a target venue name, generates a complete ``.tex`` file from
Markdown paper content + BibTeX references.

Usage::

    from researchclaw.templates import get_template, markdown_to_latex

    tpl = get_template("tdsc")
    tex = markdown_to_latex(paper_md, tpl, title=..., authors=..., bib_file="references")
"""

from researchclaw.templates.conference import (
    CONFERENCE_REGISTRY,
    ConferenceTemplate,
    get_template,
    list_conferences,
)
from researchclaw.templates.converter import markdown_to_latex

__all__ = [
    "CONFERENCE_REGISTRY",
    "ConferenceTemplate",
    "get_template",
    "list_conferences",
    "markdown_to_latex",
]
