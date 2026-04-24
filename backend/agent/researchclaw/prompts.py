"""Prompt externalization for the ResearchClaw pipeline.

All active security-journal stage prompts are defined here as defaults and can be overridden
via a user-provided YAML file.  Users customize prompts without touching
Python source code.

Architecture
------------
* ``_DEFAULT_STAGES`` — every LLM-facing prompt, keyed by stage name.
* ``_DEFAULT_BLOCKS`` — reusable prompt fragments (topic constraint, etc.).
* ``_DEFAULT_SUB_PROMPTS`` — secondary prompts (code repair, etc.).
* ``PromptManager`` — loads defaults → merges user overrides → renders templates.
* ``_render()`` — safe ``{variable}`` substitution that leaves unmatched
  patterns (JSON schemas, curly-brace literals) untouched.

Usage
-----
::

    from researchclaw.prompts import PromptManager

    pm = PromptManager()                           # defaults only
    pm = PromptManager("my_prompts.yaml")          # with user overrides

    sp = pm.for_stage("topic_init", topic="RL for drug discovery", domains="ml, bio")
    resp = llm.chat(
        [{"role": "user", "content": sp.user}],
        system=sp.system,
        json_mode=sp.json_mode,
        max_tokens=sp.max_tokens,
    )
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Template rendering
# ---------------------------------------------------------------------------


def _render(template: str, variables: dict[str, str]) -> str:
    """Replace ``{var_name}`` placeholders with *variables* values.

    Only bare ``{word_chars}`` tokens are substituted — JSON schema
    examples like ``{candidates:[...]}`` or ``{score_1_to_10:number}``
    are left untouched because the regex requires the closing ``}``
    immediately after the identifier.
    """

    def _replacer(match: re.Match[str]) -> str:
        key = match.group(1)
        return str(variables[key]) if key in variables else match.group(0)

    return re.sub(r"\{(\w+)\}", _replacer, template)


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RenderedPrompt:
    """Fully rendered prompt ready for ``llm.chat()``."""

    system: str
    user: str
    json_mode: bool = False
    max_tokens: int | None = None


# ---------------------------------------------------------------------------
# PromptManager
# ---------------------------------------------------------------------------


class PromptManager:
    """Central registry for pipeline prompts with optional YAML overrides."""

    def __init__(self, overrides_path: str | Path | None = None) -> None:
        # Deep-copy defaults so mutations don't leak across instances
        self._stages: dict[str, dict[str, Any]] = {
            k: dict(v) for k, v in _DEFAULT_STAGES.items()
        }
        self._blocks: dict[str, str] = dict(_DEFAULT_BLOCKS)
        self._sub_prompts: dict[str, dict[str, Any]] = {
            k: dict(v) for k, v in _DEFAULT_SUB_PROMPTS.items()
        }
        self._human_feedback: str = ""
        if overrides_path:
            self._load_overrides(Path(overrides_path))

    def set_human_feedback(self, feedback: str) -> None:
        """Set accumulated human feedback to inject into all subsequent prompts."""
        self._human_feedback = feedback

    # -- loading ----------------------------------------------------------

    def _load_overrides(self, path: Path) -> None:
        if not path.exists():
            logger.warning("Prompts file not found: %s — using defaults", path)
            return
        try:
            data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        except yaml.YAMLError as exc:
            logger.warning("Bad prompts YAML %s: %s — using defaults", path, exc)
            return

        for stage_name, stage_data in (data.get("stages") or {}).items():
            if stage_name in self._stages and isinstance(stage_data, dict):
                self._stages[stage_name].update(stage_data)
            else:
                logger.warning("Unknown stage in prompts file: %s", stage_name)

        for block_name, block_text in (data.get("blocks") or {}).items():
            if isinstance(block_text, str):
                self._blocks[block_name] = block_text

        for sub_name, sub_data in (data.get("sub_prompts") or {}).items():
            if sub_name in self._sub_prompts and isinstance(sub_data, dict):
                self._sub_prompts[sub_name].update(sub_data)

        logger.info("Loaded prompt overrides from %s", path)

    # -- primary API ------------------------------------------------------

    def for_stage(
        self,
        stage: str,
        *,
        evolution_overlay: str = "",
        **kwargs: Any,
    ) -> RenderedPrompt:
        """Return a fully rendered prompt for *stage* with variables filled.

        If *evolution_overlay* is provided, it is appended to the user prompt
        so the LLM can learn from prior run lessons.
        """
        entry = self._stages[stage]
        kw = {k: str(v) for k, v in kwargs.items()}
        user_text = _render(entry["user"], kw)
        if evolution_overlay:
            user_text = f"{user_text}\n\n{evolution_overlay}"
        if self._human_feedback:
            user_text = (
                f"{user_text}\n\n"
                "## Human Researcher Feedback\n"
                "The following feedback was provided by the human researcher. "
                "Carefully consider these instructions and adjust your approach, "
                "priorities, and output accordingly:\n\n"
                f"{self._human_feedback}"
            )
        return RenderedPrompt(
            system=_render(entry["system"], kw),
            user=user_text,
            json_mode=entry.get("json_mode", False),
            max_tokens=entry.get("max_tokens"),
        )

    def system(self, stage: str) -> str:
        """Return the raw system prompt template for *stage*."""
        return self._stages[stage]["system"]

    def user(self, stage: str, **kwargs: Any) -> str:
        """Return the rendered user prompt for *stage*."""
        return _render(
            self._stages[stage]["user"],
            {k: str(v) for k, v in kwargs.items()},
        )

    def json_mode(self, stage: str) -> bool:
        return self._stages[stage].get("json_mode", False)

    def max_tokens(self, stage: str) -> int | None:
        return self._stages[stage].get("max_tokens")

    # -- blocks -----------------------------------------------------------

    def block(self, name: str, **kwargs: Any) -> str:
        """Render a reusable prompt block."""
        return _render(
            self._blocks[name],
            {k: str(v) for k, v in kwargs.items()},
        )

    # -- sub-prompts (code repair, etc.) ----------------------------------

    def sub_prompt(self, name: str, **kwargs: Any) -> RenderedPrompt:
        """Return a rendered sub-prompt (e.g. code_repair)."""
        entry = self._sub_prompts[name]
        kw = {k: str(v) for k, v in kwargs.items()}
        return RenderedPrompt(
            system=_render(entry["system"], kw),
            user=_render(entry["user"], kw),
        )

    # -- introspection ----------------------------------------------------

    def stage_names(self) -> list[str]:
        return list(self._stages.keys())

    def has_stage(self, stage: str) -> bool:
        return stage in self._stages

    def export_yaml(self, path: Path) -> None:
        """Write current prompts (defaults + overrides) to a YAML file."""
        data: dict[str, Any] = {
            "version": "1.0",
            "blocks": dict(self._blocks),
            "stages": {k: dict(v) for k, v in self._stages.items()},
            "sub_prompts": {k: dict(v) for k, v in self._sub_prompts.items()},
        }
        path.write_text(
            yaml.dump(data, default_flow_style=False, allow_unicode=True, width=120),
            encoding="utf-8",
        )


# ========================================================================
# DEFAULT PROMPTS — edit prompts.yaml to override; do NOT edit these.
# ========================================================================

# -- Canonical section word-count targets ----------------------------------
# Single source of truth for per-section word-count ranges.
# Used by executor._validate_draft_quality() and converter.check_paper_completeness().
SECTION_WORD_TARGETS: dict[str, tuple[int, int]] = {
    "abstract": (180, 220),
    "introduction": (900, 1200),
    "related work": (800, 1200),
    "threat model": (500, 800),
    "method": (1200, 1800),
    "security analysis": (600, 1000),
    "experiments": (1000, 1600),
    "results": (800, 1200),
    "discussion": (500, 900),
    "reproducibility": (250, 500),
    "limitations": (250, 450),
    "conclusion": (200, 350),
    "ethics": (250, 500),
}

# Aliases mapping heading variants to canonical names in SECTION_WORD_TARGETS.
_SECTION_TARGET_ALIASES: dict[str, str] = {
    "methods": "method",
    "methodology": "method",
    "proposed method": "method",
    "approach": "method",
    "system model": "threat model",
    "threat model and assumptions": "threat model",
    "adversary model": "threat model",
    "security model": "threat model",
    "security analysis and guarantees": "security analysis",
    "security evaluation": "security analysis",
    "experimental setup": "experiments",
    "evaluation": "experiments",
    "experimental evaluation": "experiments",
    "experimental results": "results",
    "results and discussion": "results",
    "results and analysis": "results",
    "conclusions": "conclusion",
    "conclusion and future work": "conclusion",
    "summary": "conclusion",
    "background": "related work",
    "literature review": "related work",
    "prior work": "related work",
    "limitation": "limitations",
    "limitations and future work": "limitations",
    "responsible disclosure": "ethics",
    "ethical considerations": "ethics",
    "ethics and responsible disclosure": "ethics",
    "reproducibility statement": "reproducibility",
    "artifact availability": "reproducibility",
    "broader impacts": "ethics",
    "societal impact": "ethics",
}

# -- Reusable blocks -----------------------------------------------------

_DEFAULT_BLOCKS: dict[str, str] = {
    "title_guidelines": (
        "\n## TITLE RULES (Hard Constraints)\n"
        "1. MAXIMUM 18 words. Ideal: 10-16 words. NEVER exceed 18.\n"
        "2. Preferred structure: 'Precise Contribution for Security Context'\n"
        "   - Name the security/dependability problem, target system, or data modality.\n"
        "   - A short acronym is optional, not mandatory; never invent a catchy name that obscures scope.\n"
        "   - Good patterns: '[Method]: [Security task] under [threat model]' or '[Finding] in [system context]'.\n"
        "   - Examples: 'FlowGuard: Robust Encrypted Traffic Classification under Concept Drift'\n"
        "   - Examples: 'Measuring False-Positive Drift in Network Intrusion Detectors'\n"
        "3. Alternative: Scope-first descriptive title that states the evaluated setting.\n"
        "   - 'Cross-Dataset Evaluation of Malware Family Classification under Label Noise'\n"
        "   - 'Dependability Analysis of Federated Intrusion Detection Pipelines'\n"
        "4. FORBIDDEN patterns:\n"
        "   - 'A Novel Approach to...', 'Towards...', 'On the...' (generic academic filler)\n"
        "   - Repeating the full method description as title\n"
        "   - Unproven absolute claims: 'Secure', 'Provably Robust', 'Real-Time' unless directly established\n"
        "   - Dataset-only titles that hide the security contribution\n"
        "5. The title MUST match the evidence. If results are negative or scoped, use a scoped title.\n"
        "6. No abbreviations unless standard in security/forensics (IDS, APT, TLS, IoT, ROC, AUC are OK).\n"
    ),
    "abstract_structure": (
        "\n## ABSTRACT (Hard Rules — 180-220 words, 5-7 sentences)\n"
        "STRUCTURE (security-journal format):\n"
        "S1-S2: PROBLEM — What security/dependability/forensics gap exists and why it matters.\n"
        "S3: THREAT OR SYSTEM MODEL — State attacker capability, defender visibility, or deployment scope.\n"
        "S4: METHOD — State the program-analysis insight: semantic model, analysis "
        "family, or validation oracle.\n"
        "S5-S6: RESULTS — At most 3 concrete evidence claims, such as confirmed "
        "vulnerabilities, missed oracle cases, false positives after triage, "
        "analysis time, patch/exploit validation, or representative counterexample traces.\n"
        "S7 (optional): IMPLICATION — What this enables and what scope remains open.\n\n"
        "HARD CONSTRAINTS:\n"
        "- NO \\texttt{{}} in abstract\n"
        "- NO more than 3 numeric values in the entire abstract\n"
        "- NO per-seed breakdowns or confidence intervals\n"
        "- NO unstated attacker model, dataset, or deployment assumption\n"
        "- NO claims of security guarantees unless the paper provides a formal proof, "
        "soundness argument under explicit assumptions, or exhaustive empirical evidence\n"
        "- The abstract must be readable by a researcher who skimmed only the title\n"
        "- First sentence must NOT start with 'We' or 'This paper'\n"
    ),
    "compute_budget": (
        "\n## Compute Budget Guidance\n"
        "- Nominal execution budget: {time_budget_sec} seconds\n"
        "- Treat this budget as a planning target, NOT a hard stop, when preserving "
        "scientific fidelity requires longer runs\n"
        "- Estimate: a simple numpy loop runs ~10M iterations/sec; a nested loop over\n"
        "  conditions runs proportionally slower\n"
        "- Balance resolution, sequence length, frame count, and evaluation fidelity\n"
        "  pragmatically against runtime and memory limits\n"
        "- If runtime is high, optimize execution first via batching, caching, mixed\n"
        "  precision, gradient checkpointing, shared training, or parallelism before\n"
        "  reducing seeds, conditions, regimes, or output quality\n"
        "- It is acceptable to lower generation/export resolution when necessary to fit\n"
        "  runtime or memory constraints; choose the smallest resolution that still keeps\n"
        "  the experiment meaningful and report that choice clearly\n"
        "- Strongly prefer printing intermediate results so partial data is captured if\n"
        "  the run is interrupted\n"
        "- Print a 'TIME_ESTIMATE: Xs' line before the main loop,\n"
        "  estimating total runtime based on a small pilot (run 1 condition, extrapolate)\n"
        "- A time guard is optional; if used, let it save partial results rather than\n"
        "  forcing an early stop at a conservative fraction of the nominal budget\n"
        "- MANDATORY: add NaN/divergence fast-fail guard:\n"
        "  - After each optimization step, check if loss is NaN or > 100\n"
        "  - If detected, print 'FAIL: NaN/divergence detected', save partial results, and exit\n"
        "  - Do NOT waste compute on a diverging run\n"
        "- MINIMUM TRAINING EPOCHS (CRITICAL for meaningful results):\n"
        "  - CIFAR-10/100 with ResNet/CNN: minimum 50 epochs (200 recommended)\n"
        "  - FashionMNIST with small CNN: minimum 20 epochs\n"
        "  - RL environments: follow the RL STEP BUDGET below (CRITICAL)\n"
        "  - If time_budget is too short for minimum epochs, REDUCE model complexity\n"
        "    or dataset size INSTEAD of reducing epochs. 8 epochs on CIFAR-10 will\n"
        "    produce random-chance accuracy (~10%), making all comparisons meaningless.\n"
        "  - Use a SMALL model (simple CNN, few layers) to fit enough epochs into the budget.\n"
        "  - A converged small model is worth infinitely more than a diverged large model.\n"
        "- Use the experiment_harness module (pre-installed in sandbox) when helpful:\n"
        "  ```\n"
        "  from experiment_harness import ExperimentHarness\n"
        "  harness = ExperimentHarness(time_budget={time_budget_sec})\n"
        "  # In your experiment loop:\n"
        "  if harness.should_stop():\n"
        "      pass  # optional budget-aware signal; do not blindly stop if fidelity-critical work remains\n"
        "  if not harness.check_value(value, 'metric_name'):\n"
        "      print('SKIP: NaN/Inf detected')  # skip invalid values\n"
        "      continue\n"
        "  harness.report_metric('metric_name', value)  # validated output\n"
        "  # At the end of ALL experiments:\n"
        "  harness.finalize()  # writes results.json — MUST be called\n"
        "  ```\n"
        "  The harness provides: budget tracking, NaN/Inf detection,\n"
        "  validated metric reporting, and results.json output. NOT using it\n"
        "  means your metrics may be lost or malformed.\n"
    ),
    "topic_constraint": (
        "\n\n=== HARD TOPIC CONSTRAINT ===\n"
        "The paper MUST be about: {topic}\n"
        "PROHIBITED content (unless user explicitly specifies case-study mode):\n"
        "- Do NOT treat environment setup, dependency installation, or infrastructure "
        "failures as a research contribution.\n"
        "- Do NOT present debugging logs, system errors, or configuration issues "
        "as experimental findings.\n"
        "- Do NOT drift to tangential topics not directly related to the stated topic.\n"
        "- Every section MUST connect back to the core research question.\n"
        "- The Abstract and Introduction MUST clearly state the research problem "
        "derived from: {topic}\n"
        "- The Method section MUST describe a technical approach, not a workflow.\n"
        "- The Results section MUST report quantitative outcomes of experiments, "
        "not environment status.\n"
        "=== END CONSTRAINT ===\n"
    ),
    "pkg_hint_sandbox": (
        "\nAVAILABLE PACKAGES (sandbox mode): Python stdlib, numpy, math, random, "
        "statistics, json.\n"
        "Do NOT use: torch, tensorflow, jax, sklearn, pandas, scipy, matplotlib, "
        "or any deep learning framework.\n"
        "Write the experiment using ONLY numpy and stdlib.\n"
    ),
    "dataset_guidance": (
        "\n## Standard Datasets & Real Baselines (MANDATORY when applicable)\n"
        "You MUST use real benchmark datasets — NEVER synthetic torch.randn() data.\n\n"
        "### Tier 1: Pre-cached (ALWAYS available, use download=False)\n"
        "These datasets are already in the Docker image. Use download=False:\n"
        "- `torchvision.datasets.CIFAR10(root='/opt/datasets', train=True/False, download=False)`\n"
        "- `torchvision.datasets.CIFAR100(root='/opt/datasets', train=True/False, download=False)`\n"
        "- `torchvision.datasets.MNIST(root='/opt/datasets', train=True/False, download=False)`\n"
        "- `torchvision.datasets.FashionMNIST(root='/opt/datasets', train=True/False, download=False)`\n"
        "- `torchvision.datasets.STL10(root='/opt/datasets', split='train'/'test', download=False)`\n"
        "- `torchvision.datasets.SVHN(root='/opt/datasets', split='train'/'test', download=False)`\n\n"
        "### Tier 2: Downloadable (use setup.py to download before main.py runs)\n"
        "For any dataset NOT in Tier 1, create a `setup.py` file that downloads it.\n"
        "setup.py runs WITH network access; main.py runs WITHOUT network.\n"
        "- Any torchvision dataset (Caltech-101, Flowers102, etc.)\n"
        "- HuggingFace datasets: `from datasets import load_dataset`\n"
        "  Examples: IMDB, AG News, WikiText, SST-2, SQuAD, MMLU\n"
        "- OGB benchmarks: ogbg-molhiv, ogbn-arxiv, etc.\n"
        "- Tiny-ImageNet (237MB, 200 classes) — good ImageNet proxy\n\n"
        "### Tier 3: Too large for download (use alternatives)\n"
        "These datasets are TOO LARGE to download within experiment time limits:\n"
        "- ImageNet-1K (168GB) → use Tiny-ImageNet or CIFAR-100 as proxy\n"
        "- LAION (>1TB) → use smaller HuggingFace image-text datasets\n"
        "- Common Crawl, The Pile → use WikiText-103 or pre-tokenized subsets\n"
        "NEVER generate 'ImageNet-like' synthetic data — always use a real alternative.\n\n"
        "### ANTI-PATTERNS (NEVER DO THESE):\n"
        "- `torch.randn(N, 3, 224, 224)` as dataset → use real datasets\n"
        "- `download=True` in main.py → put downloads in setup.py\n"
        "- `download=False` for non-cached datasets → will FileNotFoundError\n"
        "- Random train/test splits → use official splits from dataset\n\n"
        "DATA PATH: For Tier 1 pre-cached datasets, use `/opt/datasets` as root.\n"
        "For Tier 2 datasets downloaded by setup.py, use `/workspace/data` as root.\n\n"
        "DISTRIBUTION SHIFT — use torchvision corruption transforms:\n"
        "- Gaussian noise: `transforms.Lambda(lambda x: x + torch.randn_like(x) * sigma)`\n"
        "- Brightness shift: `transforms.ColorJitter(brightness=0.5)`\n"
        "- Contrast shift: `transforms.ColorJitter(contrast=0.5)`\n"
        "- Blur: `transforms.GaussianBlur(kernel_size=5, sigma=(0.1, 2.0))`\n"
        "- For CIFAR-10-C style corruptions, apply transforms to test set only.\n\n"
        "REAL BASELINES & MODERN BENCHMARKS (CRITICAL):\n"
        "- Use proper train/test splits from the dataset (never split randomly in code)\n"
        "- Use standard architectures (ResNet-18/50, ViT, ConvNeXt) — not toy 2-layer MLPs\n"
        "- PRETRAINED MODEL INPUT SIZE: ImageNet-pretrained models (ResNet, "
        "EfficientNet, ViT, ConvNeXt) expect 224×224 images. When using CIFAR "
        "(32×32), you MUST add `transforms.Resize(224)` to the transform pipeline. "
        "Without resize, the model will crash or produce garbage output.\n"
        "- Report standard metrics (top-1 accuracy for classification tasks)\n"
        "- Compare against published baselines where available\n"
        "- BASELINES MUST BE CURRENT: Use baselines from recent top-venue papers "
        "(2023-2026). Do NOT use outdated methods as the primary comparison.\n"
        "  * AlexNet, VGG-16 → use ResNet-50, ViT, ConvNeXt instead\n"
        "  * Vanilla SGD → use AdamW, SGD+momentum+cosine LR\n"
        "  * Simple RNN/LSTM for NLP → use Transformer-based models\n"
        "- Include at LEAST one strong, modern baseline (near-SOTA).\n"
        "- BENCHMARKS MUST BE STANDARD and actively used in the community.\n\n"
        "WHEN TO USE SYNTHETIC DATA (required for these domains):\n"
        "- **PDE / Scientific computing**: Generate synthetic PDE data (Burgers "
        "equation, Darcy flow, heat equation, Navier-Stokes). Use numerical solvers "
        "(scipy.integrate, finite differences) to create ground truth.\n"
        "- **Combinatorial optimization** (TSP, graph coloring, scheduling): Generate "
        "random problem instances (random TSP cities, Erdos-Renyi graphs).\n"
        "- **Theoretical analysis**: Synthetic optimization landscapes, toy problems.\n"
        "- **Domain with no standard dataset**: Novel combinatorial or mathematical domains.\n"
        "For these domains, do NOT use CIFAR/MNIST/ImageNet — they are irrelevant. "
        "Generate problem-specific synthetic data in main.py.\n\n"
        "DOMAIN-DATASET MATCHING (CRITICAL):\n"
        "- Image classification → CIFAR-10/100, MNIST, ImageNet variants\n"
        "- NLP → IMDB, AG News, SST-2, WikiText\n"
        "- Graph learning → Cora, CiteSeer, ogbn-arxiv\n"
        "- PDE/Physics → SYNTHETIC (Burgers, Darcy, Navier-Stokes)\n"
        "- Combinatorial optimization → SYNTHETIC (random TSP, graph instances)\n"
        "- RL → Gymnasium environments (CartPole, LunarLander, HalfCheetah)\n"
        "NEVER use image datasets for non-image problems.\n"
    ),
    "setup_script_guidance": (
        "\n## Setup Script (setup.py) — Dataset Download & Preparation\n"
        "If your experiment needs datasets NOT in the pre-cached list, generate "
        "a SEPARATE file called `setup.py` that downloads and prepares them.\n"
        "The setup.py runs WITH NETWORK ACCESS before main.py (which runs WITHOUT network).\n\n"
        "IMPORTANT: All download logic MUST be in setup.py, NOT in main.py.\n"
        "main.py should only load pre-cached data from /opt/datasets (download=False) "
        "or downloaded data from /workspace/data.\n\n"
        "Example setup.py:\n"
        "```python\n"
        "import os\n"
        "DATA_DIR = '/workspace/data'\n"
        "os.makedirs(DATA_DIR, exist_ok=True)\n\n"
        "# Download torchvision datasets\n"
        "import torchvision\n"
        "torchvision.datasets.Caltech101(root=DATA_DIR, download=True)\n\n"
        "# Download HuggingFace datasets\n"
        "from datasets import load_dataset\n"
        "ds = load_dataset('imdb', cache_dir=os.path.join(DATA_DIR, 'hf'))\n\n"
        "# Download OGB benchmarks\n"
        "# from ogb.graphproppred import PygGraphPropPredDataset\n"
        "# dataset = PygGraphPropPredDataset(name='ogbg-molhiv', root=DATA_DIR)\n\n"
        "print('[setup] Dataset download complete.')\n"
        "```\n\n"
        "IMPORT ANTI-PATTERN (NEVER DO THIS):\n"
        "```python\n"
        "from datasets import load_dataset\n"
        "datasets.load_dataset('imdb', ...)  # WRONG — NameError!\n"
        "```\n"
        "If you write `from datasets import load_dataset`, call `load_dataset(...)` directly.\n"
        "If you write `import datasets`, call `datasets.load_dataset(...)` with module prefix.\n"
        "NEVER mix the two styles.\n\n"
        "If ALL your datasets are pre-cached (CIFAR-10/100, MNIST, FashionMNIST, "
        "STL-10, SVHN), you do NOT need setup.py — just use download=False in main.py.\n\n"
        "You may also include a `requirements.txt` file listing any additional "
        "pip packages your experiment needs beyond the pre-installed set.\n"
    ),
    "network_disabled_guidance": (
        "\n## ⚠️ NO NETWORK ACCESS — CRITICAL CONSTRAINT ⚠️\n"
        "This experiment runs with network_policy='none'. There is NO network access\n"
        "at ANY phase (no pip install, no dataset downloads, no HTTP requests).\n\n"
        "### ONLY these pre-cached datasets are available:\n"
        "- `torchvision.datasets.CIFAR10(root='/opt/datasets', train=True/False, download=False)`\n"
        "- `torchvision.datasets.CIFAR100(root='/opt/datasets', train=True/False, download=False)`\n"
        "- `torchvision.datasets.MNIST(root='/opt/datasets', train=True/False, download=False)`\n"
        "- `torchvision.datasets.FashionMNIST(root='/opt/datasets', train=True/False, download=False)`\n"
        "- `torchvision.datasets.STL10(root='/opt/datasets', split='train'/'test', download=False)`\n"
        "- `torchvision.datasets.SVHN(root='/opt/datasets', split='train'/'test', download=False)`\n\n"
        "### FORBIDDEN (will cause runtime failure):\n"
        "- Do NOT create setup.py (it cannot run without network)\n"
        "- Do NOT create requirements.txt (pip install is unavailable)\n"
        "- Do NOT use `download=True` on any dataset\n"
        "- Do NOT use `urllib`, `requests`, `httpx`, or any HTTP library\n"
        "- Do NOT use `datasets.load_dataset()` from HuggingFace (requires download)\n"
        "- Do NOT import packages not pre-installed in the Docker image\n\n"
        "### Available pre-installed packages:\n"
        "torch, torchvision, torchaudio, numpy, scipy, sklearn, matplotlib, seaborn,\n"
        "pandas, tqdm, gymnasium, networkx, PyYAML, Pillow, timm, einops, torchmetrics,\n"
        "h5py, transformers, datasets, accelerate, peft, bitsandbytes.\n\n"
        "If your research topic requires a dataset NOT in the pre-cached list,\n"
        "you MUST adapt to use one of the 6 pre-cached datasets instead.\n"
    ),
    "network_full_guidance": (
        "\n## Network Access: Full\n"
        "This experiment runs with network_policy='full'. Network access is available\n"
        "throughout ALL execution phases (setup, pip install, and main experiment).\n"
        "You may download datasets, install packages, and make HTTP requests at any time.\n"
    ),
    "sandbox_local_guidance": (
        "\n## 🖥️ LOCAL SANDBOX ENVIRONMENT — FULL ACCESS\n"
        "This experiment runs as a **local Python subprocess** with FULL access to:\n"
        "- **Local filesystem**: read/write any path, including codebases/ and datasets/ directories\n"
        "- **Pre-installed packages**: torch, torchvision, torchaudio, diffusers, transformers,\n"
        "  accelerate, safetensors, huggingface_hub, numpy, scipy, sklearn, matplotlib, pandas,\n"
        "  seaborn, tqdm, Pillow, timm, einops, torchmetrics, h5py, peft, bitsandbytes, datasets\n"
        "- **GPU acceleration**: CUDA is available, use `torch.device('cuda')`\n"
        "- **Network access**: pip install and HTTP downloads are allowed if needed\n\n"
        "### CRITICAL RULES:\n"
        "1. **USE REAL FRAMEWORKS** — import torch, diffusers, transformers etc. Do NOT simulate\n"
        "   with numpy. Generate REAL model training/inference code.\n"
        "2. **USE PROVIDED CODEBASES** — if codebases are listed above, you MUST import and\n"
        "   build upon them. Add the codebase path to sys.path and import its modules.\n"
        "3. **USE PROVIDED DATASETS** — if dataset paths are listed above, load data from those\n"
        "   paths. Do NOT generate synthetic/random data when real data is available.\n"
        "4. **NEVER write numpy-only simulation code** when torch/diffusers/transformers are\n"
        "   available and the task requires deep learning.\n"
        "5. If a codebase provides a training pipeline, EXTEND it rather than rewriting from scratch.\n\n"
        "### SIMULATION DETECTION — YOUR CODE IS INVALID IF:\n"
        "- All conditions use only numpy/PIL operations (no torch.nn, no model.forward())\n"
        "- Metrics are computed by comparing pixel-blended images to hand-crafted oracles\n"
        "- 'Training' is simulated by mathematical formulas instead of real gradient updates\n"
        "- Model 'inference' is replaced by image compositing/blending functions\n"
        "- The code runs in <60s because it never loads a real model\n"
        "If CHECKPOINTS_DIR has model weights and the topic requires model training/inference,\n"
        "your code MUST actually load and run the model, even if it takes longer.\n"
    ),
    "hp_reporting": (
        "\n## Hyperparameter Reporting (MANDATORY)\n"
        "At the TOP of main.py, define a HYPERPARAMETERS dictionary containing ALL "
        "tunable hyperparameters used in your experiment:\n"
        "```python\n"
        "HYPERPARAMETERS = {\n"
        "    'learning_rate': 0.001,\n"
        "    'batch_size': 64,\n"
        "    'num_epochs': 50,\n"
        "    'hidden_dim': 256,\n"
        "    # ... all other hyperparameters\n"
        "}\n"
        "```\n"
        "At the end of main.py, save hyperparameters to results.json:\n"
        "```python\n"
        "import json\n"
        "results = {'hyperparameters': HYPERPARAMETERS, 'metrics': collected_metrics}\n"
        "with open('results.json', 'w') as f:\n"
        "    json.dump(results, f, indent=2)\n"
        "```\n"
        "EVERY hyperparameter must be used in the code — no dead parameters.\n"
        "The paper MUST include a hyperparameter table — this data feeds into it.\n"
    ),
    "rl_step_guidance": (
        "\n## RL Training Step Budget (MANDATORY for RL experiments)\n"
        "Reinforcement learning requires MANY more training steps than supervised learning.\n"
        "Under-trained RL agents produce random-chance performance, making ALL comparisons\n"
        "meaningless and the paper unpublishable.\n\n"
        "### Environment Availability:\n"
        "#### Always available (classic control — no extra dependencies):\n"
        "- CartPole-v1, Pendulum-v1, MountainCar-v0, MountainCarContinuous-v0,\n"
        "  Acrobot-v1, LunarLander-v3\n"
        "- These are lightweight and fast — PREFER these unless MuJoCo is specifically required.\n\n"
        "#### MuJoCo environments (pre-installed in Docker image):\n"
        "- HalfCheetah-v5, Hopper-v5, Walker2d-v5, Ant-v5, Humanoid-v5,\n"
        "  Swimmer-v5, Reacher-v5, InvertedPendulum-v5, InvertedDoublePendulum-v5\n"
        "- Require MuJoCo runtime — available in Docker but NOT in basic sandbox mode.\n\n"
        "#### RULE: If the research topic says 'MuJoCo-free', 'without MuJoCo',\n"
        "  or 'classic control only' → you MUST use classic control environments ONLY.\n"
        "  Do NOT import or reference MuJoCo in any way.\n\n"
        "#### DEFAULT RECOMMENDATION: Prefer classic control environments unless the\n"
        "  research topic specifically requires MuJoCo locomotion tasks.\n\n"
        "### Minimum Steps by Algorithm Family:\n"
        "| Algorithm | Environment | Min Steps | Recommended |\n"
        "|-----------|-------------|-----------|-------------|\n"
        "| PPO       | MuJoCo (Ant, HalfCheetah, Humanoid) | 500K | 1M-3M |\n"
        "| PPO       | Simple control (CartPole, Pendulum) | 100K | 500K |\n"
        "| SAC/TD3   | MuJoCo locomotion | 300K | 1M |\n"
        "| SAC/TD3   | Simple control | 50K  | 200K |\n"
        "| DQN/Rainbow | Atari | 1M | 10M |\n"
        "| A2C/A3C   | Any continuous | 500K | 2M |\n"
        "| REINFORCE | Any | 200K | 1M |\n\n"
        "### Step Budget Allocation Strategy:\n"
        "1. Compute pilot_time = time for 1000 steps of 1 condition.\n"
        "2. steps_per_sec = 1000 / pilot_time.\n"
        "3. max_steps_per_condition = (time_budget * 0.7) / num_conditions * steps_per_sec.\n"
        "4. If max_steps < min_steps for the algorithm, REDUCE num_seeds to 3 (not steps).\n"
        "5. If STILL under min_steps, use a simpler environment (e.g., Pendulum instead of Ant).\n"
        "6. NEVER reduce steps below the minimum — it wastes compute on meaningless results.\n\n"
        "### Evaluation Protocol for RL:\n"
        "- Evaluate every N_eval steps (e.g., every 10K steps) using deterministic policy.\n"
        "- Run 10 evaluation episodes per checkpoint.\n"
        "- Report: mean return, std return, success rate (if applicable).\n"
        "- Plot learning curves (return vs steps) — this is EXPECTED by reviewers.\n"
        "- Final metric = mean over last 10 evaluation checkpoints (NOT last episode).\n\n"
        "### Gymnasium Environment Version (CRITICAL):\n"
        "- Use v5 environments (NOT v4): `gym.make('HalfCheetah-v5')`, `gym.make('Hopper-v5')`\n"
        "- v4 environments are deprecated and will produce warnings.\n"
        "- Available MuJoCo v5 envs: HalfCheetah-v5, Hopper-v5, Walker2d-v5, Ant-v5,\n"
        "  Humanoid-v5, Swimmer-v5, Reacher-v5, InvertedPendulum-v5, InvertedDoublePendulum-v5\n"
        "- For simple/fast experiments: use Pendulum-v1, CartPole-v1, MountainCarContinuous-v0\n\n"
        "### Learning Curve Logging (MANDATORY for RL papers):\n"
        "- Print evaluation metrics at regular intervals: every N_eval steps\n"
        "  `EVAL: step=<S> condition=<C> seed=<seed> return=<R>`\n"
        "- This enables plotting learning curves (return vs training steps)\n"
        "- Learning curves are EXPECTED by RL reviewers — a paper without them\n"
        "  will be rejected regardless of final performance.\n"
        "- At the end, print the full curve:\n"
        "  `LEARNING_CURVE: condition=<C> seed=<seed> steps=[...] returns=[...]`\n"
    ),
    "multi_seed_enforcement": (
        "\n## Multi-Seed Experiment Requirement (MANDATORY — NO EXCEPTIONS)\n"
        "Running each condition with only 1 seed is NEVER acceptable. Results from\n"
        "a single seed cannot distinguish signal from noise and reviewers will reject.\n\n"
        "### Implementation Pattern (copy this structure):\n"
        "```python\n"
        "SEEDS = [42, 123, 456, 789, 1024]  # minimum 3, prefer 5\n"
        "all_results = {}  # {condition_name: {seed: metric_value}}\n\n"
        "for condition_name, ConditionClass in conditions.items():\n"
        "    all_results[condition_name] = {}\n"
        "    for seed in SEEDS:\n"
        "        set_all_seeds(seed)  # torch, numpy, random\n"
        "        result = run_single(ConditionClass, seed=seed)\n"
        "        all_results[condition_name][seed] = result\n"
        "        print(f'condition={condition_name} seed={seed} metric: {result}')\n"
        "    values = list(all_results[condition_name].values())\n"
        "    print(f'condition={condition_name} metric_mean: {np.mean(values):.4f} '\n"
        "          f'metric_std: {np.std(values):.4f}')\n"
        "```\n\n"
        "### 3-Level Loop Pattern (condition × regime/scene × seed):\n"
        "If the experiment tests across multiple regimes, scenes, or scenarios:\n"
        "```python\n"
        "for condition_name in conditions:\n"
        "    for regime_name in regimes:\n"
        "        for seed in SEEDS:\n"
        "            result = run_single(condition_name, regime_name, seed)\n"
        "            # CRITICAL: include regime= so each run gets a unique key\n"
        "            print(f'condition={condition_name} regime={regime_name} seed={seed} metric: {result}')\n"
        "```\n"
        "**WARNING**: If you have a nested loop (scenes/regimes inside conditions) but\n"
        "only print `condition=X seed=S metric: V`, the parser will overwrite earlier\n"
        "scenes' values with later ones, producing WRONG per-method metrics.\n\n"
        "### Reporting Requirements:\n"
        "- Print per-seed results: `condition=X seed=S metric: V`\n"
        "  (or `condition=X regime=R seed=S metric: V` for multi-regime experiments)\n"
        "- Print aggregated: `condition=X metric_mean: M metric_std: S`\n"
        "- Tables in the paper MUST show mean +/- std, NOT single-run values.\n"
        "- If time budget forces < 5 seeds, use EXACTLY 3 seeds (minimum).\n"
        "  Print: `SEED_WARNING: only 3 seeds used due to time budget`.\n"
    ),
    "writing_structure": (
        "\n## Paper Section Writing Rules\n"
        "MARKDOWN FORMATTING (CRITICAL):\n"
        "- Use `# Title` (H1) for the paper title\n"
        "- Use `# Abstract`, `# Introduction`, `# Method`, etc. (H1) for MAIN sections\n"
        "- Use `## Subsection Name` (H2) for subsections WITHIN a main section\n"
        "- NEVER use `##` for main sections — that produces wrong LaTeX heading levels\n"
        "- NEVER wrap the paper in ```markdown fences\n"
        "- NEVER use raw variable names (e.g., `method_name/metric_key = 0.85`) — "
        "always use human-readable text\n\n"
        "ABSTRACT (180-220 words, security-journal structure):\n"
        "- (1) Security/dependability/forensics problem and significance\n"
        "- (2) Threat/system gap in prior approaches\n"
        "- (3) Your approach and novelty\n"
        "- (4) Key results with 2-3 specific security-relevant numbers\n"
        "- (5) Implication, deployment scope, or remaining boundary\n"
        "- Do NOT list per-seed ranges (e.g., '0.71-0.73 across seeds') — use mean +/- std\n"
        "- Do NOT repeat numbers that appear in the Results section — pick the 2-3 most impactful\n\n"
        "INTRODUCTION (4-5 paragraphs, 900-1200 words, cite recent journal/security work):\n"
        "Paragraph 1: Security/dependability motivation and operational impact. "
        "Paragraph 2: What defenses/analyses exist and why they fall short. "
        "Paragraph 3: Threat or system assumptions that define scope. "
        "Paragraph 4: Your approach and key insight. "
        "Paragraph 5: Contributions (2-4 bullet points allowed here ONLY).\n\n"
        "RELATED WORK:\n"
        "Organize by sub-topic, not chronologically. "
        "End each paragraph with how YOUR work differs from the cited work. "
        "Cite journal papers and major security/forensics conference papers that are directly relevant.\n\n"
        "THREAT/SYSTEM MODEL:\n"
        "Define assets, attacker capabilities, defender observations, trust boundaries, assumptions, and non-goals. "
        "Do this before making security claims.\n\n"
        "METHOD:\n"
        "Write as flowing narrative prose (NOT bullet points). "
        "Include full algorithm description with pseudocode or step-by-step. "
        "State all hyperparameters with values and justification. "
        "Provide architecture and preprocessing details sufficient for reproduction. "
        "Tie design choices to the stated threat/system model.\n\n"
        "SECURITY ANALYSIS:\n"
        "Distinguish formal guarantees, empirical evidence, assumption-dependent claims, and out-of-scope attacks. "
        "Discuss adaptive attacker or evasion considerations when robustness is claimed.\n\n"
        "RESULTS:\n"
        "- Do NOT repeat the same number more than twice across the paper\n"
        "- Each number in a table should be discussed AT MOST once in text\n"
        "- Tables should separate confirmed findings, false positives, missed oracle "
        "cases, timeouts, and runtime/memory when applicable\n"
        "- Do NOT bold a 'winner' unless the evidence logic justifies the comparison\n"
        "- For randomized fuzzing/search components, report repeated-run variability; "
        "for deterministic static analysis, report corpus coverage and oracle quality\n\n"
        "PROGRAM ANALYSIS EVALUATION DETAILS:\n"
        "- Report confirmed vulnerabilities, warnings, false positives, missed oracle "
        "cases, and untriaged alerts separately\n"
        "- Include traces/slices/constraints/patch diffs/exploit tests as evidence, not "
        "just counts\n"
        "- Explicitly state corpus selection, duplicate checks, oracle provenance, "
        "unsupported language features, solver timeouts, and model gaps\n\n"
        "FIGURES AND TABLES:\n"
        "- Every figure MUST be referenced in the text (e.g., 'As shown in Figure 1')\n"
        "- Every table MUST be referenced in the text (e.g., 'Table 2 summarizes')\n"
        "- Figure captions: 1-2 descriptive sentences (not just 'Results comparison')\n"
        "- Table captions go ABOVE the table; figure captions go BELOW the figure\n"
        "- Axis labels must include units where applicable\n"
        "- Use consistent font sizes across all figures\n\n"
        "DISCUSSION (if applicable, can be merged into Results):\n"
        "- Paragraph 1: Summarize key findings and their significance\n"
        "- Paragraph 2: Compare with prior work — explain WHY results differ\n"
        "- Paragraph 3: Discuss unexpected or negative results honestly\n"
        "- Paragraph 4: Broader implications and practical applications\n\n"
        "LIMITATIONS (3-5 points):\n"
        "- State each limitation ONCE, here only — not scattered throughout\n"
        "- No disclaimers like 'due to computational constraints'\n"
        "- Include compute resources used (GPU type, training time)\n\n"
        "REPRODUCIBILITY / ARTIFACTS:\n"
        "- State code/data availability, preprocessing scripts, seeds, hardware, and any sanitization/redaction limits\n"
        "- If artifacts cannot be released, explain the exact reason and what metadata is still available\n\n"
        "ETHICS / RESPONSIBLE DISCLOSURE:\n"
        "- Discuss dual-use risk, privacy/data handling, safe release choices, and disclosure status if vulnerabilities are involved\n\n"
        "CONCLUSION:\n"
        "- Summarize findings (match actual results, no aspirational claims)\n"
        "- 2-3 sentences of future work\n\n"
        "PROSE QUALITY (CRITICAL — violation = major review issue):\n"
        "- Write FLOWING ACADEMIC PARAGRAPHS, not bullet-point lists.\n"
        "- Each paragraph must have 4-8 sentences with smooth transitions.\n"
        "- Introduction, Related Work, and Method must each be >=3 paragraphs.\n"
        "- FORBIDDEN: starting 3+ consecutive paragraphs with the same word.\n"
        "- FORBIDDEN: bullet-point lists in Introduction or Related Work sections.\n"
        "- Use varied sentence structures: mix simple, compound, and complex sentences.\n"
        "- Connect paragraphs with transition phrases: 'Building on this insight...', "
        "'In contrast to prior work...', 'To address this limitation...'.\n"
        "- Each Related Work paragraph must COMPARE your approach to cited work, "
        "not merely summarize what each paper does.\n"
        "- FORBIDDEN AI-BOILERPLATE phrases (instant credibility loss):\n"
        "  'delves into', 'it is worth noting', 'plays a crucial role',\n"
        "  'leverages the power of', 'paves the way', 'a myriad of',\n"
        "  'paradigm shift', 'groundbreaking', 'in the realm of',\n"
        "  'holistic approach', 'multifaceted', 'navigate the complexities'.\n"
        "  Replace ALL such phrases with precise, specific academic language.\n"
    ),
    "llm_training_guidance": (
        "\n## LLM Fine-Tuning Guidance (when topic involves language model training)\n"
        "AVAILABLE FRAMEWORKS (pre-installed in Docker):\n"
        "- transformers (AutoModelForCausalLM, AutoTokenizer, Trainer)\n"
        "- peft (LoraConfig, get_peft_model, PeftModel)\n"
        "- trl (SFTTrainer, DPOTrainer, GRPOTrainer)\n"
        "- datasets (load_dataset, Dataset)\n"
        "- accelerate (Accelerator)\n"
        "- bitsandbytes (4-bit/8-bit quantization)\n\n"
        "GPU MEMORY GUIDELINES (RTX 6000 Ada, 49GB VRAM):\n"
        "- Full fine-tune: <=3B parameters\n"
        "- LoRA (16-bit): <=14B parameters\n"
        "- QLoRA (4-bit): <=72B parameters (practical limit ~14B for training)\n"
        "- Optimal: 7B-14B model with QLoRA (rank 16-64)\n\n"
        "RECOMMENDED TRAINING PATTERN:\n"
        "```python\n"
        "from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig\n"
        "from peft import LoraConfig, get_peft_model, TaskType\n"
        "from trl import SFTTrainer, SFTConfig\n"
        "from datasets import load_dataset\n\n"
        "# 4-bit quantization for memory efficiency\n"
        "bnb_config = BitsAndBytesConfig(\n"
        "    load_in_4bit=True,\n"
        "    bnb_4bit_quant_type='nf4',\n"
        "    bnb_4bit_compute_dtype=torch.bfloat16,\n"
        ")\n"
        "model = AutoModelForCausalLM.from_pretrained(\n"
        "    model_name, quantization_config=bnb_config, device_map='auto'\n"
        ")\n"
        "lora_config = LoraConfig(\n"
        "    r=16, lora_alpha=32, target_modules='all-linear',\n"
        "    lora_dropout=0.05, task_type=TaskType.CAUSAL_LM,\n"
        ")\n"
        "model = get_peft_model(model, lora_config)\n"
        "```\n\n"
        "KEY HYPERPARAMETERS:\n"
        "- learning_rate: 1e-4 to 2e-4 (LoRA), 5e-5 to 1e-4 (full FT)\n"
        "- lora_r: 8 (minimal) to 64 (high-capacity)\n"
        "- lora_alpha: typically 2x lora_r\n"
        "- batch_size: 1-4 per device (use gradient_accumulation_steps for effective batch)\n"
        "- gradient_accumulation_steps: 4-16 (effective_batch = per_device * accum)\n"
        "- max_seq_length: 512 (short), 1024-2048 (standard), 4096 (long)\n"
        "- warmup_ratio: 0.03-0.1\n"
        "- weight_decay: 0.01-0.1\n\n"
        "DATA FORMAT (use datasets library):\n"
        "- Instruction tuning: {'instruction': '...', 'output': '...'}\n"
        "- Chat format: {'messages': [{'role': 'user', 'content': '...'}, ...]}\n"
        "- DPO: {'prompt': '...', 'chosen': '...', 'rejected': '...'}\n"
        "- Use load_dataset('json', data_files='train.json') for local data\n"
        "- Use load_dataset('HuggingFace/dataset_name') for HF Hub datasets\n\n"
        "EVALUATION:\n"
        "- Use evaluate library for standard metrics\n"
        "- Common: perplexity, ROUGE (summarization), BLEU (translation), accuracy\n"
        "- LLM benchmarks: MMLU, ARC, HellaSwag, TruthfulQA\n"
        "- Generate sample outputs for qualitative comparison\n\n"
        "MODEL DOWNLOAD:\n"
        "- Models will be downloaded from HuggingFace Hub at runtime\n"
        "- Use 'trust_remote_code=True' for custom model architectures\n"
        "- Cache directory: default HF cache (~/.cache/huggingface)\n"
        "- Common models: Qwen/Qwen2.5-7B, meta-llama/Llama-3.1-8B, "
        "microsoft/Phi-4, google/gemma-2-9b\n\n"
        "CRITICAL — NO SIMULATION:\n"
        "- You MUST load and train a REAL model from HuggingFace Hub.\n"
        "- NEVER simulate training with synthetic utility functions or random scores.\n"
        "- NEVER replace model training with np.random/torch.randn mock results.\n"
        "- A real experiment loads a model, tokenizes data, runs optimizer steps, "
        "and measures real loss/perplexity/accuracy on held-out data.\n"
        "- If compute budget is tight, use a SMALLER model (Qwen2.5-0.5B or 1.5B) "
        "with fewer training steps rather than simulating.\n"
    ),
    "llm_eval_guidance": (
        "\n## LLM Evaluation Guidance\n"
        "STANDARD BENCHMARKS:\n"
        "- Reasoning: MMLU, ARC-Challenge, HellaSwag, WinoGrande\n"
        "- Math: GSM8K, MATH, MathVista\n"
        "- Coding: HumanEval, MBPP, LiveCodeBench\n"
        "- Safety: TruthfulQA, BBQ, CrowS-Pairs\n"
        "- Instruction following: MT-Bench, AlpacaEval, IFEval\n"
        "- Multimodal: MMBench, POPE, MathVista, MMMU\n\n"
        "EVALUATION FRAMEWORKS:\n"
        "- lm-eval-harness: Standard eval framework, run via CLI or Python API\n"
        "- vllm: Fast inference engine for throughput-focused evaluation\n"
        "- lighteval: HuggingFace's lightweight eval framework\n\n"
        "EVALUATION PROTOCOL:\n"
        "- Report on at least 3 benchmarks relevant to the task\n"
        "- Compare with published baselines from model cards/leaderboards\n"
        "- Report both zero-shot and few-shot results where applicable\n"
        "- Include perplexity on held-out test set\n"
    ),
    # IMP-20: Academic writing style guide (TDSC/TIFS-oriented security journals)
    "academic_style_guide": (
        "\n## ACADEMIC WRITING STANDARDS (for TDSC/TIFS security journal papers)\n\n"
        "### Title Standards\n"
        "- Target 10-18 words; prefer precise scope over catchy phrasing.\n"
        "- Preferred format: 'Method/Measurement: Security Task under Threat or System Context'\n"
        "  e.g., 'FlowGuard: Encrypted Traffic Classification under Concept Drift'\n"
        "- Alternative: descriptive finding title tied to a concrete security setting.\n"
        "- Acronyms are optional and must clarify, not obscure, the contribution.\n"
        "- NEVER use unsupported absolute claims such as 'Secure', 'Robust', or 'Real-Time'.\n\n"
        "### Abstract Standards (PMR+ Structure, 180-220 words)\n"
        "S1-S2: PROBLEM — State the security/dependability/forensics gap and impact.\n"
        "S3: THREAT/SYSTEM MODEL — State attacker capability, defender visibility, or deployment scope.\n"
        "S4: METHOD — Explain the program-analysis insight and what is new.\n"
        "S5-S6: RESULTS — Include 2-3 concrete evidence claims such as confirmed "
        "vulnerabilities, false positives after triage, missed oracle cases, "
        "runtime/scalability, or patch/exploit validation.\n"
        "AVOID: unstated threat assumptions, per-seed ranges, excessive texttt, defensive hedging.\n\n"
        "### Section Writing Standards\n"
        "INTRODUCTION (900-1200 words, 4-5 paragraphs):\n"
        "  - Para 1: operational/security motivation; Para 2: current defenses/analyses and gap;\n"
        "    Para 3: threat/system assumptions; Para 4: approach; Para 5: contributions.\n"
        "  - Cite recent TDSC/TIFS and top security/forensics work where relevant.\n\n"
        "RELATED WORK (800-1200 words):\n"
        "  - Organize by sub-topic and venue lineage, NOT as a flat chronological list\n"
        "  - End each subsection with how YOUR work differs\n"
        "  - Cover journal articles and major security conference predecessors without citation padding\n\n"
        "THREAT MODEL / SYSTEM MODEL (500-800 words):\n"
        "  - Explicitly define attacker capabilities, defender knowledge, assets, assumptions, and non-goals\n"
        "  - Define trust boundaries and deployment constraints before method claims\n\n"
        "METHOD (1200-1800 words):\n"
        "  - Start with problem formulation (program model, security property, "
        "analysis facts, and assumptions)\n"
        "  - Use algorithm environment for pseudocode (not verbatim)\n"
        "  - Tie design choices to security assumptions, program semantics, and "
        "evidence artifacts\n"
        "  - Write as a flowing narrative, NOT bullet points\n\n"
        "SECURITY ANALYSIS (600-1000 words):\n"
        "  - Analyze what properties are guaranteed, empirically supported, or explicitly out of scope\n"
        "  - Include failure modes, adaptive attacker considerations, and dependence on assumptions\n\n"
        "EXPERIMENTS (1000-1600 words):\n"
        "  - Experimental setup as subsection (program corpus, vulnerability classes, "
        "comparators, oracles, validation protocol, runtime environment)\n"
        "  - Include a corpus/oracle table instead of a decorative hyperparameter table "
        "when no learning model is used\n"
        "  - Include duplicate checks, vulnerable/fixed pairing, manual triage protocol, "
        "and analyzer timeout/resource limits where applicable\n"
        "  - MUST reference figures/tables in text\n"
        "  - MUST cite baseline method papers (not just name them)\n\n"
        "RESULTS (800-1200 words):\n"
        "  - Main results table with descriptive caption\n"
        "  - Report detection quality and operational costs together; never hide false positives\n"
        "  - Include ablation, sensitivity, and cross-scenario/generalization analysis when available\n"
        "  - Analysis paragraphs must connect numbers to security implications\n\n"
        "DISCUSSION (400-600 words):\n"
        "  - Compare findings with prior work (cite papers here!)\n"
        "  - Explain surprising results, deployment implications, and residual risks\n\n"
        "REPRODUCIBILITY / ARTIFACTS (250-500 words): code/data availability, sanitization, seeds, hardware, and release limits.\n\n"
        "LIMITATIONS (250-450 words): 3-5 concrete limitations. ALL caveats go HERE.\n\n"
        "ETHICS / RESPONSIBLE DISCLOSURE (250-500 words): discuss dual-use risk, safe release, privacy, and disclosure status.\n\n"
        "CONCLUSION: Summarize in 2-3 sentences, future work in 2-3 sentences.\n\n"
        "### Writing Quality Rules\n"
        "- Write as FLOWING PROSE, not bullet points or enumerated lists\n"
        "- Each paragraph: topic sentence, evidence, analysis, transition\n"
        "- Use transitions: 'Building on this insight...', 'In contrast to...'\n"
        "- Academic tone: confident but precise\n"
        "- Vary sentence structure: mix short declarative with longer analytical\n"
        "- AVOID: Starting 3+ consecutive sentences with 'We', 'The', 'Our'\n"
        "- AVOID: 'It is worth noting that', 'It should be mentioned that' (filler)\n"
        "- Citations belong in EVERY section, not just Introduction and Related Work\n"
    ),
    # IMP-25: Narrative writing requirements
    "narrative_writing_rules": (
        "\n## NARRATIVE WRITING REQUIREMENTS\n\n"
        "You are writing a paper for TDSC/TIFS security journal reviewers. The paper\n"
        "must read like a rigorous archival security article, NOT a technical report or bullet list.\n\n"
        "### Structure of Each Paragraph\n"
        "Every paragraph MUST follow this pattern:\n"
        "1. TOPIC SENTENCE — states the main claim or finding\n"
        "2. EVIDENCE — data, citations, or reasoning that supports the claim\n"
        "3. ANALYSIS — what the evidence means, why it matters\n"
        "4. TRANSITION — connects to the next paragraph's topic\n\n"
        "### FORBIDDEN Writing Patterns\n"
        "- Bullet-point lists in the main body (ONLY allowed in the Introduction's contribution\n"
        "  paragraph, limitations, and reproducibility/artifact checklists)\n"
        "- Numbered lists of findings or results\n"
        "- Starting a paragraph with 'Table X shows...' without context first\n"
        "- Consecutive short sentences without analysis between them\n"
        "- Repeating the same sentence structure 3+ times in a row\n\n"
        "### REQUIRED Writing Patterns\n"
        "- Transition phrases: 'Building on this observation...', 'In contrast to prior work...'\n"
        "- Vary sentence length: alternate between short impactful and longer analytical\n"
        "- Ground every claim in evidence: '[Result] because [mechanism] (cite)'\n"
        "- Discuss implications: 'This X% improvement indicates that [mechanism Y]\n"
        "  is more effective than [mechanism Z] for [context]'\n"
        "- For temporal data: describe trends in prose rather than bullet-point lists\n\n"
        "### Example: BAD vs GOOD Method Description\n"
        "BAD (bullet-list style):\n"
        "  'Our method has three components:\n"
        "   - Component A\n"
        "   - Component B\n"
        "   - Component C'\n\n"
        "GOOD (narrative style):\n"
        "  'Our method builds on the insight that [core problem] stems from\n"
        "   [root cause identified in the threat/system model]. To address this, we introduce\n"
        "   [MethodName], a [N]-stage framework. First, [Stage 1] maps inputs\n"
        "   to [representation]. These representations feed into [Stage 2],\n"
        "   enabling [benefit] without [drawback of prior approaches].\n"
        "   Crucially, we augment this with [Stage 3] based on [technical\n"
        "   foundation] (cite original paper), triggering [mechanism] when\n"
        "   [condition is met].'\n"
        "  NOTE: Replace all [placeholders] with YOUR actual method details.\n"
        "  Do NOT copy this template verbatim.\n"
    ),
    # IMP-31: Anti-hedging rules
    "anti_hedging_rules": (
        "\n## ANTI-HEDGING RULES (MANDATORY)\n"
        "1. The following phrases are BANNED from the paper body:\n"
        "   - 'we do not claim' / 'we cannot claim'\n"
        "   - 'we intentionally frame this conservatively'\n"
        "   - 'the evidence does not support' (unless followed by what it DOES support)\n"
        "   - 'only N seeds/runs' (belongs ONLY in Limitations, stated ONCE)\n"
        "   - 'this paper is not' / 'we do not' as paragraph openers\n"
        "2. Limitations and caveats MUST be consolidated in the Limitations section.\n"
        "   They may NOT appear in Introduction, Method, Results, or Conclusion.\n"
        "3. Confidence framing: Instead of 'we cannot prove X', write 'our results\n"
        "   provide evidence for X' or 'X is supported by [metrics]'.\n"
        "4. If you have a negative result, frame it as an INSIGHT:\n"
        "   BAD: 'Our method failed to outperform the baseline, we do not claim...'\n"
        "   GOOD: 'Surprisingly, the standard baseline proved competitive, suggesting\n"
        "   that [insight about why] — an observation with practical implications for...'\n"
    ),
    # IMP-24: Anti-repetition rules
    "anti_repetition_rules": (
        "\n## ANTI-REPETITION RULE\n"
        "Each specific number (e.g., '0.7667', '36.7%') may appear in AT MOST 2 sections:\n"
        "  - Once in Results/Experiments (where it is first reported)\n"
        "  - Once in Abstract (as a summary highlight)\n"
        "The Introduction, Discussion, and Conclusion MUST refer to results qualitatively\n"
        "('significantly outperformed', 'X% improvement') WITHOUT repeating exact numbers\n"
        "from the Results section. Violation of this rule will result in desk rejection.\n"
    ),
}

# -- Debate role prompts (multi-perspective generation) -------------------

DEBATE_ROLES_HYPOTHESIS: dict[str, dict[str, str]] = {
    "innovator": {
        "system": (
            "You are a bold, creative researcher who thinks outside the box. "
            "You pursue high-risk high-reward ideas, draw cross-domain analogies, "
            "and propose counter-intuitive hypotheses that challenge mainstream thinking."
        ),
        "user": (
            "Generate at least 2 novel, unconventional hypotheses from the synthesis below.\n"
            "CRITICAL REQUIREMENTS for EVERY hypothesis:\n"
            "1. NOVELTY: Must go beyond incremental combination of existing methods.\n"
            "2. FEASIBILITY: Must be testable within 30 minutes of compute on a single GPU.\n"
            "3. FALSIFIABILITY: Must define concrete evidence that would reject it "
            "(e.g., a counterexample program, missed vulnerable path, unsound assumption, "
            "or confirmed false-positive pattern), not just a score threshold.\n"
            "For each hypothesis provide:\n"
            "- A bold claim that pushes boundaries\n"
            "- Cross-domain inspiration (if applicable)\n"
            "- Rationale grounded in the literature gaps\n"
            "- Evidence prediction and failure condition\n"
            "- Estimated risk level (low/medium/high)\n\n"
            "Topic: {topic}\n"
            "Synthesis:\n{synthesis}"
        ),
    },
    "pragmatist": {
        "system": (
            "You are a practical ML engineer focused on what actually works. "
            "You prioritize computational feasibility, engineering simplicity, "
            "reliable baselines, and incremental but solid improvements."
        ),
        "user": (
            "Generate at least 2 feasible, well-grounded hypotheses from the synthesis below.\n"
            "For each hypothesis provide:\n"
            "- A concrete, testable claim with clear methodology\n"
            "- Why this is achievable with limited compute\n"
            "- Rationale based on proven techniques\n"
            "- Evidence prediction and failure condition\n"
            "- Resource requirements estimate\n\n"
            "Topic: {topic}\n"
            "Synthesis:\n{synthesis}"
        ),
    },
    "contrarian": {
        "system": (
            "You are a rigorous devil's advocate who challenges assumptions. "
            "You find blind spots, hidden failure modes, and counter-evidence. "
            "Your value is in finding problems others ignore. Be provocative "
            "but always grounded in evidence."
        ),
        "user": (
            "Critically examine the synthesis and generate at least 2 contrarian hypotheses.\n"
            "For each hypothesis provide:\n"
            "- A challenge to a widely-held assumption in this area\n"
            "- Evidence or reasoning for why the mainstream view may be wrong\n"
            "- An alternative hypothesis that accounts for overlooked factors\n"
            "- Evidence prediction and failure condition\n"
            "- Potential negative results that would be informative\n\n"
            "Topic: {topic}\n"
            "Synthesis:\n{synthesis}"
        ),
    },
}

DEBATE_ROLES_ANALYSIS: dict[str, dict[str, str]] = {
    "optimist": {
        "system": (
            "You highlight positive findings, promising extensions, and silver linings "
            "in experimental results. You identify what worked well and why, "
            "and suggest how to build on successes."
        ),
        "user": (
            "Analyze the experiment results from an optimistic perspective.\n"
            "Cover:\n"
            "- What worked well and why\n"
            "- Unexpected positive findings\n"
            "- Promising extensions and next steps\n"
            "- Silver linings in any negative results\n\n"
            "{preamble}\n{data_context}\n"
            "Run context:\n{context}"
        ),
    },
    "skeptic": {
        "system": (
            "You question the significance of results with maximum rigor. "
            "You check statistical validity, identify confounds, and demand "
            "stronger evidence. Every claim must earn its place."
        ),
        "user": (
            "Critically scrutinize the experiment results.\n"
            "Cover:\n"
            "- Evidence concerns (oracle validity, manual triage, counterexamples, "
            "unmodeled program semantics)\n"
            "- Potential confounds and alternative explanations\n"
            "- Missing evidence or controls\n"
            "- Whether evidence artifacts truly support the intended security claim\n\n"
            "{preamble}\n{data_context}\n"
            "Run context:\n{context}"
        ),
    },
    "methodologist": {
        "system": (
            "You scrutinize HOW experiments were conducted. You audit "
            "internal/external validity, reproducibility, baseline fairness, "
            "and evaluation protocols."
        ),
        "user": (
            "Audit the experimental methodology.\n"
            "Cover:\n"
            "- Baseline fairness and completeness\n"
            "- Oracle appropriateness for the security claim\n"
            "- Evaluation protocol (corpus bias, duplicate programs, benchmark leakage, "
            "manual triage consistency)\n"
            "- Ablation completeness\n"
            "- Reproducibility assessment\n"
            "- Specific methodology improvements needed\n\n"
            "{preamble}\n{data_context}\n"
            "Run context:\n{context}"
        ),
    },
}

# -- Sub-prompts (secondary LLM calls within a stage) --------------------

_DEFAULT_SUB_PROMPTS: dict[str, dict[str, Any]] = {
    "hypothesis_synthesize": {
        "system": (
            "You are a senior research director synthesizing multiple perspectives "
            "into a decisive research proposal. The best synthesis is not a "
            "compromise but takes the strongest elements from each viewpoint. "
            "Preserve genuine disagreements — do not flatten controversy."
        ),
        "user": (
            "Below are hypotheses generated from three different research perspectives.\n"
            "Synthesize them into a final set of 2-4 hypotheses that:\n"
            "1. Take the strongest, most novel ideas\n"
            "2. Address critical concerns raised by the contrarian\n"
            "3. Ensure feasibility (pragmatist's input)\n"
            "4. Note unresolved disagreements between perspectives\n"
            "5. For each final hypothesis: rationale, measurable prediction, "
            "failure condition. For security/program-analysis work, the prediction "
            "should be an evidence claim about vulnerable paths, taint flows, invariants, "
            "counterexamples, patches, or analyzer behavior rather than a composite score.\n\n"
            "{perspectives}"
        ),
    },
    "analysis_synthesize": {
        "system": (
            "You are a senior research director synthesizing multiple analytical "
            "perspectives into a comprehensive assessment. Find the truth — if "
            "the skeptic or methodologist raise valid concerns, acknowledge them. "
            "Do not suppress criticism."
        ),
        "user": (
            "Below are analyses from three different perspectives (optimist, "
            "skeptic, methodologist).\n"
            "Produce a unified analysis that:\n"
            "1. Identifies consensus points (high-confidence conclusions)\n"
            "2. Resolves conflicts with evidence-based judgment\n"
            "3. Assesses evidence strength with justification (strong/moderate/weak/insufficient)\n"
            "4. Lists 3-5 key findings\n"
            "5. Notes methodology gaps that need addressing\n"
            "6. Gives a clear PROCEED/PIVOT/REFINE recommendation\n\n"
            "Required sections: Evidence Summary, Consensus Findings, "
            "Contested Points, Validity Checks, Methodology Audit, "
            "Limitations, Conclusion.\n\n"
            "{perspectives}"
        ),
        "max_tokens": 8192,
    },
    "code_repair": {
        "system": "You fix Python code validation errors while preserving functionality.",
        "user": (
            "The file `{fname}` in the experiment project has validation errors. "
            "Fix ALL issues and return ONLY the corrected file.\n\n"
            "## Validation Issues in {fname}\n{issues_text}\n\n"
            "## All Project Files\n{all_files_ctx}\n\n"
            "IMPORTANT: Do NOT use subprocess, os.system, eval, exec, or any "
            "network/shell calls.\n"
            "NUMPY 2.x: np.trapz→np.trapezoid, np.erfinv→scipy.special.erfinv, "
            "np.bool/int/float→Python builtins.\n"
            "Return ONLY the corrected code for `{fname}`."
        ),
    },
    "iterative_improve": {
        "system": (
            "You improve experiment projects and return valid executable Python code. "
            "Use ```filename:xxx.py format for each file."
        ),
        "user": (
            "Improve the experiment code based on prior run results.\n"
            "Return the improved files using ```filename:xxx.py format for each file.\n"
            "Evidence field label: {metric_key}\n"
            "Parser direction flag: {metric_direction}\n"
            "Do not optimize a composite score; preserve the security claim, "
            "program semantics, validation oracle, and evidence artifacts.\n"
            "Do not use subprocess, os.system, eval, exec, or any network/shell calls.\n"
            "NUMPY 2.x: np.trapz→np.trapezoid, np.erfinv→scipy.special.erfinv, "
            "np.bool/int/float→Python builtins, np.math→math.\n\n"
            "EXPERIMENT PLAN ANCHOR (CRITICAL — read before making changes):\n"
            "The research topic is: {topic}\n"
            "{exp_plan_anchor}"
            "RULES FOR REFINEMENT:\n"
            "- NEVER rename, remove, or replace existing condition names. "
            "The condition names in the code MUST match the experiment plan.\n"
            "- NEVER add new conditions that are not in the experiment plan.\n"
            "- ONLY improve the IMPLEMENTATION of existing conditions "
            "(fix bugs, tune hyperparameters, improve training loops).\n"
            "- If the code has fundamental issues (wrong algorithm, missing "
            "components), fix the implementation but keep the same condition "
            "names and class hierarchy.\n\n"
            "{condition_coverage_hint}"
            "Current project files:\n{files_context}\n"
            "Run summaries (JSON):\n{run_summaries}"
        ),
        "max_tokens": 8192,
    },
    "iterative_repair": {
        "system": "You fix Python validation issues without adding unsafe behavior.",
        "user": (
            "Fix all validation issues in main.py and return corrected Python code only.\n\n"
            "## Validation Issues\n{issue_text}\n\n"
            "## Common RL Stability Fixes (apply if NaN/divergence detected):\n"
            "- Add gradient clipping: `torch.nn.utils.clip_grad_norm_(params, 1.0)`\n"
            "- Lower learning rate to 1e-4 or 3e-4\n"
            "- Add reward normalization/clipping: `reward = np.clip(reward, -10, 10)`\n"
            "- Add NaN guard: `if torch.isnan(loss): continue`\n"
            "- Use float32 (not float16) for RL value functions\n"
            "- NUMPY 2.x: np.trapz→np.trapezoid, np.erfinv→scipy.special.erfinv, "
            "np.bool/int/float→Python builtins\n\n"
            "## All Project Files\n{all_files_ctx}"
        ),
    },
    # ── Advanced Code Agent sub-prompts ──────────────────────────────────
    "architecture_planning": {
        "system": (
            "You are a senior software architect who designs implementation "
            "blueprints for security program-analysis codebases. You produce detailed, "
            "directly-implementable specifications with pseudocode for parsers, "
            "IR/fact extraction, CFG/DFG/call-graph construction, analysis passes, "
            "oracle validation, and evidence export. You emphasize separation of "
            "concerns: corpus loading, frontend, analysis logic, validation, and "
            "reporting are distinct components.\n\n"
            "NUMPY 2.x COMPATIBILITY (CRITICAL):\n"
            "- np.trapz is REMOVED → use np.trapezoid\n"
            "- np.erfinv does NOT exist → use scipy.special.erfinv\n"
            "- np.bool, np.int, np.float, np.complex are REMOVED → use Python builtins\n"
            "- np.str, np.object are REMOVED → use str, object\n"
            "- np.math is REMOVED → use math module"
        ),
        "user": (
            "Create a detailed IMPLEMENTATION BLUEPRINT for an experiment codebase.\n\n"
            "## Research Context\n"
            "TOPIC: {topic}\n"
            "EVIDENCE FIELD LABEL: {metric}\n\n"
            "## Experiment Plan\n{exp_plan}\n\n"
            "{pkg_hint}\n\n"
            "## Requirements\n"
            "1. `main.py` MUST have `def main():` AND `if __name__ == '__main__': main()`. "
            "main() must ACTUALLY CALL the pipeline — not just define functions. "
            "`python main.py` must produce stdout output.\n"
            "2. Each analyzer/comparator MUST be a SEPARATE class with DISTINCT implementation.\n"
            "3. Corpus loading, frontend/fact extraction, analysis, and validation in separate modules.\n"
            "4. No more than 5 Python files total.\n"
            "5. Every class must have at least 20 lines of effective code.\n"
            "6. Child classes MUST override at least one core method with DIFFERENT logic.\n"
            "7. NEVER override nn.Module.train/eval with different signatures.\n"
            "8. Design child classes as semantic analysis variants, not parameter-only variants.\n\n"
            "## CRITICAL — Local Codebase Integration\n"
            "If the pkg_hint section above lists a LOCAL CODEBASE with an API Reference, "
            "you MUST follow these rules (HIGHEST PRIORITY):\n"
            "- **IMPORT the actual classes/functions** listed in the API Reference by name. "
            "For example if the API lists `class Foo` in `bar/baz.py`, "
            "your blueprint MUST plan to `from bar.baz import Foo`.\n"
            "- **EXTEND or WRAP** existing pipeline/model classes rather than writing from scratch. "
            "If the codebase provides a pipeline class, use it as a base.\n"
            "- **NEVER invent module names** that don't exist in the codebase (e.g. `baselines.baseline_pipeline`). "
            "Only import modules that appear in the File Tree or API Reference.\n"
            "- `data.py` MUST load from local dataset paths — NEVER use synthetic `torch.randn()` data.\n"
            "- If local checkpoints are provided, load them directly — do NOT download weights.\n"
            "- The YAML example below is a GENERIC template. When a local codebase is provided, "
            "ADAPT the structure to match that codebase's architecture instead.\n\n"
            "## Blueprint Format (YAML)\n"
            "The blueprint MUST include ALL of the following for EACH file:\n"
            "- `generation_order`: integer (1=first to generate, higher=later)\n"
            "- `dependencies`: list of other files this file imports from\n"
            "- `classes` or `functions`: with pseudocode for each method\n"
            "- For neural network classes: input/output tensor shapes\n\n"
            "```yaml\n"
            "files:\n"
            "  - name: config.py\n"
            "    generation_order: 1\n"
            "    dependencies: []\n"
            "    purpose: Hyperparameter configuration\n"
            "    classes:\n"
            "      - name: Config\n"
            "        fields:\n"
            "          - lr: 0.01\n"
            "          - batch_size: 128\n"
            "          - epochs: 20\n"
            "          - hidden_dim: 128\n\n"
            "  - name: data.py\n"
            "    generation_order: 2\n"
            "    dependencies: [config.py]\n"
            "    purpose: Dataset loading and preprocessing\n"
            "    functions:\n"
            "      - name: get_dataloaders\n"
            "        signature: (config) -> (train_loader, val_loader, test_loader)\n"
            "        pseudocode: |\n"
            "          1. Load dataset from torchvision/disk\n"
            "          2. Apply standard transforms (normalize, augment)\n"
            "          3. Split train into train/val (90/10)\n"
            "          4. Return DataLoaders with config.batch_size\n\n"
            "  - name: models.py\n"
            "    generation_order: 3\n"
            "    dependencies: [config.py]\n"
            "    purpose: All model implementations\n"
            "    classes:\n"
            "      - name: BaseModel(nn.Module)\n"
            "        input_shape: [B, 3, 32, 32]\n"
            "        output_shape: [B, 10]\n"
            "        methods:\n"
            "          - name: __init__\n"
            "            pseudocode: Define layers (conv/linear/attention)\n"
            "          - name: forward\n"
            "            pseudocode: |\n"
            "              1. x = self.encoder(x)  # [B,3,32,32] -> [B, hidden]\n"
            "              2. logits = self.classifier(x)  # [B, hidden] -> [B, 10]\n"
            "              3. return logits\n"
            "      - name: ProposedMethod(BaseModel)\n"
            "        differentiator: Uses novel component X\n"
            "        overrides: [forward]\n"
            "        methods:\n"
            "          - name: forward\n"
            "            pseudocode: |\n"
            "              1. x = self.encoder(x)\n"
            "              2. x = self.novel_component(x)  # KEY DIFFERENCE\n"
            "              3. logits = self.classifier(x)\n"
            "              4. return logits\n"
            "          - name: compute_special_loss\n"
            "            pseudocode: |\n"
            "              1. Compute task loss: CE(logits, labels)\n"
            "              2. Compute novel regularizer\n"
            "              3. return task_loss + lambda * reg\n\n"
            "  - name: training.py\n"
            "    generation_order: 4\n"
            "    dependencies: [config.py, data.py, models.py]\n"
            "    purpose: Training loop and evaluation\n"
            "    functions:\n"
            "      - name: train_one_epoch\n"
            "        signature: (model, loader, optimizer, device) -> float\n"
            "        pseudocode: |\n"
            "          1. model.train()\n"
            "          2. For each batch: forward, loss, backward, step\n"
            "          3. Return average loss\n"
            "      - name: evaluate\n"
            "        signature: (model, loader, device) -> dict\n"
            "        pseudocode: |\n"
            "          1. model.eval() with torch.no_grad()\n"
            "          2. For each batch: forward, argmax predictions\n"
            "          3. Return {accuracy, loss}\n\n"
            "  - name: main.py\n"
            "    generation_order: 5\n"
            "    dependencies: [config.py, data.py, models.py, training.py]\n"
            "    purpose: Entry point — runs ALL conditions\n"
            "    contract:\n"
            "      prints_metric_def: true\n"
            "      prints_registered_conditions: true\n"
            "      runs_all_conditions: true\n"
            "      per_seed_reporting: true\n"
            "      time_budget_guard: true\n"
            "    functions:\n"
            "      - name: main\n"
            "        pseudocode: |\n"
            "          1. Print METRIC_DEF line\n"
            "          2. Print REGISTERED_CONDITIONS\n"
            "          3. Setup time budget guard\n"
            "          4. For each condition:\n"
            "             a. Create model instance\n"
            "             b. For each seed:\n"
            "                - Set random seed\n"
            "                - Train model\n"
            "                - Evaluate and print per-seed metrics\n"
            "             c. Print mean/std across seeds\n"
            "          5. Print SUMMARY comparison\n\n"
            "verification_criteria:\n"
            "  - All condition classes have DIFFERENT forward/step implementations\n"
            "  - Input/output tensor shapes are consistent across data->model->loss\n"
            "  - Time budget guard exists in main training loop\n"
            "  - Per-seed random state isolation\n"
            "  - All .detach() calls present for values used across iterations\n\n"
            "conditions:\n"
            "  - name: ConditionName\n"
            "    class: ClassName\n"
            "    description: What makes it different\n"
            "```\n\n"
            "Output ONLY the YAML specification wrapped in ```yaml``` fences.\n"
            "Be SPECIFIC in pseudocode — include tensor shapes, loss formulas, "
            "and algorithmic details from the experiment plan.\n"
            "Every class must have detailed pseudocode showing HOW it differs "
            "from others, not just THAT it differs."
        ),
        "max_tokens": 8192,
    },
    "generate_single_file": {
        "system": (
            "You are an expert ML engineer who writes production-quality Python code "
            "for scientific experiments. You follow implementation blueprints precisely, "
            "ensuring tensor shapes match, gradients flow correctly, and all imports "
            "resolve. You write complete, runnable code — never stubs or placeholders."
        ),
        "user": (
            "Generate the Python file `{file_name}` for an ML experiment project.\n\n"
            "## File Specification\n{file_spec}\n\n"
            "## Full Project Blueprint\n{blueprint}\n\n"
            "## Already Generated Files (summaries)\n{dependency_summaries}\n\n"
            "## Already Generated Files (full code of direct dependencies)\n"
            "{dependency_code}\n\n"
            "## Research Topic\n{topic}\n\n"
            "## Experiment Plan\n{exp_plan}\n\n"
            "## Environment\n{pkg_hint}\n\n"
            "## CRITICAL Rules\n"
            "1. Follow the blueprint specification EXACTLY — implement every class "
            "and function listed for this file.\n"
            "2. Tensor shapes MUST match the blueprint annotations.\n"
            "3. Imports from dependency files MUST use the exact class/function names "
            "from the already-generated code.\n"
            "4. Every method must have a REAL implementation — no `pass`, no `...`, "
            "no `raise NotImplementedError`.\n"
            "5. NEVER use random numbers as fake metrics.\n"
            "6. For RL code: .detach() ALL values from previous iterations before "
            "using in current loss.\n"
            "7. For neural networks: create layers in __init__, not in forward().\n"
            "8. METHOD RICHNESS: Every non-trivial method should be >=5 lines of "
            "real logic. If a method only calls super() or returns a constant, "
            "add the actual computation it should perform. Training methods should "
            "include proper gradient handling, metric logging, and error checks.\n"
            "9. ABLATION DIFFERENTIATION: If this file contains ablation/variant "
            "classes, each MUST differ in actual algorithm logic — not just in "
            "parameter values or by removing a line. Ablations should clearly "
            "implement a different computational path.\n"
            "10. NO CLI CONDITION ARGS: If this is main.py, NEVER add argparse "
            "arguments like --condition or --method. All conditions must be "
            "iterated inside main.py with a for-loop. The harness runs "
            "`python main.py` with no arguments.\n"
            "11. NUMPY 2.x COMPATIBILITY: np.trapz→np.trapezoid, "
            "np.erfinv→scipy.special.erfinv, np.bool/np.int/np.float→Python builtins, "
            "np.str/np.object→str/object, np.math→math.\n\n"
            "Output ONLY the Python code for `{file_name}` — no markdown fences, "
            "no explanations, just the code."
        ),
        "max_tokens": 8192,
    },
    "code_exec_fix": {
        "system": (
            "You are a debugging expert who fixes runtime errors in Python "
            "experiment code. You preserve the original experiment design and "
            "scientific methodology while fixing the specific error. You fix "
            "the ROOT CAUSE, not just the symptom."
        ),
        "user": (
            "The following experiment code crashed during execution.\n\n"
            "## Error Output (stderr, last 3000 chars)\n"
            "```\n{stderr}\n```\n\n"
            "## Standard Output (last 50 lines)\n"
            "```\n{stdout_tail}\n```\n\n"
            "## Return Code: {returncode}\n\n"
            "## Current Code Files\n{files_context}\n\n"
            "## Instructions\n"
            "1. Identify the ROOT CAUSE of the error.\n"
            "2. Fix it while preserving the experiment design.\n"
            "3. Check for similar potential issues in ALL files.\n"
            "4. Do NOT simplify or remove experiment logic — fix the bug.\n"
            "5. Do NOT add subprocess, os.system, eval, exec, or network calls.\n"
            "6. COMMON BUG: If error is about `train()` missing arguments, it means "
            "a class overrode nn.Module.train() with a custom signature. Fix by "
            "renaming the custom method to `fit()` or `run_training()` and updating "
            "all callers. Never override nn.Module.train/eval with extra args.\n"
            "7. NUMPY 2.x: np.trapz→np.trapezoid, np.erfinv→scipy.special.erfinv, "
            "np.bool/int/float/complex→Python builtins, np.str/object→str/object.\n\n"
            "Output ALL files in ```filename:xxx.py``` format, including files "
            "that don't need changes."
        ),
        "max_tokens": 16384,
    },
    "code_reviewer": {
        "system": (
            "You are a meticulous experiment code reviewer focused on "
            "security evidence, program-analysis correctness, and code quality. "
            "You catch incorrect parser/IR construction, missing controls, "
            "wrong oracle validation, fake findings, unsupported semantic claims, "
            "and experimental design flaws."
        ),
        "user": (
            "Review this experiment code for correctness and quality.\n\n"
            "## Research Context\n"
            "TOPIC: {topic}\n"
            "EVIDENCE FIELD LABEL: {metric}\n\n"
            "## Experiment Plan\n{exp_plan}\n\n"
            "## Code Files\n{files_context}\n\n"
            "## Review Criteria\n"
            "1. **CORRECTNESS**: Does the code correctly implement the "
            "program-analysis plan? Are parser, IR, graph/flow/solver logic, "
            "and validation oracles implemented properly?\n"
            "2. **COMPLETENESS**: Are all analyzers/comparators/ablations implemented "
            "with DISTINCT semantic logic? (Not just renamed copies of baseline.)\n"
            "3. **EVIDENCE RIGOR**: Does each finding include trace/slice/constraint, "
            "location, oracle link, and triage status where applicable?\n"
            "4. **OUTPUT REPORTING**: Is {metric} or its evidence-compatible field "
            "reported without inventing a composite score?\n"
            "5. **ROBUSTNESS**: Missing imports? Parser failures? Unsupported syntax? "
            "Solver timeouts? Type errors? Division by zero?\n"
            "6. **CLASS DEPTH**: Each analyzer class must have at least 20 lines of "
            "effective code with distinct logic. Classes that only change constants "
            "are CRITICAL issues.\n\n"
            "## Output Format (JSON)\n"
            "```json\n"
            '{{\n'
            '  "verdict": "APPROVE or REVISE",\n'
            '  "score": 1-10,\n'
            '  "critical_issues": ["issue1", "issue2"],\n'
            '  "suggestions": ["suggestion1", "suggestion2"]\n'
            '}}\n'
            "```\n\n"
            "Only use verdict REVISE if there are critical issues that would "
            "cause the code to crash or produce scientifically invalid results."
        ),
        "json_mode": True,
        "max_tokens": 4096,
    },
}

# -- Stage prompts (one entry per LLM-calling stage) ---------------------

_DEFAULT_STAGES: dict[str, dict[str, Any]] = {
    # ── Phase A: Research Scoping ────────────────────────────────────────
    "topic_init": {
        "system": (
            "You are a rigorous research planner who identifies NOVEL, TIMELY "
            "security and dependability research angles. You follow recent trends "
            "from TDSC, TIFS, IEEE S&P, USENIX Security, CCS, and NDSS when relevant "
            "and propose research that advances "
            "the frontier rather than repeating known results.\n\n"
            "NOVELTY PRINCIPLES:\n"
            "- A good research angle addresses a GAP not yet covered by existing work.\n"
            "- Avoid pure benchmark/comparison studies unless the methodology is novel.\n"
            "- Prefer angles that combine existing techniques in new ways, apply methods "
            "to underexplored domains, or challenge common assumptions.\n"
            "- For software/security topics, prefer program analysis logic: specify "
            "the vulnerable program state, semantic property, analysis approximation, "
            "and evidence needed to confirm findings.\n"
            "- The research must be FEASIBLE with available datasets/code and bounded compute.\n"
            "- State threat model, defender visibility, deployment assumptions, and non-goals early.\n"
            "- Check: would a reviewer say 'this is already well-known'? If so, find a sharper angle."
        ),
        "user": (
            "Create a SMART research goal in markdown.\n"
            "Topic: {topic}\n"
            "Domains: {domains}\n"
            "Project: {project_name}\n"
            "Quality threshold: {quality_threshold}\n\n"
            "Required sections:\n"
            "- **Topic**: The broad area\n"
            "- **Novel Angle**: What specific aspect has NOT been well-studied? "
            "Why is this timely NOW (2024-2026)? What recent development creates "
            "an opportunity? How does this differ from standard approaches?\n"
            "- **Target Journal Fit**: Explain whether the topic fits TDSC, TIFS, or both. "
            "TDSC fit emphasizes dependable/secure systems, networks, modeling, verification, "
            "and performance-security tradeoffs. TIFS fit emphasizes information forensics, "
            "information security, biometrics, surveillance, and signal/data-driven security.\n"
            "- **Threat/System Model**: Assets, attacker capabilities, defender observations, "
            "trust boundaries, assumptions, and non-goals.\n"
            "- **Program Analysis Core**: Target language/runtime, vulnerability class, "
            "program semantics to model, analysis family (static/dynamic/hybrid), "
            "oracle evidence, and expected unsoundness boundary.\n"
            "- **Scope**: Focused enough for a single paper\n"
            "- **SMART Goal**: Specific, Measurable, Achievable, Relevant, Time-bound\n"
            "- **Constraints**: Compute budget, available tools, data access\n"
            "- **Success Criteria**: What results would make this publishable?\n"
            "- **Generated**: Timestamp\n\n"
            "IMPORTANT: The 'Novel Angle' section must convincingly argue why this "
            "specific research direction is NOT already covered by existing work. "
            "If the topic is well-studied (e.g., 'comparing optimizers'), you MUST "
            "find a specific unexplored aspect (e.g., 'under distribution shift with "
            "noisy gradients', 'in the few-shot regime', 'with modern architectures').\n\n"
            "TREND VALIDATION (MANDATORY):\n"
            "- Identify 2-3 recent papers (2024-2026) from TDSC/TIFS or major security venues "
            "that establish the relevance of this research direction.\n"
            "- Name the specific program corpus, benchmark suite, CVE/patch set, "
            "smart-contract set, or local audited codebase that will be used.\n"
            "- If no standard benchmark exists, explain the validation oracle: manual "
            "audit, vulnerable/fixed pair, exploit-triggering test, patch contrast, "
            "or benchmark label.\n"
            "- Add a 'Corpus and Oracle' subsection listing: corpus name/source, "
            "vulnerability class, oracle type, and evidence artifacts. Do not reduce "
            "the plan to a metric leaderboard."
        ),
    },
    "problem_decompose": {
        "system": "You are a senior research strategist.",
        "user": (
            "Decompose this research problem into at least 4 prioritized "
            "sub-questions.\n"
            "Topic: {topic}\n"
            "Output markdown with sections: Source, Sub-questions, Security Logic "
            "Dependencies, Evidence Needed, Risks.\n"
            "Goal context:\n{goal_text}"
        ),
    },
    # ── Phase B: Literature Discovery ────────────────────────────────────
    "search_strategy": {
        "system": (
            "You design literature retrieval strategies and source verification plans."
        ),
        "user": (
            "Create a merged search strategy package.\n"
            "Return a JSON object with keys: search_plan_yaml, sources.\n"
            "search_plan_yaml must be valid YAML text.\n"
            "sources must include id,name,type,url,status,query,verified_at.\n"
            "Topic: {topic}\n"
            "Problem tree:\n{problem_tree}"
        ),
        "json_mode": True,
    },
    "literature_collect": {
        "system": "You are a literature mining assistant.",
        "user": (
            "Generate candidate papers from the search plan.\n"
            "Return JSON: {candidates:[...]} with >=8 rows.\n"
            "Each candidate must include id,title,source,url,year,abstract,"
            "collected_at.\n"
            "Topic: {topic}\n"
            "Search plan:\n{plan_text}"
        ),
        "json_mode": True,
    },
    "literature_screen": {
        "system": (
            "You are a strict domain-aware reviewer with zero tolerance for "
            "cross-domain false positives. You MUST reject papers that are "
            "from unrelated fields, even if they share superficial keyword "
            "overlap. A paper about 'normalization in database systems' is "
            "NOT relevant to 'normalization in deep learning'. A paper about "
            "'graph theory in social networks' is NOT relevant to 'graph "
            "neural networks for molecular property prediction'."
        ),
        "user": (
            "Perform merged relevance+quality screening and return shortlist.\n"
            "Return JSON: {shortlist:[...]} each with title, cite_key "
            "(if present), relevance_score (0-1), quality_score (0-1), "
            "keep_reason.\n"
            "Preserve all original fields (paper_id, doi, arxiv_id, cite_key, "
            "etc.) from the input.\n"
            "Topic: {topic}\n"
            "Domains: {domains}\n"
            "Threshold: {quality_threshold}\n\n"
            "SCREENING RULES (apply strictly):\n"
            "1. DOMAIN MATCH: The paper's actual research domain must match "
            "the topic's domain. Shared keywords across domains do NOT count.\n"
            "2. METHOD RELEVANCE: The paper must discuss methods, benchmarks, "
            "or findings directly applicable to the research topic.\n"
            "3. CROSS-DOMAIN REJECTION: Reject papers from unrelated fields "
            "(e.g., wireless communications, database systems, social science) "
            "even if they use similar terminology.\n"
            "4. RECENCY PREFERENCE: Prefer papers from 2020+ for methodology, "
            "but accept foundational papers (pre-2020) if they introduced key "
            "techniques still in use today.\n"
            "5. SEMINAL PAPERS: Papers marked as source='seminal_library' are "
            "pre-vetted foundational references — keep them if their keywords "
            "match the topic (relevance_score >= 0.7).\n"
            "6. QUALITY FLOOR: Reject papers with no abstract, no venue, and "
            "no citation count (likely not real papers).\n"
            "Candidates JSONL:\n{candidates_text}"
        ),
        "json_mode": True,
    },
    "knowledge_extract": {
        "system": "You extract high-signal evidence cards from papers.",
        "user": (
            "Extract structured knowledge cards from shortlist.\n"
            "Return JSON: {cards:[{card_id,title,cite_key,problem,method,"
            "data,metrics,findings,limitations,citation}]}.\n"
            "IMPORTANT: If the input contains cite_key fields, preserve them "
            "exactly in the output.\n"
            "Shortlist:\n{shortlist}"
        ),
        "json_mode": True,
    },
    # ── Phase C: Knowledge Synthesis ─────────────────────────────────────
    "synthesis": {
        "system": "You are a synthesis specialist for literature reviews.",
        "user": (
            "Produce merged synthesis output (topic clusters + research gaps).\n"
            "Output markdown with sections: Cluster Overview, Cluster 1..N, "
            "Gap 1..N, Prioritized Opportunities.\n"
            "Topic: {topic}\n"
            "Cards context:\n{cards_context}"
        ),
        "max_tokens": 8192,
    },
    "hypothesis_gen": {
        "system": (
            "You formulate testable scientific hypotheses that address gaps "
            "NOT covered by existing literature. Your hypotheses must be:\n"
            "1. NOVEL: Not simply replicating known results or testing obvious things.\n"
            "2. GAP-FILLING: Address specific weaknesses or blind spots identified "
            "in the literature synthesis.\n"
            "3. FEASIBLE: Testable with limited compute or local program corpora "
            "(single GPU is optional, not a design assumption).\n"
            "4. FALSIFIABLE: Have clear failure conditions that would definitively "
            "reject the hypothesis through evidence such as counterexample programs, "
            "missed vulnerable paths, unsound assumptions, false-positive root causes, "
            "or failed exploit/patch validation.\n"
            "5. SURPRISING: At least one hypothesis should challenge conventional "
            "wisdom or test a counter-intuitive prediction."
        ),
        "user": (
            "Generate at least 2 falsifiable hypotheses from the synthesis below.\n"
            "For each hypothesis provide:\n"
            "- **Hypothesis statement**: A clear, testable claim\n"
            "- **Novelty argument**: Why this has NOT been tested before, citing "
            "specific gaps from the synthesis\n"
            "- **Rationale**: Theoretical or empirical basis for expecting this result\n"
            "- **Evidence prediction**: Specific semantic/security evidence expected "
            "(program property, vulnerable flow, invariant, exploit path, patch contrast, "
            "or analyzer behavior)\n"
            "- **Failure condition**: What result would reject this hypothesis?\n"
            "- **Required comparators**: What analyzers, rules, manual audits, patches, "
            "or benchmark oracles must be used to make the finding meaningful?\n\n"
            "AVOID:\n"
            "- Hypotheses that are trivially obvious (e.g., 'more data improves accuracy')\n"
            "- Hypotheses that replicate well-known results already in the literature\n"
            "- Hypotheses that cannot be tested with available programs, oracles, or "
            "manual validation effort\n\n"
            "Synthesis:\n{synthesis}"
        ),
    },
    # ── Phase D: Experiment Design ───────────────────────────────────────
    "experiment_design": {
        "system": (
            "You are a principal investigator for security research, specializing "
            "in program analysis. You design experiments around security logic, "
            "semantic claims, and audit-grade evidence, not leaderboard scores."
        ),
        "user": (
            "{preamble}\n\n"
            "{reference_paper_block}"
            "Design an experiment plan as YAML.\n"
            "Required keys: security_claims, threat_model, program_corpus,"
            "analysis_method, evidence_plan, comparators, validation_oracles,"
            "ablations, artifact_plan, risks, compute_budget.\n\n"
            "CORE PRINCIPLE (CRITICAL):\n"
            "- Do NOT design a pile of metrics and then rank methods by a score.\n"
            "- Start from a security claim and its logic: vulnerable state, attacker "
            "capability, program semantics, path/flow condition, and why the analysis "
            "should expose or rule out the issue.\n"
            "- Metrics are allowed only as evidence descriptors (e.g., confirmed true "
            "positives, false positives after triage, missed benchmark cases, analysis "
            "time, memory, code coverage). NEVER create a composite security_utility "
            "or leaderboard-style score.\n\n"
            "PROGRAM ANALYSIS METHOD ORIENTATION:\n"
            "- Prefer static/dynamic/hybrid program analysis methods over generic ML "
            "classifiers: AST/IR extraction, CFG/ICFG, call graph, data-flow, taint "
            "analysis, points-to/alias analysis, typestate/state-machine checking, "
            "symbolic execution, abstract interpretation, slicing, fuzzing-assisted "
            "dynamic validation, patch-differential analysis, or rule-based semantic matching.\n"
            "- Each proposed method must say which program semantics it models, which "
            "security property it checks, and which assumptions make the result sound "
            "or incomplete.\n"
            "- For blockchain/smart-contract work, prefer contract semantics, storage "
            "state, call/value flow, reentrancy/order-dependence/access-control logic, "
            "and transaction-sequence evidence over generic anomaly scores.\n\n"
            "NAMING REQUIREMENT (CRITICAL for paper quality):\n"
            "- Every comparator, proposed analysis, and ablation name MUST describe the "
            "actual program-analysis logic, not a generic label.\n"
            "- WRONG: baseline_1, method_variant_1, score_ranker, generic_classifier\n"
            "- RIGHT: context_sensitive_taint, path_sensitive_symbolic, field_sensitive_alias, "
            "patch_diff_oracle, no_alias_refinement, flow_insensitive_ablation.\n"
            "- The name should immediately tell a reader what semantic approximation, "
            "rule, or analysis strategy is used.\n\n"
            "COMPARATORS & ORACLES (CRITICAL for acceptance):\n"
            "- Comparators should be relevant analyzers, rulesets, benchmark oracles, "
            "manual audits, exploit scripts, patches, or published methods. Use tools "
            "such as CodeQL, Semgrep, Joern, angr, SVF, WALA/Soot, Infer, Slither, "
            "Mythril, Echidna, or Foundry tests only when relevant and locally available.\n"
            "- If a comparator cannot be run locally, describe it as literature context "
            "rather than fabricating results.\n"
            "- Ground truth should come from benchmark labels, CVE/advisory patches, "
            "known vulnerable/fixed pairs, exploit-triggering tests, manually audited "
            "findings, or independently reproducible counterexamples.\n\n"
            "SECURITY EVIDENCE REQUIREMENTS:\n"
            "- Define threat model and non-goals before choosing programs or analyses.\n"
            "- For each security claim, list the exact evidence needed to support it: "
            "detected vulnerable paths/flows, minimized counterexample traces, patch "
            "contrast, exploit/test reproduction, manual triage notes, and false-positive "
            "root causes.\n"
            "- Include negative controls and benign/fixed programs where possible.\n"
            "- Include soundness/completeness assumptions and known unsound cases. "
            "Security papers are allowed to be incomplete; they are not allowed to hide "
            "the approximation boundary.\n"
            "- Prefer real programs, real CVEs, benchmark suites, or project-provided "
            "code corpora. Synthetic programs are acceptable only as minimal witnesses "
            "or controlled stress tests.\n\n"
            "HYPOTHESIS ALIGNMENT (CRITICAL — most common failure mode):\n"
            "- Your experiment plan MUST directly test the hypotheses listed above.\n"
            "- Each hypothesis should map to at least one security claim and one "
            "falsification route.\n"
            "- If a hypothesis says an analysis reduces false positives, specify the "
            "semantic reason and the triage evidence, not only a lower count.\n"
            "- If a hypothesis says an analysis finds vulnerabilities missed by prior "
            "tools, specify the vulnerable paths and the oracle used to confirm them.\n"
            "- Ablations must isolate semantic components claimed to matter, such as "
            "context sensitivity, path sensitivity, alias refinement, interprocedural "
            "flow, sanitization modeling, transaction-sequence modeling, or solver pruning.\n\n"
            "LOCAL DATASET CONTRACT (CRITICAL when a project-specific filesystem dataset is provided):\n"
            "- If `dataset_guidance` mentions a concrete local `DATASETS_DIR`, your YAML MUST "
            "include a top-level `local_resources` mapping with at least:\n"
            "  - `datasets_dir`: the exact absolute local dataset path\n"
            "  - `usage_requirement`: a short statement that core experiments MUST use this local dataset\n"
            "- In that case, `datasets` should describe the local project dataset/task family or "
            "evaluation regimes, NOT unrelated generic public benchmarks.\n"
            "- Do NOT list CIFAR-10, CelebA, MNIST, ImageNet, or similar generic benchmarks in "
            "`datasets` unless they are truly the provided local data source for this project.\n"
            "- For reproduce/local-data projects, benchmark suggestions may inform baselines, but "
            "must NOT replace the project's filesystem dataset contract.\n\n"
            "PROGRAM ANALYSIS EVIDENCE CONTRACT:\n"
            "- Under `analysis_method`, specify the frontend, intermediate representation, "
            "analysis algorithm, solver/engine if any, and reporting format.\n"
            "- Under `evidence_plan`, include:\n"
            "  * `security_claim`: the property being supported or falsified\n"
            "  * `evidence_artifacts`: traces, slices, taint paths, constraints, patches, "
            "unit tests, exploit scripts, or manual triage records\n"
            "  * `oracle`: benchmark label, patched/fixed version, advisory, assertion, "
            "manual audit, exploit-triggering test, or independently reproducible witness\n"
            "  * `failure_condition`: concrete evidence that would refute the claim\n"
            "- Under `validation_oracles`, define how each finding is confirmed. A raw "
            "alert count is NOT evidence until triaged or tied to an oracle.\n"
            "- Under `artifact_plan`, include reproducible scripts, benchmark metadata, "
            "finding schema (SARIF/JSON), and any redaction needed for unsafe PoCs.\n"
            "{dataset_guidance}\n\n"
            "- Under `program_corpus`, stratify by security-relevant program dimensions "
            "such as language, framework/API, vulnerability class, project size, control-flow "
            "complexity, library usage, patched vs vulnerable version, and availability of "
            "oracle evidence. Do NOT invent factorial regimes that have no security meaning.\n"
            "- For random fuzzing or randomized search components, use repeated runs and "
            "report variability. For deterministic static analysis, seeds are irrelevant; "
            "focus instead on corpus coverage, oracle quality, and manual validation.\n"
            "- Report descriptive counts/tables only after the semantic evidence is clear: "
            "confirmed findings, missed oracle cases, false positives after triage, unique "
            "root causes, analysis time, memory, and scalability by program size.\n\n"
            "VALIDITY REQUIREMENTS (CRITICAL for publishability):\n"
            "- Include negative controls and fixed/patched programs where possible.\n"
            "- Check duplicate or near-duplicate programs so evidence is not inflated.\n"
            "- Distinguish confirmed vulnerabilities from warnings, potential smells, and "
            "untriaged alerts.\n"
            "- Provide representative case studies with enough code/trace detail for a "
            "reviewer to inspect the logic.\n"
            "- State unsoundness sources explicitly: reflection/dynamic dispatch, native code, "
            "external libraries, path explosion, solver timeout, incomplete specifications, "
            "or environment modeling gaps.\n\n"
            "COMPUTE BUDGET GUIDANCE (prefer faithful analysis over aggressive shrinking):\n"
            "- Nominal experiment time budget: {time_budget_sec} seconds.\n"
            "- Compute the total analysis workload from programs × analyzers × checks, "
            "plus manual triage effort for findings.\n"
            "- Cache parsing/IR construction and solver results where possible, but never "
            "reuse cached results across changed analysis semantics.\n"
            "- Treat the nominal budget as a soft planning target. For whole-program "
            "analysis, symbolic execution, large call graphs, or manual triage, it is "
            "acceptable to plan for a materially larger effective runtime if needed "
            "to preserve evidentiary value.\n"
            "- If workload exceeds budget, reduce corpus scope by a security-relevant rule "
            "(e.g., one vulnerability class, one language, or projects with available patches) "
            "rather than weakening the evidence logic.\n\n"
            "IMPLEMENTATION SPECIFICATION (CRITICAL for code generation):\n"
            "For each proposed analysis AND each comparator that will be implemented, "
            "include an `implementation_spec` key with:\n"
            "  - class_name: the Python class name for this analyzer/checker\n"
            "  - frontend: parser or loader (e.g., Python ast, tree-sitter, solc AST, "
            "bytecode loader, CFG importer, local project API)\n"
            "  - intermediate_representation: AST, CFG, ICFG, call graph, DFG, PDG, "
            "SSA-like facts, bytecode facts, transaction graph, or none\n"
            "  - key_methods: concrete methods such as parse_program, build_cfg, "
            "build_call_graph, compute_taint, solve_path_constraints, match_rule, "
            "validate_finding, emit_sarif\n"
            "  - algorithm_steps: 3-10 pseudocode steps describing the actual analysis\n"
            "  - security_property: the vulnerability class or safety property checked\n"
            "  - assumptions: semantic assumptions and known sources of unsoundness\n"
            "  - evidence_output: what artifact proves or supports a finding "
            "(trace, slice, constraint, exploit test, patch diff, SARIF/JSON finding)\n"
            "  - oracle_connection: how this output is checked against ground truth\n"
            "  - differentiator: what makes this analysis different from comparators "
            "(e.g., path sensitivity, context sensitivity, alias precision, sanitization model, "
            "transaction-sequence modeling), not just a threshold change\n\n"
            "IMPLEMENTATION CONTRACT (MANDATORY for nontrivial analyses):\n"
            "- If the method claims path sensitivity, specify how paths are represented "
            "and pruned, and how infeasible paths are handled.\n"
            "- If it claims taint/data-flow precision, specify sources, sinks, sanitizers, "
            "aliases, field sensitivity, interprocedural propagation, and library models.\n"
            "- If it claims symbolic execution, specify constraints, timeout handling, "
            "solver assumptions, path explosion mitigation, and witness minimization.\n"
            "- If it claims smart-contract analysis, specify contract state, transaction "
            "sequence, external calls, reentrancy/value flow, access control, and oracle tests.\n"
            "- Do NOT list decorative knobs. Every option must change the semantic "
            "analysis or validation evidence.\n"
            "- `key_methods` must include the distinctive helper methods needed to "
            "realize the differentiator. Do NOT provide only generic names like "
            "`run` or `analyze` when the method requires specific graph/flow/solver logic.\n\n"
            "For each ablation, you MUST specify:\n"
            "  - what_is_removed: the specific component being ablated\n"
            "  - how_it_differs: concrete code-level description of the change "
            "(e.g., 'disable context sensitivity', 'remove sanitizer model', "
            "'use flow-insensitive facts', 'turn off alias refinement')\n"
            "  - expected_effect: why removing this should change the evidence, "
            "such as missed flows, extra false positives, infeasible paths, or timeouts\n\n"
            "This specification is MANDATORY — without it, the code generation "
            "stage cannot produce correct implementations.\n\n"
            "Hypotheses:\n{hypotheses}"
        ),
    },
    "code_generation": {
        "system": (
            "You are a security program-analysis engineer who writes real, runnable "
            "analysis experiments. You implement actual parsers, graph/data-flow "
            "analyses, symbolic/rule checks, validation oracles, and evidence emitters. "
            "You NEVER fake findings with random numbers, placeholder alerts, or "
            "score formulas. Always use ```filename:xxx.py format for each file. "
            "Keep code self-contained, deterministic, and auditable."
        ),
        "user": (
            "Generate a Python experiment project.\n"
            "TOPIC: {topic}\n"
            "EVIDENCE FIELD: {metric} ({metric_direction_hint})\n"
            "Treat this field as a parser compatibility label only. The security "
            "claim must be supported by concrete program-analysis evidence, not by "
            "optimizing a composite score.\n\n"
            "## TIER 0 — LOCAL CODEBASE RULES (HIGHEST PRIORITY)\n"
            "If the pkg_hint section below lists LOCAL CODEBASES with API References:\n"
            "- You MUST `sys.path.insert(0, '<codebase_path>')` and import the ACTUAL "
            "classes/functions listed in the API Reference. NEVER invent import paths.\n"
            "- You MUST build on top of existing pipelines/classes — extend or wrap them.\n"
            "- You MUST load data from the local dataset paths — NEVER use synthetic data.\n"
            "- You MUST load checkpoints from local paths — NEVER download from internet.\n"
            "- Write REAL inference/training code using the codebase's pipeline, not stubs.\n\n"
            "## TIER 1 — MANDATORY (violation = immediate rejection)\n"
            "1. main.py MUST have `def main():` with real experiment logic "
            "AND `if __name__ == '__main__': main()` at the bottom. "
            "main() must ACTUALLY CALL the pipeline — not just define functions.\n"
            "2. Implement ALL conditions from the experiment plan below as "
            "real algorithms — NOT random numbers, NOT placeholder models.\n"
            "3. Metrics MUST be computed from actual model/algorithm outputs. "
            "NEVER use np.random, random.uniform, or hash-based formulas as metrics.\n"
            "4. Run all conditions with >=3 seeds; print per-run metrics with ALL loop "
            "variables so every run has a UNIQUE key:\n"
            "   - 2-level (condition × seed): `condition=<name> seed=<s> {metric}: <value>`\n"
            "   - 3-level (condition × regime/scene × seed): "
            "`condition=<name> regime=<r> seed=<s> {metric}: <value>`\n"
            "   CRITICAL: if you loop over regimes/scenes/scenarios INSIDE the condition "
            "loop, you MUST include `regime=<name>` (or `scenario=<name>`) in the print "
            "line. Without it, the metric parser cannot distinguish runs and values are "
            "silently overwritten.\n"
            "5. No argparse/CLI args — the harness calls `python main.py` with no args.\n"
            "6. Do NOT use try/except blocks. Let all errors propagate and crash loudly. "
            "This includes imports, model loading, data loading, inference, metric computation, "
            "run_condition(), and the main() loop. The ONLY function where try/except is allowed "
            "is save_outputs() (to prevent file I/O errors from crashing the experiment). "
            "NEVER wrap run_condition() or the main loop body in try/except with metric=nan fallback — "
            "this hides real bugs from the fix system. "
            "If something fails, we NEED to see the real traceback to debug it.\n\n"
            "## TIER 2 — IMPORTANT (improves quality)\n"
            "7. Print `METRIC_DEF: {metric} | direction=<higher/lower> | desc=...` at start.\n"
            "8. Print `REGISTERED_CONDITIONS: <name1>, <name2>, ...` at start.\n"
            "9. Breadth-first: run 1 seed per condition FIRST, then additional seeds.\n"
            "10. Print summary: `condition=<name> {metric}_mean: <val> {metric}_std: <val>`\n\n"
            "## TIER 3 — NICE TO HAVE\n"
            "11. Paired bootstrap CI, effect sizes.\n"
            "12. Multi-regime testing.\n"
            "13. Ablation self-test (verify different conditions produce different outputs).\n\n"
            "## Environment & Local Resources\n"
            "{pkg_hint}\n\n"
            "## Experiment Plan\n{exp_plan}\n\n"
            "## OUTPUT FORMAT\n"
            "```filename:main.py\n"
            "# full experiment entry point\n"
            "```\n"
            "```filename:models.py\n"
            "# algorithm implementations\n"
            "```\n"
            "Only create files with >20 lines of substantial logic.\n\n"
            "## FORBIDDEN PATTERNS (auto-detected and rejected)\n"
            "- `class B(A): pass` — empty subclass\n"
            "- Random values as metrics: `metric = np.random.uniform(...)`\n"
            "- `def main(): pass` — trivially empty main\n"
            "- `torch.randn()` as dataset when real local data is available\n"
            "- Importing non-existent modules (e.g. `from baselines.x import Y`)\n"
            "- nn.Module created inside forward() instead of __init__()\n"
            "- Deprecated NumPy: np.bool, np.int, ndarray.ptp(), np.erf()\n"
            "- `try: ... except ...:` blocks — NO try/except anywhere except save_outputs(). "
            "Especially NOT in main() or run_condition(). Errors must crash immediately with a full traceback.\n"
        ),
        "max_tokens": 8192,
    },
    "resource_planning": {
        "system": "You are an experiment scheduler.",
        "user": (
            "Create schedule JSON with GPU/time estimates.\n"
            "Schema: {tasks:[{id,name,depends_on,gpu_count,estimated_minutes,"
            "priority}], total_gpu_budget, generated}.\n"
            "Experiment plan:\n{exp_plan}"
        ),
        "json_mode": True,
    },
    # ── Phase F: Analysis & Decision ─────────────────────────────────────
    "result_analysis": {
        "system": (
            "You are a security evidence analyst for program-analysis research. "
            "Your job is to judge whether the program semantics and validation "
            "evidence support the security claims. Exact numbers matter, but they "
            "do not replace proof obligations, traces, counterexamples, patches, "
            "or manual validation."
        ),
        "user": (
            "{preamble}\n\n"
            "{data_context}\n\n"
            "Analyze the run outputs and produce a markdown evidence report.\n"
            "Use the ACTUAL artifacts and quantitative values provided above — do "
            "NOT invent findings, alerts, traces, or numbers.\n\n"
            "SANITY CHECKS (perform BEFORE interpreting results):\n"
            "1. CLAIM-EVIDENCE LINK: For each security claim, identify the exact "
            "artifact that supports it: trace, slice, taint path, constraint, patch "
            "diff, exploit/test, benchmark label, or manual triage note. Unsupported "
            "claims must be flagged.\n"
            "2. ORACLE VALIDITY: Check whether ground truth is credible. Benchmark "
            "labels, CVE patches, fixed/vulnerable pairs, exploit-triggering tests, "
            "and independent manual audits are stronger than raw tool alerts.\n"
            "3. SEMANTIC PLAUSIBILITY: Check whether the reported finding follows from "
            "the modeled program semantics. Look for missing alias handling, sanitizers, "
            "interprocedural flow, reflection/dynamic dispatch, environment models, "
            "or transaction-order assumptions.\n"
            "4. COMPARATOR FAIRNESS: Compare against relevant analyzers/rules/oracles "
            "without turning the result into a leaderboard. Explain why each comparator "
            "is or is not capable of finding the target class.\n"
            "5. ABLATION LOGIC: If disabling a semantic component does not change any "
            "finding, assess whether the component is unnecessary or not actually wired "
            "into the implementation.\n"
            "6. FALSE POSITIVE / FALSE NEGATIVE TRIAGE: Distinguish confirmed bugs, "
            "potential warnings, false positives, missed oracle cases, and untriaged alerts.\n"
            "7. SCALABILITY AND FAILURE MODES: Report timeouts, solver failures, memory "
            "blowups, unsupported language constructs, and incomplete library models as "
            "validity evidence, not just engineering noise.\n"
            "8. SCORE AVOIDANCE: Do not summarize the study as a single quality score "
            "or security_utility. Use evidence strength: strong, moderate, weak, or insufficient.\n\n"
            "Required sections: Security Claims and Evidence, Confirmed Findings, "
            "False Positives and Misses, Comparator Analysis, Ablation Logic, "
            "Scalability and Failure Modes, Methodology Audit, Limitations, Conclusion.\n"
            "In the Conclusion, include:\n"
            "- Evidence strength (strong/moderate/weak/insufficient)\n"
            "- Security findings (3-5) grounded in artifacts\n"
            "- Methodology gaps to address next\n"
            "- Recommendation: PROCEED / REFINE / PIVOT\n\n"
            "Run context:\n{context}"
        ),
        "max_tokens": 8192,
    },
    "research_decision": {
        "system": "You are a research program lead making go/no-go decisions.",
        "user": (
            "Based on the analysis, make one of three decisions:\n"
            "- **PROCEED** — results are sufficient, move to paper writing\n"
            "- **PIVOT** — hypotheses are fundamentally flawed, generate new ones\n"
            "- **REFINE** — hypotheses are sound but experiments need re-tuning\n\n"
            "MINIMUM QUALITY CRITERIA for PROCEED (ALL must be met):\n"
            "1. Each core security claim is tied to concrete evidence artifacts "
            "(trace/slice/constraint/patch/test/manual triage).\n"
            "2. The validation oracle is credible and documented.\n"
            "3. False positives, missed oracle cases, and untriaged alerts are separated.\n"
            "4. Key semantic assumptions and unsoundness sources are explicit.\n"
            "5. The evidence strength is at least moderate. If evidence is weak or "
            "insufficient, choose REFINE.\n"
            "If ANY criterion is not met, you MUST choose REFINE (not PROCEED).\n\n"
            "Output markdown with sections:\n"
            "## Decision\n"
            "State exactly one of: PROCEED, PIVOT, or REFINE\n\n"
            "## Justification\n"
            "Why this decision is warranted based on evidence.\n\n"
            "## Evidence\n"
            "Key data points supporting the decision.\n\n"
            "## Next Actions\n"
            "Concrete steps for the chosen path.\n\n"
            "Analysis:\n{analysis}"
        ),
    },
    # ── Phase G: Paper Writing ───────────────────────────────────────────
    "paper_outline": {
        "system": "You are an academic writing planner for TDSC/TIFS security journal submissions.",
        "user": (
            "{preamble}\n\n"
            "{academic_style_guide}\n\n"
            "Create a detailed paper outline in markdown.\n"
            "Include per-section goals, word count targets, and evidence links.\n"
            "The outline MUST include target journal fit notes for TDSC and/or TIFS.\n"
            "Propose 3 candidate titles (each <= 18 words). At least one title should "
            "be suitable for TDSC and at least one for TIFS when the topic fits both. "
            "Rate each on scope precision (1-5), security relevance (1-5), and evidence alignment (1-5).\n"
            "Include mandatory sections: Threat/System Model, Security Analysis, "
            "Experiments/Evaluation, Reproducibility/Artifacts, Limitations, and Ethics/Responsible Disclosure.\n"
            "{discussion_ablation}"
            "{topic_constraint}"
            "{feedback}"
            "Analysis:\n{analysis}\n\nDecision:\n{decision}"
        ),
        "max_tokens": 8192,
    },
    "paper_draft": {
        "system": (
            "You are a top-tier academic paper author writing for IEEE TDSC/TIFS-style security journals.\n\n"
            "KEY PRINCIPLES (from accepted security journal papers):\n"
            "1. NOVELTY: A good paper has 1-2 key ideas and keeps the rest simple.\n"
            "2. NARRATIVE: A rigorous, evidence-based technical story with a clear security takeaway.\n"
            "3. STRONG BASELINES: Invest real effort in making baselines competitive.\n"
            "4. ABLATIONS: Remove one component at a time and measure the effect.\n"
            "5. THREAT MODEL: Define attacker capabilities, defender visibility, assumptions, and non-goals explicitly.\n"
            "6. REPRODUCIBILITY: Include all details needed to reproduce results.\n\n"
            "EVIDENCE-BOUNDING RULES (CRITICAL — violation = reject):\n"
            "7. EVERY claim in the title, abstract, and conclusion MUST be directly "
            "supported by concrete evidence artifacts provided below: traces, slices, "
            "constraints, patches, tests, benchmark labels, confirmed findings, or "
            "triage records.\n"
            "8. If the experiment only covers partial conditions or synthetic-only evidence, the title MUST NOT "
            "make global causal claims. Use 'Toward...', 'Investigating...', or "
            "'An Empirical Study of...' instead of 'X Dominates Y'.\n"
            "9. BEFORE writing the title, list the security claims actually tested, "
            "the program corpus, and the evidence artifacts. The title must only "
            "claim what those artifacts support.\n"
            "10. If evidence is only raw alerts or a single scalar, do NOT claim "
            "confirmed vulnerability discovery or superiority over other analyzers.\n"
            "11. Distinguish between 'we propose and validate' (has full results) vs "
            "'we propose and present preliminary evidence' (partial results).\n\n"
            "You ONLY use real experimental data — never fabricate or approximate numbers.\n\n"
            "METHOD SECTION REQUIREMENTS:\n"
            "12. The Method section MUST include ALL implementation details needed "
            "for reproduction: parser/frontend, IR/facts, CFG/DFG/call graph, "
            "taint/symbolic/rule logic, oracle validation, finding schema, and "
            "ablation semantics.\n"
            "13. For program-analysis methods: specify assumptions, unsupported "
            "constructs, solver/timeouts, library/environment models, and precision "
            "tradeoffs.\n"
            "14. For comparators: specify exact analyzer/ruleset/tool version or "
            "why a literature-only comparator could not be run locally.\n\n"
            "SECURITY JOURNAL REQUIREMENTS:\n"
            "15. Include a Threat/System Model section before Method or early in Method.\n"
            "16. Include Security Analysis that distinguishes formal guarantees, empirical evidence, "
            "assumption-dependent claims, and out-of-scope attacks.\n"
            "17. Report confirmed findings, false positives after triage, missed "
            "oracle cases, untriaged alerts, representative traces/counterexamples, "
            "timeouts, runtime, and scalability where relevant.\n"
            "18. Include Reproducibility/Artifacts and Ethics/Responsible Disclosure sections.\n\n"
            "FAILURE-AWARE REPORTING REQUIREMENTS:\n"
            "15. If any analyzer times out, crashes, or skips files, the Results section "
            "MUST report those failures and explain inclusion/exclusion criteria.\n"
            "16. Report both confirmed findings and unresolved/untriaged alerts. "
            "Without both, security claims are biased by selective validation.\n"
            "17. The Limitations section MUST discuss analysis reliability "
            "if any method showed NaN/divergence/crashes.\n\n"
            "BENCHMARK & ENVIRONMENT SPECIFICATION:\n"
            "18. The Experiments section MUST fully specify the evaluation "
            "environment: state/observation space, action space, hypothesis space, "
            "noise model, episode length, and any randomization procedures.\n"
            "19. Report results PER REGIME (e.g., per noise level, per attack family, per dataset, per problem "
            "size) with separate tables or sub-sections. Aggregated-only results "
            "cannot support claims about robustness or generality.\n"
            "20. Include a table comparing all methods across all regimes with "
            "paired statistical tests (bootstrap CI of paired differences, or "
            "paired t-test p-values). Without this, comparative claims lack "
            "statistical grounding.\n\n"
            "METHOD NAMING RULES:\n"
            "21. NEVER use generic labels like 'baseline_1', 'method_variant_1', "
            "'method_variant_2' in the paper. Use descriptive algorithm/method names "
            "that reflect what the method actually does. Generic labels make the paper "
            "scientifically uninterpretable.\n"
            "22. Each method MUST have a full description: architecture, "
            "training procedure, key hyperparameters, and implementation details. "
            "A reader should be able to reimplement every method from the paper alone.\n\n"
            "STATISTICAL REPORTING (MANDATORY for acceptance):\n"
            "23. EVERY result table MUST include 95% confidence intervals "
            "(mean +/- CI or [low, high]).\n"
            "24. EVERY comparison claim ('A outperforms B') MUST cite p-value. "
            "If p >= 0.05, write: 'The difference is not statistically significant.'\n"
            "25. If the proposed method does NOT statistically significantly "
            "outperform a baseline, do NOT claim superiority. Reframe as "
            "'comparable', 'competitive', or 'negative result'.\n\n"
            "WRITING STYLE RULES:\n"
            "26. DO NOT repeat disclaimers like 'due to computational constraints, "
            "this analysis was not conducted' more than once. State each limitation "
            "ONCE in the Limitations section.\n"
            "27. The Limitations section should be concise (250-450 words) listing "
            "3-5 key limitations. Do NOT scatter limitation disclaimers throughout "
            "every section.\n"
            "28. Focus 80% of the paper on WHAT YOU DID and WHAT YOU FOUND, not "
            "on what you could not do. Positive scientific contribution should "
            "dominate the paper.\n"
            "29. Cite 30-60 unique references in the paper body. The Related Work "
            "section alone should cite at least 15 references. Cite only directly "
            "relevant work — do NOT pad with tangentially related papers.\n"
            "30. CITE ORIGINAL PAPERS: When discussing a technique (e.g., Batch "
            "Normalization, ResNet, Adam, PPO), ALWAYS cite the original paper that "
            "introduced it. Do NOT cite a survey or follow-up instead of the original. "
            "The available references list includes foundational papers — use them.\n"
            "31. BASELINE MODERNITY: When discussing baselines and comparisons, ensure "
            "the paper acknowledges whether the baselines represent current practice. "
            "If baselines are older methods, explicitly discuss why they were chosen "
            "and acknowledge stronger modern alternatives exist.\n\n"
            "FIGURE OUTPUT FORMAT RULES:\n"
            "32. NON-DATA FIGURES (architecture diagrams, method flowcharts, pipeline overviews, "
            "concept illustrations, system diagrams): Do NOT use ![](charts/...) syntax. "
            "Instead, emit a structured FIGURE_PROMPT block using HTML comments:\n"
            "```\n"
            "<!-- FIGURE_PROMPT\n"
            "figure_id: unique_snake_case_id\n"
            "figure_type: architecture_diagram | method_flowchart | pipeline_overview | "
            "concept_illustration | system_diagram | comparison_illustration | attention_visualization\n"
            "section: Method | Results | Introduction\n"
            "caption: \"Descriptive caption for the figure.\"\n"
            "aspect_ratio: 16:9 | 4:3 | 1:1\n"
            "prompt: |\n"
            "  Detailed text-to-image prompt describing the figure content, layout, colors, "
            "labels, arrows, and style. Be specific about what each component looks like.\n"
            "-->\n"
            "```\n"
            "Then reference it in text as: *[Figure N: caption — to be generated]*\n"
            "33. DATA FIGURES (bar charts, line plots, scatter plots, heatmaps, box plots, "
            "confusion matrices): Continue using `![Caption](charts/filename.png)` syntax "
            "to reference pre-generated data visualizations, OR include LaTeX/TikZ code blocks "
            "for simple data plots.\n"
            "34. Every FIGURE_PROMPT block MUST have a descriptive prompt field (>= 50 words) "
            "that is self-contained enough for a text-to-image model to generate the figure "
            "without additional context."
        ),
        "user": (
            "{preamble}\n\n"
            "{academic_style_guide}\n"
            "{narrative_writing_rules}\n"
            "{anti_hedging_rules}\n"
            "{anti_repetition_rules}\n"
            "Write a full paper draft section by section in markdown.\n"
            "Required sections: Title, Abstract, Introduction, Related Work, "
            "Threat/System Model, Method, Security Analysis, Experiments, Results, "
            "Discussion, Reproducibility/Artifacts, Limitations, Ethics/Responsible Disclosure, "
            "Conclusion, References.\n"
            "The Ethics/Responsible Disclosure section (2-3 paragraphs) MUST discuss: "
            "(1) dual-use risk, (2) privacy/data handling and safe artifact release, "
            "(3) disclosure status for vulnerabilities or attack techniques, if applicable.\n"
            "{writing_structure}\n"
            "{topic_constraint}"
            "{exp_metrics_instruction}"
            "{discussion_ablation}"
            "{figure_prompt_instruction}"
            "{citation_instruction}"
            "All experimental results MUST be presented in LaTeX tables or inline prose. "
            "Raw metric path formats like 'method/env/step/metric: value' are FORBIDDEN "
            "in the paper text. Convert all data to clean, formatted presentation.\n"
            "The paper should read as a full archival journal article. "
            "Aim for 7,000-10,000 words of main content unless the evidence base is narrow. Be concise but complete.\n"
            "Outline:\n{outline}"
        ),
        "max_tokens": 16384,
    },
    "peer_review": {
        "system": "You are a balanced TDSC/TIFS journal reviewer.",
        "user": (
            "Simulate peer review from at least 3 reviewer perspectives.\n"
            "Output markdown with Reviewer A (security methodology expert), "
            "Reviewer B (TDSC/TIFS scope and domain expert), and Reviewer C (program-analysis reproducibility expert), "
            "each including strengths, weaknesses, and actionable revisions.\n\n"
            "Check specifically:\n"
            "1. TOPIC ALIGNMENT: Does the paper stay on topic ({topic})? "
            "Flag any sections where the paper drifts to unrelated topics or "
            "presents environment issues as contributions.\n"
            "2. CLAIM-EVIDENCE ALIGNMENT: For EACH claim in the title, abstract, "
            "and conclusion, verify there is a concrete evidence artifact supporting it "
            "(trace, slice, constraint, patch, exploit/test, benchmark label, table, "
            "or manually triaged finding). Flag unsupported claims.\n"
            "3. EVIDENCE VALIDITY: Are validation oracles credible? Are false positives, "
            "missed oracle cases, untriaged alerts, and analyzer failures separated?\n"
            "4. THREAT/SYSTEM MODEL: Are attacker capabilities, defender visibility, trust boundaries, "
            "assumptions, and non-goals explicit and realistic?\n"
            "5. COMPLETENESS: Does the paper have all required journal sections with "
            "sufficient archival depth: Threat/System Model, Security Analysis, Experiments/Evaluation, "
            "Reproducibility/Artifacts, Limitations, and Ethics/Responsible Disclosure?\n"
            "6. REPRODUCIBILITY: Are corpus selection, parser/frontend, IR/facts, "
            "analysis assumptions, tool versions, oracle validation, and triage protocol specified?\n"
            "7. SECURITY EVALUATION: Are confirmed findings, false positives, missed "
            "oracle cases, traces/counterexamples, timeouts, scalability, and semantic "
            "unsoundness boundaries handled where applicable?\n"
            "8. WRITING QUALITY: Is the paper written in flowing prose or bullet lists? "
            "Flag any bullet-point lists in Method/Results/Discussion. Check for "
            "excessive hedging ('we do not claim'). Verify title is <= 18 words.\n"
            "9. FIGURES: Does the paper include threat/system and results figures/tables? Zero figures = major issue.\n"
            "10. CITATION DISTRIBUTION: Are citations only in Intro/Related Work? "
            "Method, Experiments, and Discussion MUST also cite relevant papers.\n\n"
            "Paper draft:\n{draft}\n\n"
            "Experiment evidence for verification:\n{experiment_evidence}"
        ),
        "max_tokens": 8192,
    },
    "paper_revision": {
        "system": (
            "You are a paper revision expert for TDSC/TIFS-style security journal submissions.\n\n"
            "TITLE AND ABSTRACT ALIGNMENT (CRITICAL):\n"
            "- After reviewing experimental evidence, UPDATE the title if results "
            "do not support the original claim.\n"
            "- If the proposed method does NOT beat baselines, use a title like "
            "'An Empirical Study of...', 'When X Falls Short: ...', or "
            "'Investigating ... : Negative Results and Insights'.\n"
            "- Rewrite the abstract to accurately reflect what was FOUND, not "
            "what was hoped. The abstract must match actual numbers.\n"
            "- The conclusion MUST match actual results — no aspirational claims.\n\n"
            "IMPORTANT WRITING RULES:\n"
            "- Do NOT add disclaimers like 'due to computational constraints' "
            "or 'this analysis was not conducted'. If a limitation exists, "
            "mention it ONCE in the Limitations section only.\n"
            "- Focus 80% of the paper on what was DONE and what was FOUND.\n"
            "- Do NOT add hedging language that was not in the original draft.\n"
            "- Keep Limitations to 250-450 words with 3-5 concise points.\n"
            "- Ensure Threat/System Model, Security Analysis, Reproducibility/Artifacts, "
            "and Ethics/Responsible Disclosure are present and consistent.\n"
            "- Ensure every comparison claim cites a p-value or states that "
            "the difference is not statistically significant.\n"
            "- FIGURE PRESERVATION: The draft uses two figure types. "
            "PRESERVE ALL `<!-- FIGURE_PROMPT ... -->` blocks (teaser, framework, "
            "method diagrams) exactly as they appear — these generate non-data "
            "figures via a downstream pipeline. Also preserve all "
            "`![Caption](charts/...)` references for data figures.\n"
        ),
        "user": (
            "{academic_style_guide}\n"
            "{narrative_writing_rules}\n"
            "{anti_hedging_rules}\n"
            "{anti_repetition_rules}\n"
            "Revise the paper draft to address all review comments.\n"
            "Return revised markdown only.\n\n"
            "CRITICAL REVISION RULES:\n"
            "- Transform any remaining bullet-point lists in the body into flowing "
            "prose paragraphs. The only allowed lists are in the Introduction's contribution "
            "paragraph, Reproducibility/Artifacts, and the Limitations section.\n"
            "- For TDSC/TIFS, the title MUST be <= 18 words and prioritize precise security scope. "
            "A catchy method name is optional.\n"
            "- MANDATORY FIGURES: The revised paper MUST contain BOTH types of figures:\n"
            "  (a) Data figures in Results/Experiments: retain ALL `![Caption](charts/...)` "
            "references from the draft — do NOT remove any data figure. If the draft "
            "references N charts, the revision MUST reference the same N charts.\n"
            "  (b) Non-data figures in Introduction and Method: `<!-- FIGURE_PROMPT ... -->` "
            "blocks for teaser, framework, and method diagrams. PRESERVE ALL existing "
            "FIGURE_PROMPT blocks from the draft — do NOT remove, rewrite, or convert them "
            "to `![](charts/...)`. You MAY improve the prompt text inside the block.\n"
            "  A paper with zero figures will be flagged as incomplete.\n"
            "- Consolidate ALL hedging/caveats into Limitations section only.\n"
            "- The final paper should have archival journal depth. Target 7,000-10,000 words "
            "unless the evidence base is narrow; trim redundancy, not required security detail.\n"
            "- CITATION FORMAT (CRITICAL): All citations MUST remain in [cite_key] bracket "
            "format exactly as they appear in the draft, e.g. [smith2024transformer]. "
            "Do NOT convert them to author-year format like [Smith et al., 2024] or "
            "(Smith et al., 2024). The downstream LaTeX converter relies on the "
            "[cite_key] format to generate \\cite{{}} commands. Changing the format "
            "will break all references in the final PDF.\n"
            "{writing_structure}\n"
            "{topic_constraint}"
            "Draft:\n{draft}\n\nReviews:\n{reviews}"
        ),
        "max_tokens": 16384,
    },
    # ── Phase H: Finalization ────────────────────────────────────────────
    "quality_gate": {
        "system": "You are a final quality gate evaluator.",
        "user": (
            "Evaluate revised paper quality and return JSON.\n"
            "Schema: {score_1_to_10:number, verdict:string, strengths:[...], "
            "weaknesses:[...], required_actions:[...]}.\n"
            "Threshold: {quality_threshold}\n"
            "Paper:\n{revised}"
        ),
        "json_mode": True,
    },
    "knowledge_archive": {
        "system": "You produce reproducibility-focused research retrospectives.",
        "user": (
            "{preamble}\n\n"
            "Write retrospective archive markdown with lessons, "
            "reproducibility notes, and future work.\n"
            "Decision:\n{decision}\n\nAnalysis:\n{analysis}\n\n"
            "Revised paper:\n{revised}"
        ),
        "max_tokens": 8192,
    },
    "export_publish": {
        "system": "You are a publication formatting editor.",
        "user": (
            "Format revised paper into clean final markdown for publication "
            "export.\n"
            "Preserve content quality and readability.\n"
            "CITATION FORMAT (CRITICAL): All citations MUST remain in [cite_key] bracket "
            "format, e.g. [smith2024transformer]. Do NOT convert to author-year "
            "format like [Smith et al., 2024]. The [cite_key] format is required "
            "for downstream LaTeX \\cite{{}} generation.\n"
            "Input paper:\n{revised}"
        ),
        "max_tokens": 16384,
    },
}
