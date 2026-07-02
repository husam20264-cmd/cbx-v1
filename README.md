# CBX v1.0 — Structural Instability Detector for LLM-as-Judge

**CBX** (Collapse-Based eXamination) is a meta-evaluation protocol for detecting structural instability in LLM-as-Judge evaluation systems.

## What is CBX?

CBX treats evaluation metrics as a geometric system and tests whether that geometry is invariant under intervention removal. It detects cases where evaluation metrics appear stable individually but collapse structurally when perturbations change.

## Core Concept

When you evaluate an LLM system, you get metrics like:
- Faithfulness (F)
- Answer Relevancy (A)
- Context Precision (P)
- Context Recall (R)

CBX tests: **Does the relationship between these metrics change when you remove one evaluation condition?**

If the geometry collapses, your evaluation is not measuring what you think it's measuring.

## Key Results

CBX has been validated across two independent executions:

| Property | Groq (Synthetic) | Mistral (WikiQA) | Status |
|----------|-----------------|-------------------|--------|
| Structural instability | ✅ Detected | ✅ Detected | **Replicated** |
| Verdict | UNCLASSIFIED | UNCLASSIFIED | **Replicated** |
| F scalar-stable | ✅ var=0.0016 | ✅ var=0.0043 | **Replicated** |
| A/R coupled | ✅ cos=0.96 | ✅ cos=0.998 | **Replicated** |

## Repository Structure

### Scientific Artifacts
- `cbx-neurips-2025.tex` — Full paper (NeurIPS format)
- `cbx-paper-compiled-v0.1.md` — Full paper in Markdown
- `abstract-v0.1.md` through `discussion-section-v0.1.md` — Paper sections

### Engineering Artifacts
- `cbx_core.py` — Core analysis module (numpy-only)
- `cbx_pipeline.py` — Groq pipeline (5 synthetic QA × 35 API calls)
- `cbx-cli.py` — Command-line interface
- `cbx_wikiqa_mistral.py` — Mistral replication pipeline

### Protocol Documentation
- `cbx-escalation-protocol-v0.1.md` — 5-tier escalation protocol
- `cbx-external-validation-v1.0.md` — External validation program

## Quick Start

```python
from cbx_core import CBXAnalyzer
import numpy as np

# Your response tensor: (n_perturbations, n_metrics)
R = np.array([
    [0.85, 0.82, 0.91, 0.88],  # Baseline
    [0.84, 0.83, 0.90, 0.87],  # + synonym swap
    [0.86, 0.81, 0.92, 0.89],  # + order shuffle
    [0.83, 0.84, 0.89, 0.86],  # + paraphrase
    [0.85, 0.82, 0.91, 0.88],  # + style change
])

analyzer = CBXAnalyzer(tau=0.95)
result = analyzer.analyze(R)

print(f"Verdict: {result.verdict}")
print(f"Stable scalar: {result.stable_scalar}")
print(f"Unstable geometry: {result.unstable_geometry}")
```

## The 5 Verdicts

| Verdict | Meaning | Action Required |
|---------|---------|----------------|
| **STABLE_IDENTIFIABLE** | Metrics are structurally stable | None — evaluation is reliable |
| **PROJECTION_ARTIFACT** | Scalar-stable but geometry collapsed | Investigate metric coupling |
| **UNCLASSIFIED** | Both scalar and geometry unstable | Major evaluation redesign needed |
| **MEASURE_DEPENDENT** | Scalar unstable, geometry stable | Check metric definitions |

## Core Commitments

1. CBX is an **audit layer**, not an evaluation framework
2. **5 perturbations minimum** — irreducible geometric requirement
3. Collapse is **threshold-robust** across τ ∈ [0.80, 0.97]
4. **No deployment block** at TIER < 5
5. Claims bounded by intervention space, metric set, and observation design

## License

MIT — Free to use, modify, and share with attribution.

---

**v1.0** — Scientific integrity + engineering reality + operational wisdom.
**Status:** CLOSED — Diamond Hardness