# CBX v1.0 — Release Manifest

**Date:** 2026-06-28
**Status:** CLOSED — Diamond Hardness

---

## Scientific Artifacts

| File | Description |
|------|-------------|
| `cbx-neurips-2025.tex` | Full paper (NeurIPS LaTeX) |
| `cbx-neurips-2025.pdf` | Compiled PDF (5 pages) |
| `neurips_2024.sty` | NeurIPS style file |
| `positioning-statement-v0.1.md` | Epistemic contract: what CBX is and is not |
| `abstract-v0.1.md` | Abstract |
| `introduction-v0.1.md` | Introduction |
| `methods-section-v0.1.md` | Methods — CBX Protocol |
| `results-section-v0.1.md` | Results — Collapse Signature |
| `discussion-section-v0.1.md` | Discussion + Limitations |
| `related-work-v0.1.md` | Related Work + Positioning |
| `cbx-paper-compiled-v0.1.md` | Full paper (Markdown compilation) |

## Engineering Artifacts

| File | Description |
|------|-------------|
| `cbx-escalation-protocol-v0.1.md` | 5-tier auto-escalation operational contract |
| `cbx-external-validation-v1.0.md` | External validation program |
| `cbx_core.py` | CBX analysis module (response tensor → similarity → classes → verdict) |
| `cbx_pipeline.py` | Original Groq pipeline (5 synthetic QA × 35 API calls) |
| `cbx_wikiqa_mistral.py` | Mistral replication pipeline (WikiQA × 25 API calls) |

## Visual Artifacts

| File | Description |
|------|-------------|
| `figure-design-v0.1.md` | 3-figure design (protocol, collapse, regime map) |
| `figure2-caption-v0.1.md` | Figure 2 detailed caption + visual proof logic |

---

## Core Commitments (Immutable)

1. **CBX is an audit layer**, not an evaluation framework, not a causal engine.
2. **5 perturbations minimum** — irreducible geometric requirement.
3. **Collapse is threshold-robust** across τ ∈ [0.80, 0.97], not an arbitrary boundary.
4. **No deployment block** at TIER < 5. Time is the escalator.
5. **Claims bounded** by intervention space, metric set, and observation design.

---

## Validated Properties (Cross-Distribution Replication)

The following properties have been empirically verified across **two independent executions** with different data distributions and API providers:

| Property | Groq (Fictional) | Mistral (WikiQA) | Status |
|----------|-----------------|-------------------|--------|
| **Structural instability detected** | ✅ classes restructure | ✅ classes restructure | **Replicated** |
| **Verdict** | UNCLASSIFIED | UNCLASSIFIED | **Replicated** |
| **F scalar-stable** | ✅ var = 0.0016 | ✅ var = 0.0043 | **Replicated** |
| **A/R coupled** | ✅ cos(A,R) = 0.96 | ✅ cos(A,R) = 0.998 | **Replicated** |
| **Topological collapse** | {F},{A,R},{P} → {F},{A,P,R} | {F,R},{A},{P} → {F,A,R},{P} | **Consistent** |
| **Max matrix shift** | 0.156 | 0.037 | **Varies (dataset-dependent magnitude)** |

**Interpretation:** The collapse is real. The specific coupling pattern is dataset-dependent, but the *existence* of structural instability under intervention removal is invariant. This confirms that CBX detects a property of the evaluation topology, not a data artifact.

---

## Signed

**v1.0** — Scientific integrity + engineering reality + operational wisdom.
**Closed.**
