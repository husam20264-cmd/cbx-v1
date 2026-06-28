# Positioning Statement: CBX

## Purpose

This document defines what CBX is, what it measures, and where it sits in the evaluation ecosystem. It is a boundary object: it prevents overclaim in one direction (scientific) and under-positioning in the other (engineering).

---

## What CBX Is

CBX is an observational protocol that tests whether a multi-metric evaluation system preserves its internal dependency structure under controlled input perturbation. It takes evaluation outputs (metric scores across perturbations) as input and produces a verdict about structural stability.

CBX is:
- A **second-order observer**: it evaluates evaluation, not models.
- A **stability test**: it checks invariance of metric geometry under intervention.
- A **platform-agnostic protocol**: it ingests any metric table and applies the same geometric framework.

CBX is not:
- A causal inference engine.
- A model explainability tool.
- An evaluation improvement technique.
- A replacement for any existing evaluation framework.

---

## What CBX Measures

CBX computes the identifiability geometry of a metric space: the correlation structure of metric response vectors across a designed intervention set. It then tests whether this geometry is invariant under changes to the intervention set.

The output is a 3-tuple collapse signature:

1. **stable_scalar**: whether metric means are invariant under perturbation.
2. **unstable_geometry**: whether metric equivalence classes shift under intervention removal.
3. **intervention_dependence**: whether the geometric change is attributable to a specific perturbation.

The verdict space is:
- **STABLE_IDENTIFIABLE**: scalar and structural stability.
- **PROJECTION_ARTIFACT**: scalar stability without structural stability.
- **MEASURE_DEPENDENT**: structural stability without scalar stability.
- **UNCLASSIFIED**: neither scalar nor structural stability.

---

## Where CBX Sits in the Ecosystem

```
Production Input → [Evaluation Framework → Metrics] → [CBX: Stability Audit]
                                            ↑
                                     CBX observes
                                     without modifying
```

CBX operates as a **shadow analysis layer**. It attaches to an existing evaluation pipeline, reads metric outputs, and produces a verdict. It does not interact with model inference, metric computation, or deployment decisions. It reports.

This design has a specific consequence: CBX's claims are bounded by the quality of the intervention space and the completeness of the metric observation. CBX does not detect structural instabilities that are not exposed by the perturbation set. It does not make claims about unobserved metrics or unseen input distributions.

---

## What CBX Does Not Claim

1. **Not a universal failure detector.** CBX detects projection artifacts relative to a specific intervention set. A clean verdict does not mean the evaluation system is universally stable.

2. **Not a framework comparison tool.** CBX does not rank evaluation frameworks. It only reports whether a specific evaluation instance exhibits structural stability.

3. **Not a recommendation system.** CBX does not say "use this metric instead." It says "your metric geometry changed under these conditions."

4. **Not an industry standard.** The protocol is reproducible and platform-agnostic, but adoption is not claimed or implied by the experimental results.

5. **Not an infrastructure layer.** CBX is a protocol, not a service. The current implementation is a research artifact.

---

## Relationship to Existing Work

| Domain | Existing Work | CBX Position |
|--------|--------------|--------------|
| LLM Evaluation | RAGAS, DeepEval, LangSmith | CBX does not produce scores. It tests whether score geometry is stable. |
| Robustness | Adversarial testing, prompt sensitivity | CBX does not perturb model outputs. It perturbs evaluation inputs to test metric structure. |
| Identifiability | Causal representation learning | CBX does not recover latent structure. It tests whether observed geometry is invariant under intervention. |

---

## Boundary Conditions

CBX's claims are valid under the following conditions:

1. The evaluation system produces at least two scalar metrics.
2. The intervention set is designed with semantic-preserving perturbations.
3. The metric response tensor is computed over multiple independent runs.
4. The equivalence class threshold is explicitly specified and justified.

Outside these conditions, CBX's output is not interpretable by the protocol's design.

---

## Summary

CBX is a protocol for detecting a specific failure mode in scalar evaluation systems: the dissociation between scalar stability and structural stability. It does this by observing metric responses under controlled perturbation and testing the invariance of the induced metric geometry. The claims are bounded by the intervention space, the metric set, and the observational design.
