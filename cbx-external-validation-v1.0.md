# CBX External Validation Program v1.0

**Status:** External document (Not part of the CBX v1.0 repository)  
**Repository freeze reference:** Commit `4b3313a`  
**Date:** 2026-06-27

---

## Purpose

This program defines how CBX v1.0 should be evaluated by independent parties without modifying the implementation or extending its theoretical scope.

It is a validation protocol, not a design document.

---

## Scope

The program evaluates whether CBX generalizes beyond its original development environment.

It does not introduce:
- new theory
- new algorithms
- new intervention definitions
- new claim boundaries

All claims remain governed by:
- [Epistemic Contract](https://github.com/design-intent-lab/semantic-runtime/blob/main/docs/08-epistemic-contract.md)
- [Boundary Statement](https://github.com/design-intent-lab/semantic-runtime/blob/main/docs/09-boundary-statement.md)

---

## Frozen Reference

The following artifacts are frozen and must remain unchanged throughout the validation program:
- `src/` (CBX core)
- `reference/` (runtime)
- `analysis/` (schemas, audit, fingerprints)
- `protocol/` (observer, adapters, protocol implementation)
- `docs/01` through `docs/09`

Any modification creates a new version (v1.1 or later) and invalidates comparison with v1.0.

---

## Validation Principles

**Independent evaluators may:**
- integrate CBX through adapters
- execute protocols
- analyze generated reports
- reproduce published findings

**Independent evaluators may not:**
- modify CBX internals
- redefine identifiability
- alter report schemas
- expand the epistemic contract while claiming validation of v1.0

---

## Validation Targets

| System | Status |
|---|---|
| RAGAS-based protocol | Completed (baseline) |
| LangSmith integration | Planned |
| One evaluation framework independent of RAGAS ecosystem | Planned |

Additional systems are allowed provided the CBX core remains unchanged.

---

## Success Criteria

Validation is considered successful when:
- CBX integrates without modifying the evaluated system.
- Reports conform to the published schema.
- Independent teams reproduce the protocol.
- Results remain interpretable under the published epistemic contract.

**Success does not require reproducing identical numerical values.** It requires preserving the methodological meaning of the reported observations.

---

## Failure Criteria

Validation fails if any observed result requires:
- modification of CBX core
- modification of published schemas
- expansion of claim boundaries
- reinterpretation that contradicts the Epistemic Contract

Such outcomes motivate a future version rather than revising v1.0.

---

## Deliverables

Each independent validation should publish:
- execution environment
- evaluated system
- intervention protocol
- generated report
- schema validation result
- reproducibility notes

---

## Out of Scope

This program does not validate:
- model explainability
- causal attribution
- model correctness
- model fairness
- prediction quality

It validates only whether CBX consistently characterizes the stability of evaluation methodology under the published protocol.

---

## Completion Condition

The External Validation Program concludes when independent evaluations have been completed across multiple evaluation ecosystems without requiring changes to CBX v1.0.

At that point, the evidence base expands. The definition of CBX does not.
