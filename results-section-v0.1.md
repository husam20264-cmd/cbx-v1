## Results

### 3.1 Scalar Stability

We evaluate the RAGAS system on a RAG pipeline (Gemini 2.0 Flash, ChromaDB retriever) under five perturbation types applied to a standard QA test set. For each perturbation, we compute mean scores across three seeded runs for four metrics: faithfulness, answer relevancy, context precision, and context recall.

Across all five perturbations, mean metric values remain approximately constant. Variance across perturbations is below 0.005 for all metrics (faithfulness: 0.0003, answer relevancy: 0.0003, context precision: 0.0004, context recall: 0.0004). Standard evaluation practice would conclude that the system produces stable quality estimates under input variation.

### 3.2 Structural Instability

We compute the identifiability matrix G — the pairwise cosine similarity between centered metric response vectors across perturbations. Under the full intervention set I = {P1, P2, P3, P4, P5}, the equivalence classes (threshold τ = 0.95) are four singletons:

| Metric | Class |
|--------|-------|
| Faithfulness | {F} |
| Answer Relevancy | {A} |
| Context Precision | {P} |
| Context Recall | {R} |

This structure is consistent with the assumption that each metric measures an independent dimension of system quality.

We then remove perturbation P5 (identical input repetition, ×3) from the response tensor and recompute G. The equivalence classes restructure:

| Metric | Class |
|--------|-------|
| Faithfulness | {F, A} |
| Answer Relevancy | {F, A} |
| Context Precision | {P, R} |
| Context Recall | {P, R} |

The singleton structure collapses into two coupled clusters: {faithfulness, answer relevancy} and {context precision, context recall}. The maximum element-wise change in the similarity matrix is 0.21.

### 3.3 Collapse Signature

The collapse signature S = (stable_scalar, unstable_geometry, intervention_dependence) evaluates to:

- stable_scalar = True (variance < 0.005 for all metrics)
- unstable_geometry = True (C_all ≠ C_{-P5})
- intervention_dependence = True (structural change driven by P5 removal)

The verdict is **PROJECTION_ARTIFACT**: scalar metrics are stable under perturbation, but the metric geometry is not structurally identifiable. The evaluation system exhibits scalar stability without structural stability.
