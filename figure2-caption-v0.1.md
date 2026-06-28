## Figure 2 — Collapse of Equivalence Classes Under Perturbation Removal

### Layout

Two rows, four columns.

**Row 1 (top):** Full intervention set I = {P1, P2, P3, P4, P5}
**Row 2 (bottom):** Reduced set I_{-P5} = {P1, P2, P3, P4}

**Columns (left to right):**
1. Identifiability matrix G (4×4 heatmap)
2. Equivalence class structure (table)
3. Delta matrix Δ (5×5 or 4×4 heatmap)
4. Class topology graph (network)

---

### Data sources (all from protocol/report.json)

- G matrix: `analysis_layer.equivalence_classes`
- Class lists: same field, before_intervention vs after_intervention
- Max shift: `analysis_layer.collapse_signature.max_similarity_matrix_shift = 0.21`

---

### Color mapping

| Metric | Color |
|---|---|
| Faithfulness | #4C72B0 (blue) |
| Answer Relevancy | #DD8452 (orange) |
| Context Precision | #55A868 (green) |
| Context Recall | #C44E52 (red) |

- Identifiability heatmap: Blue (cos = 1.0) → White (cos = 0) → Red (cos = -1.0)
- Delta matrix: same scale
- Class topology: nodes colored by metric; edges drawn where cos ≥ 0.95

---

### Caption text

**Full caption:**

> Figure 2: Collapse of equivalence classes under perturbation removal.
>
> (Top row) Under the full intervention set I = {P1 … P5}, the identifiability matrix G (column 1) shows all four metrics forming independent equivalence classes (column 2): each metric occupies its own singleton class. The delta matrix Δ (column 3) shows the pairwise response deviation across all five perturbations. The class topology graph (column 4) confirms four isolated nodes.
>
> (Bottom row) After removing the stochastic repetition perturbation P5, G is recomputed over I_{-P5}. The identifiability matrix shifts (max element-wise change = 0.21). Equivalence classes restructure into two coupled clusters (column 2): {faithfulness, answer_relevancy} and {context_precision, context_recall}. The delta matrix contracts to 4×4 and the topology graph (column 4) shows the two merged node pairs.
>
> Scalar means remain stable across both rows (variance < 0.005 for all metrics). The structural reconfiguration is not detectable from aggregate scores alone. This is the projection artifact: stable scalars masking unstable geometry.

---

### Key visual emphasis points

1. **Same color across both rows** for traceability — the reader should see blue and orange merging in the bottom row
2. **Bracket or arrow** connecting Row 1 column 2 to Row 2 column 2 labeled `S_struct = 0.21`
3. **Annotation on the delta matrices**: "stable means" (top) vs "restructured geometry" (bottom)
4. **The class topology graphs** should be simple — circles for nodes, thick lines for cos ≥ 0.95, no edges for cos < 0.95
5. **A single row of scalar values** below the figure as an inset: "Mean scores: F=0.88, A=0.84, P=0.82, R=0.80 (±0.01 across both rows)" — to visually reinforce the stable-scalar claim

---

### Why this figure proves the claim

The reviewer sees:

1. All perturbations → 4 separate classes (null model: metrics are independent)
2. P5 removed → 2 coupled classes (observation: metrics are NOT independent)
3. Scalar scores unchanged (control: means are not the confound)

The argument is:

> If metrics were truly independent, removing one perturbation should not change the class structure. The fact that it does change proves that the independence assumption is a projection artifact.
