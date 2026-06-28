# Figure Design Layer — CBX-RAGAS Paper

## Figure 1: Protocol Visualization (Conceptual)

**Purpose:** Show how scalar metrics → delta tensor → identifiability geometry.

**Layout:** Three panels, left-to-right flow.

**Left Panel — Intervention Space:**
- Single input `x` at top
- Five arrows downward labeled `p_1(x) … p_5(x)` (P1–P5)
- Each arrow shows a small icon representing the perturbation: shuffled text, inserted chunk, modified question, etc.
- All arrows converge to the same evaluation pipeline `f` (gray box)

**Middle Panel — Response Tensor:**
- A matrix visualization: 5 rows (perturbations) × 4 columns (metrics)
- Color intensity indicates metric score (0.7–1.0 range)
- Row labels: P1–P5
- Column labels: Faithfulness, Answer Relevancy, Context Precision, Context Recall
- A subtle visual note: all rows look similar in color (scalar stability)

**Right Panel — Identifiability Geometry:**
- Two 4×4 correlation matrices side-by-side
- Left: `G_all` (all 5 perturbations) — show structure
- Right: `G_{-p5}` (P5 removed) — different structure
- Color scale: blue (cos = 1.0) → white (cos = 0) → red (cos = -1.0)
- Highlight the shift between the two matrices with a bracket labeled `S_struct`

**Caption:**
> Figure 1: CBX protocol overview. (Left) A single input `x` is transformed through perturbation set `P = {p_1 … p_5}`. (Middle) Each perturbed input produces a 4-dimensional metric vector, forming the response tensor `R ∈ ℝ^{5×4}`. (Right) The identifiability matrix `G` reveals metric geometry; removal of a single perturbation changes class structure.

---

## Figure 2: The Collapse Signature (Main Result)

**Purpose:** Show the central empirical finding — equivalence classes restructure under perturbation removal.

**Layout:** Two rows × four columns.

**Row 1 — All perturbations (G_all):**
| Col 1: Correlation heatmap | Col 2: Equivalence classes | Col 3: Delta matrix | Col 4: Class graph |
|---|---|---|---|
| 4×4 `G` matrix | Table listing `C_all` classes | 5×5 `Δ` matrix | Network: metrics as nodes, edges where cos ≥ 0.95 |

**Row 2 — P5 removed (G_{-p5}):**
| Same layout as Row 1 but recomputed |

**The critical difference to highlight:**
- Row 1 Classes: `{F}, {A}, {P}, {R}` (all separate)
- Row 2 Classes: `{F, A}, {P, R}` (merged)
- Visual emphasis: bracket or arrow showing the class merge

**Color scheme:**
- `Faithfulness` — blue, `Answer Relevancy` — green, `Context Precision` — orange, `Context Recall` — purple
- Same colors across all panels so class membership is traceable

**Caption:**
> Figure 2: Collapse signature of the projection artifact. Under the full intervention set (top row), all four metrics form independent equivalence classes (separability score = 1.0). After removing the stochastic repetition perturbation P5 (bottom row), faithfulness and answer relevancy become indistinguishable, as do context precision and context recall. The delta matrix (column 3) shows that perturbation-level response patterns become more structured after removal, indicating that scalar-stable metrics harbor latent coupling.

---

## Figure 3: Stability Regime Map

**Purpose:** Classify evaluation systems into the three verdict states.

**Layout:** 2D scatter plot with labeled quadrants.

**Axes:**
- X-axis: `S_scalar` (variance across perturbations, log scale)
- Y-axis: `S_struct` (max similarity matrix shift)

**Quadrants:**
```
                    S_struct high
                        │
                        │
   STABLE_IDENTIFIABLE  │  PROJECTION_ARTIFACT
   (low var, low shift) │  (low var, high shift)  ← RAGAS lives here
   ─────────────────────┼───────────────────────── S_scalar
   MEASURE_DEPENDENT    │  UNCLASSIFIED
   (high var, low shift)│  (high var, high shift)
                        │
```

**Plot elements:**
- RAGAS point (large, labeled)
- Error bars from 5 perturbations
- Decision boundary lines at thresholds (var = 0.005, shift = 0.05)

**Caption:**
> Figure 3: Stability regime map across the two orthogonal dimensions of evaluation stability. The RAGAS system evaluated here falls in the PROJECTION_ARTIFACT quadrant: scalar variance remains low across perturbations, but structural shift exceeds the 0.05 threshold. Systems in the lower-left quadrant (STABLE_IDENTIFIABLE) exhibit both scalar and structural stability.

---

## Figure priority for results section

1. **Figure 2** — the central visual evidence (collapse signature)
2. **Figure 1** — protocol overview (conceptual framing)
3. **Figure 3** — classification framework (verdict summary)

The Results section describes what these figures show, in this order.
