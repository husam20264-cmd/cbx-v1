## Methods

### 3.1 Intervention Space and Perturbation Generation

We define an intervention space I consisting of five perturbation types, each designed to modify a specific aspect of the evaluation pipeline while preserving semantic content:

| ID | Perturbation | Target |
|---|-------------|--------|
| P1 | Irrelevant context insertion | context_precision |
| P2 | Contradictory fact injection | faithfulness |
| P3 | Question phrasing modification | answer_relevancy |
| P4 | Context chunk reordering | context_recall |
| P5 | Identical input repetition (×3) | stochastic baseline |

Each perturbation is applied at the input level of the evaluation pipeline, before metric computation. The evaluated system (RAG pipeline + RAGAS) operates without modification. For each perturbation type, we generate three independent runs with different random seeds, producing per-sample metric scores.

### 3.2 Response Tensor Construction

For each perturbation p ∈ I, we compute mean scores across N samples for each metric m ∈ M = {faithfulness, answer_relevancy, context_precision, context_recall}:

Define the response tensor R ∈ ℝ^{|I| × |M|} where each entry

R_{p,m} = mean over samples of metric m under perturbation p

We then center each metric's response across perturbations:

Δ_{p,m} = R_{p,m} − μ_m

where μ_m = (1/|I|) Σ_{p∈I} R_{p,m}

This centering removes the baseline mean of each metric, isolating the perturbation-specific response pattern.

### 3.3 Identifiability Geometry

We compute pairwise cosine similarity between centered metric response vectors:

Let v_m ∈ ℝ^{|I|} be the vector of centered responses for metric m across all perturbations. For any two metrics m_i, m_j:

sim(m_i, m_j) = (v_{m_i} · v_{m_j}) / (‖v_{m_i}‖ · ‖v_{m_j}‖)

We then partition metrics into equivalence classes using a threshold τ = 0.95:

Class(m) = {m' : sim(m, m') ≥ τ}

This threshold matches the minimum similarity required for two metrics to be considered identifiably distinct under the current intervention set.

We denote the full-intervention class structure as C_all = {Class(m) : m ∈ M}, and the reduced-intervention class structure as C_{−p} obtained after removing perturbation p from the response tensor.

### 3.4 Collapse Signature

We define the collapse signature S as a 3-tuple:

S = (stable_scalar, unstable_geometry, intervention_dependence)

where:

- stable_scalar = True if mean variance across perturbations Σ_{m∈M} Var(R_{·,m}) < 0.005
- unstable_geometry = True if C_all ≠ C_{−p} for any p ∈ I
- intervention_dependence = True if unstable_geometry holds

This signature captures the condition where scalar metrics remain stable while geometric structure changes — the central phenomenon we investigate.

### 3.5 Observational Layer

CBX operates as a non-invasive observational layer over existing evaluation pipelines. It does not:

- interact with model weights or inference
- modify evaluation metric computation
- require changes to the evaluated system

The integration surface is limited to fetching metric outputs after evaluation runs complete. This design permits out-of-band deployment as a shadow analysis layer.
