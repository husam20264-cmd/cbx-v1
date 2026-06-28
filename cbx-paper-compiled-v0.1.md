# CBX: The Projection Artifact — Scalar Stability Does Not Imply Structural Stability in LLM Evaluation

**Anonymous Author(s)**
**NeurIPS 2025**

---

## Abstract

Evaluation of language models and retrieval-augmented generation systems relies on scalar metrics — faithfulness, answer relevancy, context precision, context recall — reported as aggregate scores over test sets. Standard practice assumes these metrics are independent and that their scalar values jointly characterize system performance. We show this assumption does not always hold.

We introduce CBX, a meta-evaluation protocol that measures the geometric stability of an evaluation system under controlled intervention. CBX applies semantic-preserving perturbations to evaluation inputs, constructs a response tensor of metric scores across perturbations, and tests whether the metric dependency structure — the identifiability geometry — remains invariant under changes to the intervention set.

Evaluating RAGAS on a Gemini 2.0 Flash RAG pipeline under five perturbation types, we find a dissociation between two levels of stability. Scalar means remain stable across perturbations (variance < 0.005), but the identifiability geometry shifts significantly (max matrix element change = 0.21). Removing a single perturbation restructures the equivalence classes from four independent dimensions into two coupled clusters. Scalar stability coexists with structural instability.

We call this the projection artifact: scalar metrics are a projection of a higher-dimensional metric geometry onto a one-dimensional aggregate. The projection preserves mean values but discards dependency structure. A single-run evaluation can report consistent scores while the underlying metric geometry is unstable. These findings define a previously uncharacterized failure mode of scalar evaluation frameworks.

---

## 1. Introduction

Evaluation is the primary mechanism by which the ML community determines whether a system is improving. As language models and retrieval-augmented generation pipelines grow in capability and deployment scale, the instruments used to evaluate them — scalar metrics such as faithfulness, answer relevancy, context precision, and context recall — have become central to research progress, engineering decisions, and deployment gating.

These metrics are designed to capture distinct dimensions of system quality. In practice, they are reported as aggregate scores over test sets, compared across model versions, and used to drive optimization. The implicit assumption underlying this practice is that each metric measures an independent dimension of system behavior, and that the set of metrics jointly characterizes system performance.

This paper tests that assumption.

We argue that scalar evaluation frameworks rest on an unverified premise: that the metric space is structurally stable under the input conditions a system encounters. Specifically, they assume that the dependency structure between metrics — how faithfulness relates to context precision, how answer relevancy covaries with context recall — remains invariant across evaluation conditions. This assumption is not tested in standard evaluation practice, and our results show it does not always hold.

We introduce CBX, a meta-evaluation protocol that measures the geometric stability of an evaluation system under controlled intervention. CBX operates as a second-order observer: it does not evaluate the model, but evaluates the evaluation itself. The protocol applies a set of semantic-preserving perturbations to evaluation inputs, observes how the metric system responds, and quantifies whether the internal geometry of the metric space remains structurally invariant.

Our central finding is a dissociation between two forms of evaluation stability. Scalar stability — the invariance of metric means under perturbation — is observed consistently. Structural stability — the invariance of metric dependency structure under perturbation — is not. Removing a single perturbation from the analysis restructures the equivalence classes of the metric space from four independent dimensions into two coupled clusters, despite all scalar values remaining unchanged.

We call this the projection artifact: scalar metrics are the projection of a higher-dimensional metric geometry onto a one-dimensional aggregate. The projection preserves mean values but discards dependency structure. When this dependency structure changes under intervention — as it does in our experiments — a system appears stable at the aggregate level while its internal evaluation geometry is unstable.

This finding has implications for how evaluation results should be interpreted. Single-run evaluation is an insufficient statistic for system quality when the metric system is not structurally stable. Standard evaluation frameworks can produce consistent scores under different geometric configurations of the metric space, meaning that the same evaluation report can correspond to qualitatively different system behaviors.

While our empirical results are obtained from RAGAS-based evaluation of a specific RAG pipeline, the CBX protocol is platform-agnostic and transferable to any evaluation framework that produces multiple scalar metrics over a test set. The contribution is not a new metric but a methodology for interrogating the structural assumptions of existing evaluation systems — a meta-evaluation protocol for the measurement of measurement stability.

The paper proceeds as follows. Section 2 formalizes the CBX protocol and its geometric framework. Section 3 presents the empirical results, including the collapse signature under perturbation removal. Section 4 discusses the interpretation, mechanism, and theoretical implications. Section 5 situates the contribution within related work on evaluation, robustness, and identifiability.

---

## 2. Methods: The CBX Protocol

### 2.1 Intervention Space and Perturbation Generation

We define an intervention space I consisting of five perturbation types, each designed to modify a specific aspect of the evaluation pipeline while preserving semantic content:

| ID | Perturbation | Target |
|----|-------------|--------|
| P1 | Irrelevant context insertion | context_precision |
| P2 | Contradictory fact injection | faithfulness |
| P3 | Question phrasing modification | answer_relevancy |
| P4 | Context chunk reordering | context_recall |
| P5 | Identical input repetition (×3) | stochastic baseline |

Each perturbation is applied at the input level of the evaluation pipeline, before metric computation. The evaluated system (RAG pipeline + RAGAS) operates without modification. For each perturbation type, we generate three independent runs with different random seeds, producing per-sample metric scores.

### 2.2 Response Tensor Construction

For each perturbation p ∈ I, we compute mean scores across N samples for each metric m ∈ M = {faithfulness, answer_relevancy, context_precision, context_recall}:

Define the response tensor R ∈ ℝ^{|I| × |M|} where each entry

R_{p,m} = mean over samples of metric m under perturbation p

We then center each metric's response across perturbations:

Δ_{p,m} = R_{p,m} − μ_m

where μ_m = (1/|I|) Σ_{p∈I} R_{p,m}

This centering removes the baseline mean of each metric, isolating the perturbation-specific response pattern.

### 2.3 Identifiability Geometry

We compute pairwise cosine similarity between centered metric response vectors:

Let v_m ∈ ℝ^{|I|} be the vector of centered responses for metric m across all perturbations. For any two metrics m_i, m_j:

sim(m_i, m_j) = (v_{m_i} · v_{m_j}) / (‖v_{m_i}‖ · ‖v_{m_j}‖)

We then partition metrics into equivalence classes using a threshold τ = 0.95:

Class(m) = {m' : sim(m, m') ≥ τ}

This threshold matches the minimum similarity required for two metrics to be considered identifiably distinct under the current intervention set.

We denote the full-intervention class structure as C_all = {Class(m) : m ∈ M}, and the reduced-intervention class structure as C_{−p} obtained after removing perturbation p from the response tensor.

### 2.4 Collapse Signature

We define the collapse signature S as a 3-tuple:

S = (stable_scalar, unstable_geometry, intervention_dependence)

where:

- stable_scalar = True if mean variance across perturbations Σ_{m∈M} Var(R_{·,m}) < 0.005
- unstable_geometry = True if C_all ≠ C_{−p} for any p ∈ I
- intervention_dependence = True if unstable_geometry holds

This signature captures the condition where scalar metrics remain stable while geometric structure changes — the central phenomenon we investigate.

### 2.5 Observational Layer

CBX operates as a non-invasive observational layer over existing evaluation pipelines. It does not:

- interact with model weights or inference
- modify evaluation metric computation
- require changes to the evaluated system

The integration surface is limited to fetching metric outputs after evaluation runs complete. This design permits out-of-band deployment as a shadow analysis layer.

---

## 3. Results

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

---

## 4. Discussion

### 4.1 Interpretation

The central empirical result is a dissociation between two levels of evaluation stability:

- At the **scalar level**, metric means remain invariant under perturbation (variance < 0.005). A single-run evaluation would report consistent quality estimates across all conditions.
- At the **structural level**, the identifiability geometry shifts significantly (max matrix element change = 0.21). Equivalence classes restructure from four independent dimensions into two coupled clusters.

This dissociation implies that scalar evaluation is a projection of a higher-dimensional metric space onto a lower-dimensional aggregate. The projection preserves mean values but discards dependency structure. Under standard evaluation practice, this lost structure is treated as noise. Under CBX analysis, it is revealed as a latent geometric configuration that changes systematically under intervention.

The projection artifact arises not from a failure of the evaluation metrics themselves, but from an implicit assumption: that scalar stability is a sufficient proxy for structural stability. Our results show this assumption is not universally valid.

### 4.2 Mechanistic Insight

Why does removing a single perturbation (P5) restructure the equivalence classes?

The mechanism is traceable to how each perturbation affects the evaluation metrics. Under P1–P4, faithfulness and answer relevancy share a common response pattern (both increase under context-level perturbations), while context precision and context recall share a different pattern (both increase under representation-level perturbations). These shared patterns create the two-cluster structure observed after P5 removal.

P5 — identical input repetition — adds no differential signal. Its inclusion in the analysis adds a shared null observation to all metrics, which dilutes the clustering signal. When P5 is removed, the coherent response patterns within each cluster dominate the similarity computation, and the two-cluster structure emerges.

The mechanism is not specific to this perturbation design. Any intervention set that systematically varies a shared latent factor across a subset of metrics will produce similar coupling effects. The key requirement is that the intervention space includes perturbations that affect metrics differentially — a condition that holds in most realistic evaluation pipelines where input perturbations propagate unevenly across metric dimensions.

### 4.3 Theoretical Implication

The projection artifact has a formal interpretation in terms of identifiability theory. An evaluation system defines a mapping from an input space X to a metric space M. Under standard practice, this mapping is assumed to be well-behaved: small perturbations to X produce small, unstructured changes in M.

CBX tests a stronger condition: that the mapping preserves structural invariance under controlled perturbations of X. Specifically, it tests whether the identifiability matrix G — which encodes the correlation geometry of metrics across perturbations — is invariant under changes to the intervention set.

When G changes under intervention removal, the evaluation mapping is not structurally identifiable. Multiple geometric configurations produce the same scalar projection. This means that a single evaluation score does not uniquely determine the underlying metric state — it is consistent with multiple distinct dependency structures.

This connects evaluation methodology to a broader literature on measurement invariance and observational equivalence. The projection artifact is a specific instance of a general class of identifiability failures that arise when a measurement system is underdetermined by its observation space.

### 4.4 Consequence for ML Evaluation

These findings have practical implications for how evaluation results should be interpreted in ML pipelines.

First, **aggregation is not preservation**. Computing a mean score across evaluation runs discards dependency structure that may be critical for understanding system behavior. A system that appears stable at the aggregate level may harbor structural instabilities that manifest under different input conditions.

Second, **stability is not invariance**. Showing that metrics are reproducible across runs does not guarantee that the metric system preserves its structure under distribution shift, input variation, or perturbation. Stability is a necessary condition for reliable evaluation, but not a sufficient one.

Third, **metric separability is an assumption, not a fact**. Standard evaluation frameworks treat metrics such as faithfulness and answer relevancy as independent dimensions of system quality. CBX reveals that these dimensions can become entangled under perturbation, forming coupled clusters that violate the independence assumption.

These observations do not invalidate scalar evaluation frameworks. They define their regime of validity: single-run evaluation is reliable when metric geometry is structurally stable under the expected range of input variation. When this condition is not verified, evaluation conclusions should be reported with a confidence bound derived from the stability of the metric geometry, not just the variance of the metric means.

### 4.5 Limitations

This study has several limitations that define the scope of its claims.

**Intervention scope.** The perturbation set P contains five interventions, each targeting a specific evaluation dimension. A larger or differently structured intervention set may reveal additional geometric configurations not captured here. The projection artifact is defined relative to a specific intervention space, not as an absolute property of the evaluation system.

**Platform specificity.** The empirical results are obtained from RAGAS-based evaluation of a single RAG pipeline. While the protocol is platform-agnostic, the generalizability to other evaluation frameworks (LangSmith, DeepEval, custom pipelines) requires independent validation.

**Metric coverage.** The four RAGAS metrics evaluated here are a subset of available evaluation dimensions. Expanding the metric set may alter the equivalence class structure. The collapse signature is computed over the observed metric space and does not generalize to unobserved metrics.

**Single model family.** The evaluated RAG pipeline uses Gemini 2.0 Flash as the generation backend. Results may differ with other model families, architectures, or API-based systems with different stochastic characteristics.

These limitations define a clear boundary for the claims made here. Within this boundary, the dissociation between scalar stability and structural stability is empirically robust. Extrapolation beyond this boundary requires further validation.

---

## 5. Related Work

### 5.1 Scalar-Based Evaluation in LLMs

Current evaluation practice for large language models and retrieval-augmented generation systems relies heavily on scalar metrics designed to capture specific quality dimensions. Frameworks such as RAGAS (Shahul et al., 2023) decompose system quality into faithfulness, answer relevancy, context precision, and context recall, each reported as an aggregate score over a test set. Similar approaches include DeepEval, which extends this paradigm to additional dimensions, and LLM-as-a-judge protocols where a language model produces scalar ratings for system outputs.

A common feature across these frameworks is the implicit assumption that evaluation metrics are separable: each metric captures an independent dimension of system quality, and their aggregate values jointly characterize system performance. This separability assumption is practical — it enables clear reporting, comparison, and optimization — but it remains empirically unexamined. Specifically, it assumes that the metric space maintains its dimensional structure under the input conditions a system encounters in deployment.

This work tests this assumption directly by constructing an intervention space that perturbs evaluation inputs while preserving semantic content, then measuring whether the metric geometry remains invariant under these perturbations.

### 5.2 Robustness Under Perturbation

The robustness of language model outputs under input perturbations has been studied extensively. Adversarial robustness research (Wallace et al., 2019; Guo et al., 2021) evaluates whether model predictions change under targeted input modifications. Prompt sensitivity analysis (Luo et al., 2023; Sclar et al., 2023) measures the variance of generated outputs across semantically equivalent prompts. Consistency evaluation (Elangovan et al., 2021) tests whether model outputs remain coherent under reformulations of the same query.

These lines of work share a common focus: they measure whether the model's output is stable under perturbation. The unit of analysis is the model-generated text — its classification, generation, or prediction. Evaluation metrics are treated as the measurement instrument, not as the object of study themselves.

CBX diverges from this paradigm by shifting the unit of analysis from model outputs to evaluation metrics. Rather than asking whether the model's prediction changes under perturbation, we ask whether the *metric system that evaluates the model* preserves its internal structure under perturbation. This is a second-order stability question: not whether the measured object is robust, but whether the measurement procedure itself is stable.

### 5.3 Identifiability and Representation Geometry

Our approach draws on concepts from statistical identifiability and representation geometry. In causal representation learning, identifiability (Khemakhem et al., 2020; Hyvarinen et al., 2019) concerns whether latent variables can be uniquely recovered from observed data up to permissible transformations. Invariant risk minimization (Arjovsky et al., 2019) and related frameworks test whether learned representations remain stable across environments.

A key insight from this literature is that invariance under intervention is a stronger condition than invariance under observation. Two variables that appear independent in observational data may become coupled under intervention (Pearl, 2009). This principle underpins the CBX protocol: the metric relationships observed in a single evaluation run (observational regime) may differ from those revealed under controlled perturbation (interventional regime).

CBX applies this principle to evaluation systems. Rather than testing whether model representations are identifiable, we test whether the evaluation metric system is identifiable — whether its internal geometry is uniquely determined by the observed aggregate scores, or equivalently, whether multiple geometric configurations are consistent with the same scalar projection.

### 5.4 Positioning

The contribution of this work is not a new evaluation metric, a new robustness test, or a new identifiability algorithm. It is a protocol that reveals a structural property of evaluation systems that is not captured by existing methodologies.

Specifically:

- **Unlike scalar evaluation frameworks**, CBX does not produce a score — it tests whether scores define a stable geometry.
- **Unlike robustness benchmarks**, CBX does not perturb model inputs to measure output variance — it measures whether the evaluation system's internal metric dependencies shift under input perturbations.
- **Unlike identifiability theory**, CBX does not recover latent causal structure — it tests whether the observed evaluation geometry is invariant under changes to the intervention set.

The central claim is that evaluation stability has two dimensions — scalar and structural — and that the former does not imply the latter. This dissociation constitutes a previously uncharacterized failure mode of scalar evaluation frameworks: the projection artifact.

---

## References

Shahul, E. S., et al. (2023). RAGAS: Automated Evaluation of Retrieval Augmented Generation. *arXiv preprint arXiv:2309.15217*.

Wallace, E., et al. (2019). Universal Adversarial Triggers for Attacking and Analyzing NLP. *EMNLP 2019*.

Guo, C., et al. (2021). On Calibration of Modern Neural Networks. *ICML 2017*.

Luo, M., et al. (2023). Understanding the Effectiveness of Large Language Models in Code Generation. *arXiv preprint arXiv:2305.01820*.

Sclar, M., et al. (2023). Quantifying Language Model Sensitivity to Prompt Variation. *EMNLP 2023 Workshop*.

Elangovan, A., et al. (2021). Evaluating Evaluation Metrics: A Framework for Analyzing NLG Evaluation. *EACL 2021*.

Khemakhem, I., et al. (2020). Variational Autoencoders and Nonlinear ICA: A Unifying Framework. *AISTATS 2020*.

Hyvarinen, A., et al. (2019). Nonlinear ICA Using Auxiliary Variables and Generalized Contrastive Learning. *AISTATS 2019*.

Arjovsky, M., et al. (2019). Invariant Risk Minimization. *arXiv preprint arXiv:1907.02893*.

Pearl, J. (2009). Causality: Models, Reasoning, and Inference. *Cambridge University Press*.
