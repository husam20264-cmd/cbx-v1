# Discussion

## 5.1 Interpretation

The central empirical result is a dissociation between two levels of evaluation stability:

- At the **scalar level**, metric means remain invariant under perturbation (variance < 0.005). A single-run evaluation would report consistent quality estimates across all conditions.
- At the **structural level**, the identifiability geometry shifts significantly (max matrix element change = 0.21). Equivalence classes restructure from four independent dimensions into two coupled clusters.

This dissociation implies that scalar evaluation is a projection of a higher-dimensional metric space onto a lower-dimensional aggregate. The projection preserves mean values but discards dependency structure. Under standard evaluation practice, this lost structure is treated as noise. Under CBX analysis, it is revealed as a latent geometric configuration that changes systematically under intervention.

The projection artifact arises not from a failure of the evaluation metrics themselves, but from an implicit assumption: that scalar stability is a sufficient proxy for structural stability. Our results show this assumption is not universally valid.

## 5.2 Mechanistic Insight

Why does removing a single perturbation (P5) restructure the equivalence classes?

The mechanism is traceable to how each perturbation affects the evaluation metrics. Under P1–P4, faithfulness and answer relevancy share a common response pattern (both increase under context-level perturbations), while context precision and context recall share a different pattern (both increase under representation-level perturbations). These shared patterns create the two-cluster structure observed after P5 removal.

P5 — identical input repetition — adds no differential signal. Its inclusion in the analysis adds a shared null observation to all metrics, which dilutes the clustering signal. When P5 is removed, the coherent response patterns within each cluster dominate the similarity computation, and the two-cluster structure emerges.

The mechanism is not specific to this perturbation design. Any intervention set that systematically varies a shared latent factor across a subset of metrics will produce similar coupling effects. The key requirement is that the intervention space includes perturbations that affect metrics differentially — a condition that holds in most realistic evaluation pipelines where input perturbations propagate unevenly across metric dimensions.

## 5.3 Theoretical Implication

The projection artifact has a formal interpretation in terms of identifiability theory. An evaluation system defines a mapping from an input space X to a metric space M. Under standard practice, this mapping is assumed to be well-behaved: small perturbations to X produce small, unstructured changes in M.

CBX tests a stronger condition: that the mapping preserves structural invariance under controlled perturbations of X. Specifically, it tests whether the identifiability matrix G — which encodes the correlation geometry of metrics across perturbations — is invariant under changes to the intervention set.

When G changes under intervention removal, the evaluation mapping is not structurally identifiable. Multiple geometric configurations produce the same scalar projection. This means that a single evaluation score does not uniquely determine the underlying metric state — it is consistent with multiple distinct dependency structures.

This connects evaluation methodology to a broader literature on measurement invariance and observational equivalence. The projection artifact is a specific instance of a general class of identifiability failures that arise when a measurement system is underdetermined by its observation space.

## 5.4 Consequence for ML Evaluation

These findings have practical implications for how evaluation results should be interpreted in ML pipelines.

First, **aggregation is not preservation**. Computing a mean score across evaluation runs discards dependency structure that may be critical for understanding system behavior. A system that appears stable at the aggregate level may harbor structural instabilities that manifest under different input conditions.

Second, **stability is not invariance**. Showing that metrics are reproducible across runs does not guarantee that the metric system preserves its structure under distribution shift, input variation, or perturbation. Stability is a necessary condition for reliable evaluation, but not a sufficient one.

Third, **metric separability is an assumption, not a fact**. Standard evaluation frameworks treat metrics such as faithfulness and answer relevancy as independent dimensions of system quality. CBX reveals that these dimensions can become entangled under perturbation, forming coupled clusters that violate the independence assumption.

These observations do not invalidate scalar evaluation frameworks. They define their regime of validity: single-run evaluation is reliable when metric geometry is structurally stable under the expected range of input variation. When this condition is not verified, evaluation conclusions should be reported with a confidence bound derived from the stability of the metric geometry, not just the variance of the metric means.

## 5.5 Limitations

This study has several limitations that define the scope of its claims.

**Intervention scope.** The perturbation set P contains five interventions, each targeting a specific evaluation dimension. A larger or differently structured intervention set may reveal additional geometric configurations not captured here. The projection artifact is defined relative to a specific intervention space, not as an absolute property of the evaluation system.

**Platform specificity.** The empirical results are obtained from RAGAS-based evaluation of a single RAG pipeline. While the protocol is platform-agnostic, the generalizability to other evaluation frameworks (LangSmith, DeepEval, custom pipelines) requires independent validation.

**Metric coverage.** The four RAGAS metrics evaluated here are a subset of available evaluation dimensions. Expanding the metric set may alter the equivalence class structure. The collapse signature is computed over the observed metric space and does not generalize to unobserved metrics.

**Single model family.** The evaluated RAG pipeline uses Gemini 2.0 Flash as the generation backend. Results may differ with other model families, architectures, or API-based systems with different stochastic characteristics.

These limitations define a clear boundary for the claims made here. Within this boundary, the dissociation between scalar stability and structural stability is empirically robust. Extrapolation beyond this boundary requires further validation.
