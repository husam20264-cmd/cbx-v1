# Introduction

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
