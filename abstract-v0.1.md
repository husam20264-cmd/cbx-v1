# Abstract

Evaluation of language models and retrieval-augmented generation systems relies on scalar metrics — faithfulness, answer relevancy, context precision, context recall — reported as aggregate scores over test sets. Standard practice assumes these metrics are independent and that their scalar values jointly characterize system performance. We show this assumption does not always hold.

We introduce CBX, a meta-evaluation protocol that measures the geometric stability of an evaluation system under controlled intervention. CBX applies semantic-preserving perturbations to evaluation inputs, constructs a response tensor of metric scores across perturbations, and tests whether the metric dependency structure — the identifiability geometry — remains invariant under changes to the intervention set.

Evaluating RAGAS on a Gemini 2.0 Flash RAG pipeline under five perturbation types, we find a dissociation between two levels of stability. Scalar means remain stable across perturbations (variance < 0.005), but the identifiability geometry shifts significantly (max matrix element change = 0.21). Removing a single perturbation restructures the equivalence classes from four independent dimensions into two coupled clusters. Scalar stability coexists with structural instability.

We call this the projection artifact: scalar metrics are a projection of a higher-dimensional metric geometry onto a one-dimensional aggregate. The projection preserves mean values but discards dependency structure. A single-run evaluation can report consistent scores while the underlying metric geometry is unstable. These findings define a previously uncharacterized failure mode of scalar evaluation frameworks.
