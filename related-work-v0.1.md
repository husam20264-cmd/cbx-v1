# Related Work

## 6.1 Scalar-Based Evaluation in LLMs

Current evaluation practice for large language models and retrieval-augmented generation systems relies heavily on scalar metrics designed to capture specific quality dimensions. Frameworks such as RAGAS (Shahul et al., 2023) decompose system quality into faithfulness, answer relevancy, context precision, and context recall, each reported as an aggregate score over a test set. Similar approaches include DeepEval, which extends this paradigm to additional dimensions, and LLM-as-a-judge protocols where a language model produces scalar ratings for system outputs.

A common feature across these frameworks is the implicit assumption that evaluation metrics are separable: each metric captures an independent dimension of system quality, and their aggregate values jointly characterize system performance. This separability assumption is practical — it enables clear reporting, comparison, and optimization — but it remains empirically unexamined. Specifically, it assumes that the metric space maintains its dimensional structure under the input conditions a system encounters in deployment.

This work tests this assumption directly by constructing an intervention space that perturbs evaluation inputs while preserving semantic content, then measuring whether the metric geometry remains invariant under these perturbations.

## 6.2 Robustness Under Perturbation

The robustness of language model outputs under input perturbations has been studied extensively. Adversarial robustness research (Wallace et al., 2019; Guo et al., 2021) evaluates whether model predictions change under targeted input modifications. Prompt sensitivity analysis (Luo et al., 2023; Sclar et al., 2023) measures the variance of generated outputs across semantically equivalent prompts. Consistency evaluation (Elangovan et al., 2021) tests whether model outputs remain coherent under reformulations of the same query.

These lines of work share a common focus: they measure whether the model's output is stable under perturbation. The unit of analysis is the model-generated text — its classification, generation, or prediction. Evaluation metrics are treated as the measurement instrument, not as the object of study themselves.

CBX diverges from this paradigm by shifting the unit of analysis from model outputs to evaluation metrics. Rather than asking whether the model's prediction changes under perturbation, we ask whether the *metric system that evaluates the model* preserves its internal structure under perturbation. This is a second-order stability question: not whether the measured object is robust, but whether the measurement procedure itself is stable.

## 6.3 Identifiability and Representation Geometry

Our approach draws on concepts from statistical identifiability and representation geometry. In causal representation learning, identifiability (Khemakhem et al., 2020; Hyvarinen et al., 2019) concerns whether latent variables can be uniquely recovered from observed data up to permissible transformations. Invariant risk minimization (Arjovsky et al., 2019) and related frameworks test whether learned representations remain stable across environments.

A key insight from this literature is that invariance under intervention is a stronger condition than invariance under observation. Two variables that appear independent in observational data may become coupled under intervention (Pearl, 2009). This principle underpins the CBX protocol: the metric relationships observed in a single evaluation run (observational regime) may differ from those revealed under controlled perturbation (interventional regime).

CBX applies this principle to evaluation systems. Rather than testing whether model representations are identifiable, we test whether the evaluation metric system is identifiable — whether its internal geometry is uniquely determined by the observed aggregate scores, or equivalently, whether multiple geometric configurations are consistent with the same scalar projection.

## 6.4 Positioning

The contribution of this work is not a new evaluation metric, a new robustness test, or a new identifiability algorithm. It is a protocol that reveals a structural property of evaluation systems that is not captured by existing methodologies.

Specifically:

- **Unlike scalar evaluation frameworks**, CBX does not produce a score — it tests whether scores define a stable geometry.
- **Unlike robustness benchmarks**, CBX does not perturb model inputs to measure output variance — it measures whether the evaluation system's internal metric dependencies shift under input perturbations.
- **Unlike identifiability theory**, CBX does not recover latent causal structure — it tests whether the observed evaluation geometry is invariant under changes to the intervention set.

The central claim is that evaluation stability has two dimensions — scalar and structural — and that the former does not imply the latter. This dissociation constitutes a previously uncharacterized failure mode of scalar evaluation frameworks: the projection artifact.
