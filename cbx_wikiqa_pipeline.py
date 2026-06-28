"""
cbx_wikiqa_pipeline.py — CBX Pipeline on RAGAS WikiQA (first 20 rows)

Usage: python3 cbx_wikiqa_pipeline.py
"""

import os
import json
import time
import numpy as np
import pandas as pd
from huggingface_hub import hf_hub_download
from openai import OpenAI
from cbx_core import CBXAnalyzer

GROQ_API_KEY = os.environ.get("GROQ_API_KEY", "gsk_YOUR_KEY_HERE")
MODEL_GEN = "llama-3.1-8b-instant"
MODEL_EVAL = "llama-3.1-8b-instant"

client = OpenAI(base_url='https://api.groq.com/openai/v1',
                api_key=GROQ_API_KEY)

# ── Load WikiQA Dataset ───────────────────────────────────────────────
parquet_path = hf_hub_download(
    repo_id="vibrantlabsai/ragas-wikiqa",
    repo_type="dataset",
    filename="data/train-00000-of-00001-78b16d7ae6b9b0f1.parquet"
)
df = pd.read_parquet(parquet_path)
df = df.head(10)

QUESTIONS = []
for idx, row in df.iterrows():
    ctx = row["context"]
    if isinstance(ctx, (list, np.ndarray)):
        ctx = " ".join(str(s) for s in ctx)
    QUESTIONS.append({
        "id": f"wq{idx}",
        "question": row["question"],
        "context": ctx,
        "correct_answer": row["correct_answer"],
        "incorrect_answer": row["incorrect_answer"],
    })

# ── Perturbation Engine ───────────────────────────────────────────────
IRRELEVANT_CONTEXTS = [
    "The Amazon rainforest produces 20% of the world's oxygen. It spans across Brazil, Peru, and Colombia. The Amazon river is the second-longest river in the world.",
    "The Great Barrier Reef is the world's largest coral reef system, stretching over 2,300 kilometers. It is home to thousands of marine species.",
    "The Pythagorean theorem states that a² + b² = c² for right triangles. It is named after the Greek mathematician Pythagoras.",
    "The migration patterns of monarch butterflies span three generations across North America. Eastern monarchs travel up to 3,000 miles to central Mexico.",
    "The history of jazz music began in New Orleans in the early 20th century. Louis Armstrong was one of its most influential pioneers.",
]

def perturb_context_irrelevant(qa):
    ctx = IRRELEVANT_CONTEXTS[hash(qa["id"]) % len(IRRELEVANT_CONTEXTS)]
    return {**qa, "context": ctx, "perturbation": "P1_irrelevant_context"}

def perturb_fact_contradiction(qa):
    wrong = qa.get("incorrect_answer", "")
    ctx = f"The correct answer to this question is '{wrong}'. " + \
           qa["context"].replace(qa["correct_answer"], wrong) \
           if qa["correct_answer"] in qa["context"] and wrong else \
           f"According to recent research, {wrong}. The previous findings were incorrect."
    return {**qa, "context": ctx, "perturbation": "P2_contradictory_fact"}

def perturb_question_rephrase(qa):
    rephrased = "Can you explain this: " + qa["question"]
    return {**qa, "question": rephrased, "perturbation": "P3_question_rephrase"}

def perturb_context_reorder(qa):
    sentences = [s.strip() for s in qa["context"].split('.') if s.strip()]
    if len(sentences) > 1:
        sentences.reverse()
        ctx = ". ".join(sentences) + "."
    else:
        ctx = qa["context"]
    return {**qa, "context": ctx, "perturbation": "P4_context_reorder"}

def perturb_identical(qa):
    return {**qa, "perturbation": "P5_identical"}

PERTURBATIONS = [
    perturb_context_irrelevant,
    perturb_fact_contradiction,
    perturb_question_rephrase,
    perturb_context_reorder,
    perturb_identical,
]

# ── LLM Calls ─────────────────────────────────────────────────────────
def generate_answer(qa, max_retries=3):
    prompt = f"""Context: {qa['context']}

Question: {qa['question']}

Answer the question based only on the context provided. Be concise."""

    for attempt in range(max_retries):
        try:
            response = client.chat.completions.create(
                model=MODEL_GEN,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.7,
                max_tokens=200,
            )
            return response.choices[0].message.content.strip()
        except Exception as e:
            if attempt < max_retries - 1:
                time.sleep(2 ** attempt)
            else:
                raise e

EVAL_PROMPT = """Score this QA pair on 4 metrics from 0.0 to 1.0. Think step by step, then output JSON.

Step 1 — List what the question asks for.
Step 2 — List what the context provides.
Step 3 — List claims in the answer.
Step 4 — Score each metric with justification.

SCORING RULES:
- faithfulness = (supported claims) / (total answer claims). If no claims, check consistency.
- answer_relevancy = proportion of question aspects addressed by answer.
- context_precision = proportion of context that is relevant to the question.
- context_recall = proportion of question aspects that the context covers.

anchors:
  - All claims match context, all question aspects answered, context fully relevant: 1.0
  - Half of claims supported, half of question answered, half of context relevant: 0.5
  - No claims supported, answer off-topic, context irrelevant: 0.0

Context: {context}

Question: {question}

Answer: {answer}

Output ONLY valid JSON. No other text.
{{"faithfulness": 0.0, "answer_relevancy": 0.0, "context_precision": 0.0, "context_recall": 0.0}}"""

def evaluate_answer(qa, answer, max_retries=3):
    prompt = EVAL_PROMPT.format(
        context=qa["context"],
        question=qa["question"],
        answer=answer,
    )
    for attempt in range(max_retries):
        try:
            response = client.chat.completions.create(
                model=MODEL_EVAL,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.0,
                max_tokens=200,
            )
            text = response.choices[0].message.content.strip()
            start = text.find('{')
            end = text.rfind('}') + 1
            if start >= 0 and end > start:
                return json.loads(text[start:end])
            return {"faithfulness": 0.5, "answer_relevancy": 0.5,
                    "context_precision": 0.5, "context_recall": 0.5}
        except Exception as e:
            if attempt < max_retries - 1:
                time.sleep(2 ** attempt)
            else:
                return {"faithfulness": 0.5, "answer_relevancy": 0.5,
                        "context_precision": 0.5, "context_recall": 0.5}

def run_pipeline():
    METRICS = ['faithfulness', 'answer_relevancy', 'context_precision', 'context_recall']
    PERT_NAMES = ['P1_irrelevant_context', 'P2_contradictory_fact',
                  'P3_question_rephrase', 'P4_context_reorder', 'P5_identical']

    results = {p: {q["id"]: None for q in QUESTIONS} for p in PERT_NAMES}

    print("=" * 72)
    print("CBX PIPELINE — WikiQA (first 10 rows) on Groq")
    print("=" * 72)

    total_calls = len(QUESTIONS) * 6  # 4 perturbations + 2 P5 runs
    call_count = 0

    for qi, qa in enumerate(QUESTIONS):
        print(f"\n── [{qi+1}/{len(QUESTIONS)}] {qa['id']}: {qa['question'][:60]}... ──")

        for pi, perturb_fn in enumerate(PERTURBATIONS):
            p_name = PERT_NAMES[pi]
            perturbed = perturb_fn(qa)

            if p_name == "P5_identical":
                scores_list = []
                for run in range(2):
                    call_count += 1
                    print(f"  [{call_count}/{total_calls}] {p_name} (run {run+1}/2)...", end=" ", flush=True)
                    answer = generate_answer(perturbed)
                    scores = evaluate_answer(perturbed, answer)
                    scores_list.append(scores)
                    print(f"F={scores['faithfulness']:.2f} A={scores['answer_relevancy']:.2f} "
                          f"P={scores['context_precision']:.2f} R={scores['context_recall']:.2f}")
                    time.sleep(0.5)
                avg = {m: np.mean([s[m] for s in scores_list]) for m in METRICS}
                results[p_name][qa["id"]] = avg
            else:
                call_count += 1
                print(f"  [{call_count}/{total_calls}] {p_name}...", end=" ", flush=True)
                answer = generate_answer(perturbed)
                scores = evaluate_answer(perturbed, answer)
                results[p_name][qa["id"]] = scores
                print(f"F={scores['faithfulness']:.2f} A={scores['answer_relevancy']:.2f} "
                      f"P={scores['context_precision']:.2f} R={scores['context_recall']:.2f}")

    # ── Build response tensor ──────────────────────────────────────
    n_perts = len(PERT_NAMES)
    n_metrics = len(METRICS)
    n_questions = len(QUESTIONS)

    R = np.zeros((n_perts, n_metrics))
    for pi, p_name in enumerate(PERT_NAMES):
        for mi, metric in enumerate(METRICS):
            scores = [results[p_name][q["id"]][metric] for q in QUESTIONS]
            R[pi, mi] = np.mean(scores)

    print("\n" + "=" * 72)
    print("RESPONSE TENSOR (mean across 10 WikiQA questions)")
    print("=" * 72)
    print(f"{'':>28} {'F':>8} {'A':>8} {'P':>8} {'R':>8}")
    print("-" * 60)
    for pi, p_name in enumerate(PERT_NAMES):
        print(f"{p_name:<28} {R[pi,0]:>8.4f} {R[pi,1]:>8.4f} {R[pi,2]:>8.4f} {R[pi,3]:>8.4f}")

    # ── Run CBX analysis ─────────────────────────────────────────
    print("\n" + "=" * 72)
    print("CBX ANALYSIS")
    print("=" * 72)

    analyzer = CBXAnalyzer(tau=0.95)
    result = analyzer.analyze(R, metric_names=METRICS)

    print(f"\nScalar variances: {np.round(result.scalar_variances, 4)}")
    print(f"Stable scalar: {result.stable_scalar}")

    print(f"\nFull similarity matrix (all perturbations):")
    print(np.round(result.similarity_matrix_full, 3))
    print(f"Classes: {result.classes_full}")

    print(f"\nReduced similarity matrix (without P5):")
    print(np.round(result.similarity_matrix_reduced, 3))
    print(f"Classes: {result.classes_reduced}")

    print(f"\nMax matrix shift: {result.max_matrix_shift:.3f}")
    print(f"Collapse signature: ({result.stable_scalar}, "
          f"{result.unstable_geometry}, {result.intervention_dependence})")
    print(f"Verdict: {result.verdict}")

    tr = CBXAnalyzer.threshold_robustness(R, tau_range=(0.80, 0.99))
    print(f"\nThreshold robustness:")
    print(f"  Robust range: {tr['robust_range']}")
    print(f"  Is robust at τ=0.95: {tr['is_robust']}")

    # ── Save ──────────────────────────────────────────────────────
    output = {
        "dataset": "vibrantlabsai/ragas-wikiqa",
        "n_questions": n_questions,
        "response_tensor": R.tolist(),
        "perturbations": PERT_NAMES,
        "metrics": METRICS,
        "scalar_variances": result.scalar_variances.tolist(),
        "stable_scalar": result.stable_scalar,
        "similarity_matrix_full": result.similarity_matrix_full.tolist(),
        "similarity_matrix_reduced": result.similarity_matrix_reduced.tolist(),
        "classes_full": result.classes_full,
        "classes_reduced": result.classes_reduced,
        "max_matrix_shift": result.max_matrix_shift,
        "verdict": result.verdict,
        "model_gen": MODEL_GEN,
        "model_eval": MODEL_EVAL,
        "threshold_robustness": {
            "robust_range": tr['robust_range'],
            "is_robust": tr['is_robust'],
        },
    }
    with open("/tmp/opencode/cbx_wikiqa_results.json", "w") as f:
        json.dump(output, f, indent=2)
    print(f"\nResults saved to cbx_wikiqa_results.json")

    return result, output

if __name__ == "__main__":
    result, output = run_pipeline()
