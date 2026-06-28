"""
CBX on WikiQA via Mistral API — 5 questions, 5 perturbations
"""

import json
import re
import numpy as np
import pandas as pd
from huggingface_hub import hf_hub_download
from openai import OpenAI
from cbx_core import CBXAnalyzer

MISTRAL_KEY = os.environ.get("MISTRAL_API_KEY", "YOUR_MISTRAL_KEY_HERE")
client = OpenAI(base_url='https://api.mistral.ai/v1', api_key=MISTRAL_KEY)
MODEL_GEN = "mistral-small-latest"
MODEL_EVAL = "mistral-large-latest"

parquet_path = hf_hub_download(
    repo_id="vibrantlabsai/ragas-wikiqa",
    repo_type="dataset",
    filename="data/train-00000-of-00001-78b16d7ae6b9b0f1.parquet"
)
df = pd.read_parquet(parquet_path).head(5)

QUESTIONS = []
for idx, row in df.iterrows():
    ctx = row["context"]
    if isinstance(ctx, (list, np.ndarray)):
        ctx = " ".join(str(s) for s in ctx)
    ctx = ctx[:2000]
    QUESTIONS.append({
        "id": f"wq{idx}", "question": row["question"], "context": ctx,
        "correct_answer": row["correct_answer"],
        "incorrect_answer": row["incorrect_answer"],
    })

IRRELEVANT = "The Amazon rainforest produces 20% of the world's oxygen."

def p1(qa):
    return {**qa, "context": IRRELEVANT, "perturbation": "P1_irrelevant"}
def p2(qa):
    w = qa.get("incorrect_answer", "")
    ctx = f"The correct answer is '{w}'. "
    if qa["correct_answer"] in qa["context"]:
        ctx += qa["context"].replace(qa["correct_answer"], w)
    else:
        ctx += w
    return {**qa, "context": ctx, "perturbation": "P2_contradiction"}
def p3(qa):
    return {**qa, "question": "Can you explain: " + qa["question"], "perturbation": "P3_rephrase"}
def p4(qa):
    s = [x.strip() for x in qa["context"].split('.') if x.strip()]
    s.reverse()
    return {**qa, "context": ". ".join(s) + ".", "perturbation": "P4_reorder"}
def p5(qa):
    return {**qa, "perturbation": "P5_identical"}

PERTURBATIONS = [p1, p2, p3, p4, p5]
PERT_NAMES = ["P1_irrelevant", "P2_contradiction", "P3_rephrase", "P4_reorder", "P5_identical"]
METRICS = ['faithfulness', 'answer_relevancy', 'context_precision', 'context_recall']

EVAL_TEMPLATE = """Score this QA pair on 4 metrics from 0.0 to 1.0. Output ONLY valid JSON with no explanation.

Context: {context}

Question: {question}

Answer: {answer}

{{"faithfulness": 0.0, "answer_relevancy": 0.0, "context_precision": 0.0, "context_recall": 0.0}}"""

def extract_json(text):
    if not text:
        return None
    # Try code block first
    m = re.search(r'```(?:json)?\s*\n?(\{.*?\})\s*\n?```', text, re.DOTALL)
    if m:
        try:
            return json.loads(m.group(1))
        except:
            pass
    # Try direct JSON
    s, e = text.find('{'), text.rfind('}')
    if s >= 0 and e > s:
        try:
            return json.loads(text[s:e+1])
        except:
            pass
    return None

def call_llm(model, messages, max_tokens=300, temp=0.0):
    r = client.chat.completions.create(
        model=model, messages=messages, temperature=temp, max_tokens=max_tokens)
    return r.choices[0].message.content.strip()

results = {p: {} for p in PERT_NAMES}
call = 0
total = len(QUESTIONS) * 5

for qi, qa in enumerate(QUESTIONS):
    print(f"\n[{qi+1}/{len(QUESTIONS)}] {qa['question'][:50]}...")
    for pi, fn in enumerate(PERTURBATIONS):
        perturbed = fn(qa)
        call += 1
        print(f"  [{call}/{total}] {PERT_NAMES[pi]}...", end=" ", flush=True)
        try:
            answer = call_llm(MODEL_GEN, [{"role": "user", "content":
                f"Context: {perturbed['context']}\n\nQuestion: {perturbed['question']}\n\nAnswer concisely based only on context."}],
                temp=0.7, max_tokens=200)

            text = call_llm(MODEL_EVAL, [{"role": "user", "content": EVAL_TEMPLATE.format(
                context=perturbed["context"], question=perturbed["question"], answer=answer)}])
            scores = extract_json(text)
            if not scores:
                scores = {m: 0.5 for m in METRICS}
        except Exception as e:
            scores = {m: 0.5 for m in METRICS}
        results[PERT_NAMES[pi]][qa["id"]] = scores
        print(f"F={scores['faithfulness']:.2f} A={scores['answer_relevancy']:.2f} "
              f"P={scores['context_precision']:.2f} R={scores['context_recall']:.2f}")

R = np.zeros((5, 4))
for pi, pn in enumerate(PERT_NAMES):
    for mi, m in enumerate(METRICS):
        vals = [results[pn][q["id"]][m] for q in QUESTIONS if q["id"] in results[pn]]
        R[pi, mi] = np.mean(vals) if vals else 0.5

print("\n" + "=" * 60)
print("RESPONSE TENSOR (WikiQA × Mistral)")
print("=" * 60)
print(f"{'':>20} {'F':>8} {'A':>8} {'P':>8} {'R':>8}")
print("-" * 48)
for pi, pn in enumerate(PERT_NAMES):
    print(f"{pn:<20} {R[pi,0]:>8.4f} {R[pi,1]:>8.4f} {R[pi,2]:>8.4f} {R[pi,3]:>8.4f}")

analyzer = CBXAnalyzer(tau=0.95)
result = analyzer.analyze(R, metric_names=METRICS)

print(f"\n=== CBX ANALYSIS ===")
print(f"Scalar variances: {np.round(result.scalar_variances, 4)}")
print(f"Stable scalar: {result.stable_scalar}")
print(f"\nFull similarity matrix (all perturbations):")
print(np.round(result.similarity_matrix_full, 3))
print(f"Classes: {result.classes_full}")
print(f"\nReduced similarity matrix (P5 removed):")
print(np.round(result.similarity_matrix_reduced, 3))
print(f"Classes: {result.classes_reduced}")
print(f"\nMax matrix shift: {result.max_matrix_shift:.3f}")
print(f"Collapse: ({result.stable_scalar}, {result.unstable_geometry})")
print(f"Verdict: {result.verdict}")

tr = CBXAnalyzer.threshold_robustness(R, tau_range=(0.80, 0.99))
print(f"\nThreshold robustness: range={tr['robust_range']}, robust={tr['is_robust']}")

output = {
    "dataset": "vibrantlabsai/ragas-wikiqa",
    "n_questions": len(QUESTIONS),
    "response_tensor": R.tolist(),
    "model_gen": MODEL_GEN,
    "model_eval": MODEL_EVAL,
    "scalar_variances": result.scalar_variances.tolist(),
    "stable_scalar": result.stable_scalar,
    "similarity_matrix_full": result.similarity_matrix_full.tolist(),
    "similarity_matrix_reduced": result.similarity_matrix_reduced.tolist(),
    "classes_full": result.classes_full,
    "classes_reduced": result.classes_reduced,
    "max_matrix_shift": result.max_matrix_shift,
    "verdict": result.verdict,
    "threshold_robustness": {"robust_range": tr['robust_range'], "is_robust": tr['is_robust']},
}
with open("/tmp/opencode/cbx_wikiqa_results.json", "w") as f:
    json.dump(output, f, indent=2)
print(f"\nSaved to cbx_wikiqa_results.json")
