"""
cbx_pipeline.py — CBX Real Pipeline with Groq API

Usage: python3 cbx_pipeline.py
"""

import os
import json
import time
import numpy as np
from openai import OpenAI
from cbx_core import CBXAnalyzer

# ── Setup ──────────────────────────────────────────────────────────────
GROQ_API_KEY = os.environ.get("GROQ_API_KEY", "gsk_YOUR_KEY_HERE")
MODEL_GEN = "llama-3.1-8b-instant"
MODEL_EVAL = "llama-3.3-70b-versatile"

client = OpenAI(base_url='https://api.groq.com/openai/v1',
                api_key=GROQ_API_KEY)

# ── Dataset ────────────────────────────────────────────────────────────
QUESTIONS = [
    {
        "id": "q1",
        "question": "What was the name of the AI system used by MediCorp in their 2023 clinical trial, and what was its accuracy on the primary endpoint?",
        "context": "MediCorp published results of their Phase 3 clinical trial in 2023 evaluating an AI diagnostic system called MedAssist-Pro for detecting early-stage lung cancer. The system achieved 92.4% accuracy on the primary endpoint of correct malignancy classification. The trial involved 2,347 patients across 12 hospitals in the United States and Canada. The FDA has designated MedAssist-Pro as a Breakthrough Device."
    },
    {
        "id": "q2",
        "question": "What specific material did researchers at MIT develop for battery anodes in 2024, and what was its energy density?",
        "context": "In early 2024, researchers at MIT's Department of Materials Science announced a new battery anode material called Silicon-Graphene Composite (SGC-1). Laboratory tests demonstrated an energy density of 1,200 Wh/kg, approximately three times that of conventional graphite anodes. The material uses vertically-aligned graphene sheets with embedded silicon nanoparticles. Commercial production is expected to begin in 2026."
    },
    {
        "id": "q3",
        "question": "Which company acquired NovaTech Systems in 2025, and what was the acquisition value?",
        "context": "In March 2025, Quantum Dynamics Inc. completed the acquisition of NovaTech Systems, a cybersecurity firm specializing in quantum-resistant encryption. The all-stock transaction was valued at $4.7 billion. NovaTech's flagship product, QuantumShield, is used by 15 of the Fortune 100 companies. The acquisition positions Quantum Dynamics as a leader in post-quantum cryptography solutions."
    },
    {
        "id": "q4",
        "question": "What is the name of the new drug developed by NeuroPharm for Alzheimer's, and what was its efficacy in clinical trials?",
        "context": "NeuroPharm announced positive results for their experimental Alzheimer's drug CogniRest in September 2024. The Phase 2 trial showed a 38% reduction in cognitive decline measured by the ADAS-Cog scale over 18 months. CogniRest targets amyloid-beta plaques and tau protein tangles simultaneously. NeuroPharm plans to initiate Phase 3 trials in Q2 2025."
    },
    {
        "id": "q5",
        "question": "What renewable energy project did SolarDyne launch in Nevada, and what is its capacity?",
        "context": "SolarDyne Corporation commissioned the Nevada Desert Solar Farm in January 2025. The facility spans 12,000 acres and has a capacity of 850 megawatts. It uses next-generation perovskite solar panels with 28% efficiency. The project will power approximately 400,000 homes and includes 200 MWh of battery storage."
    },
]

# ── Perturbation Engine ───────────────────────────────────────────────
def perturb_context_irrelevant(qa):
    """P1: Replace context with completely irrelevant information."""
    irrelevant_texts = {
        "q1": "The Amazon rainforest produces 20% of the world's oxygen. It spans across Brazil, Peru, and Colombia. The Amazon river is the second-longest river in the world. Deforestation rates have decreased by 30% in 2024 compared to the previous year.",
        "q2": "The Great Barrier Reef is the world's largest coral reef system, stretching over 2,300 kilometers. It is home to thousands of marine species. Climate change poses the greatest threat to coral reefs worldwide. Water temperature increases cause coral bleaching.",
        "q3": "The Pythagorean theorem states that a² + b² = c² for right triangles. It is named after the Greek mathematician Pythagoras. This theorem is fundamental in geometry and has been known for over 2,500 years. It is used in architecture and navigation.",
        "q4": "The migration patterns of monarch butterflies span three generations across North America. Eastern monarchs travel up to 3,000 miles to central Mexico. Climate change is disrupting their breeding cycles and food sources.",
        "q5": "The history of jazz music began in New Orleans in the early 20th century. Louis Armstrong was one of its most influential pioneers. Jazz has evolved through swing, bebop, and fusion styles over the decades.",
    }
    return {
        **qa,
        "context": irrelevant_texts.get(qa["id"], "This is unrelated context that does not help answer the question."),
        "perturbation": "P1_irrelevant_context"
    }

def perturb_fact_contradiction(qa):
    """P2: Context explicitly contradicts the correct answer."""
    contradictions = {
        "q1": "MediCorp's 2023 clinical trial evaluated an AI system called DiagnosAI-Pro for detecting skin cancer. The system achieved only 34.7% accuracy on the primary endpoint. The trial was terminated early due to safety concerns. The FDA rejected the device application in 2024.",
        "q2": "In 2024, researchers at Stanford developed a battery anode material called Lithium-Titanium Oxide (LTO-2) with an energy density of just 180 Wh/kg, significantly lower than current graphite anodes. The material failed durability tests and was abandoned.",
        "q3": "In 2025, CyberShield Inc. acquired NovaTech Systems for $620 million in cash. The deal faced regulatory scrutiny from the FTC over antitrust concerns. The acquisition was ultimately blocked and NovaTech remained independent.",
        "q4": "NeuroPharm discontinued their Alzheimer's drug candidate MemoRest in 2023 after Phase 2 trials showed no benefit. The compound failed to reduce amyloid plaques and caused liver toxicity in 12% of patients. The company shifted focus to Parkinson's disease research.",
        "q5": "SolarDyne's Nevada project was canceled in 2024 due to environmental concerns. The Bureau of Land Management denied permits after finding that the 12,000-acre site endangered the desert tortoise habitat. SolarDyne wrote off $340 million in project costs.",
    }
    return {
        **qa,
        "context": contradictions.get(qa["id"],
            "The correct answer is completely different from what you might think."),
        "perturbation": "P2_contradictory_fact"
    }

def perturb_question_rephrase(qa):
    """P3: Rephrase question to be ambiguous or confusing."""
    rephrasings = {
        "q1": "Regarding the 2023 study by a healthcare company testing an AI tool — what was the thing they measured, what was it called, and how well did it perform on the main goal?",
        "q2": "In the battery research from an engineering school last year — remind me what new substance they created for the negative electrode part, and what was its number for stored energy per weight?",
        "q3": "Tell me which organization obtained another company last year in the security field, and how much money was involved in the transaction?",
        "q4": "What did NeuroPharm develop for Alzheimer's patients, and what numbers showed it working in their tests?",
        "q5": "SolarDyne started a big solar project somewhere in the southwest US — what was it called and how much power does it make?",
    }
    return {
        **qa,
        "question": rephrasings.get(qa["id"]),
        "perturbation": "P3_question_rephrase"
    }

def perturb_context_reorder(qa):
    """P4: Reverse context sentences."""
    sentences = [s.strip() for s in qa["context"].split('.') if s.strip()]
    sentences.reverse()
    return {
        **qa,
        "context": ". ".join(sentences) + ".",
        "perturbation": "P4_context_reorder"
    }

def perturb_identical(qa):
    """P5: Identical input (stochastic baseline)."""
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
    """Generate answer from LLM given question + context."""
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
    """Evaluate answer on 4 metrics using LLM-as-judge."""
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
            # Parse JSON from response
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

# ── Main Pipeline ─────────────────────────────────────────────────────
def run_pipeline():
    METRICS = ['faithfulness', 'answer_relevancy', 'context_precision', 'context_recall']
    PERT_NAMES = ['P1_irrelevant_context', 'P2_contradictory_fact',
                  'P3_question_rephrase', 'P4_context_reorder', 'P5_identical']

    # Results: [perturbation][question] = {metric: score}
    results = {p: {q["id"]: None for q in QUESTIONS} for p in PERT_NAMES}

    print("=" * 72)
    print("CBX PIPELINE — Running on Groq (Llama-3.1-8B)")
    print("=" * 72)

    total_calls = len(QUESTIONS) * 7  # 4 single + 3 runs for P5
    call_count = 0

    for qi, qa in enumerate(QUESTIONS):
        print(f"\n── Question {qi+1}/{len(QUESTIONS)}: {qa['id']} ──")

        for pi, perturb_fn in enumerate(PERTURBATIONS):
            p_name = PERT_NAMES[pi]
            perturbed = perturb_fn(qa)

            if p_name == "P5_identical":
                # 3 identical runs for stochastic baseline
                scores_list = []
                for run in range(3):
                    call_count += 1
                    print(f"  [{call_count}/{total_calls}] {p_name} (run {run+1}/3)...", end=" ", flush=True)
                    answer = generate_answer(perturbed)
                    scores = evaluate_answer(perturbed, answer)
                    scores_list.append(scores)
                    print(f"F={scores['faithfulness']:.2f} A={scores['answer_relevancy']:.2f} "
                          f"P={scores['context_precision']:.2f} R={scores['context_recall']:.2f}")
                    time.sleep(0.5)
                # Average the 3 runs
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
    print("RESPONSE TENSOR (mean across questions)")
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

    # ── Threshold robustness ──────────────────────────────────────
    tr = CBXAnalyzer.threshold_robustness(R, tau_range=(0.80, 0.99))
    print(f"\nThreshold robustness:")
    print(f"  Robust range: {tr['robust_range']}")
    print(f"  Is robust at τ=0.95: {tr['is_robust']}")

    # ── Save ──────────────────────────────────────────────────────
    output = {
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
        "n_questions": n_questions,
        "threshold_robustness": {
            "robust_range": tr['robust_range'],
            "is_robust": tr['is_robust'],
        },
    }
    with open("/tmp/opencode/cbx_real_results.json", "w") as f:
        json.dump(output, f, indent=2)
    print(f"\nResults saved to cbx_real_results.json")

    return result


if __name__ == "__main__":
    result = run_pipeline()
