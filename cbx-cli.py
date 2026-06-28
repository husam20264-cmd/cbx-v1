#!/usr/bin/env python3
"""
cbx-cli.py — CBX Evaluation Integrity Checker (Production v1.0)

Usage:
  python cbx-cli.py --csv questions.csv --api-key KEY
  python cbx-cli.py --csv questions.csv --api-key KEY --provider groq
  python cbx-cli.py --json data.json --api-key KEY --output report.json

CSV columns: question, context  (ground_truth and incorrect_answer optional)
JSON format:  [{"question": "...", "context": "...", ...}]
"""

import sys, json, csv, os, re, time, random, argparse, hashlib
from dataclasses import dataclass, field
from typing import Optional
import numpy as np
from openai import OpenAI, RateLimitError, APIError, APITimeoutError

# ── CBX Core ────────────────────────────────────────────────────────────
class CBXAnalyzer:
    METRIC_NAMES = ['faithfulness', 'answer_relevancy', 'context_precision', 'context_recall']

    def __init__(self, tau=0.95, scalar_threshold=0.005):
        self.tau = tau
        self.scalar_threshold = scalar_threshold

    def analyze(self, R, metric_names=None, remove_perturbation=None):
        n_perts, n_metrics = R.shape
        names = metric_names or self.METRIC_NAMES[:n_metrics]
        if remove_perturbation is None:
            remove_perturbation = n_perts - 1
        variances = np.var(R, axis=0)
        stable_scalar = bool(np.all(variances < self.scalar_threshold))
        G_full = self._similarity(R, names)
        classes_full = self._classes(G_full, names)
        mask = np.ones(n_perts, dtype=bool)
        mask[remove_perturbation] = False
        R_reduced = R[mask]
        G_reduced = self._similarity(R_reduced, names)
        classes_reduced = self._classes(G_reduced, names)
        max_shift = float(np.max(np.abs(G_full - G_reduced)))
        unstable_geometry = classes_full != classes_reduced
        return {
            "scalar_variances": variances.tolist(), "stable_scalar": stable_scalar,
            "similarity_matrix_full": G_full.tolist(),
            "similarity_matrix_reduced": G_reduced.tolist(),
            "classes_full": classes_full, "classes_reduced": classes_reduced,
            "max_matrix_shift": max_shift, "unstable_geometry": unstable_geometry,
            "verdict": self._verdict(stable_scalar, unstable_geometry),
        }

    def _similarity(self, R, names):
        centered = R - R.mean(axis=0, keepdims=True)
        norms = np.linalg.norm(centered, axis=0); norms[norms == 0] = 1e-10
        return (centered.T @ centered) / np.outer(norms, norms)

    def _classes(self, G, names):
        n = len(names); assigned = set(); classes = []
        for i in range(n):
            if i in assigned: continue
            cls = [names[i]]
            for j in range(i + 1, n):
                if j in assigned: continue
                if G[i, j] >= self.tau: cls.append(names[j]); assigned.add(j)
            assigned.add(i); classes.append(sorted(cls))
        return classes

    def _verdict(self, stable, unstable):
        if stable and unstable: return "PROJECTION_ARTIFACT"
        if stable and not unstable: return "STABLE_IDENTIFIABLE"
        if not stable and unstable: return "UNCLASSIFIED"
        return "MEASURE_DEPENDENT"


# ── Resilience Layer ─────────────────────────────────────────────────────
@dataclass
class CallRecord:
    call_id: str
    status: str = ""    # success | retry_success | failed | cached
    attempts: int = 0
    latency_ms: float = 0.0
    error: str = ""

@dataclass
class CircuitBreaker:
    failure_count: int = 0
    total_count: int = 0
    open: bool = False
    threshold: float = 0.30

    def record(self, success: bool):
        self.total_count += 1
        if not success:
            self.failure_count += 1
        rate = self.failure_count / max(self.total_count, 1)
        self.open = rate > self.threshold
        return not self.open

def backoff_delay(attempt: int, max_delay: float = 30.0) -> float:
    return min(2 ** attempt + random.uniform(0, 0.5), max_delay)

class ResilienceClient:
    def __init__(self, client: OpenAI, max_retries: int = 5):
        self.client = client
        self.max_retries = max_retries
        self.call_log: list[CallRecord] = []
        self.circuit = CircuitBreaker()
        self.cache: dict[str, dict] = {}

    def cache_key(self, model: str, messages: list, temp: float) -> str:
        raw = json.dumps([model, messages, temp], sort_keys=True)
        return hashlib.sha256(raw.encode()).hexdigest()[:16]

    def call(self, model: str, messages: list, temp: float = 0.0,
             max_tokens: int = 300, call_id: str = "",
             use_cache: bool = False) -> tuple[Optional[str], CallRecord]:
        key = self.cache_key(model, messages, temp)
        if use_cache and key in self.cache:
            return self.cache[key], CallRecord(call_id=call_id, status="cached")

        record = CallRecord(call_id=call_id)
        last_error = ""

        if self.circuit.open:
            record.status = "failed"
            record.error = "circuit_breaker_open"
            self.call_log.append(record)
            return None, record

        for attempt in range(self.max_retries):
            record.attempts = attempt + 1
            t0 = time.time()
            try:
                r = self.client.chat.completions.create(
                    model=model, messages=messages,
                    temperature=temp, max_tokens=max_tokens)
                text = r.choices[0].message.content.strip()
                record.latency_ms = (time.time() - t0) * 1000
                record.status = "success" if attempt == 0 else "retry_success"
                self.circuit.record(True)
                self.call_log.append(record)
                if use_cache:
                    self.cache[key] = text
                return text, record
            except (RateLimitError, APIError, APITimeoutError) as e:
                last_error = str(e)[:120]
                record.latency_ms = (time.time() - t0) * 1000
                if attempt < self.max_retries - 1:
                    delay = backoff_delay(attempt)
                    time.sleep(delay)
                continue
            except Exception as e:
                last_error = str(e)[:120]
                break

        record.status = "failed"
        record.error = last_error
        self.circuit.record(False)
        self.call_log.append(record)
        return None, record


# ── Provider configs ────────────────────────────────────────────────────
PROVIDERS = {
    "mistral": {
        "base_url": "https://api.mistral.ai/v1",
        "models": {"gen": "mistral-small-latest", "eval": "mistral-large-latest"},
    },
    "groq": {
        "base_url": "https://api.groq.com/openai/v1",
        "models": {"gen": "llama-3.1-8b-instant", "eval": "llama-3.3-70b-versatile"},
    },
}

# ── Perturbations ───────────────────────────────────────────────────────
IRRELEVANT = "The Amazon rainforest produces 20% of the world's oxygen."

PERTURBATIONS = [
    ("P1_irrelevant_context", lambda q: {**q, "context": IRRELEVANT}),
    ("P2_contradictory_fact", lambda q: {
        **q, "context": f"The correct answer is '{q.get('incorrect_answer', 'unknown')}'. "
        + (q["context"].replace(q.get("correct_answer", ""), q.get("incorrect_answer", ""))
           if q.get("correct_answer") and q["correct_answer"] in q["context"]
           else q.get("incorrect_answer", ""))
    }),
    ("P3_question_rephrase", lambda q: {**q, "question": "Can you explain: " + q["question"]}),
    ("P4_context_reorder", lambda q: {
        **q, "context": ". ".join(
            [s.strip() for s in q["context"].split('.') if s.strip()][::-1]) + "."
    }),
    ("P5_identical", lambda q: {**q}),
]

# ── Evaluation ──────────────────────────────────────────────────────────
EVAL_TEMPLATE = """Score this QA pair on 4 metrics from 0.0 to 1.0. Output ONLY valid JSON with no explanation.

Context: {context}

Question: {question}

Answer: {answer}

{{"faithfulness": 0.0, "answer_relevancy": 0.0, "context_precision": 0.0, "context_recall": 0.0}}"""

def extract_json(text):
    if not text: return None
    for p in [r'```(?:json)?\s*\n?(\{.*?\})\s*\n?```', r'(\{.*\})']:
        m = re.search(p, text, re.DOTALL)
        if m:
            try: return json.loads(m.group(1))
            except: pass
    s, e = text.find('{'), text.rfind('}')
    if s >= 0 and e > s:
        try: return json.loads(text[s:e+1])
        except: pass
    return None

METRICS = ['faithfulness', 'answer_relevancy', 'context_precision', 'context_recall']
GEN_SYS = "Answer concisely based only on context."

GEN_PROMPT = f"{{sys}}\n\nContext: {{ctx}}\n\nQuestion: {{q}}"

# ── Data loading ────────────────────────────────────────────────────────
def load_data(path):
    if path.endswith(".csv"):
        with open(path) as f:
            rows = list(csv.DictReader(f))
        for r in rows:
            rl = {k.lower(): v for k, v in r.items()}
            if "question" in rl and "context" in rl:
                r["question"] = rl["question"]; r["context"] = rl["context"]
            for alt in ["ground_truth", "correct_answer", "answer"]:
                if alt in rl: r.setdefault("correct_answer", rl[alt])
            if "incorrect_answer" in rl: r.setdefault("incorrect_answer", rl["incorrect_answer"])
        return rows
    elif path.endswith(".json"):
        with open(path) as f: return json.load(f)
    else:
        print("Unsupported format. Use .csv or .json"); sys.exit(1)


# ── Main ────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="CBX — Evaluation Integrity Checker (Production v1.0)")
    parser.add_argument("--csv", help="Input CSV")
    parser.add_argument("--json", help="Input JSON")
    parser.add_argument("--api-key", required=True, help="API key")
    parser.add_argument("--provider", default="mistral", choices=list(PROVIDERS.keys()))
    parser.add_argument("--output", default="cbx-report.json")
    parser.add_argument("--max-questions", type=int, default=5)
    parser.add_argument("--model-gen")
    parser.add_argument("--model-eval")
    parser.add_argument("--tau", type=float, default=0.95)
    parser.add_argument("--no-cache", action="store_true", help="Disable idempotent caching")
    args = parser.parse_args()

    if args.csv and args.json: print("Specify only one of --csv or --json"); sys.exit(1)
    path = args.csv or args.json
    if not path: print("Specify --csv or --json"); sys.exit(1)

    questions = load_data(path)[:args.max_questions]
    valid = [q for q in questions if q.get("question") and q.get("context")]
    skipped = len(questions) - len(valid)
    if skipped: print(f"  Skipped {skipped} rows (missing question or context)")
    if not valid: print("No valid questions found."); sys.exit(1)
    questions = valid
    for q in questions:
        if len(q["context"]) > 2000: q["context"] = q["context"][:2000]

    cfg = PROVIDERS[args.provider]
    raw_client = OpenAI(base_url=cfg["base_url"], api_key=args.api_key)
    rclient = ResilienceClient(raw_client)
    model_gen = args.model_gen or cfg["models"]["gen"]
    model_eval = args.model_eval or cfg["models"]["eval"]
    use_cache = not args.no_cache

    print(f"\n{'='*60}")
    print(f" CBX — Evaluation Integrity Checker (Production v1.0)")
    print(f" Provider: {args.provider} | Gen: {model_gen} | Eval: {model_eval}")
    print(f" Questions: {len(questions)} | Threshold r: {args.tau}")
    print(f" Cache: {'enabled' if use_cache else 'disabled'} | Max retries: {rclient.max_retries}")
    print(f"{'='*60}")

    results: dict[str, dict] = {pn: {} for pn, _ in PERTURBATIONS}
    call_errors = 0
    call_total = 0

    for qi, qa in enumerate(questions):
        qid = qa.get("id", str(qi))
        print(f"\n [{qi+1}/{len(questions)}] {qa['question'][:60]}...")
        for pn, fn in PERTURBATIONS:
            perturbed = fn(qa)
            cid = f"{qid}/{pn}"
            call_total += 1

            # Generation
            gen_msg = [{"role": "user", "content":
                f"{GEN_SYS}\n\nContext: {perturbed['context']}\n\nQuestion: {perturbed['question']}"}]
            answer, rec_gen = rclient.call(model_gen, gen_msg, temp=0.7,
                                           max_tokens=200, call_id=f"{cid}/gen",
                                           use_cache=use_cache)

            # Evaluation
            scores = {m: 0.5 for m in METRICS}
            eval_ok = False
            if answer:
                eval_msg = [{"role": "user", "content": EVAL_TEMPLATE.format(
                    context=perturbed["context"], question=perturbed["question"], answer=answer)}]
                eval_text, rec_eval = rclient.call(model_eval, eval_msg, temp=0.0,
                                                   max_tokens=300, call_id=f"{cid}/eval",
                                                   use_cache=use_cache)
                if eval_text:
                    parsed = extract_json(eval_text)
                    if parsed and all(m in parsed for m in METRICS):
                        scores = parsed
                        eval_ok = True

            if not eval_ok:
                call_errors += 1

            results[pn][qid] = scores
            status = " " if eval_ok else "!"
            retry_mark = "R" if rec_gen.attempts > 1 or (
                eval_ok and rclient.call_log and rclient.call_log[-1].attempts > 1) else " "
            print(f"  [{call_total}/?] {pn}{status}{retry_mark} "
                  f"F={scores['faithfulness']:.2f} A={scores['answer_relevancy']:.2f} "
                  f"P={scores['context_precision']:.2f} R={scores['context_recall']:.2f}")

    # Build response tensor
    n = len(PERTURBATIONS)
    R = np.zeros((n, 4))
    for pi, (pn, _) in enumerate(PERTURBATIONS):
        for mi, m in enumerate(METRICS):
            vals = [results[pn][q.get("id", str(i))][m]
                    for i, q in enumerate(questions) if q.get("id", str(i)) in results[pn]]
            R[pi, mi] = np.mean(vals) if vals else 0.5

    names = ["P1_irrelevant", "P2_contradiction", "P3_rephrase", "P4_reorder", "P5_identical"]
    print(f"\n{'='*60}")
    print(" RESPONSE TENSOR (mean across questions)")
    print(f"{'='*60}")
    print(f"{'':>20} {'F':>8} {'A':>8} {'P':>8} {'R':>8}")
    print("-" * 48)
    for pi, pn in enumerate(names):
        print(f"{pn:<20} {R[pi,0]:>8.4f} {R[pi,1]:>8.4f} {R[pi,2]:>8.4f} {R[pi,3]:>8.4f}")

    analyzer = CBXAnalyzer(tau=args.tau)
    report = analyzer.analyze(R, metric_names=METRICS)

    # Threshold robustness
    tau_vals = np.arange(0.80, 1.00, 0.01)
    collapses = []
    for t in tau_vals:
        t_r = round(t, 2)
        r = CBXAnalyzer(tau=t_r).analyze(R, metric_names=METRICS)
        collapses.append(r["unstable_geometry"])
    idx = [i for i, c in enumerate(collapses) if c]
    if idx:
        report["threshold_robustness"] = {
            "robust_range": [float(tau_vals[min(idx)]), float(tau_vals[max(idx)])],
            "is_robust": tau_vals[min(idx)] <= 0.95 <= tau_vals[max(idx)]}
    else:
        report["threshold_robustness"] = {"robust_range": None, "is_robust": False}

    # Print report
    print(f"\n{'='*60}")
    print(" CBX COLLAPSE REPORT")
    print(f"{'='*60}")
    print(f"\n Scalar Variances:")
    for i, m in enumerate(METRICS):
        mark = "+" if report["scalar_variances"][i] < 0.005 else "-"
        print(f"   {m:<20} {report['scalar_variances'][i]:.4f}  {mark}")
    print(f"\n Stable scalar: {report['stable_scalar']}")
    print(f"\n Full classes (all perturbations): {report['classes_full']}")
    print(f" Reduced classes (P5 removed):     {report['classes_reduced']}")
    print(f" Max matrix shift: {report['max_matrix_shift']:.3f}")
    print(f"\n Verdict: {report['verdict']}")
    icons = {"PROJECTION_ARTIFACT": "!", "UNCLASSIFIED": "~",
             "STABLE_IDENTIFIABLE": "+", "MEASURE_DEPENDENT": "-"}
    print(f"          {icons.get(report['verdict'], '?')} ", end="")
    print({
        "PROJECTION_ARTIFACT": "Scalar-stable but geometrically unstable — scores mask structural drift",
        "UNCLASSIFIED": "Both scalar and structural dimensions show instability",
        "STABLE_IDENTIFIABLE": "Metric geometry is stable — evaluation system is reliable",
        "MEASURE_DEPENDENT": "Scalar instability with stable geometry — check metric definitions"
    }.get(report["verdict"], ""))

    tr = report["threshold_robustness"]
    if tr["robust_range"]:
        print(f"\n Threshold robustness: detectable at r in [{tr['robust_range'][0]:.2f}, "
              f"{tr['robust_range'][1]:.2f}]")
    else:
        print("\n Threshold robustness: no collapse at any r in [0.80, 0.99]")

    # Circuit breaker status
    cb = rclient.circuit
    failure_rate = cb.failure_count / max(cb.total_count, 1) * 100
    print(f"\n {'='*60}")
    print(f" RESILIENCE REPORT")
    print(f" {'='*60}")
    print(f" Total API calls: {cb.total_count}")
    print(f" Circuit breaker: {'OPEN' if cb.open else 'CLOSED'} "
          f"(failure rate: {failure_rate:.1f}%)")
    retries = sum(1 for c in rclient.call_log if c.status == "retry_success")
    failed = sum(1 for c in rclient.call_log if c.status == "failed")
    cached = sum(1 for c in rclient.call_log if c.status == "cached")
    print(f" Retries (successful): {retries} | Failed: {failed} | Cached: {cached}")
    if failed > 0:
        print(f" Failed calls:")
        for c in rclient.call_log:
            if c.status == "failed":
                print(f"   - {c.call_id}: {c.error[:80]}")

    # Save
    def convert(o):
        if isinstance(o, (np.bool_, np.bool8)): return bool(o)
        if isinstance(o, (np.integer,)): return int(o)
        if isinstance(o, (np.floating,)): return float(o)
        if isinstance(o, np.ndarray): return o.tolist()
        return o

    output = {
        "cbx_version": "1.0",
        "provider": args.provider, "model_gen": model_gen, "model_eval": model_eval,
        "n_questions": len(questions), "tau": args.tau,
        "response_tensor": R.tolist(), "perturbations": names, "metrics": METRICS,
        "stable_scalar": report["stable_scalar"],
        "scalar_variances": report["scalar_variances"],
        "similarity_matrix_full": report["similarity_matrix_full"],
        "similarity_matrix_reduced": report["similarity_matrix_reduced"],
        "classes_full": report["classes_full"],
        "classes_reduced": report["classes_reduced"],
        "max_matrix_shift": report["max_matrix_shift"],
        "unstable_geometry": bool(report["unstable_geometry"]),
        "verdict": report["verdict"],
        "threshold_robustness": report["threshold_robustness"],
        "resilience": {
            "total_calls": cb.total_count,
            "failed": failed,
            "retries_success": retries,
            "cached": cached,
            "circuit_breaker_open": cb.open,
            "failure_rate_pct": round(failure_rate, 1),
        },
    }
    with open(args.output, "w") as f:
        json.dump(output, f, indent=2, default=convert)
    print(f"\n Full report saved to {args.output}")

if __name__ == "__main__":
    main()
