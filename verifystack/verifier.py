"""Layer 2: the verifier. This is the core of the product.

Question it answers: "Is the optimized model still the same model, and is it
fast enough, every time?"

Accuracy checks (optimized vs. the original FP32 model on the same inputs):
  cosine similarity  1.0 = outputs point the same way; a good FP16 model is ~0.9999
  max abs error      the largest difference in any single output number
  top-1 agreement    for classifiers: how often both models pick the same class
Timing check:
  pXX latency (default p99) must be under the budget you give (e.g. 33 ms for 30 fps)

The result is PASS only if every check passes. Every check is listed with its
measured value and its limit, so a failure says exactly what went wrong.
"""
import numpy as np

from verifystack import profiler


class Policy(object):
    """The limits a model must meet. Plain attributes so it is easy to save as JSON."""

    def __init__(self, min_cosine=0.99, max_abs_err=None, min_top1=0.98, budget_ms=None,
                 percentile=99, max_miss_rate=None):
        self.min_cosine = min_cosine
        self.max_abs_err = max_abs_err
        self.min_top1 = min_top1
        self.budget_ms = budget_ms
        self.percentile = percentile
        self.max_miss_rate = max_miss_rate

    def to_dict(self):
        return dict(self.__dict__)


def _cosine(a, b):
    a = a.ravel().astype(np.float64)
    b = b.ravel().astype(np.float64)
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na == 0 and nb == 0:
        return 1.0
    if na == 0 or nb == 0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def compare_outputs(ref_outputs, cand_outputs):
    """ref_outputs/cand_outputs: list (per sample) of lists (per output) of arrays."""
    n_out = len(ref_outputs[0])
    per_output = []
    for k in range(n_out):
        cos, mae, maxe, agree, n_cls = [], [], 0.0, [], 0
        for r_all, c_all in zip(ref_outputs, cand_outputs):
            r = np.asarray(r_all[k], dtype=np.float64)
            c = np.asarray(c_all[k], dtype=np.float64).reshape(r.shape)
            if not np.all(np.isfinite(c)):
                cos.append(0.0)
                maxe = float("inf")
                continue
            cos.append(_cosine(r, c))
            d = np.abs(r - c)
            mae.append(float(d.mean()))
            maxe = max(maxe, float(d.max()))
            if r.ndim >= 1 and r.shape[-1] > 1:
                agree.append(float(np.mean(r.argmax(-1) == c.argmax(-1))))
                n_cls = r.shape[-1]
        row = {"output": k, "min_cosine": float(min(cos)), "mean_cosine": float(np.mean(cos)),
               "max_abs_err": maxe, "mean_abs_err": float(np.mean(mae)) if mae else float("inf")}
        if agree and n_cls > 1:
            row["top1_agreement"] = float(np.mean(agree))
        per_output.append(row)
    return per_output


def run_all(compiled, samples):
    return [[np.asarray(o) for o in compiled.run(s)] for s in samples]


def check_accuracy(ref_outputs, cand_outputs, policy):
    per_output = compare_outputs(ref_outputs, cand_outputs)
    checks = []
    for row in per_output:
        k = row["output"]
        checks.append(_check("output{} cosine".format(k), row["min_cosine"], ">=", policy.min_cosine))
        if policy.max_abs_err is not None:
            checks.append(_check("output{} max_abs_err".format(k), row["max_abs_err"], "<=", policy.max_abs_err))
        if policy.min_top1 is not None and "top1_agreement" in row:
            checks.append(_check("output{} top1_agreement".format(k), row["top1_agreement"], ">=", policy.min_top1))
    return per_output, checks


def check_timing(stats, latencies, policy):
    checks = []
    if policy.budget_ms is not None:
        value = float(np.percentile(latencies, policy.percentile))
        checks.append(_check("p{} latency_ms".format(policy.percentile), value, "<=", policy.budget_ms))
        if policy.max_miss_rate is not None:
            checks.append(_check("deadline_miss_rate", stats["deadline_miss_rate"], "<=", policy.max_miss_rate))
    return checks


def _check(name, value, op, limit):
    ok = value >= limit if op == ">=" else value <= limit
    return {"check": name, "value": value, "op": op, "limit": limit, "passed": bool(ok)}


def verify(reference, candidate, samples, policy, runs=200, warmup=20, rate_hz=None, timing=True,
           ref_outputs=None):
    """Full verification. `reference` is usually the original model in FP32 on ort-cpu.

    ref_outputs can be passed in to avoid re-running the reference (the tuner does this).
    """
    if ref_outputs is None:
        ref_outputs = run_all(reference, samples)
    cand_outputs = run_all(candidate, samples)
    per_output, checks = check_accuracy(ref_outputs, cand_outputs, policy)
    report = {"policy": policy.to_dict(), "accuracy": per_output, "n_samples": len(samples)}
    accuracy_ok = all(c["passed"] for c in checks)
    # No point timing a model that gives wrong answers, unless asked to
    if timing and (accuracy_ok or timing == "always"):
        prof = profiler.profile(candidate, samples, runs=runs, warmup=warmup, rate_hz=rate_hz,
                                budget_ms=policy.budget_ms)
        report["timing"] = prof["stats"]
        report["latencies_ms"] = prof["latencies_ms"]
        report["environment"] = prof["environment"]
        checks += check_timing(prof["stats"], prof["latencies_ms"], policy)
    report["checks"] = checks
    report["accuracy_passed"] = accuracy_ok
    report["passed"] = all(c["passed"] for c in checks) and (not timing or "timing" in report)
    return report


def format_checks(checks):
    lines = []
    for c in checks:
        lines.append("  [{}] {:<26} {:>12.5g} {} {:g}".format(
            "PASS" if c["passed"] else "FAIL", c["check"], c["value"], c["op"], c["limit"]))
    return "\n".join(lines)
