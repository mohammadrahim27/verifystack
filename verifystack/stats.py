"""Latency statistics.

For a drone or robot the *average* latency is not what matters most. What
matters is the slow outliers: if the model usually takes 10 ms but sometimes
takes 40 ms, the flight controller gets a late answer exactly when it may
need it. So we report percentiles (p99 = 99% of runs were at least this fast),
the worst case, and "jitter" (how much the timing wanders).
"""
import numpy as np


def latency_stats(latencies_ms, budget_ms=None):
    """Summarize a list of latencies (milliseconds) into a dict."""
    a = np.asarray(latencies_ms, dtype=np.float64)
    if a.size == 0:
        raise ValueError("no latency samples")
    p = np.percentile(a, [50, 90, 99, 99.9])
    out = {
        "count": int(a.size),
        "mean_ms": float(a.mean()),
        "std_ms": float(a.std()),
        "min_ms": float(a.min()),
        "p50_ms": float(p[0]),
        "p90_ms": float(p[1]),
        "p99_ms": float(p[2]),
        "p999_ms": float(p[3]),
        "max_ms": float(a.max()),
        # jitter: how far the slow tail sits above the typical run
        "jitter_p99_minus_p50_ms": float(p[2] - p[0]),
    }
    if budget_ms is not None:
        misses = int((a > budget_ms).sum())
        out["budget_ms"] = float(budget_ms)
        out["deadline_misses"] = misses
        out["deadline_miss_rate"] = misses / float(a.size)
    return out


def format_stats(s):
    line = ("p50 {p50_ms:.2f} ms | p99 {p99_ms:.2f} ms | max {max_ms:.2f} ms | "
            "mean {mean_ms:.2f} ± {std_ms:.2f} ms | jitter(p99-p50) {jitter_p99_minus_p50_ms:.2f} ms"
            ).format(**s)
    if "budget_ms" in s:
        line += " | misses {}/{} over {:.1f} ms".format(s["deadline_misses"], s["count"], s["budget_ms"])
    return line
