"""Layer 1: the tracer / profiler.

Runs a compiled model many times on the device and records how long each run
took, end to end (input copy -> compute -> output copy). Then reports the
percentiles and worst case, plus which layers are slowest.

Tips for trustworthy numbers on a Jetson:
  sudo nvpmodel -m 0     # max power mode
  sudo jetson_clocks     # lock clocks at max so timing doesn't drift
Otherwise the chip changes its clock speed while you measure, which shows up
as jitter that isn't the model's fault.
"""
import os
import platform
import sys
import time

from verifystack.stats import latency_stats

_clock = time.perf_counter


def environment_info():
    """Where were these numbers measured? Saved in every report."""
    info = {"python": sys.version.split()[0], "machine": platform.machine(),
            "system": platform.system(), "processor": platform.processor() or platform.machine()}
    try:
        import numpy
        info["numpy"] = numpy.__version__
    except ImportError:
        pass
    for mod in ("onnxruntime", "tensorrt"):
        try:
            info[mod] = __import__(mod).__version__
        except Exception:
            pass
    if os.path.exists("/etc/nv_tegra_release"):  # this is a Jetson
        with open("/etc/nv_tegra_release") as f:
            info["jetson_l4t"] = f.readline().strip()
    try:
        with open("/proc/device-tree/model") as f:
            info["board"] = f.read().strip("\x00\n ")
    except (IOError, OSError):
        pass
    return info


def measure(compiled, samples, runs=200, warmup=20, rate_hz=None, budget_ms=None):
    """Time `runs` inferences after `warmup` untimed ones.

    rate_hz: if set, start one inference every 1/rate_hz seconds, like a camera
    delivering frames at 30 Hz. Back-to-back runs (the default) keep caches
    hot and the clocks up, which can hide real-world jitter.
    """
    for i in range(warmup):
        compiled.run(samples[i % len(samples)])
    period = 1.0 / rate_hz if rate_hz else 0.0
    lat = []
    next_start = _clock()
    for i in range(runs):
        if period:
            now = _clock()
            if next_start > now:
                time.sleep(next_start - now)
            next_start += period
        t0 = _clock()
        compiled.run(samples[i % len(samples)])
        lat.append((_clock() - t0) * 1000.0)
    return lat


def profile(compiled, samples, runs=200, warmup=20, rate_hz=None, budget_ms=None, layers=False, layer_runs=50):
    lat = measure(compiled, samples, runs=runs, warmup=warmup, rate_hz=rate_hz)
    report = {"stats": latency_stats(lat, budget_ms), "latencies_ms": [round(x, 4) for x in lat],
              "runs": runs, "warmup": warmup, "rate_hz": rate_hz, "environment": environment_info()}
    if layers:
        report["layers"] = compiled.layer_profile(samples, runs=layer_runs)
    return report
