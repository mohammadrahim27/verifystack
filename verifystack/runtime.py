"""Layer 6: several AI jobs on one chip, with the critical ones on time.

A job is a model that must run on every new camera frame, before a deadline.
The overload test runs the same jobs three ways and compares them:

  threads   every job in its own thread, all using the chip at once. This is
            what you get when each model is its own program.
  fifo      one job at a time, oldest waiting frame first.
  deadline  one job at a time, chosen by the scheduler in native/sched.

All three keep only the newest frame of each job, so none is handicapped by
working through a backlog. A frame that never got processed counts as a miss.
"""
import gc
import glob
import json
import os
import threading
import time

import numpy as np

from verifystack import native, profiler, verifier
from verifystack.backends import config_key, get_backend
from verifystack.data import load_samples, read_input_specs

MODES = ("threads", "fifo", "deadline")


def _now():
    return int(time.perf_counter() * 1e9)


class Version(object):
    """One way to run a job: a model on a backend with a config."""

    def __init__(self, model, backend, config, compiled, samples, frames):
        self.model, self.backend, self.config = model, backend, config
        self.compiled, self.samples, self.frames = compiled, samples, frames
        self.input_name = list(samples[0])[0]
        self.buffer = np.empty(samples[0][self.input_name].shape, np.float32) if frames else None
        self.cost_ns = None
        self.accuracy = None

    @property
    def label(self):
        return "{} {} [{}]".format(os.path.basename(self.model), self.backend, config_key(self.config))

    def run(self, k):
        if self.frames:
            native.preprocess(self.frames[k % len(self.frames)], out=self.buffer)
            return self.compiled.run({self.input_name: self.buffer})
        return self.compiled.run(self.samples[k % len(self.samples)])


class Job(object):
    def __init__(self, name, critical, rate_hz, deadline_ms, versions):
        self.name, self.critical, self.versions = name, critical, versions
        self.period_ns = int(1e9 / rate_hz)
        self.deadline_ns = int(deadline_ms * 1e6)


def load_jobs(spec, base_dir=".", cache_dir=".verifystack_cache", n_samples=8, log=print):
    """Build every model version in a jobs file (see docs/RUNTIME.md for the format)."""
    jobs, names = [], set()
    for j in spec["jobs"]:
        if j["name"] in names:
            raise ValueError("two jobs are called {!r}".format(j["name"]))
        names.add(j["name"])
        versions = []
        for v in j["versions"]:
            model = os.path.join(base_dir, v.get("model", j.get("model", "")))
            backend = get_backend(v["backend"])
            cfg = backend.default_config()
            cfg.update(v.get("config", {}))
            specs = read_input_specs(model)
            samples = load_samples(model, specs, n_samples, images=j.get("images"))
            frames = None
            if j.get("camera"):
                s = specs[0]
                if len(specs) != 1 or len(s.shape) != 4 or s.shape[:2] != [1, 3] or s.dtype != np.float32:
                    raise ValueError("{}: camera needs one float32 input shaped 1x3xHxW".format(j["name"]))
                rng = np.random.RandomState(0)
                frames = [rng.randint(0, 256, (s.shape[2], s.shape[3], 3)).astype(np.uint8) for _ in range(4)]
            log("building {}: {} {}".format(j["name"], os.path.basename(model), v["backend"]))
            compiled = backend.prepare(model, cfg, calib_samples=samples, cache_dir=cache_dir)
            versions.append(Version(model, backend.name, cfg, compiled, samples, frames))
        if not versions:
            raise ValueError("{} has no versions".format(j["name"]))
        rate = float(j["rate_hz"])
        jobs.append(Job(j["name"], bool(j.get("critical")), rate, float(j.get("deadline_ms", 1000.0 / rate)), versions))
    if not jobs:
        raise ValueError("no jobs")
    return jobs


def measure_costs(jobs, runs=30):
    """Time every version alone, as the scheduler's first estimate (it keeps measuring later)."""
    for job in jobs:
        for v in job.versions:
            for k in range(5):
                v.run(k)
            t = []
            for k in range(runs):
                a = _now()
                v.run(k)
                t.append(_now() - a)
            v.cost_ns = int(np.percentile(t, 98))


def verify_versions(jobs, policy, cache_dir=".verifystack_cache"):
    """Do optimized versions still give the original model's answers?

    A version that is a *different* model (say, a smaller one) cannot be compared this
    way. It is marked so, and needs its own accuracy number from labelled data.
    """
    ref_backend = get_backend("ort-cpu")
    have_ref = ref_backend.availability()[0]
    for job in jobs:
        base, ref = job.versions[0].model, None
        for v in job.versions:
            if v.model != base:
                v.accuracy = {"status": "different model", "passed": None}
                continue
            if not have_ref:
                v.accuracy = {"status": "no reference (install onnxruntime)", "passed": None}
                continue
            if ref is None:
                c = ref_backend.prepare(base, ref_backend.default_config(), cache_dir=cache_dir)
                ref = verifier.run_all(c, v.samples)
            rows, checks = verifier.check_accuracy(ref, verifier.run_all(v.compiled, v.samples), policy)
            ok = all(c["passed"] for c in checks)
            v.accuracy = {"status": "matches original" if ok else "WRONG ANSWERS", "passed": ok,
                          "min_cosine": min(r["min_cosine"] for r in rows)}


class _Log(object):
    """What happened to each frame of each job."""

    def __init__(self, jobs, start):
        self.start = start
        self.done = [{} for _ in jobs]  # frame number -> (end_ns, version)

    def finished(self, job, frame, version, end):
        self.done[job][frame] = (end, version)


def _sleep_until(t):
    d = t - _now()
    if d > 0:
        time.sleep(d / 1e9)


def _run_threads(jobs, log, end):
    errors = []

    def worker(i, job):
        v = job.versions[0]
        try:
            with v.compiled.in_thread():
                last = -1
                while True:
                    now = _now()
                    if now >= end:
                        return
                    k = (now - log.start) // job.period_ns
                    if now < log.start or k == last:
                        _sleep_until(min(end, log.start + (last + 1) * job.period_ns))
                        continue
                    last = k
                    v.run(k)
                    log.finished(i, k, 0, _now())
        except Exception as e:
            errors.append(e)

    ts = [threading.Thread(target=worker, args=(i, j)) for i, j in enumerate(jobs)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    if errors:
        raise errors[0]


def _run_one_at_a_time(jobs, log, end, choose, release, complete):
    """Shared loop for fifo and deadline: hand over new frames, ask what to run, run it."""
    seen = [-1] * len(jobs)
    _sleep_until(log.start)
    while True:
        now = _now()
        if now >= end:
            return
        for i, job in enumerate(jobs):
            k = (now - log.start) // job.period_ns
            if k > seen[i]:
                seen[i] = k
                release(i, log.start + k * job.period_ns)
        task, version, released, wait = choose(now)
        if task is None:
            arrival = min(log.start + (seen[i] + 1) * j.period_ns for i, j in enumerate(jobs))
            _sleep_until(min(wait, arrival, end))
            continue
        k = (released - log.start) // jobs[task].period_ns
        t0 = _now()
        jobs[task].versions[version].run(k)
        t1 = _now()
        complete(task, version, t0, t1)
        log.finished(task, k, version, t1)


def _run_fifo(jobs, log, end):
    pending = {}

    def choose(now):
        if not pending:
            return None, None, None, end
        i = min(pending, key=pending.get)
        return i, 0, pending.pop(i), None

    _run_one_at_a_time(jobs, log, end, choose, pending.__setitem__, lambda *a: None)


def _run_deadline(jobs, log, end, margin_pct):
    s = native.Scheduler(margin_pct)
    try:
        for j in jobs:
            s.add_task(j.critical, j.period_ns, j.deadline_ns, [v.cost_ns for v in j.versions])
        _run_one_at_a_time(jobs, log, end, s.next, s.release, s.complete)
    finally:
        s.close()


def summarize(job, done, start, end):
    """Every frame whose deadline falls inside the test is either on time or a miss."""
    n = max(0, (end - start - job.deadline_ns) // job.period_ns + 1)
    latency, misses, streak, worst_streak = [], 0, 0, 0
    versions = [0] * len(job.versions)
    for k in range(n):
        released = start + k * job.period_ns
        ok = False
        if k in done:
            t, v = done[k]
            latency.append((t - released) / 1e6)
            versions[v] += 1
            ok = t <= released + job.deadline_ns
        streak = 0 if ok else streak + 1
        misses += not ok
        worst_streak = max(worst_streak, streak)
    out = {"name": job.name, "critical": job.critical, "frames": int(n), "processed": len(latency),
           "missed": misses, "miss_rate": misses / float(n) if n else None, "longest_miss_streak": worst_streak,
           "deadline_ms": job.deadline_ns / 1e6, "runs_per_version": versions}
    if latency:
        out["p50_ms"], out["p99_ms"] = [float(x) for x in np.percentile(latency, [50, 99])]
        out["max_ms"] = max(latency)
    return out


class Telemetry(object):
    """Once a second: hottest sensor, GPU clock, and Jetson over-current events."""

    def __init__(self):
        self._stop = threading.Event()
        self.temps, self.clocks = [], []
        self._zones = glob.glob("/sys/class/thermal/thermal_zone*/temp")
        self._gpu = [p for p in glob.glob("/sys/class/devfreq/*/cur_freq") if "gpu" in p or "ga10b" in p or "gv11b" in p]
        self._oc = glob.glob("/sys/class/hwmon/hwmon*/oc*_event_cnt")

    @staticmethod
    def _read(paths):
        out = []
        for p in paths:
            try:
                with open(p) as f:
                    out.append(int(f.read()))
            except (OSError, ValueError):
                pass  # some Jetson sensors refuse to be read while their part is off
        return out

    def _loop(self):
        while not self._stop.is_set():
            t, c = self._read(self._zones), self._read(self._gpu)
            if t:
                self.temps.append(max(t) / 1000.0)
            if c:
                self.clocks.append(max(c) / 1e6)
            self._stop.wait(1.0)

    def __enter__(self):
        self._oc0 = sum(self._read(self._oc))
        self._t = threading.Thread(target=self._loop)
        self._t.start()
        return self

    def __exit__(self, *a):
        self._stop.set()
        self._t.join()

    def report(self):
        out = {}
        if self.temps:
            out.update(temp_start_c=self.temps[0], temp_max_c=max(self.temps))
        if self.clocks:
            out.update(gpu_mhz_min=min(self.clocks), gpu_mhz_max=max(self.clocks))
        if self._oc:
            out["over_current_events"] = sum(self._read(self._oc)) - self._oc0
        return out


def run_mode(jobs, mode, seconds, margin_pct=10):
    gc.collect()
    gc.disable()  # a garbage collection pause would look like a slow model
    try:
        with Telemetry() as tel:
            start = _now() + 50000000
            end = start + int(seconds * 1e9)
            log = _Log(jobs, start)
            if mode == "threads":
                _run_threads(jobs, log, end)
            elif mode == "fifo":
                _run_fifo(jobs, log, end)
            elif mode == "deadline":
                _run_deadline(jobs, log, end, margin_pct)
            else:
                raise ValueError("unknown mode {!r}".format(mode))
    finally:
        gc.enable()
    return {"mode": mode, "seconds": seconds, "jobs": [summarize(j, log.done[i], start, end) for i, j in enumerate(jobs)],
            "device": tel.report()}


def overload(jobs, seconds=20, modes=MODES, margin_pct=10, max_miss_rate=0.01, policy=None,
             cache_dir=".verifystack_cache", log=print):
    log("checking answers and measuring each model alone...")
    verify_versions(jobs, policy or verifier.Policy(), cache_dir)
    measure_costs(jobs)
    results = []
    for m in modes:
        log("running {} for {:g} s...".format(m, seconds))
        results.append(run_mode(jobs, m, seconds, margin_pct))
    for r in results:
        r["critical_on_time"] = all(j["miss_rate"] is not None and j["miss_rate"] <= max_miss_rate
                                    for j in r["jobs"] if j["critical"])
    load = sum(j.versions[0].cost_ns / float(j.period_ns) for j in jobs)
    wrong = [v.label for j in jobs for v in j.versions if v.accuracy["passed"] is False]
    final = results[-1]
    return {"load": load, "max_miss_rate": max_miss_rate, "margin_pct": margin_pct, "results": results,
            "wrong_answers": wrong, "passed": final["critical_on_time"] and not wrong,
            "versions": [{"job": j.name, "version": i, "label": v.label, "alone_p98_ms": v.cost_ns / 1e6,
                          "accuracy": v.accuracy} for j in jobs for i, v in enumerate(j.versions)],
            "environment": profiler.environment_info()}


def format_overload(rep):
    out = ["", "model versions (timed alone):"]
    for v in rep["versions"]:
        out.append("  {:<11} v{} {:>8.2f} ms  {:<18} {}".format(v["job"], v["version"], v["alone_p98_ms"],
                                                              v["accuracy"]["status"], v["label"]))
    out.append("work asked for at full quality: {:.0f}% of what the chip can do".format(100 * rep["load"]))
    out += ["", "{:<9} {:<11} {:<8} {:>7} {:>7} {:>8} {:>8} {:>8} {:>7}  {}".format(
        "mode", "job", "", "frames", "missed", "p50 ms", "p99 ms", "limit", "streak", "runs per version")]
    for r in rep["results"]:
        for j in r["jobs"]:
            f = lambda k: "{:.1f}".format(j[k]) if k in j else "-"
            out.append("{:<9} {:<11} {:<8} {:>7} {:>6.1f}% {:>8} {:>8} {:>8.1f} {:>7}  {}".format(
                r["mode"], j["name"], "CRITICAL" if j["critical"] else "normal", j["frames"],
                100 * (j["miss_rate"] or 0), f("p50_ms"), f("p99_ms"), j["deadline_ms"], j["longest_miss_streak"],
                " / ".join(str(n) for n in j["runs_per_version"])))
        d = r["device"]
        if d:
            out.append("          " + ", ".join("{} {:g}".format(k, v) for k, v in sorted(d.items())))
    out.append("")
    if rep["wrong_answers"]:
        out.append("wrong answers from: " + "; ".join(rep["wrong_answers"]))
    out.append("RESULT: {} (critical jobs may miss at most {:g}% in {} mode)".format(
        "PASS" if rep["passed"] else "FAIL", 100 * rep["max_miss_rate"], rep["results"][-1]["mode"]))
    return "\n".join(out)


def make_demo(out_dir, backend=None, cache_dir=".verifystack_cache"):
    """Three MobileNet-shaped jobs that ask for more than this machine has.

    The rates are set from the speeds measured here, so the demo overloads a laptop and
    a Jetson alike. It shows the scheduling, it is not a realistic drone workload.
    """
    from verifystack.models import make_mobilenet_v2
    if backend is None:
        backend = "tensorrt" if get_backend("tensorrt").availability()[0] else "ort-cpu"
    cfg = {"precision": "fp16"} if backend == "tensorrt" else {}
    files = {}
    if not os.path.isdir(out_dir):
        os.makedirs(out_dir)
    for size in (128, 192, 320):
        files[size] = "mobilenet_{}.onnx".format(size)
        if not os.path.exists(os.path.join(out_dir, files[size])):
            make_mobilenet_v2(os.path.join(out_dir, files[size]), resolution=size)
    ver = lambda size: {"model": files[size], "backend": backend, "config": cfg}
    spec = {"jobs": [
        {"name": "obstacles", "critical": True, "rate_hz": 1, "camera": True, "versions": [ver(128)]},
        {"name": "detector", "critical": False, "rate_hz": 1, "camera": True, "versions": [ver(320), ver(128)]},
        {"name": "mapping", "critical": False, "rate_hz": 1, "camera": True, "versions": [ver(192), ver(128)]}]}
    jobs = load_jobs(spec, out_dir, cache_dir)
    measure_costs(jobs)
    crit, det, mapping = [j.versions[0].cost_ns / 1e9 for j in jobs]
    for j, period in zip(spec["jobs"], (crit + 1.3 * det, det / 0.9, mapping / 0.5)):
        j["rate_hz"] = round(1 / period, 3)
        j["deadline_ms"] = round(1000 * period, 3)
    path = os.path.join(out_dir, "jobs.json")
    with open(path, "w") as f:
        json.dump(spec, f, indent=2)
    return path
