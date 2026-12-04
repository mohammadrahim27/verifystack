"""Layer 4: the autotuner.

Tries different settings (precision, threads, ...) on each backend, and for
each one asks the verifier: same answers? fast enough at p99? Then picks the
candidate with the lowest p99 latency among those that pass.

Why p99 and not average? Because a drone's control loop has a deadline every
frame. A setting that is fast on average but sometimes very slow is worse
than one that is a bit slower but always on time.

Today the search simply tries every config (the spaces are small). The
CostModel hook is where a learned model will later predict which configs are
worth trying, so we can search much bigger spaces without timing everything.
"""
import json
import os
import time
import traceback

from verifystack import agent as agent_mod
from verifystack import verifier
from verifystack.backends import BackendUnavailable, config_key, get_backend


class CostModel(object):
    """Interface for a (future) learned cost model.

    predict() returns an estimated latency in ms (lower = try sooner), or None
    if it has no idea. update() is called with every real measurement so the
    model can learn from this device.
    """

    def predict(self, backend_name, config):
        return None

    def update(self, backend_name, config, stats):
        pass


def _reference(model_path, backends, cache_dir, samples):
    """The 'truth' to compare against: the original model in FP32 on ONNX Runtime CPU if possible."""
    for name in ["ort-cpu"] + list(backends):
        b = get_backend(name)
        if b.availability()[0]:
            return name, b.prepare(model_path, b.default_config(), calib_samples=samples, cache_dir=cache_dir)
    raise BackendUnavailable("no backend available to compute reference outputs")


def tune(model_path, backend_names, samples, calib_samples, policy, runs=200, warmup=20, rate_hz=None,
         diagnoser=None, apply_fixes=True, max_trials=None, cost_model=None, cache_dir=".verifystack_cache",
         log=print):
    cost_model = cost_model or CostModel()
    diagnoser = diagnoser or agent_mod.RuleBasedDiagnoser()
    summary = agent_mod.model_summary(model_path)

    ref_name, ref = _reference(model_path, backend_names, cache_dir, samples)
    ref_outputs = verifier.run_all(ref, samples)
    log("reference: {} fp32 on {} samples".format(ref_name, len(samples)))

    queue, seen = [], set()

    def enqueue(bname, cfg, origin):
        k = bname + "|" + config_key(cfg)
        if k not in seen:
            seen.add(k)
            queue.append((bname, cfg, origin))

    for bname in backend_names:
        b = get_backend(bname)
        ok, why = b.availability()
        if not ok:
            log("skip backend {}: {}".format(bname, why))
            continue
        space = b.config_space()
        space.sort(key=lambda c: (cost_model.predict(bname, c) is None, cost_model.predict(bname, c) or 0))
        for cfg in space:
            enqueue(bname, cfg, "search")

    trials = []
    failed_numerics = {}  # accuracy signature -> config_key of the trial that failed accuracy
    i = 0
    while i < len(queue) and (max_trials is None or len(trials) < max_trials):
        bname, cfg, origin = queue[i]
        i += 1
        trial = {"backend": bname, "config": cfg, "config_key": config_key(cfg), "origin": origin}
        log("[{}/{}] {} {} ...".format(i, len(queue), bname, config_key(cfg)))
        sig = _accuracy_signature(bname, cfg)
        if sig in failed_numerics:
            # Same precision/quantization as a config that already gave wrong answers:
            # only speed settings differ, so the outputs would be identical. Skip it.
            trial["status"] = "skipped"
            trial["note"] = "same numerics as failed [{}]".format(failed_numerics[sig])
            log("    -> skipped ({})".format(trial["note"]))
            trials.append(trial)
            continue
        t0 = time.time()
        compiled = None
        try:
            compiled = get_backend(bname).prepare(model_path, cfg, calib_samples=calib_samples, cache_dir=cache_dir)
            rep = verifier.verify(ref, compiled, samples, policy, runs=runs, warmup=warmup, rate_hz=rate_hz,
                                  ref_outputs=ref_outputs)
            trial["verify"] = {k: v for k, v in rep.items() if k != "latencies_ms"}
            if rep["passed"]:
                trial["status"] = "passed"
            elif not rep["accuracy_passed"]:
                trial["status"] = "failed_accuracy"
            else:
                trial["status"] = "failed_timing"
            if "timing" in rep:
                trial["p50_ms"] = rep["timing"]["p50_ms"]
                trial["p99_ms"] = rep["timing"]["p99_ms"]
                trial["max_ms"] = rep["timing"]["max_ms"]
                cost_model.update(bname, cfg, rep["timing"])
        except Exception as e:
            trial["status"] = "failed_build"
            trial["error"] = "{}: {}".format(type(e).__name__, e)
            trial["traceback"] = traceback.format_exc(limit=3)
        finally:
            if compiled is not None:
                compiled.close()
        trial["seconds"] = round(time.time() - t0, 2)
        log("    -> {}{}".format(trial["status"], "  p99 {:.2f} ms".format(trial["p99_ms"]) if "p99_ms" in trial
                                 else ("  " + trial.get("error", "")[:200] if "error" in trial else "")))

        if trial["status"] == "failed_accuracy":
            failed_numerics[sig] = trial["config_key"]
        if trial["status"] != "passed":
            stage = {"failed_build": "build", "failed_accuracy": "accuracy", "failed_timing": "timing"}[trial["status"]]
            failure = {"backend": bname, "config": cfg, "stage": stage, "error": trial.get("error"),
                       "verify_report": trial.get("verify"), "model_summary": summary}
            try:
                proposals = diagnoser.diagnose(failure)
            except NotImplementedError:
                proposals = []
            trial["diagnosis"] = [p.to_dict() for p in proposals]
            # Fixes are tried one level deep (we don't fix the fixes), and every fix
            # goes through the same verifier as everything else.
            if apply_fixes and origin == "search":
                for p in proposals:
                    if p.config_patch:
                        enqueue(bname, _apply_patch(cfg, p.config_patch), "fix: " + p.reason.split(".")[0])
        trials.append(trial)

    passed = [t for t in trials if t["status"] == "passed"]
    best = min(passed, key=lambda t: t["p99_ms"]) if passed else None
    accurate = [t for t in trials if "p99_ms" in t and t["verify"]["accuracy_passed"]]
    fastest_accurate = min(accurate, key=lambda t: t["p99_ms"]) if accurate else None
    return {"model": os.path.abspath(model_path), "reference": ref_name, "policy": policy.to_dict(),
            "n_samples": len(samples), "trials": trials, "best": best,
            "fastest_accurate": fastest_accurate}


def _accuracy_signature(bname, cfg):
    keys = get_backend(bname).accuracy_keys
    return bname + "|" + repr([(k, cfg.get(k)) for k in keys])


def _apply_patch(cfg, patch):
    new = dict(cfg)
    new.update(patch)
    if new.get("precision") != "int8":
        new.pop("exclude_nodes", None)  # only meaningful for INT8
    return new


def format_diagnoses(result):
    """Unique diagnosis messages, each with the configs it applied to."""
    seen = {}
    for t in result["trials"]:
        for d in t.get("diagnosis", []):
            seen.setdefault(d["reason"], []).append(t["backend"] + " " + t["config_key"])
    lines = []
    for reason, where in seen.items():
        lines.append("- {}\n    (seen on {} config{}, e.g. {})".format(reason, len(where), "s" if len(where) > 1 else "",
                                                                         where[0]))
    return "\n".join(lines)


def format_table(result):
    rows = ["{:<9} {:<44} {:<16} {:>9} {:>9} {:>9} {:>8}".format(
        "backend", "config", "status", "p50 ms", "p99 ms", "max ms", "cosine")]
    for t in result["trials"]:
        cos = ""
        if t.get("verify"):
            cos = "{:.5f}".format(min(o["min_cosine"] for o in t["verify"]["accuracy"]))
        f = lambda k: "{:.2f}".format(t[k]) if k in t else "-"
        rows.append("{:<9} {:<44} {:<16} {:>9} {:>9} {:>9} {:>8}".format(
            t["backend"], t["config_key"][:44], t["status"], f("p50_ms"), f("p99_ms"), f("max_ms"), cos))
    return "\n".join(rows)


def save(result, out_dir):
    if not os.path.isdir(out_dir):
        os.makedirs(out_dir)
    with open(os.path.join(out_dir, "tune_results.json"), "w") as f:
        json.dump(result, f, indent=2, default=str)
    if result["best"]:
        with open(os.path.join(out_dir, "best_config.json"), "w") as f:
            json.dump({"backend": result["best"]["backend"], "config": result["best"]["config"],
                       "p99_ms": result["best"]["p99_ms"]}, f, indent=2)
