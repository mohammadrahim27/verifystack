"""Command line interface.  Run `verifystack --help` or `python3 -m verifystack --help`."""
import argparse
import json
import os
import sys

from verifystack import __version__, profiler, tuner, verifier
from verifystack.backends import BACKENDS, config_key, get_backend
from verifystack.data import load_samples, parse_shape_overrides, read_input_specs
from verifystack.stats import format_stats


def _parse_config(text, backend):
    """--config 'precision=fp16,threads=2' -> dict merged over the backend default."""
    cfg = backend.default_config()
    if not text:
        return cfg
    if text.strip().startswith("{") or os.path.exists(text):
        data = json.loads(open(text).read() if os.path.exists(text) else text)
        cfg.update(data.get("config", data))
        return cfg
    for part in text.split(","):
        k, _, v = part.partition("=")
        v = v.strip()
        if v.lower() in ("true", "false"):
            v = v.lower() == "true"
        else:
            try:
                v = int(v)
            except ValueError:
                pass
        cfg[k.strip()] = v
    return cfg


def _samples(args, n):
    specs = read_input_specs(args.model, parse_shape_overrides(args.input_shape))
    return load_samples(args.model, specs, n, inputs=args.inputs, images=args.images, seed=args.seed)


def _write(path, obj):
    if path:
        d = os.path.dirname(os.path.abspath(path))
        if not os.path.isdir(d):
            os.makedirs(d)
        with open(path, "w") as f:
            json.dump(obj, f, indent=2, default=str)
        print("report written to", path)


def cmd_backends(args):
    print("{:<10} {:<10} {}".format("backend", "status", "details"))
    for b in BACKENDS:
        ok, why = b.availability()
        print("{:<10} {:<10} {}{}".format(b.name, "ready" if ok else "missing", b.description,
                                          "" if ok else "\n{:<21} -> {}".format("", why)))


def cmd_make_model(args):
    from verifystack.models import make_mobilenet_v2
    path = make_mobilenet_v2(args.out, resolution=args.resolution)
    print("wrote", path, "(MobileNetV2 structure, random weights)")


def cmd_fetch_model(args):
    from verifystack.models import fetch_model
    print("wrote", fetch_model(args.name, args.out))


def cmd_profile(args):
    backend = get_backend(args.backend)
    cfg = _parse_config(args.config, backend)
    samples = _samples(args, max(args.samples, 1))
    print("profiling {} on {} [{}]".format(args.model, backend.name, config_key(cfg)))
    compiled = backend.prepare(args.model, cfg, calib_samples=samples, cache_dir=args.cache_dir)
    rep = profiler.profile(compiled, samples, runs=args.runs, warmup=args.warmup, rate_hz=args.rate_hz,
                           budget_ms=args.budget_ms, layers=args.layers)
    rep.update({"model": args.model, "backend": backend.name, "config": cfg})
    print(format_stats(rep["stats"]))
    if rep.get("layers"):
        total = sum(r["mean_ms"] for r in rep["layers"])
        print("\nslowest layers (mean per inference, {:.2f} ms total in layers):".format(total))
        for r in rep["layers"][:args.top]:
            print("  {:>8.3f} ms  {:>5.1f}%  {:<18} {}".format(r["mean_ms"], 100 * r["mean_ms"] / total if total else 0,
                                                             r["op"], r["layer"]))
    elif args.layers:
        print("(this backend can't report per-layer times)")
    _write(args.out, rep)


def _policy(args):
    return verifier.Policy(min_cosine=args.min_cosine, max_abs_err=args.max_abs_err,
                           min_top1=None if args.no_top1 else args.min_top1,
                           budget_ms=args.budget_ms, percentile=args.percentile, max_miss_rate=args.max_miss_rate)


def cmd_verify(args):
    backend = get_backend(args.backend)
    cfg = _parse_config(args.config, backend)
    samples = _samples(args, args.samples)
    ref_name = args.reference
    if ref_name == "auto":  # ONNX Runtime CPU if installed, else the same backend in its default FP32 mode
        ref_name = "ort-cpu" if get_backend("ort-cpu").availability()[0] else backend.name
    args.reference = ref_name
    ref_backend = get_backend(ref_name)
    ref = ref_backend.prepare(args.model, ref_backend.default_config(), calib_samples=samples,
                              cache_dir=args.cache_dir)
    cand = backend.prepare(args.model, cfg, calib_samples=samples, cache_dir=args.cache_dir)
    print("verifying {} [{}] against {} fp32 on {} samples".format(backend.name, config_key(cfg),
                                                                  args.reference, len(samples)))
    rep = verifier.verify(ref, cand, samples, _policy(args), runs=args.runs, warmup=args.warmup,
                          rate_hz=args.rate_hz, timing="always")
    if "timing" in rep:
        print(format_stats(rep["timing"]))
    print(verifier.format_checks(rep["checks"]))
    print("RESULT:", "PASS" if rep["passed"] else "FAIL")
    rep.update({"model": args.model, "backend": backend.name, "config": cfg})
    _write(args.out, rep)
    sys.exit(0 if rep["passed"] else 1)


def cmd_tune(args):
    names = args.backends.split(",") if args.backends else [b.name for b in BACKENDS if b.availability()[0]]
    samples = _samples(args, args.samples)
    calib = samples
    res = tuner.tune(args.model, names, samples, calib, _policy(args), runs=args.runs, warmup=args.warmup,
                     rate_hz=args.rate_hz, apply_fixes=not args.no_fixes, max_trials=args.max_trials,
                     cache_dir=args.cache_dir)
    print()
    print(tuner.format_table(res))
    print()
    diag = tuner.format_diagnoses(res)
    if diag:
        print("What the diagnoser noticed (layer 5, rule-based for now):")
        print(diag)
    if res["best"]:
        b = res["best"]
        print("\nBEST: {} [{}]  p50 {:.2f} ms  p99 {:.2f} ms  max {:.2f} ms".format(
            b["backend"], b["config_key"], b["p50_ms"], b["p99_ms"], b["max_ms"]))
    else:
        print("\nNo candidate passed every check.")
        if res["fastest_accurate"]:
            f = res["fastest_accurate"]
            print("Fastest with correct outputs: {} [{}] p99 {:.2f} ms (over the {} ms budget)".format(
                f["backend"], f["config_key"], f["p99_ms"], args.budget_ms))
    tuner.save(res, args.out_dir)
    print("results in", args.out_dir)


def cmd_demo(args):
    """make a model -> list backends -> profile -> tune. Everything on this machine."""
    model = os.path.join(args.out_dir, "mobilenetv2_random.onnx")
    if not os.path.exists(model):
        from verifystack.models import make_mobilenet_v2
        make_mobilenet_v2(model)
        print("made demo model", model)
    common = ["--samples", "16", "--runs", str(args.runs), "--cache-dir", args.cache_dir]
    print("\n=== 1. which engines can run here? ===")
    main(["backends"])
    print("\n=== 2. profile the original model (FP32, ONNX Runtime CPU) ===")
    main(["profile", model, "--layers", "--top", "8", "--out", os.path.join(args.out_dir, "profile.json")] + common)
    print("\n=== 3. search settings, verify each, pick the best p99 ===")
    budget = ["--budget-ms", str(args.budget_ms)] if args.budget_ms else []
    main(["tune", model, "--out-dir", args.out_dir, "--backends", args.backends] + budget + common)


def cmd_overload(args):
    from verifystack import runtime
    path = args.jobs
    if args.demo:
        path = runtime.make_demo(args.demo_dir, args.backend, args.cache_dir)
        print("wrote", path, "(edit it and run `verifystack overload {}`)".format(path))
    if not path:
        sys.exit("give a jobs file, or use --demo")
    with open(path) as f:
        spec = json.load(f)
    jobs = runtime.load_jobs(spec, os.path.dirname(os.path.abspath(path)), args.cache_dir)
    policy = verifier.Policy(min_cosine=args.min_cosine, min_top1=None)
    modes = [m for m in runtime.MODES if m in args.modes.split(",")]
    if not modes:
        sys.exit("--modes must name at least one of " + ", ".join(runtime.MODES))
    rep = runtime.overload(jobs, args.seconds, modes, args.margin, args.max_miss_rate, policy, args.cache_dir)
    print(runtime.format_overload(rep))
    _write(args.out, rep)
    sys.exit(0 if rep["passed"] else 1)


def cmd_kernels(args):
    import numpy as np
    from verifystack import native
    frame = np.random.RandomState(0).randint(0, 256, (args.height, args.width, 3)).astype(np.uint8)
    out = native.preprocess(frame)
    ref = native.preprocess(frame, reference=True)
    same = np.array_equal(out, ref)
    print("camera frame {}x{} -> model input, {}".format(args.width, args.height, native.preprocess_impl()))
    for name, kw in (("this chip's version", {}), ("plain C++", {"reference": True})):
        t = []
        for _ in range(300):
            a = profiler._clock()
            native.preprocess(frame, out=out, **kw)
            t.append((profiler._clock() - a) * 1000)
        print("  {:<20} p50 {:.3f} ms  p99 {:.3f} ms".format(name, *np.percentile(t, [50, 99])))
    print("RESULT:", "PASS (identical output)" if same else "FAIL (outputs differ)")
    sys.exit(0 if same else 1)


def _add_common(p, model=True):
    if model:
        p.add_argument("model", help="path to an .onnx model")
    p.add_argument("--input-shape", action="append", metavar="NAME:1x3x224x224",
                   help="fix the shape of a dynamic input (can repeat)")
    p.add_argument("--inputs", help=".npz file with one array per input name, shaped (N, *input_shape)")
    p.add_argument("--images", help="folder of .jpg/.png images (needs pillow) for one NCHW image input")
    p.add_argument("--samples", type=int, default=32, help="how many inputs to verify/calibrate with")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--runs", type=int, default=300, help="timed inferences")
    p.add_argument("--warmup", type=int, default=30, help="untimed inferences first")
    p.add_argument("--rate-hz", type=float, help="run at a fixed frame rate (e.g. 30) instead of back to back")
    p.add_argument("--budget-ms", type=float, help="timing budget per inference, e.g. 33 for 30 fps")
    p.add_argument("--cache-dir", default=".verifystack_cache")


def _add_policy(p):
    p.add_argument("--min-cosine", type=float, default=0.99, help="min cosine similarity vs. the original")
    p.add_argument("--max-abs-err", type=float, help="max absolute difference in any output value")
    p.add_argument("--min-top1", type=float, default=0.95, help="min top-1 agreement for classifier outputs")
    p.add_argument("--no-top1", action="store_true",
                   help="skip the top-1 check (use for detectors like YOLO, where argmax means nothing)")
    p.add_argument("--percentile", type=float, default=99, help="which latency percentile must meet the budget")
    p.add_argument("--max-miss-rate", type=float, help="max fraction of runs allowed over the budget")


def build_parser():
    ap = argparse.ArgumentParser(prog="verifystack", description="Fast, verified, predictable ML on edge chips.")
    ap.add_argument("--version", action="version", version=__version__)
    sub = ap.add_subparsers(dest="cmd")

    p = sub.add_parser("backends", help="list engines/chips and whether they work on this machine")
    p.set_defaults(fn=cmd_backends)

    p = sub.add_parser("make-model", help="build a MobileNetV2-shaped demo model (random weights, offline)")
    p.add_argument("--out", default="models/mobilenetv2_random.onnx")
    p.add_argument("--resolution", type=int, default=224)
    p.set_defaults(fn=cmd_make_model)

    p = sub.add_parser("fetch-model", help="download a trained model from the ONNX Model Zoo")
    p.add_argument("name", choices=["mobilenetv2", "resnet18", "squeezenet"])
    p.add_argument("--out", default="models/model.onnx")
    p.set_defaults(fn=cmd_fetch_model)

    p = sub.add_parser("profile", help="layer 1: measure latency (p50/p99/max/jitter) and per-layer time")
    _add_common(p)
    p.add_argument("--backend", default="ort-cpu")
    p.add_argument("--config", help="e.g. 'precision=fp16' or a best_config.json file")
    p.add_argument("--layers", action="store_true", help="also time each layer")
    p.add_argument("--top", type=int, default=15, help="how many slow layers to print")
    p.add_argument("--out", help="write the JSON report here")
    p.set_defaults(fn=cmd_profile)

    p = sub.add_parser("verify", help="layer 2: check outputs match the original and timing meets the budget")
    _add_common(p)
    _add_policy(p)
    p.add_argument("--backend", default="ort-cpu")
    p.add_argument("--config", help="e.g. 'precision=int8,threads=2' or a best_config.json file")
    p.add_argument("--reference", default="auto",
                   help="backend that runs the original FP32 model (default: ort-cpu if installed)")
    p.add_argument("--out", help="write the JSON report here")
    p.set_defaults(fn=cmd_verify)

    p = sub.add_parser("tune", help="layer 4: search settings and pick the best verified p99")
    _add_common(p)
    _add_policy(p)
    p.add_argument("--backends", help="comma list, default: every backend that is ready here")
    p.add_argument("--max-trials", type=int)
    p.add_argument("--no-fixes", action="store_true", help="don't try the diagnoser's proposed fixes")
    p.add_argument("--out-dir", default="verifystack_out")
    p.set_defaults(fn=cmd_tune)

    p = sub.add_parser("overload", help="layer 6: run several jobs at once and see which ones miss deadlines")
    p.add_argument("jobs", nargs="?", help="jobs file, see docs/RUNTIME.md")
    p.add_argument("--demo", action="store_true", help="make a jobs file that overloads this machine, and run it")
    p.add_argument("--demo-dir", default="verifystack_demo/overload")
    p.add_argument("--backend", help="backend for --demo (default: tensorrt if it works here, else ort-cpu)")
    p.add_argument("--seconds", type=float, default=20, help="length of each mode")
    p.add_argument("--modes", default="threads,fifo,deadline")
    p.add_argument("--margin", type=int, default=10, help="safety margin on model costs, in percent")
    p.add_argument("--max-miss-rate", type=float, default=0.01, help="allowed for critical jobs")
    p.add_argument("--min-cosine", type=float, default=0.99)
    p.add_argument("--cache-dir", default=".verifystack_cache")
    p.add_argument("--out", help="write the JSON report here")
    p.set_defaults(fn=cmd_overload)

    p = sub.add_parser("kernels", help="check and time the native camera kernel on this chip")
    p.add_argument("--width", type=int, default=640)
    p.add_argument("--height", type=int, default=480)
    p.set_defaults(fn=cmd_kernels)

    p = sub.add_parser("demo", help="run the whole pipeline on a demo model on this machine")
    p.add_argument("--out-dir", default="verifystack_demo")
    p.add_argument("--backends", default="ort-cpu")
    p.add_argument("--budget-ms", type=float)
    p.add_argument("--runs", type=int, default=200)
    p.add_argument("--cache-dir", default=".verifystack_cache")
    p.set_defaults(fn=cmd_demo)
    return ap


def main(argv=None):
    ap = build_parser()
    args = ap.parse_args(argv)
    if not getattr(args, "fn", None):
        ap.print_help()
        return
    args.fn(args)


if __name__ == "__main__":
    main()
