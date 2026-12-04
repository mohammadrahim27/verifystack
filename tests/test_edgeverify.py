import json
import os

import numpy as np
import pytest

from verifystack import profiler, tuner, verifier
from verifystack.backends import get_backend
from verifystack.cli import main
from verifystack.data import read_input_specs, synthetic_samples
from verifystack.stats import latency_stats


def test_stats_percentiles_and_misses():
    s = latency_stats(list(range(1, 101)), budget_ms=95)
    assert s["max_ms"] == 100 and s["min_ms"] == 1
    assert abs(s["p50_ms"] - 50.5) < 1e-9
    assert s["deadline_misses"] == 5


def test_specs_and_samples_repeatable(small_model):
    specs = read_input_specs(small_model)
    assert specs[0].shape == [1, 3, 96, 96]
    a = synthetic_samples(specs, 2, seed=1)
    b = synthetic_samples(specs, 2, seed=1)
    assert np.array_equal(a[1]["input"], b[1]["input"])


def test_verifier_passes_identical_and_fails_corrupted(small_model):
    specs = read_input_specs(small_model)
    samples = synthetic_samples(specs, 4)
    b = get_backend("ort-cpu")
    ref = b.prepare(small_model, b.default_config())

    class Broken(object):
        def run(self, s):
            return [o + np.random.RandomState(0).standard_normal(o.shape).astype(o.dtype) * 5 for o in ref.run(s)]

    pol = verifier.Policy(budget_ms=1e6)
    ok = verifier.verify(ref, ref, samples, pol, runs=10, warmup=1)
    assert ok["passed"] and ok["accuracy"][0]["min_cosine"] > 0.9999
    bad = verifier.verify(ref, Broken(), samples, pol, runs=10, warmup=1)
    assert not bad["passed"] and not bad["accuracy_passed"]
    tight = verifier.verify(ref, ref, samples, verifier.Policy(budget_ms=1e-6), runs=10, warmup=1)
    assert tight["accuracy_passed"] and not tight["passed"]


def test_layer_profile_ort(small_model):
    b = get_backend("ort-cpu")
    c = b.prepare(small_model, b.default_config())
    samples = synthetic_samples(read_input_specs(small_model), 2)
    rep = profiler.profile(c, samples, runs=5, warmup=1, layers=True, layer_runs=3)
    assert rep["layers"] and rep["layers"][0]["mean_ms"] >= rep["layers"][-1]["mean_ms"]


def test_tuner_picks_passing_config(small_model, tmp_path):
    samples = synthetic_samples(read_input_specs(small_model), 8)
    res = tuner.tune(small_model, ["ort-cpu"], samples, samples, verifier.Policy(), runs=10, warmup=2,
                     cache_dir=str(tmp_path / "c"), log=lambda *a: None)
    assert res["best"] is not None and res["best"]["status"] == "passed"
    statuses = set(t["status"] for t in res["trials"])
    assert "passed" in statuses
    tuner.save(res, str(tmp_path / "out"))
    best = json.load(open(str(tmp_path / "out" / "best_config.json")))
    assert best["backend"] == "ort-cpu"


def test_cli_profile_and_verify(small_model, tmp_path):
    out = str(tmp_path / "p.json")
    main(["profile", small_model, "--runs", "5", "--warmup", "1", "--samples", "2", "--out", out])
    assert json.load(open(out))["stats"]["count"] == 5
    with pytest.raises(SystemExit) as e:
        main(["verify", small_model, "--runs", "5", "--warmup", "1", "--samples", "2", "--budget-ms", "100000"])
    assert e.value.code == 0


def test_tensorrt_backend_plumbing_with_fake_trt(small_model, tmp_path):
    from tests import fake_trt
    fake_trt.install(fast_int8=True)
    try:
        b = get_backend("tensorrt")
        assert b.availability()[0]
        assert [c["precision"] for c in b.config_space()] == ["fp32", "fp16", "int8"]
        samples = synthetic_samples(read_input_specs(small_model), 3)
        ref = get_backend("ort-cpu").prepare(small_model, {"precision": "fp32"})
        for prec in ("fp16", "int8"):
            c = b.prepare(small_model, {"precision": prec}, calib_samples=samples, cache_dir=str(tmp_path))
            rep = verifier.verify(ref, c, samples, verifier.Policy(budget_ms=1e6), runs=5, warmup=1)
            assert rep["passed"], rep["checks"]
            layers = c.layer_profile(samples, runs=2)
            assert layers[0]["layer"] == "fake_layer_a"
    finally:
        fake_trt.uninstall()


def test_rule_based_diagnoser_int8():
    from verifystack.agent import RuleBasedDiagnoser
    props = RuleBasedDiagnoser().diagnose({"backend": "ort-cpu", "stage": "accuracy",
                                           "config": {"precision": "int8"},
                                           "model_summary": {"first_nodes": ["a"], "last_nodes": ["z"]}})
    assert props[0].config_patch == {"exclude_nodes": ["a", "z"]}
