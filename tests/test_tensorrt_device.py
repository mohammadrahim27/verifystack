"""Real TensorRT on a real NVIDIA GPU. Skipped everywhere else."""
import pytest

from verifystack import runtime, verifier
from verifystack.backends import get_backend
from verifystack.data import read_input_specs, synthetic_samples

ok, why = get_backend("tensorrt").availability()
pytestmark = pytest.mark.skipif(not ok, reason="needs a real NVIDIA board: " + why)


def test_fp16_matches_original_and_reports_layers(small_model, tmp_path):
    samples = synthetic_samples(read_input_specs(small_model), 4)
    b = get_backend("tensorrt")
    ref = b.prepare(small_model, {"precision": "fp32"}, calib_samples=samples, cache_dir=str(tmp_path))
    c = b.prepare(small_model, {"precision": "fp16"}, calib_samples=samples, cache_dir=str(tmp_path))
    rep = verifier.verify(ref, c, samples, verifier.Policy(budget_ms=1000), runs=50, warmup=5)
    assert rep["passed"], rep["checks"]
    assert c.layer_profile(samples, runs=3)


def test_models_run_from_other_threads(small_model, tmp_path):
    v = [{"backend": "tensorrt", "config": {"precision": "fp16"}}]
    spec = {"jobs": [{"name": n, "critical": n == "a", "rate_hz": 20, "model": small_model, "versions": v}
                     for n in "ab"]}
    jobs = runtime.load_jobs(spec, "", str(tmp_path))
    for j in runtime.run_mode(jobs, "threads", 1)["jobs"]:
        assert j["processed"] > 5
