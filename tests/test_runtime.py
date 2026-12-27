"""The runtime with real native code, a real clock and real models."""
import json
import time

import numpy as np
import pytest

from verifystack import native, runtime, verifier
from verifystack.native import NativeMissing, Scheduler, preprocess

MS = 10 ** 6
try:
    Scheduler().close()
    preprocess(np.zeros((1, 1, 3), np.uint8))
except NativeMissing as e:
    pytest.skip(str(e), allow_module_level=True)


class Sleeper(object):
    """A job that only takes time, so scheduling can be tested without a model."""

    def __init__(self, ms):
        self.ms, self.cost_ns = ms, int(ms * MS)
        self.compiled = self

    def run(self, k):
        time.sleep(self.ms / 1000.0)


def job(name, critical, period_ms, *costs):
    return runtime.Job(name, critical, 1000.0 / period_ms, period_ms, [Sleeper(c) for c in costs])


def test_preprocess_matches_numpy_and_swaps_channels():
    frame = np.random.RandomState(0).randint(0, 256, (37, 53, 3)).astype(np.uint8)
    want = (frame.astype(np.float64) * native.IMAGENET_SCALE + native.IMAGENET_BIAS).transpose(2, 0, 1)[None]
    assert np.allclose(preprocess(frame), want, atol=1e-5)
    assert np.array_equal(preprocess(frame[:, :, ::-1], bgr=True), preprocess(frame))
    assert np.array_equal(preprocess(frame), preprocess(frame, reference=True))
    assert np.array_equal(preprocess(frame[4:20, 5:40]), preprocess(frame[4:20, 5:40].copy()))


def test_preprocess_rejects_bad_input():
    with pytest.raises(ValueError):
        preprocess(np.zeros((4, 4, 3), np.float32))
    with pytest.raises(ValueError):
        preprocess(np.zeros((4, 4, 3), np.uint8), out=np.zeros((1, 3, 4, 5), np.float32))


def test_deadline_mode_protects_the_critical_job_and_fifo_does_not():
    # The normal job asks for 150% of the time on its own. A 45 ms run cannot fit
    # between critical frames, a 10 ms run can.
    jobs = [job("critical", True, 50, 10), job("normal", False, 30, 45, 10)]
    crit = {m: runtime.run_mode(jobs, m, 3)["jobs"] for m in ("fifo", "deadline")}
    assert crit["fifo"][0]["miss_rate"] > 0.2
    assert crit["deadline"][0]["miss_rate"] <= 0.05
    assert crit["deadline"][1]["processed"] > 20  # the normal job is not starved


def test_summary_counts_frames_that_never_ran():
    j = job("a", True, 10, 1)
    done = {0: (5 * MS, 0), 1: (25 * MS, 0), 4: (45 * MS, 0)}  # frame 1 late, 2 and 3 never ran
    s = runtime.summarize(j, done, 0, 50 * MS)
    assert (s["frames"], s["processed"], s["missed"], s["longest_miss_streak"]) == (5, 3, 3, 3)


def test_failure_inside_a_thread_is_reported(small_model):
    spec = {"jobs": [{"name": "a", "rate_hz": 20, "critical": True, "model": small_model,
                      "versions": [{"backend": "ort-cpu"}]}]}
    jobs = runtime.load_jobs(spec, "", log=lambda *a: None)
    jobs[0].versions[0].run = lambda k: 1 / 0
    with pytest.raises(ZeroDivisionError):
        runtime.run_mode(jobs, "threads", 0.2)


def test_overload_report_and_wrong_answers(small_model, tmp_path):
    spec = {"jobs": [{"name": "a", "critical": True, "rate_hz": 5, "model": small_model, "camera": True,
                      "versions": [{"backend": "ort-cpu"}]}]}
    jobs = runtime.load_jobs(spec, "", str(tmp_path), log=lambda *a: None)
    rep = runtime.overload(jobs, 1, log=lambda *a: None)
    assert rep["passed"], runtime.format_overload(rep)
    json.dumps(rep, default=str)

    real = jobs[0].versions[0].compiled.run
    jobs[0].versions[0].compiled.run = lambda s: [-o for o in real(s)]
    rep = runtime.overload(jobs, 1, ["deadline"], policy=verifier.Policy(min_top1=None), log=lambda *a: None)
    assert rep["wrong_answers"] and not rep["passed"]
