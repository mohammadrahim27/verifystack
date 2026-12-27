"""The backend interface (layer 3).

Every chip/engine (ONNX Runtime on a CPU, TensorRT on a Jetson GPU, Qualcomm
QNN, Hailo, ...) is wrapped in a Backend. The rest of verifystack (profiler,
verifier, tuner) only talks to this interface, so adding a new chip means
writing one new file in this folder and nothing else.

A *config* is a plain dict of settings, e.g. {"precision": "fp16"}. Each
backend says which configs it supports via config_space().
"""
import contextlib
import hashlib
import json
import os


class BackendUnavailable(RuntimeError):
    """Raised when a backend's libraries or hardware are missing on this machine."""


class Backend(object):
    name = "base"
    description = ""
    # Settings that change the model's numbers (and so its accuracy). Settings not
    # listed here (threads, spinning, ...) only change speed. The tuner uses this to
    # skip re-checking accuracy for configs that must give identical outputs.
    accuracy_keys = ("precision",)

    @classmethod
    def availability(cls):
        """Return (True, "") if usable here, else (False, "why not")."""
        return False, "not implemented"

    def default_config(self):
        return {"precision": "fp32"}

    def config_space(self):
        """List of config dicts the autotuner may try on this backend."""
        return [self.default_config()]

    def prepare(self, model_path, config, calib_samples=None, cache_dir=".verifystack_cache"):
        """Optimize/compile the model for this config and return a CompiledModel."""
        raise NotImplementedError


class CompiledModel(object):
    """A model that is ready to run on one backend with one config."""

    def run(self, sample):
        """Run one inference. `sample` is {input_name: np.ndarray}. Returns a list of np.ndarrays.

        The call must not return until the result is in host (CPU) memory, so
        that timing it measures the true end-to-end latency, including copies
        to and from the accelerator.
        """
        raise NotImplementedError

    def layer_profile(self, samples, runs=50):
        """Per-layer timing. Returns a list of {"layer", "op", "mean_ms"} dicts, slowest first,
        or None if the backend can't report it."""
        return None

    @contextlib.contextmanager
    def in_thread(self):
        """Wrap use from a thread other than the one that built the model."""
        yield

    def close(self):
        pass


def config_key(config):
    """Stable short text form of a config, used in reports and cache file names."""
    return ",".join("{}={}".format(k, config[k]) for k in sorted(config))


def cache_path(cache_dir, model_path, backend_name, config, ext):
    """Cache compiled artifacts (TensorRT engines, quantized models) so we only build once."""
    h = hashlib.sha1()
    with open(model_path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    h.update(json.dumps(config, sort_keys=True).encode())
    h.update(backend_name.encode())
    if not os.path.isdir(cache_dir):
        os.makedirs(cache_dir)
    base = os.path.splitext(os.path.basename(model_path))[0]
    return os.path.join(cache_dir, "{}.{}.{}{}".format(base, backend_name, h.hexdigest()[:12], ext))
