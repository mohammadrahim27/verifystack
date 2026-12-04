"""ONNX Runtime backends: plain CPU (works on any laptop) and CUDA (Jetson with onnxruntime-gpu).

Settings the tuner can change on the CPU backend:
  precision  fp32, or int8 (static quantization, calibrated on sample inputs)
  threads    how many CPU threads one inference may use
  spin       whether idle threads busy-wait. Spinning lowers latency but can
             add jitter when other processes (e.g. the flight stack) need the CPU.
"""
import json
import multiprocessing
import os

import numpy as np

from verifystack.backends.base import Backend, BackendUnavailable, CompiledModel, cache_path


def _import_ort():
    try:
        import onnxruntime as ort
        return ort
    except ImportError:
        raise BackendUnavailable("onnxruntime is not installed (pip install onnxruntime)")


class OrtCompiledModel(CompiledModel):
    def __init__(self, model_path, providers, config):
        ort = _import_ort()
        self._ort = ort
        self.model_path = model_path
        self.providers = providers
        self.config = config
        self.sess = ort.InferenceSession(model_path, self._options(profiling=False), providers=providers)
        self.output_names = [o.name for o in self.sess.get_outputs()]

    def _options(self, profiling):
        ort = self._ort
        so = ort.SessionOptions()
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        threads = int(self.config.get("threads", 0))
        if threads:
            so.intra_op_num_threads = threads
        so.inter_op_num_threads = 1
        if "spin" in self.config:
            so.add_session_config_entry("session.intra_op.allow_spinning", "1" if self.config["spin"] else "0")
        if profiling:
            so.enable_profiling = True
        return so

    def run(self, sample):
        return self.sess.run(self.output_names, sample)

    def layer_profile(self, samples, runs=50):
        """Uses ONNX Runtime's built-in profiler, which records how long every node took."""
        ort = self._ort
        sess = ort.InferenceSession(self.model_path, self._options(profiling=True), providers=self.providers)
        for i in range(runs):
            sess.run(None, samples[i % len(samples)])
        path = sess.end_profiling()
        try:
            with open(path) as f:
                events = json.load(f)
        finally:
            try:
                os.remove(path)
            except OSError:
                pass
        per_node = {}
        for e in events:
            if e.get("cat") != "Node" or not e.get("name", "").endswith("_kernel_time"):
                continue
            node = e["name"][:-len("_kernel_time")]
            d = per_node.setdefault(node, {"layer": node, "op": e.get("args", {}).get("op_name", "?"), "us": []})
            d["us"].append(e["dur"])
        rows = []
        for d in per_node.values():
            # mean over runs; a node may run more than once per run, so sum then divide
            rows.append({"layer": d["layer"], "op": d["op"], "mean_ms": sum(d["us"]) / 1000.0 / runs,
                         "max_ms": max(d["us"]) / 1000.0})
        rows.sort(key=lambda r: -r["mean_ms"])
        return rows


def quantize_int8(model_path, calib_samples, out_path, exclude_nodes=None, per_channel=True):
    try:
        from onnxruntime.quantization import (CalibrationDataReader, QuantFormat, QuantType,
                                              quantize_static)
    except ImportError:
        raise BackendUnavailable("onnxruntime.quantization needs the `onnx` package (pip install onnx)")
    if not calib_samples:
        raise ValueError("INT8 needs calibration samples")

    class Reader(CalibrationDataReader):
        """Feeds sample inputs to ONNX Runtime's INT8 calibrator."""

        def __init__(self):
            self._it = iter(calib_samples)

        def get_next(self):
            return next(self._it, None)

    quantize_static(model_path, out_path, Reader(),
                    quant_format=QuantFormat.QDQ,
                    activation_type=QuantType.QUInt8,
                    weight_type=QuantType.QInt8,
                    per_channel=per_channel,
                    nodes_to_exclude=list(exclude_nodes or []))
    return out_path


class OrtCpuBackend(Backend):
    name = "ort-cpu"
    description = "ONNX Runtime on the CPU (any laptop, Raspberry Pi, Jetson CPU cores)"
    providers = ["CPUExecutionProvider"]
    accuracy_keys = ("precision", "exclude_nodes")

    @classmethod
    def availability(cls):
        try:
            ort = _import_ort()
        except BackendUnavailable as e:
            return False, str(e)
        missing = [p for p in cls.providers if p not in ort.get_available_providers()]
        if missing:
            return False, "onnxruntime has no {} on this machine".format(", ".join(missing))
        return True, ""

    def default_config(self):
        return {"precision": "fp32", "threads": 0, "spin": True}

    def config_space(self):
        n = multiprocessing.cpu_count()
        threads = sorted(set(t for t in [1, 2, 4, n] if t <= n))
        space = []
        for precision in ["fp32", "int8"]:
            for t in threads:
                for spin in [True, False]:
                    space.append({"precision": precision, "threads": t, "spin": spin})
        return space

    def prepare(self, model_path, config, calib_samples=None, cache_dir=".verifystack_cache"):
        ok, why = self.availability()
        if not ok:
            raise BackendUnavailable(why)
        precision = config.get("precision", "fp32")
        path = model_path
        if precision == "int8":
            qcfg = {"precision": "int8", "exclude": config.get("exclude_nodes", []),
                    "n_calib": len(calib_samples or [])}
            path = cache_path(cache_dir, model_path, self.name + "-q", qcfg, ".onnx")
            if not os.path.exists(path):
                quantize_int8(model_path, calib_samples, path, exclude_nodes=config.get("exclude_nodes"))
        elif precision != "fp32":
            raise ValueError("{} supports precision fp32/int8, not {}".format(self.name, precision))
        return OrtCompiledModel(path, self.providers, config)


class OrtCudaBackend(OrtCpuBackend):
    name = "ort-cuda"
    description = "ONNX Runtime with the CUDA GPU provider (Jetson with onnxruntime-gpu, NVIDIA PCs)"
    providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]

    def default_config(self):
        return {"precision": "fp32"}

    def config_space(self):
        return [{"precision": "fp32"}]

    def prepare(self, model_path, config, calib_samples=None, cache_dir=".verifystack_cache"):
        ok, why = self.availability()
        if not ok:
            raise BackendUnavailable(why)
        if config.get("precision", "fp32") != "fp32":
            raise ValueError("ort-cuda backend only supports fp32 here; use the tensorrt backend for fp16/int8")
        return OrtCompiledModel(model_path, self.providers, config)
