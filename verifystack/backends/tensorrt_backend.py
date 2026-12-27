"""TensorRT backend for NVIDIA Jetson (and NVIDIA desktop GPUs).

Tested API targets: TensorRT 8.2 (Jetson Nano, JetPack 4.6, Python 3.6) up to
TensorRT 10 (newer Jetsons). Needs `tensorrt` (comes with JetPack) and
`pycuda` (pip3 install pycuda) for GPU memory.

What happens in prepare():
  1. TensorRT reads the ONNX file and builds an "engine": a version of the
     model compiled for this exact GPU, picking the fastest kernel per layer.
  2. With precision=fp16 it may use half-precision math (much faster on
     Jetson). With precision=int8 it calibrates 8-bit scales on your samples.
  3. The engine is saved in the cache folder, so the slow build only happens once.
"""
import contextlib
import os

import numpy as np

from verifystack.backends.base import Backend, BackendUnavailable, CompiledModel, cache_path


def _imports():
    try:
        import tensorrt as trt
    except ImportError:
        raise BackendUnavailable("TensorRT python package not found (it ships with JetPack on Jetson)")
    try:
        import pycuda.driver as cuda
        import pycuda.autoinit  # noqa: F401  (creates the CUDA context)
    except ImportError:
        raise BackendUnavailable("pycuda not installed (on Jetson: pip3 install pycuda)")
    except Exception as e:  # no GPU / driver
        raise BackendUnavailable("CUDA not usable: {}".format(e))
    return trt, cuda


_LOGGER = None


def _logger(trt):
    global _LOGGER
    if _LOGGER is None:
        _LOGGER = trt.Logger(trt.Logger.WARNING)
    return _LOGGER


def _trt_major(trt):
    return int(trt.__version__.split(".")[0])


class _Int8Calibrator(object):
    """Factory for a TensorRT entropy calibrator fed with our samples."""

    @staticmethod
    def make(trt, cuda, samples, input_names, cache_file):
        class Calib(trt.IInt8EntropyCalibrator2):
            def __init__(self):
                trt.IInt8EntropyCalibrator2.__init__(self)
                self.samples = samples
                self.i = 0
                self.dev = {n: cuda.mem_alloc(samples[0][n].nbytes) for n in input_names}

            def get_batch_size(self):
                return 1

            def get_batch(self, names):
                if self.i >= len(self.samples):
                    return None
                s = self.samples[self.i]
                self.i += 1
                for n in names:
                    cuda.memcpy_htod(self.dev[n], np.ascontiguousarray(s[n]))
                return [int(self.dev[n]) for n in names]

            def read_calibration_cache(self):
                if os.path.exists(cache_file):
                    with open(cache_file, "rb") as f:
                        return f.read()
                return None

            def write_calibration_cache(self, cache):
                with open(cache_file, "wb") as f:
                    f.write(cache)

        return Calib()


def build_engine(trt, cuda, model_path, config, calib_samples, engine_path):
    logger = _logger(trt)
    builder = trt.Builder(logger)
    flags = 1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH) if _trt_major(trt) < 10 else 0
    network = builder.create_network(flags)
    parser = trt.OnnxParser(network, logger)
    with open(model_path, "rb") as f:
        if not parser.parse(f.read()):
            errs = [str(parser.get_error(i)) for i in range(parser.num_errors)]
            raise RuntimeError("TensorRT could not parse the ONNX model:\n  " + "\n  ".join(errs))
    bcfg = builder.create_builder_config()
    ws = int(config.get("workspace_mb", 256)) << 20
    if hasattr(bcfg, "set_memory_pool_limit"):
        bcfg.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, ws)
    else:  # TensorRT 8.2 and older
        bcfg.max_workspace_size = ws

    # Fixed input shapes: one optimization profile with min = opt = max
    shapes = config.get("_input_shapes", {})
    if any(-1 in tuple(network.get_input(i).shape) for i in range(network.num_inputs)):
        prof = builder.create_optimization_profile()
        for i in range(network.num_inputs):
            inp = network.get_input(i)
            shp = tuple(shapes.get(inp.name, [1 if d == -1 else d for d in inp.shape]))
            prof.set_shape(inp.name, shp, shp, shp)
        bcfg.add_optimization_profile(prof)

    precision = config.get("precision", "fp32")
    if precision not in ("fp32", "fp16", "int8"):
        raise ValueError("tensorrt precision must be fp32, fp16 or int8")
    if precision in ("fp16", "int8"):
        if not getattr(builder, "platform_has_fast_fp16", True):
            raise RuntimeError("this GPU has no fast FP16")
        bcfg.set_flag(trt.BuilderFlag.FP16)
    if precision == "int8":
        if not getattr(builder, "platform_has_fast_int8", True):
            raise RuntimeError("this GPU has no fast INT8 (the original Jetson Nano does not: its "
                               "Maxwell GPU lacks INT8 tensor math, so use fp16 there)")
        bcfg.set_flag(trt.BuilderFlag.INT8)
        names = [network.get_input(i).name for i in range(network.num_inputs)]
        bcfg.int8_calibrator = _Int8Calibrator.make(trt, cuda, calib_samples, names, engine_path + ".calib")

    serialized = builder.build_serialized_network(network, bcfg)
    if serialized is None:
        raise RuntimeError("TensorRT engine build failed (see TensorRT log above)")
    with open(engine_path, "wb") as f:
        f.write(serialized)


class _LayerTimer(object):
    @staticmethod
    def make(trt):
        class P(trt.IProfiler):
            def __init__(self):
                trt.IProfiler.__init__(self)
                self.times = {}

            def report_layer_time(self, layer_name, ms):
                self.times.setdefault(layer_name, []).append(ms)

        return P()


class TrtCompiledModel(CompiledModel):
    def __init__(self, trt, cuda, engine_path):
        self.trt, self.cuda = trt, cuda
        self.cuda_context = cuda.Context.get_current()
        runtime = trt.Runtime(_logger(trt))
        with open(engine_path, "rb") as f:
            self.engine = runtime.deserialize_cuda_engine(f.read())
        self.context = self.engine.create_execution_context()
        self.stream = cuda.Stream()
        self.new_api = hasattr(self.engine, "num_io_tensors")  # TensorRT >= 8.5
        self.inputs, self.outputs = [], []  # (name, host_buf, dev_buf, shape)
        names = ([self.engine.get_tensor_name(i) for i in range(self.engine.num_io_tensors)] if self.new_api
                 else [self.engine.get_binding_name(i) for i in range(self.engine.num_bindings)])
        self.bindings = []
        for idx, name in enumerate(names):
            if self.new_api:
                is_input = self.engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT
                shape = tuple(self.engine.get_tensor_shape(name))
                dtype = trt.nptype(self.engine.get_tensor_dtype(name))
                if is_input and -1 in shape:
                    shape = tuple(self.engine.get_tensor_profile_shape(name, 0)[1])
                    self.context.set_input_shape(name, shape)
            else:
                is_input = self.engine.binding_is_input(idx)
                shape = tuple(self.engine.get_binding_shape(idx))
                dtype = trt.nptype(self.engine.get_binding_dtype(idx))
                if is_input and -1 in shape:
                    shape = tuple(self.engine.get_profile_shape(0, idx)[1])
                    self.context.set_binding_shape(idx, shape)
            if not is_input and -1 in shape:
                shape = tuple(self.context.get_tensor_shape(name) if self.new_api
                              else self.context.get_binding_shape(idx))
            host = cuda.pagelocked_empty(int(np.prod(shape)), dtype)
            dev = cuda.mem_alloc(host.nbytes)
            self.bindings.append(int(dev))
            if self.new_api:
                self.context.set_tensor_address(name, int(dev))
            (self.inputs if is_input else self.outputs).append((name, host, dev, shape))

    @contextlib.contextmanager
    def in_thread(self):
        """CUDA only works in a thread after the thread has been given the context."""
        self.cuda_context.push()
        try:
            yield
        finally:
            self.cuda.Context.pop()

    def _execute(self, sync_for_profiler=False):
        if sync_for_profiler:
            if self.new_api:
                self.context.execute_async_v3(self.stream.handle)
                self.stream.synchronize()
            else:
                self.context.execute_v2(self.bindings)
        elif self.new_api:
            self.context.execute_async_v3(self.stream.handle)
        else:
            self.context.execute_async_v2(self.bindings, self.stream.handle)

    def run(self, sample, _sync_for_profiler=False):
        cuda = self.cuda
        for name, host, dev, shape in self.inputs:
            np.copyto(host, np.asarray(sample[name]).ravel().astype(host.dtype, copy=False))
            cuda.memcpy_htod_async(dev, host, self.stream)
        self._execute(_sync_for_profiler)
        for name, host, dev, shape in self.outputs:
            cuda.memcpy_dtoh_async(host, dev, self.stream)
        self.stream.synchronize()
        return [host.reshape(shape).copy() for _, host, _, shape in self.outputs]

    def layer_profile(self, samples, runs=50):
        prof = _LayerTimer.make(self.trt)
        self.context.profiler = prof
        try:
            for i in range(runs):
                self.run(samples[i % len(samples)], _sync_for_profiler=True)
        finally:
            self.context.profiler = None
        rows = [{"layer": k, "op": "trt", "mean_ms": float(np.mean(v)), "max_ms": float(np.max(v))}
                for k, v in prof.times.items()]
        rows.sort(key=lambda r: -r["mean_ms"])
        return rows


class TensorRTBackend(Backend):
    name = "tensorrt"
    description = "NVIDIA TensorRT on the GPU (Jetson Nano/Orin/Thor, NVIDIA PCs)"

    @classmethod
    def availability(cls):
        try:
            _imports()
            return True, ""
        except BackendUnavailable as e:
            return False, str(e)

    def default_config(self):
        return {"precision": "fp32"}

    def config_space(self):
        trt, cuda = _imports()
        builder = trt.Builder(_logger(trt))
        space = [{"precision": "fp32"}]
        if getattr(builder, "platform_has_fast_fp16", True):
            space.append({"precision": "fp16"})
        if getattr(builder, "platform_has_fast_int8", True):
            space.append({"precision": "int8"})
        return space

    def prepare(self, model_path, config, calib_samples=None, cache_dir=".verifystack_cache"):
        trt, cuda = _imports()
        cfg = dict(config)
        if calib_samples:
            cfg["_input_shapes"] = {k: list(v.shape) for k, v in calib_samples[0].items()}
        key = {k: v for k, v in cfg.items() if not k.startswith("_")}
        key["trt"] = trt.__version__
        engine_path = cache_path(cache_dir, model_path, self.name, key, ".engine")
        if not os.path.exists(engine_path):
            print("  building TensorRT engine ({}), this can take minutes on a Jetson Nano...".format(
                cfg.get("precision")))
            build_engine(trt, cuda, model_path, cfg, calib_samples, engine_path)
        return TrtCompiledModel(trt, cuda, engine_path)
