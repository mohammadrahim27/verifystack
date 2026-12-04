"""A tiny fake of the TensorRT 8.2 + pycuda Python APIs, so the TensorRT backend's
code paths can be exercised on a machine without a GPU. The "engine" runs the
ONNX model with ONNX Runtime underneath. This checks our plumbing (buffers,
bindings, profiler hooks, caching), NOT TensorRT itself; that needs a real Jetson.
"""
import sys
import types

import numpy as np

_MEM = {}


def install(fast_int8=False):
    trt = types.ModuleType("tensorrt")
    trt.__version__ = "8.2.1.8"

    class Logger(object):
        WARNING = 2

        def __init__(self, level=None):
            pass

    class NetworkDefinitionCreationFlag(object):
        EXPLICIT_BATCH = 0

    class BuilderFlag(object):
        FP16, INT8 = "fp16", "int8"

    class _Input(object):
        def __init__(self, name, shape):
            self.name, self.shape = name, shape

    class Network(object):
        def __init__(self):
            self.inputs = []
            self.model_bytes = None

        @property
        def num_inputs(self):
            return len(self.inputs)

        def get_input(self, i):
            return self.inputs[i]

    class OnnxParser(object):
        def __init__(self, network, logger):
            self.network = network
            self.num_errors = 0

        def parse(self, data):
            import onnx
            m = onnx.load_from_string(data)
            self.network.model_bytes = data
            inits = set(i.name for i in m.graph.initializer)
            for inp in m.graph.input:
                if inp.name not in inits:
                    dims = tuple(d.dim_value or -1 for d in inp.type.tensor_type.shape.dim)
                    self.network.inputs.append(_Input(inp.name, dims))
            return True

    class BuilderConfig(object):
        def __init__(self):
            self.flags = set()
            self.max_workspace_size = 0
            self.int8_calibrator = None

        def set_flag(self, f):
            self.flags.add(f)

    class Builder(object):
        platform_has_fast_fp16 = True
        platform_has_fast_int8 = fast_int8

        def __init__(self, logger):
            pass

        def create_network(self, flags):
            return Network()

        def create_builder_config(self):
            return BuilderConfig()

        def build_serialized_network(self, network, config):
            if config.int8_calibrator is not None:
                c = config.int8_calibrator
                names = [i.name for i in network.inputs]
                while c.get_batch(names) is not None:
                    pass
                c.write_calibration_cache(b"fake")
            return network.model_bytes

    class Runtime(object):
        def __init__(self, logger):
            pass

        def deserialize_cuda_engine(self, data):
            return Engine(data)

    class Engine(object):
        def __init__(self, data):
            import onnxruntime as ort
            self.sess = ort.InferenceSession(data, providers=["CPUExecutionProvider"])
            self.ins = self.sess.get_inputs()
            self.outs = self.sess.get_outputs()
            self.num_bindings = len(self.ins) + len(self.outs)

        def _io(self, i):
            return self.ins[i] if i < len(self.ins) else self.outs[i - len(self.ins)]

        def get_binding_name(self, i):
            return self._io(i).name

        def binding_is_input(self, i):
            return i < len(self.ins)

        def get_binding_shape(self, i):
            return tuple(self._io(i).shape)

        def get_binding_dtype(self, i):
            return "float32"

        def create_execution_context(self):
            return Context(self)

    class Context(object):
        def __init__(self, engine):
            self.engine = engine
            self.profiler = None

        def _run(self, bindings):
            e = self.engine
            feeds = {}
            for i, inp in enumerate(e.ins):
                feeds[inp.name] = _MEM[bindings[i]].view(np.float32).reshape(inp.shape)
            outs = e.sess.run(None, feeds)
            for j, o in enumerate(outs):
                _MEM[bindings[len(e.ins) + j]][:] = np.ascontiguousarray(o, np.float32).view(np.uint8).ravel()
            if self.profiler is not None:
                self.profiler.report_layer_time("fake_layer_a", 0.5)
                self.profiler.report_layer_time("fake_layer_b", 0.2)
            return True

        def execute_v2(self, bindings):
            return self._run(bindings)

        def execute_async_v2(self, bindings, stream_handle):
            return self._run(bindings)

    class IProfiler(object):
        def __init__(self):
            pass

    class IInt8EntropyCalibrator2(object):
        def __init__(self):
            pass

    def nptype(t):
        return np.float32

    for k, v in list(locals().items()):
        if not k.startswith("_") or k == "_Input":
            setattr(trt, k, v)

    pycuda = types.ModuleType("pycuda")
    driver = types.ModuleType("pycuda.driver")
    autoinit = types.ModuleType("pycuda.autoinit")

    class Stream(object):
        handle = 0

        def synchronize(self):
            pass

    def mem_alloc(nbytes):
        buf = np.zeros(nbytes, np.uint8)
        key = id(buf)
        _MEM[key] = buf
        return _DevPtr(key)

    class _DevPtr(int):
        pass

    def pagelocked_empty(n, dtype):
        return np.empty(n, dtype)

    def memcpy_htod_async(dev, host, stream=None):
        _MEM[int(dev)][:] = np.ascontiguousarray(host).view(np.uint8).ravel()

    def memcpy_dtoh_async(host, dev, stream=None):
        host.view(np.uint8)[:] = _MEM[int(dev)]

    def memcpy_htod(dev, host):
        memcpy_htod_async(dev, host)

    driver.Stream, driver.mem_alloc, driver.pagelocked_empty = Stream, mem_alloc, pagelocked_empty
    driver.memcpy_htod_async, driver.memcpy_dtoh_async, driver.memcpy_htod = (
        memcpy_htod_async, memcpy_dtoh_async, memcpy_htod)
    pycuda.driver, pycuda.autoinit = driver, autoinit
    sys.modules.update({"tensorrt": trt, "pycuda": pycuda, "pycuda.driver": driver, "pycuda.autoinit": autoinit})
    return trt


def uninstall():
    for k in ("tensorrt", "pycuda", "pycuda.driver", "pycuda.autoinit"):
        sys.modules.pop(k, None)
