"""Model inputs: reading what a model expects, and making sample inputs.

A "sample" is a dict {input_name: numpy array}. We need samples for three
things: timing runs, accuracy checks, and INT8 calibration (TensorRT and
ONNX Runtime look at real-looking data to pick the INT8 scales).
Real data (your own camera frames) always beats random data for accuracy
checks and calibration. Use --images or --inputs when you have it.
"""
import glob
import os

import numpy as np

_ONNX_TO_NP = {
    1: np.float32, 2: np.uint8, 3: np.int8, 5: np.int16, 6: np.int32,
    7: np.int64, 9: np.bool_, 10: np.float16, 11: np.float64,
}


class InputSpec(object):
    def __init__(self, name, shape, dtype):
        self.name = name
        self.shape = list(shape)   # ints, or None for an unknown (dynamic) dim
        self.dtype = np.dtype(dtype)

    def __repr__(self):
        return "InputSpec({!r}, {}, {})".format(self.name, self.shape, self.dtype)


def parse_shape_overrides(items):
    """Parse ["input:1x3x224x224", ...] into {"input": [1,3,224,224]}."""
    out = {}
    for item in items or []:
        name, _, dims = item.rpartition(":")
        if not name:
            raise ValueError("bad --input-shape {!r}, expected name:1x3x224x224".format(item))
        out[name] = [int(d) for d in dims.lower().split("x")]
    return out


def read_input_specs(model_path, shape_overrides=None):
    """Read input names/shapes/dtypes from an ONNX file.

    Uses the `onnx` package if installed, otherwise onnxruntime. Unknown
    (dynamic) dimensions become 1 for the first (batch) dim; other unknown
    dims must be given with --input-shape.
    """
    shape_overrides = shape_overrides or {}
    specs = []
    try:
        import onnx
        m = onnx.load(model_path, load_external_data=False)
        inits = set(i.name for i in m.graph.initializer)
        for inp in m.graph.input:
            if inp.name in inits:
                continue
            tt = inp.type.tensor_type
            dims = [d.dim_value if d.HasField("dim_value") and d.dim_value > 0 else None
                    for d in tt.shape.dim]
            specs.append(InputSpec(inp.name, dims, _ONNX_TO_NP.get(tt.elem_type, np.float32)))
    except ImportError:
        try:
            import onnxruntime as ort
        except ImportError:
            if not shape_overrides:
                raise RuntimeError("To read the model's inputs, install `onnx` or `onnxruntime`, "
                                   "or give every input with --input-shape name:1x3x224x224 (float32 assumed)")
            return [InputSpec(n, d, np.float32) for n, d in shape_overrides.items()]
        sess = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])
        for inp in sess.get_inputs():
            dims = [d if isinstance(d, int) and d > 0 else None for d in inp.shape]
            dt = {"tensor(float)": np.float32, "tensor(float16)": np.float16,
                  "tensor(int64)": np.int64, "tensor(int32)": np.int32,
                  "tensor(uint8)": np.uint8}.get(inp.type, np.float32)
            specs.append(InputSpec(inp.name, dims, dt))
    for s in specs:
        if s.name in shape_overrides:
            s.shape = list(shape_overrides[s.name])
        if s.shape and s.shape[0] is None:
            s.shape[0] = 1
        if any(d is None for d in s.shape):
            raise ValueError("input {!r} has unknown dims {}; pass --input-shape {}:1x3x224x224".format(
                s.name, s.shape, s.name))
    return specs


def synthetic_samples(specs, n, seed=0):
    """Random but repeatable inputs (same seed -> same data on every machine)."""
    rng = np.random.RandomState(seed)
    out = []
    for _ in range(n):
        sample = {}
        for s in specs:
            if s.dtype.kind == "f":
                # roughly what a normalized image looks like
                sample[s.name] = rng.standard_normal(s.shape).astype(s.dtype)
            elif s.dtype == np.bool_:
                sample[s.name] = rng.randint(0, 2, size=s.shape).astype(np.bool_)
            else:
                sample[s.name] = rng.randint(0, 255, size=s.shape).astype(s.dtype)
        out.append(sample)
    return out


def npz_samples(path, specs):
    """Load samples from an .npz with one array per input, shaped (N, *input_shape)."""
    data = np.load(path)
    n = min(data[s.name].shape[0] for s in specs)
    return [{s.name: data[s.name][i].astype(s.dtype).reshape(s.shape) for s in specs} for i in range(n)]


def image_samples(folder, specs, limit=200):
    """Load .jpg/.png images, resized and ImageNet-normalized, for a single NCHW image input.

    Needs Pillow (pip install pillow). Use this with your own drone camera
    frames for realistic INT8 calibration and accuracy checks.
    """
    from PIL import Image
    if len(specs) != 1 or len(specs[0].shape) != 4:
        raise ValueError("--images only works for models with one NCHW image input")
    s = specs[0]
    _, c, h, w = s.shape
    files = sorted(glob.glob(os.path.join(folder, "*.jpg")) + glob.glob(os.path.join(folder, "*.jpeg"))
                   + glob.glob(os.path.join(folder, "*.png")))[:limit]
    if not files:
        raise ValueError("no images found in " + folder)
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)
    out = []
    for f in files:
        img = Image.open(f).convert("RGB").resize((w, h))
        x = np.asarray(img, dtype=np.float32).transpose(2, 0, 1) / 255.0
        x = (x - mean) / std
        out.append({s.name: x[None].astype(s.dtype)})
    return out


def load_samples(model_path, specs, n, inputs=None, images=None, seed=0):
    if inputs:
        samples = npz_samples(inputs, specs)
    elif images:
        samples = image_samples(images, specs)
    else:
        return synthetic_samples(specs, n, seed)
    # repeat real data if we need more samples than we have
    return [samples[i % len(samples)] for i in range(max(n, 1))]
