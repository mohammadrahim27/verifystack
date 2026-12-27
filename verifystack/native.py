"""Python side of the native code in native/ (Rust scheduler, C++/assembly kernels).

Build it once on every machine with ./native/build.sh. There is no slow Python
fallback on purpose: a silent fallback would make timing results misleading.
"""
import ctypes
import os

import numpy as np

_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_lib")
_LIBS = {}


class NativeMissing(RuntimeError):
    pass


def _load(name):
    if name not in _LIBS:
        path = os.path.join(_DIR, name)
        if not os.path.exists(path):
            raise NativeMissing("{} is not built. Run ./native/build.sh first".format(name))
        try:
            _LIBS[name] = ctypes.CDLL(path)
        except OSError as e:
            raise NativeMissing("{} does not load here ({}). Rebuild it with ./native/build.sh".format(name, e))
    return _LIBS[name]


class _Decision(ctypes.Structure):
    _fields_ = [("run", ctypes.c_int32), ("task", ctypes.c_int32), ("variant", ctypes.c_int32),
                ("release_ns", ctypes.c_int64), ("wait_until_ns", ctypes.c_int64)]


class Scheduler(object):
    """See native/sched/src/lib.rs. All times are integer nanoseconds. Use from one thread."""

    def __init__(self, margin_pct=10):
        lib = _load("libvs_sched.so")
        i32, i64, ptr = ctypes.c_int32, ctypes.c_int64, ctypes.c_void_p
        for name, res, args in [("new", ptr, [i32]), ("free", None, [ptr]),
                                ("add_task", i32, [ptr, i32, i64, i64]), ("add_variant", i32, [ptr, i32, i64]),
                                ("release", None, [ptr, i32, i64]), ("complete", None, [ptr, i32, i32, i64, i64]),
                                ("next", None, [ptr, i64, ctypes.POINTER(_Decision)])]:
            f = getattr(lib, "vs_sched_" + name)
            f.restype, f.argtypes = res, args
        self._lib = lib
        self._h = lib.vs_sched_new(margin_pct)
        self._d = _Decision()

    def add_task(self, critical, period_ns, deadline_ns, costs_ns):
        """costs_ns: expected cost of each model version, best quality first."""
        t = self._lib.vs_sched_add_task(self._h, int(critical), period_ns, deadline_ns)
        for c in costs_ns:
            self._lib.vs_sched_add_variant(self._h, t, c)
        return t

    def release(self, task, at_ns):
        self._lib.vs_sched_release(self._h, task, at_ns)

    def complete(self, task, variant, start_ns, end_ns):
        self._lib.vs_sched_complete(self._h, task, variant, start_ns, end_ns)

    def next(self, now_ns):
        """(task, variant, release_ns, None) to run something, or (None, None, None, wait_until_ns)."""
        d = self._d
        self._lib.vs_sched_next(self._h, now_ns, ctypes.byref(d))
        if d.run:
            return d.task, d.variant, d.release_ns, None
        return None, None, None, d.wait_until_ns

    def close(self):
        if self._h:
            self._lib.vs_sched_free(self._h)
            self._h = None


IMAGENET_SCALE = 1.0 / (255.0 * np.array([0.229, 0.224, 0.225]))
IMAGENET_BIAS = -np.array([0.485, 0.456, 0.406]) / np.array([0.229, 0.224, 0.225])


def preprocess(frame, scale=IMAGENET_SCALE, bias=IMAGENET_BIAS, bgr=False, out=None, reference=False):
    """uint8 (H, W, 3) frame -> float32 (1, 3, H, W): pixel * scale + bias, per RGB channel."""
    lib = _load("libvs_kernels.so")
    if frame.dtype != np.uint8 or frame.ndim != 3 or frame.shape[2] != 3:
        raise ValueError("expected a uint8 frame shaped (height, width, 3)")
    if frame.strides[2] != 1 or frame.strides[1] != 3 or frame.strides[0] < 0:
        frame = np.ascontiguousarray(frame)
    h, w = frame.shape[:2]
    if out is None:
        out = np.empty((1, 3, h, w), np.float32)
    elif out.shape != (1, 3, h, w) or out.dtype != np.float32 or not out.flags.c_contiguous:
        raise ValueError("out must be a contiguous float32 array shaped (1, 3, height, width)")
    f = lib.vs_preprocess_ref if reference else lib.vs_preprocess
    f.restype = None
    size, ptr = ctypes.c_size_t, ctypes.c_void_p
    f.argtypes = [ptr, size, size, size, ptr, ptr, ctypes.c_int, ptr]
    s, b = np.asarray(scale, np.float32), np.asarray(bias, np.float32)
    f(frame.ctypes.data, w, h, frame.strides[0], s.ctypes.data, b.ctypes.data, int(bgr), out.ctypes.data)
    return out


def preprocess_impl():
    f = _load("libvs_kernels.so").vs_preprocess_impl
    f.restype = ctypes.c_char_p
    return f().decode()
