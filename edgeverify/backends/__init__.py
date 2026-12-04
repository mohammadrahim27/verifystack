"""Backend registry. To add a chip: write a Backend subclass and add it to BACKENDS."""
from edgeverify.backends.base import Backend, BackendUnavailable, CompiledModel, config_key
from edgeverify.backends.ort_backend import OrtCpuBackend, OrtCudaBackend
from edgeverify.backends.stubs import HailoBackend, QnnBackend
from edgeverify.backends.tensorrt_backend import TensorRTBackend

BACKENDS = [OrtCpuBackend, OrtCudaBackend, TensorRTBackend, QnnBackend, HailoBackend]


def get_backend(name):
    for b in BACKENDS:
        if b.name == name:
            return b()
    raise ValueError("unknown backend {!r}; choose from {}".format(name, ", ".join(b.name for b in BACKENDS)))


def available_backends():
    return [b.name for b in BACKENDS if b.availability()[0]]


__all__ = ["Backend", "BackendUnavailable", "CompiledModel", "config_key", "BACKENDS",
           "get_backend", "available_backends"]
