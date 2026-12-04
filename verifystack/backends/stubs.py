"""Placeholders for chips we will support next. They show where the code goes.

Qualcomm QNN (ModalAI VOXL 2, RB5 / QRB5165 drone boards):
  Path 1: ONNX Runtime built with the QNN execution provider
          (providers=["QNNExecutionProvider"], provider_options={"backend_path": "libQnnHtp.so"}).
          This can subclass OrtCpuBackend with different providers, like OrtCudaBackend does.
  Path 2: Qualcomm AI Engine Direct SDK: qnn-onnx-converter -> qnn-model-lib-generator ->
          qnn-net-run, with qnn-profile-viewer for per-layer timing.
  INT8 is mandatory on the Hexagon NPU, so the verifier's accuracy check matters most here.

Hailo (Hailo-8 / 8L, e.g. on Raspberry Pi 5 drone builds):
  Hailo Dataflow Compiler: ClientRunner(hw_arch="hailo8").translate_onnx_model(...),
  .optimize(calib_dataset) for quantization, .compile() -> .hef file.
  Run with HailoRT (hailo_platform.VDevice / InferVStreams).
  The compiler runs on an x86 Linux PC, the .hef runs on the device.
"""
from verifystack.backends.base import Backend


class QnnBackend(Backend):
    name = "qnn"
    description = "Qualcomm QNN / Hexagon NPU (VOXL 2, RB5) - stub, not implemented yet"

    @classmethod
    def availability(cls):
        try:
            import onnxruntime as ort
            if "QNNExecutionProvider" in ort.get_available_providers():
                return False, "QNN provider found, but this backend is still a stub"
        except ImportError:
            pass
        return False, "stub: Qualcomm QNN support is planned"

    def config_space(self):
        return [{"precision": "int8"}, {"precision": "int16_act"}]


class HailoBackend(Backend):
    name = "hailo"
    description = "Hailo-8 / 8L NPU - stub, not implemented yet"

    @classmethod
    def availability(cls):
        return False, "stub: Hailo support is planned"

    def config_space(self):
        return [{"precision": "int8"}]
