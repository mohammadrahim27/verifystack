"""verifystack: make ML models run fast *and predictably* on edge chips.

Layers (see docs/HOW_IT_WORKS.md):
  1. profiler  - measures latency on the device, focusing on worst case / p99
  2. verifier  - checks an optimized model still gives the same answers and
                 meets a timing budget
  3. backends  - one interface over many engines/chips (ONNX Runtime, TensorRT, ...)
  4. tuner     - searches engine settings for the best p99 that still passes the verifier
  5. agent     - (interface only) diagnoses failures and proposes fixes

The package is written to run on Python 3.6+ so it works on the original
Jetson Nano (JetPack 4.6).
"""
__version__ = "0.1.0"
