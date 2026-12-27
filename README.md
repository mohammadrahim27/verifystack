# verifystack

Make an ML model run **fast and on time, every time** on the chip inside a drone or robot, and
**prove** that the optimized model still gives the same answers.

It doesn't replace the engines that already exist (TensorRT, ONNX Runtime, later Qualcomm QNN and
Hailo). It sits on top of them and adds what they don't give you:

| Layer | What it does | Command |
|---|---|---|
| 1. Profiler | Times thousands of runs on the device: p50, **p99, worst case, jitter**, slowest layers | `verifystack profile` |
| 2. Verifier | Checks the optimized model matches the original (cosine, max error, top-1) **and** meets a timing budget. Prints PASS/FAIL with reasons | `verifystack verify` |
| 3. Backends | One interface over many engines/chips: `ort-cpu`, `ort-cuda`, `tensorrt`, stubs for `qnn` and `hailo` | `verifystack backends` |
| 4. Autotuner | Tries precision (FP32/FP16/INT8), threads and other settings, verifies each, and picks the **lowest p99** that passes | `verifystack tune` |
| 5. Diagnoser | When a setting fails, explains why and proposes a fix, which then has to pass the verifier. Simple rules today; the interface is ready for an LLM | runs inside `tune` |
| 6. Runtime | Runs several models at once and keeps the critical ones on time, using lighter versions when the chip is overloaded | `verifystack overload` |

Plain-English explanation of each part: [docs/HOW_IT_WORKS.md](docs/HOW_IT_WORKS.md).
Running several models at once: [docs/RUNTIME.md](docs/RUNTIME.md).
Running on a Jetson: [Orin Nano Super](docs/JETSON_ORIN_NANO.md), [original Nano](docs/JETSON_NANO.md).

## Try it on your laptop (5 minutes)

Needs Python 3.6 or newer.

```bash
git clone https://github.com/mohammadrahim27/verifystack.git
cd verifystack
python3 -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -e ".[cpu]"

verifystack demo --budget-ms 8
```

The demo builds a MobileNetV2-shaped model (random weights, no download needed), profiles it,
then tunes it on your CPU. You will see a table like this (numbers from a 4-core cloud VM):

```
backend   config                                  status            p50 ms    p99 ms    max ms   cosine
ort-cpu   precision=fp32,spin=True,threads=1      failed_timing       7.39     10.85     12.73  1.00000
ort-cpu   precision=fp32,spin=True,threads=4      passed              2.69      3.78      9.23  1.00000
ort-cpu   precision=fp32,spin=False,threads=4     failed_timing       5.12      8.07      9.20  1.00000
ort-cpu   precision=int8,spin=True,threads=1      failed_accuracy        -         -         -  0.65315
...
BEST: ort-cpu [precision=fp32,spin=True,threads=4]  p50 2.69 ms  p99 3.78 ms
```

How to read it:
- **p99** is the number that matters for a drone: 99 out of 100 frames finish faster than this.
- **cosine** compares outputs with the original model: 1.0 means identical.
- INT8 fails the accuracy check here because the demo model has *random* weights, which quantize
  badly. That's the verifier doing its job: it refuses to ship a fast model that gives wrong
  answers. With a trained model INT8 usually passes (try `verifystack fetch-model mobilenetv2`).
- Same precision with different speed settings can give very different p99 (compare `spin=True`
  and `spin=False` above). That is exactly the timing unpredictability this tool exists to measure.

## Commands

```bash
verifystack backends                                   # what can run on this machine?
verifystack make-model --out models/demo.onnx          # offline demo model
verifystack fetch-model mobilenetv2 --out models/mnv2.onnx   # trained model (needs internet)

# 1. profile: timing + slowest layers. --rate-hz 30 simulates a 30 fps camera
verifystack profile models/mnv2.onnx --backend ort-cpu --runs 1000 --layers --out profile.json

# 2. verify one setting against the original FP32 model, with a 33 ms budget (30 fps)
verifystack verify models/mnv2.onnx --backend ort-cpu --config precision=int8 --budget-ms 33

# 4. search every setting on every available backend, save the best one
verifystack tune models/mnv2.onnx --budget-ms 33 --out-dir results/
verifystack profile models/mnv2.onnx --config results/best_config.json   # reuse the winner
```

Useful options:
- `--images my_frames/`: use your own camera frames (needs `pip install pillow`). Real data
  gives much better INT8 calibration and a more honest accuracy check than random inputs.
- `--inputs data.npz`: arrays named like the model inputs, shaped `(N, *input_shape)`.
- `--input-shape images:1x3x320x320`: fix a dynamic input size.
- `--no-top1`: for detectors (YOLO etc.) where "top-1 class" doesn't apply; cosine and
  `--max-abs-err` still apply.
- `--percentile 99.9` / `--max-miss-rate 0.001`: stricter timing rules.

Every command writes a JSON report (`--out`), including the raw per-run latencies and the device
details, so results from your laptop and your Jetson can be compared later.

## Bring your own model

Anything exported to ONNX works. For a YOLO detector, on your laptop:

```bash
pip install ultralytics
yolo export model=yolov8n.pt format=onnx opset=12 imgsz=320     # opset 12 works with the Nano's TensorRT 8.2
verifystack tune yolov8n.onnx --no-top1 --budget-ms 50
```

## Tests

```bash
pip install -e ".[cpu,dev]"
pytest -q
```

Nothing is faked. The TensorRT tests need a real NVIDIA board and are skipped elsewhere; the
runtime tests need `./native/build.sh` first. On a board, run `./scripts/board_check.sh`.

## Project layout

```
verifystack/
  cli.py            command line
  profiler.py       layer 1
  verifier.py       layer 2
  backends/         layer 3: base.py (interface), ort_backend.py, tensorrt_backend.py, stubs.py
  tuner.py          layer 4 (+ CostModel hook for a future learned cost model)
  agent.py          layer 5 (Diagnoser interface, rule-based version, LLM stub)
  runtime.py        layer 6: overload test and job loop
  native.py         Python side of native/
  stats.py, data.py, models.py
native/
  sched/            deadline scheduler (Rust)
  kernels/          camera frame to model input (C++ and ARM assembly)
scripts/board_check.sh
tests/
docs/
```
