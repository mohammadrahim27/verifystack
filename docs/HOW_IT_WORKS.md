# How verifystack works, in plain English

## The problem

A drone team trains a vision model on a big GPU. Then they need it on the drone's small chip
(Jetson, Qualcomm, Hailo, ...). Each chip has its own engine, and each engine has its own
settings. Lower precision (FP16, INT8) makes models faster but can quietly change their answers.
And speed isn't one number: a model that usually takes 10 ms but sometimes takes 40 ms can make
the flight controller act on a late answer.

verifystack answers three questions for any model on any supported chip:
1. **How fast is it, including the slow outliers?** (profiler)
2. **Is the optimized model still the same model, and always on time?** (verifier)
3. **Which settings give the best worst-case speed that still passes?** (tuner)

## Words you'll see

- **Inference**: running the model once on one input (one camera frame).
- **Latency**: how long one inference takes, in milliseconds (ms).
- **p50 / p99**: sort all the timings. p50 is the middle one (typical). p99 is the one that's
  slower than 99% of runs. For real-time systems, p99 and max matter more than the average.
- **Jitter**: how much timing varies. We report p99 minus p50.
- **Budget / deadline**: the time you can afford per frame. At 30 fps that's 33 ms, minus
  whatever else the drone has to do in that frame.
- **FP32 / FP16 / INT8**: how many bits each number uses. Fewer bits = faster and smaller, but
  less exact. INT8 needs **calibration**: the engine looks at sample inputs to choose how to squeeze
  the numbers into 8 bits.
- **Engine / backend**: the software that runs the model on a chip (TensorRT for NVIDIA GPUs,
  ONNX Runtime for CPUs, QNN for Qualcomm, HailoRT for Hailo).
- **ONNX**: a standard file format for models. Every backend here reads it.

## Layer 1: profiler (`verifystack/profiler.py`)

1. Warm up: run the model a few times without timing it (the first runs are slow while caches
   and clocks settle).
2. Time each of N runs with a high-resolution clock. The clock starts before the input is copied
   to the chip and stops after the output is back in normal memory, because that's what your
   drone software actually waits for.
3. Optionally run at a fixed rate (`--rate-hz 30`) like a real camera. Back-to-back runs can look
   better than reality.
4. Ask the backend for per-layer times (ONNX Runtime's profiler, TensorRT's `IProfiler`), to see
   *where* the time goes.
5. Save everything, raw timings included, with details of the device it ran on.

## Layer 2: verifier (`verifystack/verifier.py`), the core of the product

1. Run the **original** model in FP32 on the same inputs. That's the reference: the "truth".
2. Run the **optimized** model on the same inputs.
3. Compare outputs:
   - *cosine similarity*: do the outputs point the same way? 1.0 = identical.
   - *max absolute error*: the single biggest difference.
   - *top-1 agreement*: for classifiers, how often both pick the same class.
4. If the outputs match, time it (layer 1) and check pXX latency against the budget.
5. PASS only if every check passes. Each check is listed with its value and limit.

This is what a customer would pay for: a signed-off answer to "can I ship this model on this
chip with these settings?"

## Layer 3: backends (`verifystack/backends/`)

Every engine is wrapped in the same small interface (`base.py`):
- `availability()`: can it run on this machine? If not, why not.
- `config_space()`: which settings may the tuner try.
- `prepare(model, config)`: compile/optimize the model and return something with `run(input)`.

Adding a chip = writing one new file. `stubs.py` has notes on how Qualcomm QNN and Hailo will
plug in. `accuracy_keys` tells the tuner which settings change the model's numbers (precision)
and which only change speed (threads), so it doesn't re-check accuracy needlessly.

If you write your own compiler, it can become a backend too: wrap it in this interface and the
profiler, verifier and tuner work on it unchanged.

## Layer 4: tuner (`verifystack/tuner.py`)

1. Compute the reference outputs once.
2. For each backend and each config: build it, verify it, record the result.
3. If a config fails accuracy, skip other configs with the same numerics (only their speed
   settings differ, so their answers would be identical).
4. Pick the passing config with the lowest p99. Save `best_config.json`.

Today it tries every config because the lists are short. The `CostModel` class is where a
**learned cost model** goes later: it predicts which configs will be fast, so the tuner can
search much bigger spaces (per-layer precision, operator fusion choices, thread pinning)
without timing everything. Every real measurement is fed back to it through `update()`.

## Layer 5: diagnoser (`verifystack/agent.py`), designed, rules only for now

When a config fails, the tuner hands the failure (stage, config, error text, verifier report,
model summary) to a `Diagnoser`, which returns proposed fixes as config changes. Each proposed
fix is tried **and must pass the verifier**, so a bad suggestion can't ship.

`RuleBasedDiagnoser` covers common cases (INT8 lost accuracy: keep the first and last layers in
FP32; chip has no INT8: use FP16; parser errors: re-export with an older opset).
`LLMDiagnoser` is the planned version: same input and output, with an LLM reading logs and
reports. The verifier gate is what makes it safe to let an LLM propose changes.

## What's next (suggested order)

1. Run it on your Nano with a real model (MobileNetV2, then a small YOLO) and keep the reports.
2. Real calibration and test data: frames from your own drone camera via `--images`.
3. A Qualcomm QNN backend (VOXL 2 is common on drones), starting with ONNX Runtime's QNN provider.
4. Per-layer mixed precision in the tuner (search which layers stay FP16/FP32).
5. Output to PX4: publish detections with timestamps and the measured worst-case latency, so the
   flight controller knows how old each answer is.
6. The learned cost model, then the LLM diagnoser.
