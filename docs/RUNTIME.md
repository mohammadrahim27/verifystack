# Layer 6: several AI jobs on one chip

A drone runs several models on one small computer. When they ask for more than the chip has,
something is late. The runtime decides what.

## Try it

```bash
./native/build.sh                 # once per machine, needs g++ and cargo
verifystack overload --demo       # makes jobs that overload this machine, and runs them
verifystack overload jobs.json    # your own jobs
```

## Jobs file

```json
{"jobs": [
  {"name": "obstacles", "critical": true, "rate_hz": 30, "deadline_ms": 20, "camera": true,
   "model": "obstacles.onnx",
   "versions": [{"backend": "tensorrt", "config": {"precision": "fp16"}}]},
  {"name": "detector", "rate_hz": 15, "camera": true,
   "versions": [
     {"model": "yolo_640.onnx", "backend": "tensorrt", "config": {"precision": "fp16"}},
     {"model": "yolo_320.onnx", "backend": "tensorrt", "config": {"precision": "fp16"}}]}
]}
```

- `critical`: must be on time. Everything else gets the time that is left.
- `deadline_ms`: counted from the moment the frame arrives. Default: until the next frame.
- `versions`: best quality first. The scheduler picks one for every frame.
- `camera`: convert a uint8 camera frame to model input as part of the job, as a real program must.
- `images`: folder of real pictures for calibration and the answer check.

Model paths are relative to the jobs file.

## How it decides (`native/sched`, Rust)

A running model cannot be interrupted, so the check happens before starting one: *if I start this
now, do all critical jobs, including frames that have not arrived yet, still finish on time?* If
not, it tries a lighter version, and if none fits, the job waits. Costs come from recent runs, so
it follows the chip as it heats up.

**What is guaranteed:** if no run takes longer than its estimate, a normal job never makes a
critical job late. The tests check this on thousands of random overloads with a simulated clock.
**What is not:** a run slower than anything seen recently can still cause a miss. `--margin` makes
that rarer and leaves less time for normal jobs.

## First results

Two-core cloud CPU, ONNX Runtime, MobileNet-shaped models with random weights, 8 ms deadline for
the critical job, two runs of 12 s each. **Not Jetson numbers.** Share of critical frames missed:

| | full-size models (about 143% load) | lightest models only (about 53% load) |
|---|---|---|
| threads | 36% to 47% | 2.3% to 5.5% |
| fifo | 99% or more | 3.2% to 6.6% |
| deadline | 0.2% to 0.4% (it switched to lighter versions) | 0.0% to 0.2% |

Read this honestly:
- Most of the gain over threads comes from switching to lighter models. The scheduling itself
  accounts for the step from a few percent to near zero.
- It is not free. In deadline mode the normal jobs ran mostly on their light version and missed 4%
  to 23% of their frames. With the light models only, threads served the normal jobs better.
- With a relaxed 21 ms deadline, plain threads did not miss any critical frames either. The
  scheduler only helps when time is tight.

A GPU shares work differently from a CPU, so expect different numbers on a Jetson.

## Other chips

| Part | On a new chip |
|---|---|
| Scheduler (Rust) | Nothing to change |
| Camera kernel | The C++ version works anywhere, assembly is optional |
| Running models | Needs a backend in `verifystack/backends/` |

## Known limits

- One accelerator, one job at a time.
- The loop that starts models is Python. The scheduling decision takes about 2 microseconds, but
  the loop itself can add delays. A C++ loop comes next if the board shows it matters.
- A smaller version of a job is a different model, so its answers cannot be checked against the
  original. The report says "different model": measure its accuracy on labelled pictures.
