# Running verifystack on a Jetson Nano

This guide is for the **original Jetson Nano** (4 GB or 2 GB). Its last supported software is
JetPack 4.6.x, which means **Ubuntu 18.04, Python 3.6, CUDA 10.2, TensorRT 8.2**. verifystack is
written to work within those limits.

If you have a **Jetson Orin Nano** instead (JetPack 5/6, Python 3.8/3.10, TensorRT 8.5/10), the
same steps work, and INT8 is available too.

Check what you have:

```bash
cat /etc/nv_tegra_release                 # R32.x = JetPack 4.x (original Nano)
python3 --version                         # 3.6.9 on JetPack 4.6
python3 -c "import tensorrt; print(tensorrt.__version__)"   # 8.2.x
```

## 1. Set the Nano up for honest timing

The Nano changes its clock speed with temperature and load. If you don't fix the clocks, the
measurements wander and you see jitter that isn't the model's fault.

```bash
sudo nvpmodel -m 0        # MAXN, the 10 W mode (use a 5V/4A barrel-jack supply, not micro-USB)
sudo jetson_clocks        # pin CPU/GPU/memory clocks at max
sudo tegrastats           # optional, in a second terminal: watch temperature and GPU load
```

A fan helps. If the board gets hot it throttles, and your p99 gets worse over a long run.

## 2. Install

TensorRT's Python package lives in the system Python, so the virtual environment must be allowed
to see it (`--system-site-packages`). Also use the system numpy from apt: some pip numpy builds
crash on the Nano with "Illegal instruction".

```bash
sudo apt-get update
sudo apt-get install -y python3-pip python3-venv python3-dev python3-numpy git

git clone https://github.com/mohammadrahim27/verifystack.git
cd verifystack
python3 -m venv --system-site-packages .venv
source .venv/bin/activate
pip install --upgrade "pip<22"            # pip 21.x is the last that supports Python 3.6

# pycuda: TensorRT needs it here to move data to/from the GPU. It compiles, ~10 minutes.
export PATH=/usr/local/cuda/bin:$PATH
export CPATH=/usr/local/cuda/include:$CPATH
export LIBRARY_PATH=/usr/local/cuda/lib64:$LIBRARY_PATH
pip install "pycuda<2022.2"

pip install -e .
verifystack backends
```

`verifystack backends` should show `tensorrt  ready`.

Optional extras:
- **ONNX Runtime with CUDA** (adds the `ort-cuda` backend and the CPU reference): NVIDIA's
  prebuilt wheels for JetPack 4.6 / Python 3.6 are listed on the
  [Jetson Zoo](https://elinux.org/Jetson_Zoo#ONNX_Runtime) page. Download the `cp36` wheel and
  `pip install` it.
- **onnx** (to build the demo model on the Nano): `pip install onnx==1.11.0`. You don't need it
  if you make models on your laptop and copy them over.

## 3. Get a model onto the Nano

Easiest: make or export it on your laptop and copy it.

```bash
# on your laptop
verifystack make-model --out models/demo.onnx          # or fetch-model / your own YOLO export
scp models/demo.onnx <user>@<nano-ip>:~/verifystack/models/
```

Use ONNX **opset 13 or lower**: TensorRT 8.2 doesn't understand newer ones.

## 4. Run it

```bash
cd ~/verifystack && source .venv/bin/activate

# Layer 1: how fast and how steady is plain FP32 on the GPU? (first run builds the engine: 1-5 min)
verifystack profile models/demo.onnx --backend tensorrt --runs 1000 --layers --out nano_fp32.json

# Simulate a 30 fps camera instead of back-to-back runs
verifystack profile models/demo.onnx --backend tensorrt --config precision=fp16 --rate-hz 30 --runs 1000

# Layer 2: is FP16 still the same model, and does it make a 33 ms budget?
verifystack verify models/demo.onnx --backend tensorrt --config precision=fp16 --budget-ms 33

# Layer 4: try everything, keep the best verified p99
verifystack tune models/demo.onnx --backends tensorrt,ort-cpu --budget-ms 33 --out-dir nano_results
```

What to expect on the original Nano:
- **FP16 is the big win** (often around 2x faster than FP32 on the GPU).
- **INT8 is not offered**: the Nano's Maxwell GPU has no fast INT8, so TensorRT can't use it.
  The tuner skips it automatically. (Orin boards do support INT8.)
- Engines are cached in `.verifystack_cache/`, so only the first run of each setting is slow.
  Delete that folder after a JetPack/TensorRT upgrade.
- If ONNX Runtime isn't installed, the reference "truth" for verification is TensorRT FP32.
- Out of memory during the engine build? Add swap (`sudo fallocate -l 4G /swapfile && sudo chmod
  600 /swapfile && sudo mkswap /swapfile && sudo swapon /swapfile`) and close the desktop
  (`sudo systemctl isolate multi-user.target`).

## 5. Compare with NVIDIA's own tool

`trtexec` ships with JetPack and is a good sanity check for the numbers:

```bash
/usr/src/tensorrt/bin/trtexec --onnx=models/demo.onnx --fp16 --iterations=1000 --percentile=99
```

verifystack's numbers will be a little higher, because it includes copying the input to the GPU
and the output back (which your drone software also has to pay for). trtexec reports GPU compute
time separately.

## What has and hasn't been tested

- Tested: everything on a laptop CPU with ONNX Runtime; the TensorRT code paths against a fake
  TensorRT 8.2 API (`tests/fake_trt.py`); the code is checked to need nothing newer than Python 3.6.
- **Not yet tested on a real Jetson.** The TensorRT backend follows the TensorRT 8.2 Python API
  (and the newer TensorRT 10 API), but the first real run on your Nano is the real test. If
  something fails, save the full error text: that's exactly the kind of failure layer 5 is meant
  to learn from.
