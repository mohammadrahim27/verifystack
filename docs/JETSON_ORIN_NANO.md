# Running on the Jetson Orin Nano Super

For JetPack 6 (Ubuntu 22.04, Python 3.10, TensorRT 10). The original Jetson Nano is a different,
older board: see [JETSON_NANO.md](JETSON_NANO.md).

**None of this has run on the board yet.** The steps below are the first real test.

## 1. Install

```bash
cat /etc/nv_tegra_release        # R36.x = JetPack 6
sudo apt update
sudo apt install -y g++ cargo python3-venv python3-dev python3-libnvinfer git

git clone https://github.com/mohammadrahim27/verifystack.git && cd verifystack
python3 -m venv --system-site-packages .venv      # so it can see JetPack's TensorRT
source .venv/bin/activate
export PATH=/usr/local/cuda/bin:$PATH
pip install "numpy<2" pycuda
pip install -e ".[cpu,dev]" "numpy<2"
```

## 2. Lock the clocks

Otherwise the chip changes speed while you measure.

```bash
grep "POWER_MODEL ID" /etc/nvpmodel.conf   # list this board's power modes
sudo nvpmodel -m <ID of the MAXN mode>
sudo jetson_clocks
```

## 3. Run everything

```bash
./scripts/board_check.sh
```

It builds the native code on the board, runs every test (including the real TensorRT ones that
are skipped elsewhere), checks the ARM assembly, and runs the overload test. Everything is saved
in `board_results/`. If a step fails, keep that folder: the text files say what went wrong.

Then try your own jobs: see [RUNTIME.md](RUNTIME.md).

## 4. Longer runs

`./scripts/board_check.sh 600` runs each overload mode for 10 minutes, long enough for the chip to
heat up. The report shows the temperature, the GPU clock and over-current events when the board
exposes them. Also try it without `jetson_clocks`, since a drone will not run with locked clocks.
