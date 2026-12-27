#!/usr/bin/env bash
# Everything to run on a new board, in order. Saves all output in board_results/.
# Usage: ./scripts/board_check.sh [seconds per overload mode, default 60]
set -uo pipefail
cd "$(dirname "$0")/.."
seconds=${1:-60}
dir=board_results/$(date +%Y%m%d_%H%M%S)
mkdir -p "$dir"
failed=()
step() {
    local name=$1; shift
    echo; echo "=== $name"
    "$@" 2>&1 | tee "$dir/$name.txt"
    [ "${PIPESTATUS[0]}" -eq 0 ] || failed+=("$name")
}
model=models/demo.onnx
step 1_build        ./native/build.sh
step 2_backends     verifystack backends
step 3_tests        python3 -m pytest -q -rs
step 4_camera       verifystack kernels
[ -f "$model" ] || verifystack make-model --out "$model"
if python3 -c 'from verifystack.backends import get_backend as g; import sys; sys.exit(not g("tensorrt").availability()[0])'; then
    step 5_fp16     verifystack verify "$model" --backend tensorrt --config precision=fp16 --budget-ms 33 --out "$dir/fp16.json"
else
    echo; echo "=== TensorRT is not ready here (see 2_backends), using the CPU instead"; failed+=(5_tensorrt)
fi
step 6_overload     verifystack overload --demo --seconds "$seconds" --out "$dir/overload.json"
echo; echo "saved in $dir"
if [ ${#failed[@]} -eq 0 ]; then echo "ALL STEPS PASSED"; else echo "NEEDS A LOOK: ${failed[*]}"; exit 1; fi
