#!/usr/bin/env bash
# Builds the native libraries for the machine this runs on, checks them, and puts
# them in verifystack/_lib. Needs g++ and cargo. Run it on the board itself.
set -euo pipefail
cd "$(dirname "$0")"
for tool in g++ cargo; do
    command -v "$tool" >/dev/null || { echo "missing: $tool  (sudo apt install g++ cargo)"; exit 1; }
done
out=../verifystack/_lib
mkdir -p "$out" build

flags="-std=c++17 -O3 -Wall -Wextra -ffp-contract=off -fPIC"
src="kernels/preprocess.cpp"
case "$(uname -m)" in aarch64|arm64) src="$src kernels/preprocess_arm64.S" ;; esac
# shellcheck disable=SC2086
g++ $flags $src kernels/check.cpp -o build/check
./build/check
# shellcheck disable=SC2086
g++ $flags -shared $src -o "$out/libvs_kernels.so"

(cd sched && cargo test --release --quiet && cargo build --release --quiet)
cp sched/target/release/libvs_sched.so "$out/"
echo "built for $(uname -m): $(ls "$out" | tr '\n' ' ')"
