#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

MODE="${1:-all}"

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

BUILD_DIR="${BUILD_DIR:-build}"
NPROC="$(nproc 2>/dev/null || sysctl -n hw.ncpu 2>/dev/null || echo 1)"
BENCH="$BUILD_DIR/main_bench"

usage() {
  cat <<'EOF'
Usage: ./run.sh [MODE]

Modes:
  build      Configure and build main_bench (Release)
  smoke      Build and run quick RLWE / NTRU smoke bootstraps (2 chained rounds)
  bench      Build and run main single-LUT Tensor CRT benchmarks (RLWE & NTRU)
  dense      Build and run pure dense uniform-binary benchmarks (RLWE & NTRU)
  multilut   Build and run Cyclic CRT --multilut=16 benchmarks (RLWE & NTRU)
  carriers   Build and run cyclic / pm1 / tensor carrier comparison (RLWE & NTRU)
  all        Run smoke and main benchmarks (default)

Environment:
  CMAKE_ARGS  Extra CMake configure arguments
              (e.g. CMAKE_ARGS="-DDYADOCHE_FFT_BACKEND=PORTABLE" ./run.sh smoke)
  BUILD_DIR   Build directory (default: build)
EOF
}

build() {
  echo "==> Building DyadocHE..."
  cmake -S . -B "$BUILD_DIR" -DCMAKE_BUILD_TYPE=Release ${CMAKE_ARGS:-}
  cmake --build "$BUILD_DIR" -j"$NPROC"
}

run_case() {
  local set_name="$1"
  local out_name="$2"
  shift 2
  echo "  -> $set_name [$out_name]"
  "$BENCH" --set="$set_name" "$@" --json-out="results/$out_name.json"
}

run_smoke() {
  build
  echo "==> Running RLWE & NTRU smoke bootstraps (N=128, 2 chained rounds)..."
  "$BENCH" --set=SMOKE_RLWE --chain-rounds=2
  "$BENCH" --set=SMOKE_NTRU --chain-rounds=2
}

run_bench() {
  build
  mkdir -p results
  echo "==> Running main single-LUT Tensor CRT benchmarks (RLWE & NTRU)..."
  local s
  for s in RLWE_P4 RLWE_P5 RLWE_P6 RLWE_P7 RLWE_P8 NTRU_P6 NTRU_P7 NTRU_P8; do
    run_case "$s" "${s}_tensor" --crt=tensor --multilut=1
  done
}

run_dense() {
  build
  mkdir -p results
  echo "==> Running pure dense uniform-binary benchmarks (RLWE & NTRU)..."
  local s
  for s in DENSE_RLWE_P4 DENSE_RLWE_P5 DENSE_RLWE_P6 DENSE_RLWE_P7 \
           DENSE_NTRU_P5 DENSE_NTRU_P6 DENSE_NTRU_P7; do
    run_case "$s" "${s}_tensor" --crt=tensor --multilut=1
  done
}

run_multilut() {
  build
  mkdir -p results
  echo "==> Running Cyclic CRT --multilut=16 benchmarks (RLWE & NTRU)..."
  local s
  for s in RLWE_P4 RLWE_P5 RLWE_P6 RLWE_P7 RLWE_P8 NTRU_P6 NTRU_P7 NTRU_P8; do
    run_case "$s" "${s}_cyclic_multilut16" --crt=cyclic --multilut=16
  done
}

run_carriers() {
  build
  mkdir -p results
  echo "==> Running carrier comparison (cyclic / pm1 / tensor, RLWE & NTRU)..."
  local s c
  for s in RLWE_P6 NTRU_P6; do
    for c in cyclic pm1 tensor; do
      run_case "$s" "${s}_carrier_${c}" --crt="$c" --multilut=1
    done
  done
}

case "$MODE" in
  build)    build ;;
  smoke)    run_smoke ;;
  bench)    run_bench ;;
  dense)    run_dense ;;
  multilut) run_multilut ;;
  carriers) run_carriers ;;
  all)
    run_smoke
    run_bench
    ;;
  -h|--help|help)
    usage
    ;;
  *)
    echo "Unknown mode: $MODE" >&2
    usage >&2
    exit 1
    ;;
esac
