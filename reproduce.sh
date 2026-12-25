#!/bin/bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")" && pwd)"
POLYBENCH_DIR="$REPO_ROOT/benchmark/polybench"
EXECUTOR_DIR="$REPO_ROOT/toolchain/wasmtime-executor"
RESULTS_DIR="${RESULTS_DIR:-$REPO_ROOT/results}"
PERF_LOG="$RESULTS_DIR/perf.jsonl"

SIZE="${SIZE:-small}"
DEVICE="${DEVICE:-local_wasmtime}"
ITERATIONS="${ITERATIONS:-10}"
WARMUP="${WARMUP:-3}"
JOBS="${JOBS:-1}"
BENCHMARK_FILTER="${BENCHMARK_FILTER:-.}"
BINARYEN_OPT_LEVELS=(0 2 4)
LLVM_OPT_LEVEL=3

usage() {
    cat <<EOF
Usage: $0 [all|build|correctness|perf|plot|stack-switching]...

  build            Build WAMI tools and the wasmtime executor
  correctness      Differential test of polybench/small (WAMI vs LLVM)
  perf             Measure polybench execution time (WAMI vs LLVM)
  plot             Plot the measurements of the last perf run
  stack-switching  Run stack-switching and coroutine lit tests on Wizard Engine
  all              Everything above, in this order (default)

Required environment: MLIR_DIR, WASI_SDK_PATH, WIZARD_ENGINE_DIR
Optional environment: SIZE=$SIZE DEVICE=$DEVICE ITERATIONS=$ITERATIONS
                      WARMUP=$WARMUP JOBS=$JOBS BENCHMARK_FILTER=<regex>
                      RESULTS_DIR=$RESULTS_DIR
EOF
}

use_toolchain() {
    : "${MLIR_DIR:?MLIR_DIR must point to <llvm-install>/lib/cmake/mlir}"
    : "${WASI_SDK_PATH:?WASI_SDK_PATH must point to a wasi-sdk install}"
    export WASI_SDK_PATH
    LLVM_BIN_DIR="$(cd "$MLIR_DIR/../../../bin" && pwd)"
    export PATH="$LLVM_BIN_DIR:$PATH"
    mkdir -p "$RESULTS_DIR"
}

build() {
    cmake -G Ninja -S "$REPO_ROOT" -B "$REPO_ROOT/build" \
        -DMLIR_DIR="$MLIR_DIR" \
        -DLLVM_EXTERNAL_LIT="$(command -v lit)" \
        -DCMAKE_BUILD_TYPE=Release
    cmake --build "$REPO_ROOT/build"
    (cd "$EXECUTOR_DIR" && cargo +nightly build --quiet --release)
}

correctness() {
    "$POLYBENCH_DIR/validate_small_correctness.py" --filter "$BENCHMARK_FILTER" |
        tee "$RESULTS_DIR/correctness.log"
}

perf() {
    local levels
    levels="$(printf '%s\n' "${BINARYEN_OPT_LEVELS[@]}" | jq -sc .)"
    rm -f "$PERF_LOG"
    (
        cd "$POLYBENCH_DIR"
        ./gencmds.py --skip-build --iterations="$ITERATIONS" --warmup="$WARMUP" |
            jq -c --arg device "$DEVICE" --arg size "$SIZE" \
                --arg filter "$BENCHMARK_FILTER" --argjson levels "$levels" \
                --argjson llvm_opt_level "$LLVM_OPT_LEVEL" '
                select(.device == $device and .size == $size)
                | select(.tag | test($filter))
                | select(.binaryen_opt_level as $level | $levels | index($level))
                | select(.compiler == "wami" or .llvm_opt_level == $llvm_opt_level)' |
            ./runcmds.py --silent --jobs "$JOBS" --output "$PERF_LOG"
    )
    "$POLYBENCH_DIR/parse_log.py" "$PERF_LOG" | tee "$RESULTS_DIR/perf.tsv"
}

plot() {
    local level mode aot_flag
    for level in "${BINARYEN_OPT_LEVELS[@]}"; do
        for mode in interpreter aot; do
            aot_flag=()
            if [ "$mode" = aot ]; then aot_flag=(--aot); fi
            MPLBACKEND=Agg "$POLYBENCH_DIR/plot_bar_chart.py" "$PERF_LOG" \
                "${aot_flag[@]}" --binaryen-opt-level "$level" --normalize \
                -o "$RESULTS_DIR/perf-$mode-binaryen-O$level.png" >/dev/null
        done
    done
    ls "$RESULTS_DIR"/perf-*.png
}

stack_switching() {
    : "${WIZARD_ENGINE_DIR:?WIZARD_ENGINE_DIR must point to a built wizard-engine}"
    export WIZARD_ENGINE_DIR
    RUN_WIZARD_STACK_SWITCHING=1 lit -v \
        "$REPO_ROOT/build/test/integration/stack-switching" \
        "$REPO_ROOT/build/test/integration/coro" |
        tee "$RESULTS_DIR/stack-switching.log"
}

run_step() {
    case "$1" in
    build) build ;;
    correctness) correctness ;;
    perf) perf ;;
    plot) plot ;;
    stack-switching) stack_switching ;;
    all)
        build
        correctness
        perf
        plot
        stack_switching
        ;;
    *)
        usage
        exit 1
        ;;
    esac
}

if [ "$#" -eq 0 ]; then set -- all; fi
case "$1" in -h | --help)
    usage
    exit 0
    ;;
esac
use_toolchain
for step in "$@"; do
    run_step "$step"
done
