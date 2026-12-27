#!/usr/bin/env bash
# Executes expand-wide-ints / expand-f128 output against a reference compiler.
#
# The generated operations are expanded by wasm-opt, lowered to a wasm object
# through upstream MLIR and LLVM, so that a mismatch can only come from the
# expansion and not from the WAMI backend, linked with compiler-rt and
# wasi-libc, and compared on a grid of inputs with the same operations compiled
# from C by wasi-sdk clang.
# Linking against the real runtime also checks every libcall signature: wasm-ld
# reports a signature mismatch between a declaration and its definition.
#
# usage: run.sh <wasm-opt> <llvm-bin-dir> <wasi-sdk-dir> <run_wasi.mjs> <work-dir>
set -euo pipefail

wasm_opt=$1
PATH="$2:$PATH"
wasi_sdk=$3
run_wasi=$4
work=$5
here=$(cd "$(dirname "$0")" && pwd)
sysroot_lib=$wasi_sdk/share/wasi-sysroot/lib/wasm32-wasi
builtins=$("$wasi_sdk/bin/clang" --target=wasm32-wasi --rtlib=compiler-rt -print-libgcc-file-name)

mkdir -p "$work"
python3 "$here/generate.py" "$work/ops.mlir" "$work/harness.c"
"$wasi_sdk/bin/clang" --target=wasm32-wasi -O0 -c "$work/harness.c" -o "$work/harness.o"

run_pass_order() {
  local name=$1
  shift
  "$wasm_opt" "$work/ops.mlir" "$@" |
    python3 "$here/wami_memory_to_llvm.py" >"$work/$name.llvm.mlir"
  mlir-opt "$work/$name.llvm.mlir" --convert-scf-to-cf \
    --convert-math-to-llvm --convert-arith-to-llvm --convert-func-to-llvm \
    --convert-cf-to-llvm --reconcile-unrealized-casts |
    mlir-translate --mlir-to-llvmir >"$work/$name.ll"
  llc -mtriple=wasm32-wasi -O0 -filetype=obj "$work/$name.ll" -o "$work/$name.o"
  "$wasi_sdk/bin/wasm-ld" -m wasm32 --fatal-warnings -L"$sysroot_lib" \
    "$sysroot_lib/crt1-command.o" "$work/harness.o" "$work/$name.o" -lc \
    "$builtins" \
    --stack-first -z stack-size=8388608 -o "$work/$name.wasm"
  echo "== $name: $*"
  node "$run_wasi" "$work/$name.wasm"
}

run_pass_order f128-first --expand-f128 --expand-wide-ints
run_pass_order wide-ints-first --expand-wide-ints --expand-f128
