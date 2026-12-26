// REQUIRES: wasi_exec
// RUN: %python %S/Inputs/early_returns.py 1000 > %t.mlir
// RUN: sh -c 'ulimit -s 1024 && "$0" "$@"' wasm-opt %t.mlir %core_contract_pipeline -o %t.wasmstack.mlir
// RUN: sh -c 'ulimit -s 1024 && "$0" "$@"' wasm-emit %t.wasmstack.mlir --mlir-to-wasm --relocatable -o %t.o
// RUN: %wasi_link %t.o -o %t.wasm
// RUN: %expect_exit 99 %run_wasi %t.wasm

// The tools recurse once per nested region, and do so on stacks of their own
// that do not depend on the stack limit they are started with.
