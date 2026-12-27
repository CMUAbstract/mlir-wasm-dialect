// REQUIRES: wasi_exec
// RUN: %python %S/Inputs/early_returns.py 1000 | wasm-opt %core_contract_pipeline | wasm-emit --mlir-to-wasm --relocatable -o %t.o
// RUN: %wasi_link %t.o -o %t.wasm
// RUN: %expect_exit 99 %run_wasi %t.wasm
