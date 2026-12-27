// REQUIRES: wasi_exec
// RUN: %python %S/Inputs/switch_with_returns.py 2000 3 | wasm-opt %core_contract_pipeline -o %t.wasmstack.mlir
// RUN: FileCheck %s < %t.wasmstack.mlir
// RUN: wasm-emit %t.wasmstack.mlir --mlir-to-wasm --relocatable -o %t.o
// RUN: %wasi_link %t.o -o %t.wasm
// RUN: %expect_exit 0 %run_wasi %t.wasm

// The search passes its results from one level to the next in locals, but no
// more of them than one level needs are live at the same time.

// CHECK-LABEL: wasmstack.func @f
// CHECK-NOT:     wasmstack.local 3 :
// CHECK-LABEL: wasmstack.func @__main_void
