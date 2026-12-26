// REQUIRES: wasi_exec
// RUN: wasm-opt %s --wami-convert-all --reconcile-unrealized-casts --convert-to-wasmstack --verify-wasmstack | wasm-emit --mlir-to-wasm --relocatable -o %t.o
// RUN: wasm-validate %t.o
// RUN: %wasi_link %t.o -o %t.wasm
// RUN: wasm-validate %t.wasm
// RUN: %expect_exit 0 %run_wasi %t.wasm

// Weak references nobody defines resolve to a null address and a null table
// index instead of failing the link.

func.func private @optional_hook() -> i32 attributes {wasm.binding = "weak"}
wami.global private weak @optional_data external
func.func @__main_void() -> i32 {
  %hook = wami.func_address @optional_hook : i32
  %data = wami.symbol_address @optional_data : i32
  %sum = arith.addi %hook, %data : i32
  return %sum : i32
}
