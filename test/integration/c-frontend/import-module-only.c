// RUN: %cir_clang %s -o - | wasm-opt %cir_to_wasmstack_pipeline | wasm-emit --mlir-to-wasm --relocatable -o %t.o
// RUN: not %wasi_link %t.o -o %t.wasm 2>&1 | FileCheck %s
// RUN: %wasi_clang -c %s -o %t.ref.o
// RUN: not %wasi_link %t.ref.o -o %t.ref.wasm 2>&1 | FileCheck %s

// Without an import_name, the function has to be defined by another object.

// CHECK: undefined symbol: missing

__attribute__((import_module("host"))) int missing(int value);

int main(void) { return missing(3); }
