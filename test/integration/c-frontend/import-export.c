// RUN: %cir_clang %s -o - | wasm-opt %cir_to_wasmstack_pipeline | wasm-emit --mlir-to-wasm --relocatable -o %t.o
// RUN: %wasi_link %t.o -o %t.wasm
// RUN: wasm-objdump -x %t.wasm | FileCheck %s --check-prefix=MODULE
// RUN: %node %S/Inputs/run_with_host.mjs %t.wasm | FileCheck %s

// The attributes that name imports and exports. The host defines env.scale and
// host.log-value, and calls the exports.

// MODULE-LABEL: Import[
// MODULE-DAG:     <scale> <- env.scale
// MODULE-DAG:     <host_log> <- host.log-value
// MODULE-LABEL: Export[
// MODULE-DAG:     <twice> -> "exported-twice"
// MODULE-DAG:     <_start> -> "_start"
// MODULE-NOT:     hidden_helper
// MODULE:       Elem[

__attribute__((import_name("scale"))) int scale(int value);
__attribute__((import_module("host"), import_name("log-value"))) void
host_log(int value, double number);

int hidden_helper(int value) { return scale(value) + 1; }

__attribute__((export_name("exported-twice"))) int twice(int value) {
  return hidden_helper(value) * 2;
}

int main(void) {
  // An import can also be called through its address.
  void (*volatile log)(int, double) = host_log;
  host_log(scale(4), 0.5);
  log(twice(1), 1.5);
  return 0;
}

// CHECK:      log 40 0.5
// CHECK-NEXT: log 22 1.5
// CHECK-NEXT: exported-twice(5) = 102
