// REQUIRES: wabt
// RUN: wasm-emit %s --mlir-to-wasm --relocatable -o %t.o
// RUN: wasm-objdump -x %t.o | FileCheck %s

// A function may have the name that the emitter gives to a data segment.

// CHECK: 0: F <.data.0> func=0
// CHECK: 1: F <caller> func=1
// CHECK: 2: D <.data.0> segment=0
// CHECK: R_WASM_FUNCTION_INDEX_LEB {{.*}} symbol=0 <.data.0>
// CHECK: R_WASM_MEMORY_ADDR_SLEB {{.*}} symbol=2 <.data.0>

wasmstack.module {
  wasmstack.memory @memory min = 1
  wasmstack.data @memory offset = 1024 "abcd"
  wasmstack.func @".data.0" : () -> () {
    wasmstack.return
  }
  wasmstack.func @caller : () -> () {
    wasmstack.call @".data.0" : () -> ()
    wasmstack.return
  }
}
