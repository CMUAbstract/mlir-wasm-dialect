// REQUIRES: wabt, wasm_ld
// RUN: wasm-emit %s --mlir-to-wasm --relocatable -o %t.f.o
// RUN: sed 's/@f/@g/' %s | wasm-emit --mlir-to-wasm --relocatable -o %t.g.o
// RUN: wasm-ld --no-entry --export=f --export=g %t.f.o %t.g.o -o %t.wasm
// RUN: wasm-validate %t.wasm
// RUN: wasm-objdump -x -d %t.wasm | FileCheck %s

// Every object keeps its own table.

// CHECK: Table[2]:
// CHECK: <f>:
// CHECK: call_indirect 0
// CHECK: <g>:
// CHECK: call_indirect 1

wasmstack.module {
  wasmstack.func @f : () -> () {
    wasmstack.i32.const 0
    wasmstack.call_indirect @table : () -> ()
    wasmstack.return
  }
}
