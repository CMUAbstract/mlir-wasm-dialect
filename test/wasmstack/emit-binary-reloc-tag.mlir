// REQUIRES: wabt
// RUN: wasm-emit %s --mlir-to-wasm --relocatable -o %t.o
// RUN: wasm-objdump -x %t.o | FileCheck %s

// The linker renumbers tags, so references to them need relocations.

// CHECK: symbol table [count=3]
// CHECK: 1: E <first> tag=0
// CHECK: 2: E <second> tag=1
// CHECK: R_WASM_TAG_INDEX_LEB {{.*}} symbol=2 <second>

wasmstack.module {
  wasmstack.tag @first : () -> ()
  wasmstack.tag @second : () -> ()
  wasmstack.func @f : () -> () {
    wasmstack.suspend @second
    wasmstack.return
  }
}
