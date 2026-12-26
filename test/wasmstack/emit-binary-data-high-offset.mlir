// REQUIRES: wabt
// RUN: wasm-emit %s --mlir-to-wasm -o %t.wasm
// RUN: wasm-validate %t.wasm
// RUN: wasm-objdump -x %t.wasm | FileCheck %s

// An address in the upper half of the memory is a negative i32.const.
// CHECK: Data[1]:
// CHECK-NEXT: segment[0] memory=0 size=4 - init i32=2147483648

wasmstack.module {
  wasmstack.memory @memory min = 32769
  wasmstack.data @memory offset = 0x80000000 "abcd"
}
