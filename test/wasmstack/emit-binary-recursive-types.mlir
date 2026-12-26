// RUN: wasm-emit %s --mlir-to-wasm -o %t.wasm
// RUN: od -An -tx1 -v %t.wasm | tr -d ' \n' | FileCheck %s

// @ft and @ct refer to each other, so they share a recursion group.
//   type[0] = func () -> ()                60 00 00
//   rec group of 2                         4e 02
//     type[1] = func (ref null 2) -> ()      60 01 6302 00
//     type[2] = cont 1                       5d 01
// CHECK: 0061736d01000000010d026000004e0260016302005d01

wasmstack.module {
  wasmstack.type.func @ft = (!wasmstack.contref<@ct>) -> ()
  wasmstack.type.func @plain = () -> ()
  wasmstack.type.cont @ct = cont @ft

  wasmstack.func @f : (!wasmstack.contref<@ct>) -> () {
    wasmstack.return
  }
}
