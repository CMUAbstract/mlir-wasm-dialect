// RUN: wasm-emit %s --mlir-to-wasm -o %t.wasm
// RUN: od -An -tx1 -v %t.wasm | tr -d ' \n' | FileCheck %s

// A type can only refer to earlier types, so @takes_ct has to follow @ct.
//   type[0] = func () -> ()              60 00 00
//   type[1] = cont 0                     5d 00
//   type[2] = func (ref null 1) -> ()    60 01 6301 00
//   type[3] = cont 2                     5d 02
// CHECK: 0061736d01000000010d046000005d0060016301005d02

wasmstack.module {
  wasmstack.type.func @ft = () -> ()
  wasmstack.type.func @takes_ct = (!wasmstack.contref<@ct>) -> ()
  wasmstack.type.cont @ct = cont @ft
  wasmstack.type.cont @takes_ct_cont = cont @takes_ct

  wasmstack.func @f : () -> () {
    wasmstack.return
  }
}
