// RUN: wasm-emit %s --mlir-to-wasm -o %t.wasm
// RUN: od -An -tx1 -v %t.wasm | tr -d ' \n' | FileCheck %s

// Reference operands need the typed select (1c) with its result type; numeric
// operands keep the untyped one (1b).

// CHECK: 2000200020011c0163010f0b
// CHECK-SAME: 2000200020001b0f0b

wasmstack.module {
  wasmstack.type.func @ft = () -> ()
  wasmstack.type.cont @ct = cont @ft
  wasmstack.func @select_cont : (!wasmstack.contref<@ct>, i32) -> !wasmstack.contref<@ct> {
    wasmstack.local.get 0 : !wasmstack.contref<@ct>
    wasmstack.local.get 0 : !wasmstack.contref<@ct>
    wasmstack.local.get 1 : i32
    wasmstack.select : !wasmstack.contref<@ct>
    wasmstack.return
  }
  wasmstack.func @select_i32 : (i32) -> i32 {
    wasmstack.local.get 0 : i32
    wasmstack.local.get 0 : i32
    wasmstack.local.get 0 : i32
    wasmstack.select : i32
    wasmstack.return
  }
}
