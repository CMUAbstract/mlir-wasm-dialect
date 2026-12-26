// REQUIRES: wizard_exec
// RUN: wasm-opt %s --verify-wasmstack | wasm-emit --mlir-to-wasm -o %t.wasm
// RUN: %run_wizard_bin --input %t.wasm --expect-i32 42 --quiet
//
// @first passes 40 to @second, which switches back with 41.

wasmstack.module {
  wasmstack.type.func @ft = (i32, !wasmstack.contref<@ct>) -> i32
  wasmstack.type.cont @ct = cont @ft
  wasmstack.tag @swap : () -> i32

  wasmstack.func @first : (i32, !wasmstack.contref<@ct>) -> i32 {
    wasmstack.local.get 0 : i32
    wasmstack.ref.func @second
    wasmstack.cont.new @ct
    wasmstack.switch @ct (tag: @swap)
    wasmstack.drop : !wasmstack.contref<@ct>
    wasmstack.i32.const 1
    wasmstack.add : i32
    wasmstack.return
  }

  wasmstack.func @second : (i32, !wasmstack.contref<@ct>) -> i32 {
    wasmstack.local.get 0 : i32
    wasmstack.i32.const 1
    wasmstack.add : i32
    wasmstack.local.get 1 : !wasmstack.contref<@ct>
    wasmstack.switch @ct (tag: @swap)
    wasmstack.unreachable
  }

  wasmstack.func @main : () -> i32 export("main") {
    wasmstack.i32.const 40
    wasmstack.ref.null : !wasmstack.contref<@ct>
    wasmstack.ref.func @first
    wasmstack.cont.new @ct
    wasmstack.resume @ct (@swap -> switch)
    wasmstack.return
  }
}
