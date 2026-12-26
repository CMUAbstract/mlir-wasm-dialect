// REQUIRES: wabt
// RUN: wasm-emit %s --mlir-to-wasm -o %t.wasm
// RUN: wasm-validate %t.wasm
// RUN: wasm-objdump -d %t.wasm | FileCheck %s

// Floating-point constants are written bit for bit: signalling NaNs keep
// their payload and 0.1f is the nearest float, not a rounded double.

// CHECK: 43 01 00 a0 7f {{ *}}| f32.const
// CHECK: 43 cd cc cc 3d {{ *}}| f32.const
// CHECK: 44 01 00 00 00 00 00 f4 7f {{ *}}| f64.const

wasmstack.module {
  wasmstack.func @constants : () -> () {
    wasmstack.f32.const 0x7FA00001
    wasmstack.drop : f32
    wasmstack.f32.const 0.1
    wasmstack.drop : f32
    wasmstack.f64.const 0x7FF4000000000001
    wasmstack.drop : f64
    wasmstack.return
  }
}
