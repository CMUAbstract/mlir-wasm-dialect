// REQUIRES: wabt
// RUN: wasm-opt %s --verify-wasmstack | wasm-emit --mlir-to-wasm --relocatable -o %t.o
// RUN: wasm-validate %t.o
// RUN: wasm-objdump -d %t.o | FileCheck %s --check-prefix=CODE

// Opcode and log2 alignment immediate of every sized load and store.

// CODE-LABEL: <loads>:
// CODE: 28 02 00 {{ *}}| i32.load 2 0
// CODE: 2d 00 00 {{ *}}| i32.load8_u 0 0
// CODE: 2c 00 00 {{ *}}| i32.load8_s 0 0
// CODE: 2f 01 00 {{ *}}| i32.load16_u 1 0
// CODE: 2e 00 00 {{ *}}| i32.load16_s 0 0
// CODE: 29 03 00 {{ *}}| i64.load 3 0
// CODE: 31 00 00 {{ *}}| i64.load8_u 0 0
// CODE: 30 00 00 {{ *}}| i64.load8_s 0 0
// CODE: 33 01 00 {{ *}}| i64.load16_u 1 0
// CODE: 32 01 00 {{ *}}| i64.load16_s 1 0
// CODE: 35 02 00 {{ *}}| i64.load32_u 2 0
// CODE: 34 01 00 {{ *}}| i64.load32_s 1 0
// CODE: 2a 02 00 {{ *}}| f32.load 2 0
// CODE: 2b 00 00 {{ *}}| f64.load 0 0
// CODE-LABEL: <stores>:
// CODE: 36 02 00 {{ *}}| i32.store 2 0
// CODE: 3a 00 00 {{ *}}| i32.store8 0 0
// CODE: 3b 01 00 {{ *}}| i32.store16 1 0
// CODE: 37 02 00 {{ *}}| i64.store 2 0
// CODE: 3c 00 00 {{ *}}| i64.store8 0 0
// CODE: 3d 00 00 {{ *}}| i64.store16 0 0
// CODE: 3e 02 00 {{ *}}| i64.store32 2 0
// CODE: 38 02 00 {{ *}}| f32.store 2 0
// CODE: 39 03 00 {{ *}}| f64.store 3 0

wasmstack.module {
  wasmstack.memory @memory min = 1

  wasmstack.func @loads : (i32) -> () {
    wasmstack.local.get 0 : i32
    wasmstack.i32.load offset = 0 align = 4 : i32
    wasmstack.drop : i32
    wasmstack.local.get 0 : i32
    wasmstack.i32.load8_u offset = 0 align = 1 : i32
    wasmstack.drop : i32
    wasmstack.local.get 0 : i32
    wasmstack.i32.load8_s offset = 0 align = 1 : i32
    wasmstack.drop : i32
    wasmstack.local.get 0 : i32
    wasmstack.i32.load16_u offset = 0 align = 2 : i32
    wasmstack.drop : i32
    wasmstack.local.get 0 : i32
    wasmstack.i32.load16_s offset = 0 align = 1 : i32
    wasmstack.drop : i32
    wasmstack.local.get 0 : i32
    wasmstack.i64.load offset = 0 align = 8 : i64
    wasmstack.drop : i64
    wasmstack.local.get 0 : i32
    wasmstack.i64.load8_u offset = 0 align = 1 : i64
    wasmstack.drop : i64
    wasmstack.local.get 0 : i32
    wasmstack.i64.load8_s offset = 0 align = 1 : i64
    wasmstack.drop : i64
    wasmstack.local.get 0 : i32
    wasmstack.i64.load16_u offset = 0 align = 2 : i64
    wasmstack.drop : i64
    wasmstack.local.get 0 : i32
    wasmstack.i64.load16_s offset = 0 align = 2 : i64
    wasmstack.drop : i64
    wasmstack.local.get 0 : i32
    wasmstack.i64.load32_u offset = 0 align = 4 : i64
    wasmstack.drop : i64
    wasmstack.local.get 0 : i32
    wasmstack.i64.load32_s offset = 0 align = 2 : i64
    wasmstack.drop : i64
    wasmstack.local.get 0 : i32
    wasmstack.f32.load offset = 0 align = 4 : f32
    wasmstack.drop : f32
    wasmstack.local.get 0 : i32
    wasmstack.f64.load offset = 0 align = 1 : f64
    wasmstack.drop : f64
    wasmstack.return
  }

  wasmstack.func @stores : (i32, i32, i64, f32, f64) -> () {
    wasmstack.local.get 0 : i32
    wasmstack.local.get 1 : i32
    wasmstack.i32.store offset = 0 align = 4 : i32
    wasmstack.local.get 0 : i32
    wasmstack.local.get 1 : i32
    wasmstack.i32.store8 offset = 0 align = 1 : i32
    wasmstack.local.get 0 : i32
    wasmstack.local.get 1 : i32
    wasmstack.i32.store16 offset = 0 align = 2 : i32
    wasmstack.local.get 0 : i32
    wasmstack.local.get 2 : i64
    wasmstack.i64.store offset = 0 align = 4 : i64
    wasmstack.local.get 0 : i32
    wasmstack.local.get 2 : i64
    wasmstack.i64.store8 offset = 0 align = 1 : i64
    wasmstack.local.get 0 : i32
    wasmstack.local.get 2 : i64
    wasmstack.i64.store16 offset = 0 align = 1 : i64
    wasmstack.local.get 0 : i32
    wasmstack.local.get 2 : i64
    wasmstack.i64.store32 offset = 0 align = 4 : i64
    wasmstack.local.get 0 : i32
    wasmstack.local.get 3 : f32
    wasmstack.f32.store offset = 0 align = 4 : f32
    wasmstack.local.get 0 : i32
    wasmstack.local.get 4 : f64
    wasmstack.f64.store offset = 0 align = 8 : f64
    wasmstack.return
  }
}
