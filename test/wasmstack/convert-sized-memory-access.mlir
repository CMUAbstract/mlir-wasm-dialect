// RUN: wasm-opt %s --convert-to-wasmstack --verify-wasmstack | FileCheck %s

// Every access width of wami.load and wami.store selects the matching
// WebAssembly instruction. The alignment hint defaults to the access width
// and never exceeds it.

module {
  // CHECK-LABEL: wasmstack.func @loads
  wasmssa.func @loads(%p: !wasmssa<local ref to i32>) {
    %a = wasmssa.local_get %p : !wasmssa<local ref to i32>
    // CHECK: wasmstack.i32.load offset = 0 align = 4 : i32
    %l0 = wami.load %a align 16 : i32
    // CHECK: wasmstack.i32.load8_u offset = 0 align = 1 : i32
    %l1 = wami.load %a from i8 : i32
    // CHECK: wasmstack.i32.load8_s offset = 0 align = 1 : i32
    %l2 = wami.load %a from i8 signed : i32
    // CHECK: wasmstack.i32.load16_u offset = 0 align = 2 : i32
    %l3 = wami.load %a from i16 : i32
    // CHECK: wasmstack.i32.load16_s offset = 0 align = 1 : i32
    %l4 = wami.load %a from i16 signed align 1 : i32
    // CHECK: wasmstack.i64.load offset = 0 align = 8 : i64
    %l5 = wami.load %a : i64
    // CHECK: wasmstack.f32.load offset = 0 align = 4 : f32
    %l6 = wami.load %a : f32
    // CHECK: wasmstack.f64.load offset = 0 align = 1 : f64
    %l7 = wami.load %a align 1 : f64
    wasmssa.return
  }

  // CHECK-LABEL: wasmstack.func @stores
  wasmssa.func @stores(%p: !wasmssa<local ref to i32>, %n: !wasmssa<local ref to i32>,
                       %w: !wasmssa<local ref to i64>, %f: !wasmssa<local ref to f32>,
                       %d: !wasmssa<local ref to f64>) {
    %a = wasmssa.local_get %p : !wasmssa<local ref to i32>
    %narrow = wasmssa.local_get %n : !wasmssa<local ref to i32>
    %wide = wasmssa.local_get %w : !wasmssa<local ref to i64>
    %single = wasmssa.local_get %f : !wasmssa<local ref to f32>
    %double = wasmssa.local_get %d : !wasmssa<local ref to f64>
    // CHECK: wasmstack.i32.store offset = 0 align = 4 : i32
    wami.store %a, %narrow : i32
    // CHECK: wasmstack.i32.store8 offset = 0 align = 1 : i32
    wami.store %a, %narrow to i8 : i32
    // CHECK: wasmstack.i32.store16 offset = 0 align = 2 : i32
    wami.store %a, %narrow to i16 : i32
    // CHECK: wasmstack.i32.store16 offset = 0 align = 1 : i32
    wami.store %a, %narrow to i16 align 1 : i32
    // CHECK: wasmstack.i64.store offset = 0 align = 4 : i64
    wami.store %a, %wide align 4 : i64
    // CHECK: wasmstack.f32.store offset = 0 align = 4 : f32
    wami.store %a, %single : f32
    // CHECK: wasmstack.f64.store offset = 0 align = 8 : f64
    wami.store %a, %double align 64 : f64
    wasmssa.return
  }
}
