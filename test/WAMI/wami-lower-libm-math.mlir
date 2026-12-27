// RUN: wasm-opt %s --wami-lower-libm-math | FileCheck %s

// CHECK-LABEL: func.func @libm(
// CHECK-SAME:      %[[F32:.*]]: f32, %[[F64:.*]]: f64)
// CHECK-NEXT:    call @fma(%[[F64]], %[[F64]], %[[F64]]) : (f64, f64, f64) -> f64
// CHECK-NEXT:    call @roundf(%[[F32]]) : (f32) -> f32
// CHECK-NEXT:    call @pow(%[[F64]], %[[F64]]) : (f64, f64) -> f64
// CHECK-NEXT:    call @expf(%[[F32]]) : (f32) -> f32
// CHECK-NEXT:    call @log(%[[F64]]) : (f64) -> f64
func.func @libm(%a: f32, %b: f64) -> (f64, f32, f64, f32, f64) {
  %0 = math.fma %b, %b, %b : f64
  %1 = math.round %a : f32
  %2 = math.powf %b, %b : f64
  %3 = math.exp %a : f32
  %4 = math.log %b : f64
  return %0, %1, %2, %3, %4 : f64, f32, f64, f32, f64
}

// Functions the module already declares are called as they are.
// CHECK-LABEL: func.func @reuse_declarations(
// CHECK-SAME:      %[[ARG:.*]]: f64)
// CHECK-NEXT:    %[[SIN0:.*]] = call @sin(%[[ARG]])
// CHECK-NEXT:    %[[SIN1:.*]] = call @sin(%[[SIN0]])
// CHECK-NEXT:    %[[COS0:.*]] = call @cos(%[[SIN1]])
// CHECK-NEXT:    call @cos(%[[COS0]])
func.func @reuse_declarations(%a: f64) -> f64 {
  %0 = math.sin %a : f64
  %1 = math.sin %0 : f64
  %2 = call @cos(%1) : (f64) -> f64
  %3 = math.cos %2 : f64
  return %3 : f64
}

// Operations with a WebAssembly instruction and types without a C library
// function of the f32/f64 families stay.
// CHECK-LABEL: func.func @kept(
// CHECK-NEXT:    math.sqrt
// CHECK-NEXT:    math.floor
// CHECK-NEXT:    math.exp {{.*}} : f128
func.func @kept(%a: f64, %b: f128) -> (f64, f64, f128) {
  %0 = math.sqrt %a : f64
  %1 = math.floor %a : f64
  %2 = math.exp %b : f128
  return %0, %1, %2 : f64, f64, f128
}

// CHECK-COUNT-1: func.func private @cos(f64) -> f64
func.func private @cos(f64) -> f64

// CHECK-DAG: func.func private @fma(f64, f64, f64) -> f64
// CHECK-DAG: func.func private @roundf(f32) -> f32
// CHECK-DAG: func.func private @pow(f64, f64) -> f64
// CHECK-DAG: func.func private @expf(f32) -> f32
// CHECK-DAG: func.func private @log(f64) -> f64
// CHECK-DAG: func.func private @sin(f64) -> f64
