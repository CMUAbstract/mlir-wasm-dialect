// RUN: wasm-opt %s --wami-convert-scf | FileCheck %s

// CHECK-LABEL: func.func @if_si32
// CHECK-NOT: arith.trunci
// CHECK: wasmssa.if
// CHECK: wasmssa.block_return %{{.*}} : i32
func.func @if_si32(%cond: i1, %a: si32, %b: si32) -> si32 {
  %x = scf.if %cond -> si32 {
    scf.yield %a : si32
  } else {
    scf.yield %b : si32
  }
  return %x : si32
}
