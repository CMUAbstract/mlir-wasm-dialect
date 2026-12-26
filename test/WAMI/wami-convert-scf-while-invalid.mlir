// RUN: not wasm-opt %s --wami-convert-scf 2>&1 | FileCheck %s

// A loop result that is not one of the loop-carried values needs a
// placeholder on the never-executed path after the loop, which only exists
// for numeric types.
func.func @reference_result(%f: !wami.funcref<@callee>, %n: i32) -> !wami.funcref<@callee> {
  %zero = arith.constant 0 : i32
  %count, %last = scf.while (%i = %zero) : (i32) -> (i32, !wami.funcref<@callee>) {
    %continue = arith.cmpi slt, %i, %n : i32
    scf.condition(%continue) %i, %f : i32, !wami.funcref<@callee>
  } do {
  ^bb0(%carried: i32, %unused: !wami.funcref<@callee>):
    scf.yield %carried : i32
  }
  return %last : !wami.funcref<@callee>
}

// CHECK: failed to legalize operation 'scf.while'
