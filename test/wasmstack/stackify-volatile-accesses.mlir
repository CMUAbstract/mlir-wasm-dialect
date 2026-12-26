// RUN: wasm-opt %s --convert-to-wasmstack --verify-wasmstack | FileCheck %s

// Volatile accesses keep their order, even when the first loaded value is the
// second operand of its user.

// CHECK-LABEL: wasmstack.func @volatile_loads
// CHECK: wasmstack.local.get 0 : i32
// CHECK-NEXT: wasmstack.i32.load
// CHECK-NEXT: wasmstack.local.set [[FIRST:[0-9]+]] : i32
// CHECK-NEXT: wasmstack.local.get 1 : i32
// CHECK-NEXT: wasmstack.i32.load
// CHECK-NEXT: wasmstack.local.get [[FIRST]] : i32
// CHECK-NEXT: wasmstack.sub : i32
wasmssa.func @volatile_loads(%p: !wasmssa<local ref to i32>, %q: !wasmssa<local ref to i32>) -> i32 {
  %a = wasmssa.local_get %p : ref to i32
  %b = wasmssa.local_get %q : ref to i32
  %first = wami.load %a volatile : i32
  %second = wami.load %b volatile : i32
  %d = wasmssa.sub %second %first : i32
  wasmssa.return %d : i32
}
