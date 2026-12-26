// RUN: wasm-opt %s --convert-to-wasmstack --verify-wasmstack | FileCheck %s

// A cast between types with the same representation forwards the stack value.

// CHECK-LABEL: wasmstack.func @cast_consumes_tee
// CHECK: wasmstack.add : i32
// CHECK-NEXT: wasmstack.local.tee [[B:[0-9]+]] : i32
// CHECK-NEXT: wasmstack.local.get [[B]] : i32
// CHECK-NEXT: wasmstack.sub : i32
// CHECK-NEXT: wasmstack.return
wasmssa.func @cast_consumes_tee(%p: !wasmssa<local ref to i32>) -> i32 {
  %a = wasmssa.local_get %p : ref to i32
  %b = wasmssa.add %a %a : i32
  %c = builtin.unrealized_conversion_cast %b : i32 to index
  %d = builtin.unrealized_conversion_cast %c : index to i32
  %e = wasmssa.sub %d %b : i32
  wasmssa.return %e : i32
}

// CHECK-LABEL: wasmstack.func @cast_of_parameter
// CHECK-NEXT: wasmstack.local.get 0 : i32
// CHECK-NEXT: wasmstack.return
wasmssa.func @cast_of_parameter(%p: !wasmssa<local ref to i32>) -> i32 {
  %a = builtin.unrealized_conversion_cast %p : !wasmssa<local ref to i32> to i32
  wasmssa.return %a : i32
}
