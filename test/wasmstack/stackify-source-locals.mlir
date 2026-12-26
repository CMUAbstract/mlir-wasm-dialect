// RUN: wasm-opt %s --convert-to-wasmstack --verify-wasmstack | FileCheck %s

// Accesses to locals declared in the source function.

// CHECK-LABEL: wasmstack.func @single_use_local
// CHECK-NEXT: wasmstack.local 0 : i32
// CHECK-NEXT: wasmstack.local.get 0 : i32
// CHECK-NEXT: wasmstack.return
wasmssa.func @single_use_local() -> i32 {
  %l = wasmssa.local of type i32
  %v = wasmssa.local_get %l : ref to i32
  wasmssa.return %v : i32
}
