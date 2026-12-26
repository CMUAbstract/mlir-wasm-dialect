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

// The read must stay before the write.
// CHECK-LABEL: wasmstack.func @read_before_write
// CHECK: wasmstack.local.get 0 : i32
// CHECK-NEXT: wasmstack.local.set [[OLD:[0-9]+]] : i32
// CHECK: wasmstack.local.set 0 : i32
// CHECK-NEXT: wasmstack.local.get [[OLD]] : i32
// CHECK-NEXT: wasmstack.return
wasmssa.func @read_before_write(%p: !wasmssa<local ref to i32>) -> i32 {
  %old = wasmssa.local_get %p : ref to i32
  %c7 = wasmssa.const 7 : i32
  wasmssa.local_set %p : ref to i32 to %c7 : i32
  wasmssa.return %old : i32
}
