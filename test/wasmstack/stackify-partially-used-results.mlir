// RUN: wasm-opt %s --convert-to-wasmstack --verify-wasmstack | FileCheck %s

// Unused results are dropped where they are popped, so that the used results
// below them reach their own locals.

wasmssa.import_func "f" from "env" as @f : () -> (i32, i64, i32)

// CHECK-LABEL: wasmstack.func @unused_middle_result
// CHECK: wasmstack.call @f
// CHECK-NEXT: wasmstack.local.set [[R2:[0-9]+]] : i32
// CHECK-NEXT: wasmstack.drop : i64
// CHECK-NEXT: wasmstack.local.set [[R0:[0-9]+]] : i32
// CHECK-NEXT: wasmstack.local.get [[R0]] : i32
// CHECK-NEXT: wasmstack.local.get [[R2]] : i32
// CHECK-NEXT: wasmstack.sub : i32
wasmssa.func @unused_middle_result() -> i32 {
  %r:3 = wasmssa.call @f() : () -> (i32, i64, i32)
  %d = wasmssa.sub %r#0 %r#2 : i32
  wasmssa.return %d : i32
}

// CHECK-LABEL: wasmstack.func @unused_last_results
// CHECK: wasmstack.call @f
// CHECK-NEXT: wasmstack.drop : i32
// CHECK-NEXT: wasmstack.drop : i64
// CHECK-NEXT: wasmstack.local.set [[R0:[0-9]+]] : i32
// CHECK-NEXT: wasmstack.local.get [[R0]] : i32
// CHECK-NEXT: wasmstack.return
wasmssa.func @unused_last_results() -> i32 {
  %r:3 = wasmssa.call @f() : () -> (i32, i64, i32)
  wasmssa.return %r#0 : i32
}

// CHECK-LABEL: wasmstack.func @unused_first_results
// CHECK: wasmstack.call @f
// CHECK-NEXT: wasmstack.local.set [[R2:[0-9]+]] : i32
// CHECK-NEXT: wasmstack.drop : i64
// CHECK-NEXT: wasmstack.drop : i32
// CHECK-NEXT: wasmstack.local.get [[R2]] : i32
// CHECK-NEXT: wasmstack.return
wasmssa.func @unused_first_results() -> i32 {
  %r:3 = wasmssa.call @f() : () -> (i32, i64, i32)
  wasmssa.return %r#2 : i32
}
