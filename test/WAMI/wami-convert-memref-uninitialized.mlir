// RUN: wasm-opt %s --wami-convert-all | FileCheck %s

// CHECK: wami.data @buffer_data = dense<0> : tensor<4xi32> at 1024 base @buffer_base
// CHECK: wasmssa.global @buffer_base i32 : {
// CHECK-NEXT: wasmssa.const 1024 : i32
memref.global @buffer : memref<4xi32> = uninitialized

// CHECK: wami.data @next_data = {{.*}} at 1040
memref.global @next : memref<2xi32> = dense<[1, 2]>

// CHECK-LABEL: wasmssa.func @roundtrip
func.func @roundtrip(%v: i32) -> i32 {
  %m = memref.get_global @buffer : memref<4xi32>
  %c2 = arith.constant 2 : index
  // CHECK: wami.store
  memref.store %v, %m[%c2] : memref<4xi32>
  // CHECK: wami.load
  %x = memref.load %m[%c2] : memref<4xi32>
  return %x : i32
}
