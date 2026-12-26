// RUN: wasm-opt %s --wami-convert-all | FileCheck %s
// RUN: wasm-opt %s --wami-convert-all --convert-to-wasmstack --verify-wasmstack | FileCheck %s --check-prefix=STACK

// CHECK: wami.data @indices_data = dense<[1, -2]> : tensor<2xi32> at 1024
memref.global @indices : memref<2xindex> = dense<[1, -2]>
// CHECK: wami.data @flags_data = dense<[true, false]> : tensor<2xi1> at 1032
memref.global @flags : memref<2xi1> = dense<[true, false]>
// CHECK: wami.data @next_data = {{.*}} at 1034
memref.global @next : memref<2xi8> = dense<[1, 2]>

// CHECK-LABEL: wasmssa.func @load_store_i1
// CHECK-NOT: wasmssa.mul
// CHECK: wami.load %{{.*}} from i8 : i32
// CHECK: wami.store %{{.*}}, %{{.*}} to i8 : i32
// STACK-LABEL: wasmstack.func @load_store_i1
// STACK: wasmstack.i32.load8_u offset = 0 align = 1 : i32
// STACK: wasmstack.i32.store8 offset = 0 align = 1 : i32
func.func @load_store_i1(%m: memref<4xi1>, %i: index, %j: index) {
  %x = memref.load %m[%i] : memref<4xi1>
  memref.store %x, %m[%j] : memref<4xi1>
  return
}

// CHECK-LABEL: wasmssa.func @load_store_i16
// CHECK: %[[STRIDE:.*]] = wasmssa.const 2 : i32
// CHECK: wasmssa.mul %{{.*}} %[[STRIDE]]
// CHECK: wami.load %{{.*}} from i16 : i32
// CHECK: wami.store %{{.*}}, %{{.*}} to i16 : i32
// STACK-LABEL: wasmstack.func @load_store_i16
// STACK: wasmstack.i32.load16_u offset = 0 align = 2 : i32
// STACK: wasmstack.i32.store16 offset = 0 align = 2 : i32
func.func @load_store_i16(%m: memref<4xi16>, %i: index, %j: index) {
  %x = memref.load %m[%i] : memref<4xi16>
  memref.store %x, %m[%j] : memref<4xi16>
  return
}

// CHECK-LABEL: wasmssa.func @load_store_index
// CHECK: %[[STRIDE:.*]] = wasmssa.const 4 : i32
// CHECK: wasmssa.mul %{{.*}} %[[STRIDE]]
// CHECK: wami.load %{{.*}} : i32
// CHECK: wami.store %{{.*}}, %{{.*}} : i32
func.func @load_store_index(%m: memref<4xindex>, %i: index, %j: index) {
  %x = memref.load %m[%i] : memref<4xindex>
  memref.store %x, %m[%j] : memref<4xindex>
  return
}

// STACK: wasmstack.data @__linear_memory offset = 1032 "\01\00"
