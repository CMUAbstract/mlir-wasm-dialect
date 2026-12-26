// RUN: wasm-opt %s --wami-convert-all --convert-to-wasmstack | FileCheck %s

// The memory is large enough for all data segments.

// CHECK: wasmstack.memory @__linear_memory min = 2
// CHECK: wasmstack.data @__linear_memory offset = 1024 "" size = 80000
// CHECK: wasmstack.data @__linear_memory offset = 81024 "\04\00\00\00\05\00\00\00"

memref.global @a : memref<20000xi32> = uninitialized
memref.global @b : memref<2xi32> = dense<[4, 5]>
