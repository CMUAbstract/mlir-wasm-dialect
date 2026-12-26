// REQUIRES: wabt
// RUN: wasm-opt %s --wami-convert-all --convert-to-wasmstack | FileCheck %s
// RUN: wasm-opt %s --wami-convert-all --convert-to-wasmstack | wasm-emit --mlir-to-wasm -o %t.wasm
// RUN: wasm-objdump -x %t.wasm | FileCheck %s --check-prefix=BINARY

// Zero-filled memory is described by its size, and takes no space in the
// standalone binary.

// CHECK: wasmstack.data @__linear_memory offset = 1024 "" size = 400 base @buffer_base
// CHECK: wasmstack.data @__linear_memory offset = 1424 "" size = 16 base @zeros_base
// CHECK: wasmstack.data @__linear_memory offset = 1440 "\01\00\00\00" base @one_base

// BINARY: segment[0] memory=0 size=0 - init i32=1024
// BINARY: segment[1] memory=0 size=0 - init i32=1424
// BINARY: segment[2] memory=0 size=4 - init i32=1440

memref.global @buffer : memref<100xi32> = uninitialized
memref.global @zeros : memref<2xi64> = dense<0>
memref.global @one : memref<1xi32> = dense<1>
