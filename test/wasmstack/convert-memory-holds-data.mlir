// RUN: wasm-opt %s --convert-to-wasmstack | FileCheck %s

// The segment ends at 1024 + 80000 bytes, in the second 64 KiB page.

// CHECK: wasmstack.memory @__linear_memory min = 2 max = 32767
wami.data @large = dense<0> : tensor<20000xi32> at 1024
wami.data @small = dense<0> : tensor<1xi32> at 81024
