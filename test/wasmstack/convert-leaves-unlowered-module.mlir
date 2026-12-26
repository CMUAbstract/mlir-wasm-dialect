// RUN: wasm-opt %s --convert-to-wasmstack | FileCheck %s

// Nothing here has been lowered to wasmssa or wami, so there is nothing to
// stackify.

// CHECK-NOT: wasmstack.module
// CHECK: func.func @unlowered
// CHECK-NOT: wasmstack.module

func.func @unlowered() {
  return
}
