// RUN: not wasm-opt %s --wami-convert-func 2>&1 | FileCheck %s

// CHECK: error: failed to legalize operation 'func.call'
func.func @caller() {
  %x = func.call @callee() : () -> f16
  return
}

func.func private @callee() -> f16
