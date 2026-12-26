// RUN: wasm-opt %s --wami-convert-func | FileCheck %s
// RUN: wasm-opt %s --wami-convert-func --wami-convert-arith | FileCheck %s --check-prefix=SPLIT

// CHECK-LABEL: wasmssa.func @return_true
// CHECK: %[[TRUE:.*]] = arith.constant 1 : i32
// CHECK: wasmssa.return %[[TRUE]] : i32
// SPLIT-LABEL: wasmssa.func @return_true
// SPLIT-NOT: wasmssa.const -1
func.func @return_true() -> i1 {
  %true = arith.constant true
  return %true : i1
}
