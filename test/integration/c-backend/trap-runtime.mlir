// REQUIRES: wasi_exec
// RUN: wasm-opt %s --wami-convert-all --reconcile-unrealized-casts --convert-to-wasmstack --verify-wasmstack | wasm-emit --mlir-to-wasm --relocatable -o %t.o
// RUN: wasm-validate %t.o
// RUN: %wasi_link %t.o -o %t.wasm
// RUN: wasm-validate %t.wasm
// RUN: %expect_exit 134 %run_wasi %t.wasm 2>&1 | FileCheck %s

// wami.trap in the middle of a block becomes a plain unreachable instruction.

// CHECK: trap: unreachable

func.func private @fail_unless(%condition: i1) {
  scf.if %condition {
  } else {
    wami.trap
  }
  return
}

func.func @__main_void() -> i32 {
  %holds = arith.constant true
  func.call @fail_unless(%holds) : (i1) -> ()
  %broken = arith.constant false
  func.call @fail_unless(%broken) : (i1) -> ()
  %status = arith.constant 0 : i32
  return %status : i32
}
