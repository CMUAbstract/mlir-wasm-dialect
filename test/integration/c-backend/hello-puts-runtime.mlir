// REQUIRES: wasi_exec
// RUN: wasm-opt %s --wami-convert-all --reconcile-unrealized-casts --convert-to-wasmstack --verify-wasmstack | wasm-emit --mlir-to-wasm --relocatable -o %t.o
// RUN: wasm-validate %t.o
// RUN: %wasi_link %t.o -o %t.wasm
// RUN: wasm-validate %t.wasm
// RUN: %expect_exit 0 %run_wasi %t.wasm | FileCheck %s

// A string constant passed to libc: one local read-only data symbol, one
// undefined function, and crt1 entering through __main_void.

// CHECK: hello, world

wami.global private constant @".L.str" size 13 align 1 initializer "hello, world\00"
func.func private @puts(i32) -> i32
func.func @__main_void() -> i32 {
  %s = wami.symbol_address @".L.str" : i32
  %r = func.call @puts(%s) : (i32) -> i32
  %z = arith.constant 0 : i32
  return %z : i32
}
