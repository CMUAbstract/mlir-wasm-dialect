// RUN: wasm-opt %s --convert-to-wasmstack --verify-wasmstack | FileCheck %s

// A constant with several uses is rematerialized next to its later use. The
// earlier use must not be left reading a local that is only written further
// down.

// CHECK-LABEL: wasmstack.func @constant_used_before_and_after_a_load
// CHECK: wasmstack.f64.const 2.500000e+00
// CHECK: wasmstack.f64.store
// CHECK: wasmstack.f64.load
// CHECK-NEXT: wasmstack.f64.const 2.500000e+00
// CHECK-NEXT: wasmstack.mul : f64

module {
  wami.global private @buffer size 8 align 8
  wasmssa.import_func "check" from "env" as @check : (i32, i32) -> ()

  wasmssa.func @constant_used_before_and_after_a_load() -> i32 {
    %address = wami.symbol_address @buffer : i32
    %ratio = wasmssa.const 2.500000e+00 : f64
    wami.store %address, %ratio : f64
    %reloaded = wami.load %address : f64
    %scaled = wasmssa.mul %reloaded %ratio : f64
    %truncated = wasmssa.trunc_sat_si %scaled : f64 to i32
    %expected = wasmssa.const 6 : i32
    wasmssa.call @check(%truncated, %expected) : (i32, i32) -> ()
    %status = wasmssa.const 0 : i32
    wasmssa.return %status : i32
  }
}
