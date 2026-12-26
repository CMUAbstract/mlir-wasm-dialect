// RUN: wasm-opt %s --convert-to-wasmstack --verify-wasmstack | FileCheck %s

// Conversions select their instruction from the operand and result types.

module {
  // CHECK-LABEL: wasmstack.func @sign_extend_i32
  wasmssa.func @sign_extend_i32(%p: !wasmssa<local ref to i32>) -> i32 {
    %a = wasmssa.local_get %p : !wasmssa<local ref to i32>
    // CHECK: wasmstack.i32.extend8_s
    %b = wasmssa.extend 8 low bits from %a : i32
    // CHECK-NEXT: wasmstack.i32.extend16_s
    %c = wasmssa.extend 16 low bits from %b : i32
    wasmssa.return %c : i32
  }

  // CHECK-LABEL: wasmstack.func @sign_extend_i64
  wasmssa.func @sign_extend_i64(%p: !wasmssa<local ref to i64>) -> i64 {
    %a = wasmssa.local_get %p : !wasmssa<local ref to i64>
    // CHECK: wasmstack.i64.extend8_s
    %b = wasmssa.extend 8 low bits from %a : i64
    // CHECK-NEXT: wasmstack.i64.extend16_s
    %c = wasmssa.extend 16 low bits from %b : i64
    // CHECK-NEXT: wasmstack.i64.extend32_s
    %d = wasmssa.extend 32 low bits from %c : i64
    wasmssa.return %d : i64
  }

  // CHECK-LABEL: wasmstack.func @reinterpret
  wasmssa.func @reinterpret(%p: !wasmssa<local ref to f32>, %q: !wasmssa<local ref to f64>) -> f64 {
    %single = wasmssa.local_get %p : !wasmssa<local ref to f32>
    %double = wasmssa.local_get %q : !wasmssa<local ref to f64>
    // CHECK: wasmstack.i32.reinterpret_f32
    %a = wasmssa.reinterpret %single : f32 as i32
    // CHECK: wasmstack.f32.reinterpret_i32
    %b = wasmssa.reinterpret %a : i32 as f32
    // CHECK: wasmstack.i64.reinterpret_f64
    %c = wasmssa.reinterpret %double : f64 as i64
    // CHECK: wasmstack.f64.reinterpret_i64
    %d = wasmssa.reinterpret %c : i64 as f64
    wasmssa.return %d : f64
  }

  // CHECK-LABEL: wasmstack.func @trapping_truncation
  wasmssa.func @trapping_truncation(%p: !wasmssa<local ref to f32>, %q: !wasmssa<local ref to f64>) {
    %single = wasmssa.local_get %p : !wasmssa<local ref to f32>
    %double = wasmssa.local_get %q : !wasmssa<local ref to f64>
    // CHECK: wasmstack.i32.trunc_f32_s
    %a = wasmssa.trunc_si %single : f32 to i32
    // CHECK: wasmstack.i32.trunc_f32_u
    %b = wasmssa.trunc_ui %single : f32 to i32
    // CHECK: wasmstack.i32.trunc_f64_s
    %c = wasmssa.trunc_si %double : f64 to i32
    // CHECK: wasmstack.i32.trunc_f64_u
    %d = wasmssa.trunc_ui %double : f64 to i32
    // CHECK: wasmstack.i64.trunc_f32_s
    %e = wasmssa.trunc_si %single : f32 to i64
    // CHECK: wasmstack.i64.trunc_f32_u
    %f = wasmssa.trunc_ui %single : f32 to i64
    // CHECK: wasmstack.i64.trunc_f64_s
    %g = wasmssa.trunc_si %double : f64 to i64
    // CHECK: wasmstack.i64.trunc_f64_u
    %h = wasmssa.trunc_ui %double : f64 to i64
    wasmssa.return
  }

  // CHECK-LABEL: wasmstack.func @saturating_truncation
  wasmssa.func @saturating_truncation(%p: !wasmssa<local ref to f32>, %q: !wasmssa<local ref to f64>) {
    %single = wasmssa.local_get %p : !wasmssa<local ref to f32>
    %double = wasmssa.local_get %q : !wasmssa<local ref to f64>
    // CHECK: wasmstack.i32.trunc_sat_f32_s
    %a = wasmssa.trunc_sat_si %single : f32 to i32
    // CHECK: wasmstack.i32.trunc_sat_f32_u
    %b = wasmssa.trunc_sat_ui %single : f32 to i32
    // CHECK: wasmstack.i32.trunc_sat_f64_s
    %c = wasmssa.trunc_sat_si %double : f64 to i32
    // CHECK: wasmstack.i32.trunc_sat_f64_u
    %d = wasmssa.trunc_sat_ui %double : f64 to i32
    // CHECK: wasmstack.i64.trunc_sat_f32_s
    %e = wasmssa.trunc_sat_si %single : f32 to i64
    // CHECK: wasmstack.i64.trunc_sat_f32_u
    %f = wasmssa.trunc_sat_ui %single : f32 to i64
    // CHECK: wasmstack.i64.trunc_sat_f64_s
    %g = wasmssa.trunc_sat_si %double : f64 to i64
    // CHECK: wasmstack.i64.trunc_sat_f64_u
    %h = wasmssa.trunc_sat_ui %double : f64 to i64
    wasmssa.return
  }

  // CHECK-LABEL: wasmstack.func @rounding
  wasmssa.func @rounding(%p: !wasmssa<local ref to f64>) -> f64 {
    %a = wasmssa.local_get %p : !wasmssa<local ref to f64>
    // CHECK: wasmstack.nearest : f64
    %b = wasmssa.nearest %a : f64
    wasmssa.return %b : f64
  }

  // The condition is the last operand WebAssembly pops.
  // CHECK-LABEL: wasmstack.func @select
  wasmssa.func @select(%c: !wasmssa<local ref to i32>, %t: !wasmssa<local ref to i64>, %f: !wasmssa<local ref to i64>) -> i64 {
    %cond = wasmssa.local_get %c : !wasmssa<local ref to i32>
    %on_true = wasmssa.local_get %t : !wasmssa<local ref to i64>
    %on_false = wasmssa.local_get %f : !wasmssa<local ref to i64>
    // CHECK: wasmstack.local.get 1 : i64
    // CHECK-NEXT: wasmstack.local.get 2 : i64
    // CHECK-NEXT: wasmstack.local.get 0 : i32
    // CHECK-NEXT: wasmstack.select : i64
    %r = wasmssa.select %cond, %on_true, %on_false : i64
    wasmssa.return %r : i64
  }

  // A constant keeps its exact bit pattern, including NaN payloads.
  // CHECK-LABEL: wasmstack.func @exact_float_constants
  wasmssa.func @exact_float_constants() -> f32 {
    // CHECK: wasmstack.f32.const 0x7FC00001
    %nan = wasmssa.const 0x7FC00001 : f32
    wasmssa.return %nan : f32
  }
}
