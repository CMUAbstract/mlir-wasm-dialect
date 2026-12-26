// RUN: wasm-opt %s --split-input-file --verify-diagnostics --wami-convert-arith
// RUN: wasm-opt %s --split-input-file --verify-diagnostics --wami-convert-all

// Input outside the frontend contract is diagnosed instead of being
// miscompiled.

func.func @wide_multiply(%a: i64, %b: i64) -> i64 {
  // expected-error@+1 {{failed to legalize operation 'arith.mulsi_extended'}}
  %low, %high = arith.mulsi_extended %a, %b : i64
  return %high : i64
}

// -----

func.func private @fmod(f32, f32) -> f32

func.func @runtime_function_declared_with_other_signature(%a: f64) -> f64 {
  // expected-error@+1 {{failed to legalize operation 'arith.remf'}}
  %0 = arith.remf %a, %a : f64
  return %0 : f64
}

// -----

func.func @vector_constant() {
  // expected-error@+1 {{failed to legalize operation 'arith.constant'}}
  %0 = arith.constant dense<[1, 2, 3, 4]> : vector<4xi32>
  return
}
