// RUN: wasm-opt %s --wami-convert-all -split-input-file -verify-diagnostics

// expected-error @+1 {{failed to legalize operation 'func.func'}}
func.func @f16_param(%a: f16) {
  return
}

// -----

// expected-error @+1 {{failed to legalize operation 'func.func'}}
func.func @vector_param(%a: vector<4xi32>) {
  return
}

// -----

// expected-error @+1 {{failed to legalize operation 'func.func'}}
func.func @unranked_memref_param(%a: memref<*xi32>) {
  return
}

// -----

// expected-error @+1 {{failed to legalize operation 'func.func'}}
func.func @function_param(%a: () -> ()) {
  return
}

// -----

// expected-error @+1 {{failed to legalize operation 'func.func'}}
func.func private @f16_result() -> f16

// -----

func.func @f16_from_int(%a: i32) {
  // expected-error @+1 {{failed to legalize operation 'arith.sitofp'}}
  %x = arith.sitofp %a : i32 to f16
  return
}

// -----

func.func @f128_from_f32(%a: f32) {
  // expected-error @+1 {{failed to legalize operation 'arith.extf'}}
  %x = arith.extf %a : f32 to f128
  return
}

// -----

func.func @f16_from_f64(%a: f64) {
  // expected-error @+1 {{failed to legalize operation 'arith.truncf'}}
  %x = arith.truncf %a : f64 to f16
  return
}

// -----

func.func @f16_constant() {
  // expected-error @+1 {{failed to legalize operation 'arith.constant'}}
  %x = arith.constant 1.0 : f16
  return
}

// -----

func.func @i128_constant() {
  // expected-error @+1 {{failed to legalize operation 'arith.constant'}}
  %x = arith.constant 73786976294838206465 : i128
  return
}

// -----

func.func @i128_from_i64(%a: i64) {
  // expected-error @+1 {{failed to legalize operation 'arith.extui'}}
  %x = arith.extui %a : i64 to i128
  return
}

// -----

func.func @i8_negative_constant(%n: i8) -> i1 {
  // expected-error @+1 {{failed to legalize operation 'arith.constant'}}
  %m = arith.constant -2 : i8
  %x = arith.cmpi ult, %n, %m : i8
  return %x : i1
}
