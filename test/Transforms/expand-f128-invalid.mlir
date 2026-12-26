// RUN: wasm-opt %s --expand-f128 --split-input-file --verify-diagnostics

// expected-error@+1 {{result of type 'f128' is not supported: the C ABI returns it through memory}}
func.func @f128_result(%a: f128) -> f128 {
  return %a : f128
}

// -----

func.func @operation_without_expansion(%a: f128, %p: i32) {
  // expected-error@+1 {{failed to legalize operation 'math.rsqrt'}}
  %r = math.rsqrt %a : f128
  wami.scalar_store %p, %r : f128
  return
}

// -----

func.func @library_has_no_roundevenl(%a: f128, %p: i32) {
  // expected-error@+1 {{failed to legalize operation 'math.roundeven'}}
  %r = math.roundeven %a : f128
  wami.scalar_store %p, %r : f128
  return
}

// -----

func.func @power_with_64_bit_exponent(%a: f128, %n: i64, %p: i32) {
  // expected-error@+1 {{failed to legalize operation 'math.fpowi'}}
  %r = math.fpowi %a, %n : f128, i64
  wami.scalar_store %p, %r : f128
  return
}

// -----

func.func @extension_from_half(%a: f16, %p: i32) {
  // expected-error@+1 {{failed to legalize operation 'arith.extf'}}
  %r = arith.extf %a : f16 to f128
  wami.scalar_store %p, %r : f128
  return
}

// -----

func.func @integer_wider_than_128_bits(%a: f128) -> i129 {
  // expected-error@+1 {{failed to legalize operation 'arith.fptosi'}}
  %r = arith.fptosi %a : f128 to i129
  return %r : i129
}

// -----

// expected-error@+1 {{runtime library function '__addtf3' must have type '(i32, i64, i64, i64, i64) -> ()'}}
func.func private @__addtf3(f128, f128) -> i64

func.func @conflicting_declaration(%a: f128, %p: i32) {
  // expected-error@+1 {{failed to legalize operation 'arith.addf'}}
  %r = arith.addf %a, %a : f128
  wami.scalar_store %p, %r : f128
  return
}
