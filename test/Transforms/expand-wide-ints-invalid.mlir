// RUN: wasm-opt %s --expand-wide-ints --split-input-file --verify-diagnostics

// expected-error@+1 {{result of type 'i128' is not supported: the C ABI returns it through memory}}
func.func @wide_result(%a: i128) -> i128 {
  return %a : i128
}

// -----

// expected-error@+1 {{result of type 'i96' is not supported: the C ABI returns it through memory}}
func.func private @wide_result_of_declaration() -> i96

// -----

// expected-error@+1 {{values of type 'i129' are not supported}}
func.func @wider_than_128_bits(%a: i129) -> i64 {
  %r = arith.trunci %a : i129 to i64
  return %r : i64
}

// -----

func.func @operation_without_expansion(%a: i128, %b: i128) -> i64 {
  // expected-error@+1 {{failed to legalize operation 'arith.ceildivsi'}}
  %q = arith.ceildivsi %a, %b : i128
  %r = arith.trunci %q : i128 to i64
  return %r : i64
}

// -----

func.func @float_type_without_runtime_function(%a: i128) -> f16 {
  // expected-error@+1 {{failed to legalize operation 'arith.sitofp'}}
  %f = arith.sitofp %a : i128 to f16
  return %f : f16
}

// -----

// expected-error@+1 {{runtime library function '__multi3' must have type '(i32, i64, i64, i64, i64) -> ()'}}
func.func private @__multi3(i32, i64, i64)

func.func @conflicting_declaration(%a: i128, %b: i128) -> i64 {
  // expected-error@+1 {{failed to legalize operation 'arith.muli'}}
  %product = arith.muli %a, %b : i128
  %r = arith.trunci %product : i128 to i64
  return %r : i64
}

// -----

// expected-error@+1 {{symbol '__divti3' must be a function: it names a runtime library function}}
wami.global @__divti3 size 4 align 4

func.func @conflicting_symbol(%a: i128, %b: i128) -> i64 {
  // expected-error@+1 {{failed to legalize operation 'arith.divsi'}}
  %quotient = arith.divsi %a, %b : i128
  %r = arith.trunci %quotient : i128 to i64
  return %r : i64
}
