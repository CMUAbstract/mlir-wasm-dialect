// RUN: wasm-opt %s -split-input-file -verify-diagnostics

func.func @wrong_arity(%x: i32) -> i32 {
  // expected-error @+1 {{result arity mismatch: expected 1 but got 0}}
  wami.return
  return %x : i32
}

// -----

func.func @wrong_type(%x: i32, %y: i64) -> i32 {
  // expected-error @+1 {{result type mismatch}}
  wami.return %y : i64
  return %x : i32
}

// -----

// expected-error @+1 {{must be inside a function}}
wami.return
