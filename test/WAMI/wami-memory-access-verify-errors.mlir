// RUN: wasm-opt %s -split-input-file -verify-diagnostics

func.func @load_i16(%addr: i32) {
  // expected-error @+1 {{'wami.load' op result #0 must be}}
  %v = wami.load %addr : i16
  return
}

// -----

func.func @store_i128(%addr: i32, %v: i128) {
  // expected-error @+1 {{'wami.store' op operand #1 must be}}
  wami.store %addr, %v : i128
  return
}
