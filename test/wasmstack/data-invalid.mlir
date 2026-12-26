// RUN: wasm-opt %s -split-input-file -verify-diagnostics

wasmstack.module {
  wasmstack.memory @memory min = 1
  // expected-error @+1 {{base @unknown must be an immutable i32 global that is not exported}}
  wasmstack.data @memory offset = 1024 "abcd" base @unknown
}

// -----

wasmstack.module {
  wasmstack.memory @memory min = 1
  wasmstack.global @base : i32 mutable {
    wasmstack.i32.const 1024
  }
  // expected-error @+1 {{base @base must be an immutable i32 global that is not exported}}
  wasmstack.data @memory offset = 1024 "abcd" base @base
}

// -----

wasmstack.module {
  wasmstack.memory @memory min = 1
  // expected-error @+1 {{size is smaller than the data}}
  wasmstack.data @memory offset = 1024 "abcd" size = 3
}
