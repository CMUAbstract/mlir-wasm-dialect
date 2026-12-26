// RUN: wasm-opt %s -split-input-file -verify-wasmstack -verify-diagnostics

// Rules of the WebAssembly validation algorithm. Modules without an
// expected-error are valid and must be accepted.

wasmstack.module @br_table_targets_must_be_labels {
  wasmstack.func @f : () -> () {
    wasmstack.block @b : ([]) -> [] {
      wasmstack.i32.const 0
      // expected-error @+1 {{attribute 'targets' failed to satisfy constraint: flat symbol ref array attribute}}
      wasmstack.br_table [1, 2] default @b
    }
  }
}
