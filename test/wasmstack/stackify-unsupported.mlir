// RUN: wasm-opt %s -split-input-file --convert-to-wasmstack -verify-diagnostics

// Input that has no WebAssembly equivalent is diagnosed, not dropped.

wasmssa.func @load_i16(%p: !wasmssa<local ref to i32>) {
  %addr = wasmssa.local_get %p : ref to i32
  // expected-error @+1 {{unsupported load of type i16}}
  %v = wami.load %addr : i16
  wasmssa.return
}

// -----

wasmssa.func @store_v128(%p: !wasmssa<local ref to i32>, %q: !wasmssa<local ref to i128>) {
  %addr = wasmssa.local_get %p : ref to i32
  %v = wasmssa.local_get %q : ref to i128
  // expected-error @+1 {{unsupported store of type i128}}
  wami.store %addr, %v : i128
  wasmssa.return
}

// -----

wasmssa.func @trunc_to_i16(%p: !wasmssa<local ref to f32>) {
  %f = wasmssa.local_get %p : ref to f32
  // expected-error @+1 {{unsupported conversion from f32 to i16}}
  %v = wami.trunc_s %f : f32 to i16
  wasmssa.return
}
