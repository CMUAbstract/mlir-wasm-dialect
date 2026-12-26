// RUN: wasm-opt %s --convert-to-wasmstack -split-input-file -verify-diagnostics

module {
  wasmssa.func @reject_unlegalized_load_type() {
    %addr = wasmssa.const 16 : i32
    // expected-error @+1 {{unhandled operation in stackification emitter}}
    %v = wami.scalar_load %addr : i8
    wasmssa.return
  }
}

// -----

module {
  wasmssa.func @reject_unlegalized_wide_load_type() {
    %addr = wasmssa.const 16 : i32
    // expected-error @+1 {{unhandled operation in stackification emitter}}
    %v = wami.scalar_load %addr : f128
    wasmssa.return
  }
}
