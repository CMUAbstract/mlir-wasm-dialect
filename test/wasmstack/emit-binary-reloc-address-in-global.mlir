// RUN: wasm-emit %s --mlir-to-wasm --relocatable -split-input-file -verify-diagnostics

// Linkers patch the code and data sections only.
wasmstack.module {
  wasmstack.data_object @object size = 4 align = 4
  wasmstack.global @address : i32 {
    // expected-error @+1 {{cannot be relocated in a global initializer}}
    wasmstack.data_address @object
  }
}

// -----

wasmstack.module {
  wasmstack.func @f : () -> () {
    wasmstack.return
  }
  wasmstack.global @pointer : i32 {
    // expected-error @+1 {{cannot be relocated in a global initializer}}
    wasmstack.table_index @f
  }
}
