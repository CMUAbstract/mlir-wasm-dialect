// RUN: wasm-emit %s --mlir-to-wasm -split-input-file -verify-diagnostics

wasmstack.module {
  wasmstack.memory @memory min = 1
  wasmstack.func @f : () -> i32 {
    wasmstack.i32.const 0
    // expected-error @+1 {{alignment 0 is not a power of two up to the natural alignment of 4}}
    wasmstack.i32.load offset = 0 align = 0 : i32
  }
}

// -----

wasmstack.module {
  wasmstack.memory @memory min = 1
  wasmstack.func @f : () -> f64 {
    wasmstack.i32.const 0
    // expected-error @+1 {{alignment 3 is not a power of two up to the natural alignment of 8}}
    wasmstack.f64.load offset = 0 align = 3 : f64
  }
}

// -----

wasmstack.module {
  wasmstack.memory @memory min = 1
  wasmstack.func @f : () -> () {
    wasmstack.i32.const 0
    wasmstack.i64.const 0
    // expected-error @+1 {{alignment 4 is not a power of two up to the natural alignment of 2}}
    wasmstack.i64.store16 offset = 0 align = 4 : i64
  }
}
