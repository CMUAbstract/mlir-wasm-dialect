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

// -----

wasmstack.module {
  wasmstack.memory @memory min = 1
  wasmstack.global @base : i32 {
    wasmstack.i32.const 1028
  }
  // expected-error @+1 {{base @base must be initialized to the offset of the segment}}
  wasmstack.data @memory offset = 1024 "abcd" base @base
}

// -----

wasmstack.module {
  wasmstack.memory @memory min = 1
  wasmstack.global @a : i32 {
    wasmstack.i32.const 1024
  }
  wasmstack.global @base : i32 {
    wasmstack.global.get @a : i32
  }
  // expected-error @+1 {{base @base must be initialized to the offset of the segment}}
  wasmstack.data @memory offset = 1024 "abcd" base @base
}

// -----

wasmstack.module {
  wasmstack.memory @memory min = 1
  wasmstack.global @base : i32 {
    wasmstack.i32.const 1024
  }
  wasmstack.data @memory offset = 1024 "abcd" base @base
  // expected-error @+1 {{base @base must be initialized to the offset of the segment}}
  wasmstack.data @memory offset = 2048 "efgh" base @base
}

// -----

wasmstack.module {
  wasmstack.memory @memory min = 1
  wasmstack.global @base : i32 {
    wasmstack.i32.const 1024
    wasmstack.i32.const 4
    wasmstack.add : i32
  }
  // expected-error @+1 {{base @base must be initialized to the offset of the segment}}
  wasmstack.data @memory offset = 1024 "abcd" base @base
}
