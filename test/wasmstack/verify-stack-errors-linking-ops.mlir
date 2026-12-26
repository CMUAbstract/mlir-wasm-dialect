// RUN: wasm-opt %s -split-input-file --verify-wasmstack -verify-diagnostics

// The stack verifier knows the operand and result types of the bulk-memory,
// sign-extension, address and indirect-call instructions.

wasmstack.module {
  wasmstack.func @copy_needs_three : () -> () {
    wasmstack.i32.const 0
    wasmstack.i32.const 0
    // expected-error @+1 {{stack underflow: expected 'i32' but stack is empty at this frame level}}
    wasmstack.memory.copy
    wasmstack.return
  }
}

// -----

wasmstack.module {
  wasmstack.func @fill_wants_i32 : () -> () {
    wasmstack.i32.const 0
    wasmstack.i64.const 0
    wasmstack.i32.const 0
    // expected-error @+1 {{type mismatch: expected 'i32' but got 'i64'}}
    wasmstack.memory.fill
    wasmstack.return
  }
}

// -----

wasmstack.module {
  wasmstack.func @extend_wants_i64 : () -> i64 {
    wasmstack.i32.const 0
    // expected-error @+1 {{type mismatch: expected 'i64' but got 'i32'}}
    wasmstack.i64.extend32_s
    wasmstack.return
  }
}

// -----

wasmstack.module {
  wasmstack.func @address_is_i32 : () -> i64 {
    wasmstack.data_address @address_is_i32
    // expected-error @+1 {{type mismatch: expected 'i64' but got 'i32'}}
    wasmstack.return
  }
}

// -----

wasmstack.module {
  wasmstack.import_table "__indirect_function_table" from "env" as @table min = 0
  wasmstack.func @callee_index_is_i32 : () -> () {
    wasmstack.i32.const 1
    wasmstack.f32.const 1.0
    // expected-error @+1 {{type mismatch: expected 'i32' but got 'f32'}}
    wasmstack.call_indirect @table : (i32) -> ()
    wasmstack.return
  }
}
