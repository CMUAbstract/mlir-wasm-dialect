// RUN: wasm-emit %s --mlir-to-wasm -split-input-file -verify-diagnostics

wasmstack.module {
  wasmstack.func @f : () -> () {
    wasmstack.i32.const 0
    // expected-error @+1 {{unresolved table symbol 'missing'}}
    wasmstack.call_indirect @missing : () -> ()
    wasmstack.return
  }
}

// -----

wasmstack.module {
  // expected-error @+1 {{unresolved function symbol @missing}}
  wasmstack.table @table [@missing]
}
