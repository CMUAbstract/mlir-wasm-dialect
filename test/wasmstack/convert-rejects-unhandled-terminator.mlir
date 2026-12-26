// RUN: wasm-opt %s --convert-to-wasmstack -verify-diagnostics

module {
  wasmssa.func @reject_unhandled_terminator() -> i32 {
    %a = wasmssa.const 1 : i32
    // expected-error @+1 {{unhandled terminator in stackification emitter}}
    cf.br ^next
  ^next:
    wasmssa.return %a : i32
  }
}
