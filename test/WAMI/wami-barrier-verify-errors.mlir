// RUN: wasm-opt %s -split-input-file -verify-diagnostics

wasmssa.func @no_terminator() -> i32 {
  %r = "wami.barrier"() ({
    // expected-error @+1 {{block with no terminator}}
    %c = wasmssa.const 1 : i32
  }) : () -> i32
  wasmssa.return %r : i32
}

// -----

wasmssa.func @empty_body() {
  // expected-error @+1 {{expects a non-empty block}}
  "wami.barrier"() ({
  ^bb0:
  }) : () -> ()
  wasmssa.return
}

// -----

wasmssa.func @wrong_terminator() {
  // expected-error @+1 {{barrier body must terminate with wami.barrier.yield}}
  "wami.barrier"() ({
    wasmssa.return
  }) : () -> ()
  wasmssa.return
}

// -----

wasmssa.func @valid() -> i32 {
  %r = "wami.barrier"() ({
    %c = wasmssa.const 1 : i32
    wami.barrier.yield %c : i32
  }) : () -> i32
  wasmssa.return %r : i32
}
