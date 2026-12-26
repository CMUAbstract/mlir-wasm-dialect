// RUN: wasm-opt %s --split-input-file --verify-diagnostics

func.func private @imported()
// expected-error@+1 {{alias target @imported does not reference a function definition}}
wami.func_alias @alias alias @imported : () -> ()

// -----

wasmssa.func @target() {
  wasmssa.return
}
// expected-error@+1 {{has type '() -> i32' but its target @target has type '() -> ()'}}
wami.func_alias @alias alias @target : () -> i32

// -----

func.func @target() {
  return
}
// expected-error@+1 {{cannot be both local and weak}}
wami.func_alias @alias alias @target : () -> () local weak
