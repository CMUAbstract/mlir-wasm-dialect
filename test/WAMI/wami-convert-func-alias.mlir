// RUN: wasm-opt %s --wami-convert-func --split-input-file --verify-diagnostics | FileCheck %s

// A bodiless function with wasm.alias_of names an existing definition and must
// not become an import. Without wasm.binding it is global, although MLIR makes
// every declaration private.

// CHECK: wami.func_alias @global_alias alias @target : (i32) -> i32{{$}}
// CHECK: wami.func_alias @weak_alias alias @target : (i32) -> i32 weak{{$}}
// CHECK: wami.func_alias @static_alias alias @target : (i32) -> i32 local{{$}}
// CHECK-NOT: import_func
// CHECK: wasmssa.func @target(
// CHECK: wami.func_address @static_alias
// CHECK: wasmssa.call @weak_alias
func.func private @global_alias(i32) -> i32 attributes {wasm.alias_of = @target}
func.func private @weak_alias(i32) -> i32 attributes {wasm.alias_of = @target, wasm.binding = "weak"}
func.func private @static_alias(i32) -> i32 attributes {wasm.alias_of = @target, wasm.binding = "local"}

func.func @target(%x: i32) -> i32 attributes {wasm.retain} {
  return %x : i32
}

func.func @uses() -> i32 {
  %address = wami.func_address @static_alias : i32
  %result = func.call @weak_alias(%address) : (i32) -> i32
  return %result : i32
}

// -----

// expected-error@+2 {{wasm.alias_of must be a flat symbol reference, but got "target"}}
// expected-error@+1 {{failed to legalize operation 'func.func'}}
func.func private @malformed_target() attributes {wasm.alias_of = "target"}

// -----

func.func @target() {
  return
}
// expected-error@+2 {{a function with wasm.alias_of must not have a body}}
// expected-error@+1 {{failed to legalize operation 'func.func'}}
func.func @alias_with_a_body() attributes {wasm.alias_of = @target} {
  return
}
