// RUN: wasm-opt %s --wami-convert-func | FileCheck %s
// RUN: wasm-opt %s --wami-convert-func | wasm-opt --convert-to-wasmstack | FileCheck %s --check-prefix=STACK

// Linkage of C functions survives the conversion to wasmssa and a textual
// round trip into the stackifier: `static` definitions stay local, weak
// definitions and weak undefined references stay weak.

// CHECK: wasmssa.import_func "optional_hook" from "env" as @optional_hook : () -> () {wasm.binding = "weak"}
// CHECK: wasmssa.import_func "required_hook" from "env" as @required_hook : () -> (){{$}}
// CHECK: wasmssa.import_func "host_function" from "env" as @host_function : () -> () {wasm.import_name = "host_function"}
// CHECK: wasmssa.func @static_helper() attributes {wasm.binding = "local"}
// CHECK: wasmssa.func @weak_default() attributes {wasm.binding = "weak"}
// CHECK: wasmssa.func @constructor() attributes {wasm.binding = "local", wasm.init_priority = 101 : i32}
// CHECK: wasmssa.func @global_function() {
// CHECK: wasmssa.func exported @exported_function() {
// CHECK: wasmssa.func @renamed_export() attributes {wasm.export_name = "entry"}

// STACK: wasmstack.import_func "optional_hook" from "env" as @optional_hook : () -> () weak
// STACK: wasmstack.import_func "required_hook" from "env" as @required_hook : () -> (){{$}}
// STACK: wasmstack.import_func "host_function" from "env" as @host_function : () -> () host
// STACK: wasmstack.func @static_helper : () -> () local {
// STACK: wasmstack.func @weak_default : () -> () weak {
// STACK: wasmstack.func @constructor : () -> () local init_priority(101) {
// STACK: wasmstack.func @global_function : () -> () {
// STACK: wasmstack.func @exported_function : () -> () export("exported_function") {
// STACK: wasmstack.func @renamed_export : () -> () export("entry") {

func.func private @optional_hook() attributes {wasm.binding = "weak"}
func.func private @required_hook()

// An import name makes this a function of the host, even if it is the name of
// the symbol.
func.func private @host_function() attributes {wasm.import_name = "host_function"}

func.func private @static_helper() {
  return
}

func.func @weak_default() attributes {wasm.binding = "weak"} {
  return
}

func.func private @constructor() attributes {wasm.init_priority = 101 : i32} {
  return
}

func.func @global_function() {
  return
}

// An export is visible outside of the object, so it overrides the visibility.
func.func private @exported_function() attributes {exported} {
  return
}

func.func private @renamed_export() attributes {wasm.export_name = "entry"} {
  return
}
