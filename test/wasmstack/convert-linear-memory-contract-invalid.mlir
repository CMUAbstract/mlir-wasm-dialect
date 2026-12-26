// RUN: wasm-opt %s --convert-to-wasmstack -split-input-file -verify-diagnostics

module {
  // expected-error @+1 {{wasm.binding must be "weak" or "local", but got "strong"}}
  wasmssa.func @unknown_binding() attributes {wasm.binding = "strong"} {
    wasmssa.return
  }
}

// -----

module {
  // expected-error @+1 {{wasm.init_priority must be a non-negative 32-bit integer, but got -1 : i32}}
  wasmssa.func @negative_priority() attributes {wasm.init_priority = -1 : i32} {
    wasmssa.return
  }
}

// -----

module {
  // expected-error @+1 {{an init function must have type () -> ()}}
  wasmssa.func @constructor_with_argument(%x: !wasmssa<local ref to i32>) attributes {wasm.init_priority = 5 : i32} {
    wasmssa.return
  }
}

// -----

module {
  // expected-error @+1 {{an imported function cannot be a constructor}}
  wasmssa.import_func "f" from "env" as @imported_constructor : () -> () {wasm.init_priority = 5 : i32}
  wasmssa.func @user() {
    wasmssa.return
  }
}

// -----

module {
  // expected-error @+1 {{an imported function cannot have local binding}}
  wasmssa.import_func "f" from "env" as @local_import : () -> () {wasm.binding = "local"}
  wasmssa.func @user() {
    wasmssa.return
  }
}

// -----

module {
  // expected-error @+1 {{symbol '__stack_pointer' is reserved for the linker runtime}}
  wasmssa.func @__stack_pointer() -> i32 {
    %sp = wami.stack_save : i32
    wasmssa.return %sp : i32
  }
}

// -----

module {
  // expected-error @+1 {{symbol '__indirect_function_table' is reserved for the linker runtime}}
  wasmssa.func @__indirect_function_table() -> i32 {
    %f = wami.func_address @__indirect_function_table : i32
    wasmssa.return %f : i32
  }
}
