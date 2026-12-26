// RUN: wasm-opt %s | FileCheck %s
// RUN: wasm-opt %s -mlir-print-op-generic | wasm-opt | FileCheck %s

// CHECK: wami.global @zero_initialized size 4 align 4
wami.global @zero_initialized size 4 align 4

// CHECK: wami.global public @explicitly_public size 4 align 4
wami.global public @explicitly_public size 4 align 4

// CHECK: wami.global @empty size 0 align 1
wami.global @empty size 0 align 1

// CHECK: wami.global private constant @greeting size 6 align 1 initializer "hello\00"
wami.global private constant @greeting size 6 align 1 initializer "hello\00"

// CHECK: wami.global weak @weak_default size 4 align 4 initializer "*\00\00\00"
wami.global weak @weak_default size 4 align 4 initializer "\2A\00\00\00"

// CHECK: wami.global weak constant retain @all_flags size 2 align 2 initializer "\FF\80"
wami.global weak constant retain @all_flags size 2 align 2 initializer "\FF\80"

// CHECK: wami.global private retain @kept size 1 align 1
wami.global private retain @kept size 1 align 1

// CHECK: wami.global constant @pointers size 12 align 4 initializer "\00\00\00\00\00\00\00\00\00\00\00\00" relocations [#wami.relocation<offset = 0, kind = function, symbol = @callback>, #wami.relocation<offset = 4, kind = data, symbol = @greeting, addend = 2>, #wami.relocation<offset = 8, kind = data, symbol = @stdout, addend = -4>]
wami.global constant @pointers size 12 align 4
    initializer "\00\00\00\00\00\00\00\00\00\00\00\00"
    relocations [
      #wami.relocation<offset = 0, kind = function, symbol = @callback>,
      #wami.relocation<offset = 4, kind = data, symbol = @greeting, addend = 2>,
      #wami.relocation<offset = 8, kind = data, symbol = @stdout, addend = -4>]

// CHECK: wami.global @self_reference size 4 align 4 initializer "\00\00\00\00" relocations [#wami.relocation<offset = 0, kind = data, symbol = @self_reference>]
wami.global @self_reference size 4 align 4 initializer "\00\00\00\00"
    relocations [#wami.relocation<offset = 0, kind = data, symbol = @self_reference, addend = 0>]

// CHECK: wami.global @imported_function_pointer size 4 align 4 initializer "\00\00\00\00" relocations [#wami.relocation<offset = 0, kind = function, symbol = @imported>]
wami.global @imported_function_pointer size 4 align 4 initializer "\00\00\00\00"
    relocations [#wami.relocation<offset = 0, kind = function, symbol = @imported>]

// CHECK: wami.global private retain @entry size 4 align 4 section "registry" initializer "\01\00\00\00"
wami.global private retain @entry size 4 align 4 section "registry" initializer "\01\00\00\00"

// CHECK: wami.global @zero_entry size 4 align 4 section "registry"
wami.global @zero_entry size 4 align 4 section "registry"

// CHECK: wami.global private @stdout external
wami.global private @stdout external

// CHECK: wami.global private weak constant @optional_table external
wami.global private weak constant @optional_table external

// CHECK: wami.global @counter_alias alias @zero_initialized
wami.global @counter_alias alias @zero_initialized

// CHECK: wami.global weak constant @weak_alias alias @greeting
wami.global weak constant @weak_alias alias @greeting

// CHECK: wami.global private @local_alias alias @kept
wami.global private @local_alias alias @kept

func.func @callback() {
  return
}

wasmssa.import_func "imported" from "env" as @imported : () -> ()

func.func @keep_declarations_alive() -> (i32, i32) {
  %stdout = wami.symbol_address @stdout : i32
  %table = wami.symbol_address @optional_table : i32
  return %stdout, %table : i32, i32
}

// CHECK-LABEL: func.func @address_of_alias
func.func @address_of_alias() -> i32 {
  // CHECK: wami.symbol_address @counter_alias : i32
  %address = wami.symbol_address @counter_alias : i32
  return %address : i32
}
