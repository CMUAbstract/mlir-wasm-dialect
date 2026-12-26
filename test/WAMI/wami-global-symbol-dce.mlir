// RUN: wasm-opt %s --symbol-dce | FileCheck %s --implicit-check-not=unused_ --implicit-check-not=dead_global

// CHECK-DAG: wami.global private constant @used_by_relocation
wami.global private constant @used_by_relocation size 4 align 4 initializer "abcd"

// CHECK-DAG: wami.global private @used_by_symbol_address
wami.global private @used_by_symbol_address size 4 align 4

// CHECK-DAG: wami.global private @used_through_private_chain
wami.global private @used_through_private_chain size 4 align 4

// CHECK-DAG: wami.global private @private_link
wami.global private @private_link size 4 align 4 initializer "\00\00\00\00"
    relocations [#wami.relocation<offset = 0, kind = data, symbol = @used_through_private_chain>]

// CHECK-DAG: wami.global private @declaration_used_by_relocation external
wami.global private @declaration_used_by_relocation external

// CHECK-DAG: func.func private @function_used_by_relocation
func.func private @function_used_by_relocation() {
  return
}

// CHECK-DAG: wami.global @public_table
wami.global @public_table size 16 align 4
    initializer "\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00"
    relocations [
      #wami.relocation<offset = 0, kind = data, symbol = @used_by_relocation, addend = 1>,
      #wami.relocation<offset = 4, kind = function, symbol = @function_used_by_relocation>,
      #wami.relocation<offset = 8, kind = data, symbol = @declaration_used_by_relocation>,
      #wami.relocation<offset = 12, kind = data, symbol = @private_link>]

wami.global private @unused_private size 4 align 4
wami.global private @unused_declaration external
wami.global private @only_used_by_dead_global size 4 align 4
wami.global private @dead_global size 4 align 4 initializer "\00\00\00\00"
    relocations [#wami.relocation<offset = 0, kind = data, symbol = @only_used_by_dead_global>]

func.func private @unused_function() {
  return
}

// CHECK-DAG: func.func @public_user
func.func @public_user() -> i32 {
  %address = wami.symbol_address @used_by_symbol_address : i32
  return %address : i32
}
