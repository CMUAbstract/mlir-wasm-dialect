// RUN: wasm-opt %s --verify-wasmstack | FileCheck %s --check-prefix=ROUNDTRIP
// RUN: wasm-opt %s --verify-wasmstack | wasm-opt --verify-wasmstack | FileCheck %s --check-prefix=ROUNDTRIP

// The linker-level wasmstack operations print in the form they parse from and
// pass stack verification.

// ROUNDTRIP: wasmstack.import_func "hook" from "env" as @hook : () -> () weak
// ROUNDTRIP: wasmstack.import_global "__stack_pointer" from "env" as @__stack_pointer : i32 mutable
// ROUNDTRIP: wasmstack.import_table "__indirect_function_table" from "env" as @__indirect_function_table min = 0
// ROUNDTRIP: wasmstack.data_object @message local constant size = 3 align = 1 "hi\00"
// ROUNDTRIP: wasmstack.data_object @zeroes weak retain size = 16 align = 8
// ROUNDTRIP: wasmstack.data_object @pointers size = 8 align = 4 "\00\00\00\00\00\00\00\00" relocations [#wasmstack.address_reloc<offset = 0, symbol = @message, addend = 1>, #wasmstack.function_reloc<offset = 4, symbol = @callee>]
// ROUNDTRIP: wasmstack.data_object @entry local retain size = 4 align = 4 section = "registry" "\01\00\00\00"
// ROUNDTRIP: wasmstack.data_import @stdout
// ROUNDTRIP: wasmstack.data_import @optional weak
// ROUNDTRIP: wasmstack.func @callee : (i32) -> i32 local {
// ROUNDTRIP: wasmstack.i32.extend8_s
// ROUNDTRIP: wasmstack.i32.extend16_s
// ROUNDTRIP: wasmstack.func @weak_default : () -> () weak {
// ROUNDTRIP: wasmstack.func @constructor : () -> () local init_priority(65535) {
// ROUNDTRIP: wasmstack.i64.extend8_s
// ROUNDTRIP: wasmstack.i64.extend16_s
// ROUNDTRIP: wasmstack.i64.extend32_s
// ROUNDTRIP: wasmstack.func @main : () -> i32 export("main") {
// ROUNDTRIP: wasmstack.data_address @pointers
// ROUNDTRIP: wasmstack.data_address @message addend = 2
// ROUNDTRIP: wasmstack.memory.copy
// ROUNDTRIP: wasmstack.memory.fill
// ROUNDTRIP: wasmstack.table_index @callee
// ROUNDTRIP: wasmstack.call_indirect @__indirect_function_table : (i32) -> i32

wasmstack.module {
  wasmstack.import_func "puts" from "env" as @puts : (i32) -> i32
  wasmstack.import_func "hook" from "env" as @hook : () -> () weak
  wasmstack.import_global "__stack_pointer" from "env" as @__stack_pointer : i32 mutable
  wasmstack.import_table "__indirect_function_table" from "env" as @__indirect_function_table min = 0
  wasmstack.data_object @message local constant size = 3 align = 1 "hi\00"
  wasmstack.data_object @zeroes weak retain size = 16 align = 8
  wasmstack.data_object @pointers size = 8 align = 4 "\00\00\00\00\00\00\00\00" relocations [#wasmstack.address_reloc<offset = 0, symbol = @message, addend = 1>, #wasmstack.function_reloc<offset = 4, symbol = @callee>]
  wasmstack.data_object @entry local retain size = 4 align = 4 section = "registry" "\01\00\00\00"
  wasmstack.data_import @stdout
  wasmstack.data_import @optional weak

  wasmstack.func @callee : (i32) -> i32 local {
    wasmstack.local.get 0 : i32
    wasmstack.i32.extend8_s
    wasmstack.i32.extend16_s
    wasmstack.return
  }

  wasmstack.func @weak_default : () -> () weak {
    wasmstack.return
  }

  wasmstack.func @constructor : () -> () local init_priority(65535) {
    wasmstack.return
  }

  wasmstack.func @widen : (i64) -> i64 {
    wasmstack.local.get 0 : i64
    wasmstack.i64.extend8_s
    wasmstack.i64.extend16_s
    wasmstack.i64.extend32_s
    wasmstack.return
  }

  wasmstack.func @main : () -> i32 export("main") {
    wasmstack.global.get @__stack_pointer : i32
    wasmstack.global.set @__stack_pointer : i32
    wasmstack.data_address @pointers
    wasmstack.data_address @message addend = 2
    wasmstack.i32.const 1
    wasmstack.memory.copy
    wasmstack.data_address @zeroes
    wasmstack.i32.const 0
    wasmstack.i32.const 16
    wasmstack.memory.fill
    wasmstack.i32.const 7
    wasmstack.table_index @callee
    wasmstack.call_indirect @__indirect_function_table : (i32) -> i32
    wasmstack.return
  }
}
