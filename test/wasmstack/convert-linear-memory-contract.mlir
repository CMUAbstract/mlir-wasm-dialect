// RUN: wasm-opt %s --convert-to-wasmstack --verify-wasmstack | FileCheck %s

// The linear-memory contract operations of the wami dialect and the linkage
// attributes of functions lower to linker-level wasmstack operations.

// CHECK: wasmstack.memory @__linear_memory
// CHECK-NEXT: wasmstack.import_func "hook" from "env" as @hook : () -> () weak
// CHECK-NEXT: wasmstack.import_global "__stack_pointer" from "env" as @__stack_pointer : i32 mutable
// CHECK-NEXT: wasmstack.import_table "__indirect_function_table" from "env" as @__indirect_function_table min = 0

// CHECK: wasmstack.func @callee : (i32) -> i32 local {
// CHECK: wasmstack.func @weak_default : () -> () weak {
// CHECK: wasmstack.func @constructor : () -> () local init_priority(65535) {

// CHECK-LABEL: wasmstack.func @addresses
// CHECK-DAG: wasmstack.data_address @stdout addend = -4
// CHECK-DAG: wasmstack.table_index @callee
// CHECK-DAG: wasmstack.data_address @counter
// CHECK-DAG: wasmstack.data_address @text addend = 2

// CHECK-LABEL: wasmstack.func @frame
// CHECK: wasmstack.global.get @__stack_pointer : i32
// CHECK: wasmstack.sub : i32
// CHECK-NEXT: wasmstack.global.set @__stack_pointer : i32
// CHECK-NEXT: wasmstack.local.get
// CHECK-NEXT: wasmstack.global.set @__stack_pointer : i32

// WebAssembly pops the callee last, after the arguments in order.
// CHECK-LABEL: wasmstack.func @indirect
// CHECK: wasmstack.local.get 0 : i32
// CHECK-NEXT: wasmstack.local.set [[CALLEE:[0-9]+]] : i32
// CHECK-NEXT: wasmstack.local.get 1 : i64
// CHECK-NEXT: wasmstack.local.set [[WIDE:[0-9]+]] : i64
// CHECK-NEXT: wasmstack.i32.const 7
// CHECK-NEXT: wasmstack.local.set [[SEVEN:[0-9]+]] : i32
// CHECK-NEXT: wasmstack.local.get [[SEVEN]] : i32
// CHECK-NEXT: wasmstack.local.get [[WIDE]] : i64
// CHECK-NEXT: wasmstack.local.get [[CALLEE]] : i32
// CHECK-NEXT: wasmstack.call_indirect @__indirect_function_table : (i32, i64) -> i32
// CHECK: wasmstack.call_indirect @__indirect_function_table : () -> ()

// CHECK-LABEL: wasmstack.func @bulk
// CHECK: wasmstack.local.get 0 : i32
// CHECK-NEXT: wasmstack.local.get 1 : i32
// CHECK-NEXT: wasmstack.local.get 2 : i32
// CHECK-NEXT: wasmstack.memory.copy
// CHECK-NEXT: wasmstack.local.get 0 : i32
// CHECK-NEXT: wasmstack.i32.const 0
// CHECK-NEXT: wasmstack.local.get 2 : i32
// CHECK-NEXT: wasmstack.memory.fill

// CHECK-LABEL: wasmstack.func @memory_size_and_growth
// CHECK: wasmstack.local.get 0 : i32
// CHECK-NEXT: wasmstack.memory.grow
// CHECK-NEXT: wasmstack.drop : i32
// CHECK-NEXT: wasmstack.memory.size
// CHECK-NEXT: wasmstack.return

// CHECK-LABEL: wasmstack.func @trap_then_continue
// CHECK: wasmstack.if
// CHECK-NEXT: wasmstack.unreachable
// CHECK-NEXT: }
// CHECK-NEXT: wasmstack.i32.const 1

// CHECK-LABEL: wasmstack.func @never_returns
// CHECK-NEXT: wasmstack.unreachable
// CHECK-NEXT: wasmstack.unreachable
// CHECK-NEXT: }

// CHECK: wasmstack.data_object @counter size = 4 align = 4
// CHECK-NEXT: wasmstack.data_object @entry local retain size = 4 align = 4 section = "registry" "\01\00\00\00"
// CHECK-NEXT: wasmstack.data_object @text local constant size = 3 align = 1 "hi\00"
// CHECK-NEXT: wasmstack.data_object @table weak retain size = 8 align = 4 "\00\00\00\00\00\00\00\00" relocations [#wasmstack.function_reloc<offset = 0, symbol = @callee>, #wasmstack.address_reloc<offset = 4, symbol = @text, addend = 1>]
// CHECK-NEXT: wasmstack.data_import @stdout
// CHECK-NEXT: wasmstack.data_import @optional weak

module {
  wami.global @counter size 4 align 4
  wami.global private retain @entry size 4 align 4 section "registry" initializer "\01\00\00\00"
  wami.global private constant @text size 3 align 1 initializer "hi\00"
  wami.global weak retain @table size 8 align 4 initializer "\00\00\00\00\00\00\00\00"
      relocations [#wami.relocation<offset = 0, kind = function, symbol = @callee>,
                   #wami.relocation<offset = 4, kind = data, symbol = @text, addend = 1>]
  wami.global private @stdout external
  wami.global private weak @optional external

  wasmssa.import_func "hook" from "env" as @hook : () -> () {wasm.binding = "weak"}

  wasmssa.func @callee(%x: !wasmssa<local ref to i32>) -> i32 attributes {wasm.binding = "local"} {
    %v = wasmssa.local_get %x : !wasmssa<local ref to i32>
    wasmssa.return %v : i32
  }

  wasmssa.func @weak_default() attributes {wasm.binding = "weak"} {
    wasmssa.return
  }

  wasmssa.func @constructor() attributes {wasm.binding = "local", wasm.init_priority = 65535 : i32} {
    wasmssa.return
  }

  wasmssa.func @addresses() -> i32 {
    %a = wami.symbol_address @counter : i32
    %b = wami.symbol_address @text + 2 : i32
    %c = wami.symbol_address @stdout + -4 : i32
    %f = wami.func_address @callee : i32
    %ab = wasmssa.add %a %b : i32
    %cf = wasmssa.add %c %f : i32
    %r = wasmssa.add %ab %cf : i32
    wasmssa.return %r : i32
  }

  wasmssa.func @frame() {
    %sp = wami.stack_save : i32
    %size = wasmssa.const 16 : i32
    %new = wasmssa.sub %sp %size : i32
    wami.stack_restore %new
    wami.stack_restore %sp
    wasmssa.return
  }

  wasmssa.func @indirect(%f: !wasmssa<local ref to i32>, %x: !wasmssa<local ref to i64>) -> i32 {
    %callee = wasmssa.local_get %f : !wasmssa<local ref to i32>
    %arg = wasmssa.local_get %x : !wasmssa<local ref to i64>
    %seven = wasmssa.const 7 : i32
    %r = wami.call_indirect %callee(%seven, %arg) : (i32, i64) -> i32
    wami.call_indirect %callee() : () -> ()
    wasmssa.return %r : i32
  }

  wasmssa.func @bulk(%d: !wasmssa<local ref to i32>, %s: !wasmssa<local ref to i32>, %n: !wasmssa<local ref to i32>) {
    %dst = wasmssa.local_get %d : !wasmssa<local ref to i32>
    %src = wasmssa.local_get %s : !wasmssa<local ref to i32>
    %len = wasmssa.local_get %n : !wasmssa<local ref to i32>
    wami.memory_copy %dst, %src, %len
    %zero = wasmssa.const 0 : i32
    wami.memory_fill %dst, %zero, %len
    wasmssa.return
  }

  wasmssa.func @memory_size_and_growth(%d: !wasmssa<local ref to i32>) -> i32 {
    %delta = wasmssa.local_get %d : !wasmssa<local ref to i32>
    %previous = wami.memory_grow %delta : i32
    %size = wami.memory_size : i32
    wasmssa.return %size : i32
  }

  wasmssa.func @trap_then_continue(%c: !wasmssa<local ref to i32>) -> i32 {
    %cond = wasmssa.local_get %c : !wasmssa<local ref to i32>
    wasmssa.if %cond : {
      wami.trap
      wasmssa.block_return
    } > ^done
  ^done:
    %r = wasmssa.const 1 : i32
    wasmssa.return %r : i32
  }

  wasmssa.func @never_returns() -> i32 {
    wami.trap
    ub.unreachable
  }
}
