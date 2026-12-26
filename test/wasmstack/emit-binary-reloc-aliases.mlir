// REQUIRES: wabt
// RUN: wasm-emit %s --mlir-to-wasm --relocatable -o %t.o
// RUN: wasm-validate %t.o
// RUN: wasm-objdump -x -r %t.o | FileCheck %s

// An alias adds a symbol but neither a function nor a data segment, and
// relocations keep naming the alias so that the linker can still override it.

// CHECK-LABEL: Function[2]:
// CHECK-LABEL: Data[2]:

// CHECK-LABEL: symbol table [count=8]
// CHECK-NEXT: 0: F <target> func=0 [ no_strip binding=local vis=default ]
// CHECK-NEXT: 1: F <uses> func=1 [ binding=global vis=default ]
// CHECK-NEXT: 2: D <padding> segment=0 offset=0 size=4 [ binding=global vis=default ]
// CHECK-NEXT: 3: D <pointers> segment=1 offset=0 size=8 [ no_strip binding=global vis=default ]
// CHECK-NEXT: 4: F <target_alias> func=0 [ binding=global vis=default ]
// CHECK-NEXT: 5: F <weak_target_alias> func=0 [ binding=weak vis=default ]
// CHECK-NEXT: 6: D <pointers_alias> segment=1 offset=0 size=8 [ binding=weak vis=default ]
// CHECK-NEXT: 7: D <static_alias> segment=1 offset=0 size=8 [ binding=local vis=default ]

// CHECK-LABEL: name: "reloc.CODE"
// CHECK: R_WASM_FUNCTION_INDEX_LEB {{.*}} symbol=5 <weak_target_alias>
// CHECK-NEXT: R_WASM_TABLE_INDEX_SLEB {{.*}} symbol=4
// CHECK-NEXT: R_WASM_MEMORY_ADDR_SLEB {{.*}} symbol=6 <pointers_alias>+0x4
// CHECK-LABEL: name: "reloc.DATA"
// CHECK: R_WASM_MEMORY_ADDR_I32 {{.*}} symbol=7 <static_alias>
// CHECK-NEXT: R_WASM_TABLE_INDEX_I32 {{.*}} symbol=5 <weak_target_alias>

wasmstack.module {
  wasmstack.import_table "__indirect_function_table" from "env" as @__indirect_function_table min = 0
  wasmstack.func @target : () -> () local retain {
    wasmstack.return
  }
  wasmstack.func @uses : () -> () {
    wasmstack.call @weak_target_alias : () -> ()
    wasmstack.table_index @target_alias
    wasmstack.drop : i32
    wasmstack.data_address @pointers_alias addend = 4
    wasmstack.drop : i32
    wasmstack.return
  }
  wasmstack.alias @target_alias = @target
  wasmstack.alias @weak_target_alias = @target weak
  wasmstack.data_object @padding size = 4 align = 4
  wasmstack.data_object @pointers retain size = 8 align = 4 "\00\00\00\00\00\00\00\00" relocations [#wasmstack.address_reloc<offset = 0, symbol = @static_alias>, #wasmstack.function_reloc<offset = 4, symbol = @weak_target_alias>]
  wasmstack.alias @pointers_alias = @pointers weak
  wasmstack.alias @static_alias = @pointers local
}
