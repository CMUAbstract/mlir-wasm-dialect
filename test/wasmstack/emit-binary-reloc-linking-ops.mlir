// REQUIRES: wabt
// RUN: wasm-emit %s --mlir-to-wasm --relocatable -o %t.o
// RUN: wasm-validate %t.o
// RUN: wasm-objdump -x -r %t.o | FileCheck %s
// RUN: wasm-objdump -d -r %t.o | FileCheck %s --check-prefix=CODE

// The object file layout of everything a C translation unit needs from the
// linker: imports of the runtime memory, stack pointer and function table,
// per-symbol data segments named by content, symbol bindings, constructors
// and the code and data relocations.

// CHECK-LABEL: Import[5]:
// CHECK-NEXT: memory[0] pages: initial=1 <- env.__linear_memory
// CHECK-NEXT: func[0] sig=0 <puts> <- env.puts
// CHECK-NEXT: func[1] sig=1 <hook> <- env.hook
// CHECK-NEXT: global[0] i32 mutable=1 <- env.__stack_pointer
// CHECK-NEXT: table[0] type=funcref initial=0 <- env.__indirect_function_table

// CHECK-LABEL: Data[3]:
// CHECK-NEXT: segment[0] <.rodata.message> memory=0 size=3 - init i32=0
// CHECK-NEXT: 6869 00
// CHECK-NEXT: segment[1] <.bss.zeroes> memory=0 size=16 - init i32=8
// CHECK-NEXT: 0000 0000 0000 0000 0000 0000 0000 0000
// CHECK-NEXT: segment[2] <.data.pointers> memory=0 size=8 - init i32=24
// CHECK-NEXT: 0000 0000 0000 0000
// CHECK-NEXT: R_WASM_MEMORY_ADDR_I32 8 + 1 <message>
// CHECK-NEXT: R_WASM_TABLE_INDEX_I32 2 <callee>

// CHECK-LABEL: symbol table [count=13]
// CHECK-NEXT: 0: F <puts> func=0 [ undefined binding=global vis=default ]
// CHECK-NEXT: 1: F <hook> func=1 [ undefined binding=weak vis=default ]
// CHECK-NEXT: 2: F <callee> func=2 [ binding=local vis=default ]
// CHECK-NEXT: 3: F <weak_default> func=3 [ binding=weak vis=default ]
// CHECK-NEXT: 4: F <constructor> func=4 [ binding=local vis=default ]
// CHECK-NEXT: 5: F <widen> func=5 [ binding=global vis=default ]
// CHECK-NEXT: 6: F <main> func=6 [ exported binding=global vis=default ]
// CHECK-NEXT: 7: G <env.__stack_pointer> global=0 [ undefined binding=global vis=default ]
// CHECK-NEXT: 8: D <message> segment=0 offset=0 size=3 [ binding=local vis=default ]
// CHECK-NEXT: 9: D <zeroes> segment=1 offset=0 size=16 [ no_strip binding=weak vis=default ]
// CHECK-NEXT: 10: D <pointers> segment=2 offset=0 size=8 [ binding=global vis=default ]
// CHECK-NEXT: 11: D <stdout> [ undefined binding=global vis=default ]
// CHECK-NEXT: 12: D <optional> [ undefined binding=weak vis=default ]
// CHECK-NEXT: segment info [count=3]
// CHECK-NEXT: 0: .rodata.message p2align=0 [ ]
// The retain flag (0x4) predates the wabt release used here.
// CHECK-NEXT: 1: .bss.zeroes p2align=3 [ {{.*}}0x4{{.*}} ]
// CHECK-NEXT: 2: .data.pointers p2align=2 [ ]
// CHECK-NEXT: init functions [count=1]
// CHECK-NEXT: 4: priority=65535 <constructor>

// CHECK-LABEL: name: "reloc.CODE"
// CHECK-NEXT: relocations for section: 4 (Code) [7]
// CHECK-NEXT: R_WASM_GLOBAL_INDEX_LEB {{.*}} symbol=7 <env.__stack_pointer>
// CHECK-NEXT: R_WASM_GLOBAL_INDEX_LEB {{.*}} symbol=7 <env.__stack_pointer>
// CHECK-NEXT: R_WASM_MEMORY_ADDR_SLEB {{.*}} symbol=10 <pointers>
// CHECK-NEXT: R_WASM_MEMORY_ADDR_SLEB {{.*}} symbol=8 <message>+0x2
// CHECK-NEXT: R_WASM_MEMORY_ADDR_SLEB {{.*}} symbol=9 <zeroes>
// CHECK-NEXT: R_WASM_TABLE_INDEX_SLEB {{.*}} symbol=2 <callee>
// CHECK-NEXT: R_WASM_TYPE_INDEX_LEB {{.*}} type=0

// CHECK-LABEL: name: "reloc.DATA"
// CHECK-NEXT: relocations for section: 5 (Data) [2]
// CHECK-NEXT: R_WASM_MEMORY_ADDR_I32 offset=0x000023{{.*}} symbol=8 <message>+0x1
// CHECK-NEXT: R_WASM_TABLE_INDEX_I32 offset=0x000027{{.*}} symbol=2 <callee>

// CODE-LABEL: <callee>:
// CODE: c0 {{ *}}| i32.extend8_s
// CODE: c1 {{ *}}| i32.extend16_s
// CODE-LABEL: <widen>:
// CODE: c2 {{ *}}| i64.extend8_s
// CODE: c3 {{ *}}| i64.extend16_s
// CODE: c4 {{ *}}| i64.extend32_s
// CODE-LABEL: <main>:
// CODE: 23 80 80 80 80 00 {{ *}}| global.get 0 <env.__stack_pointer>
// CODE: 24 80 80 80 80 00 {{ *}}| global.set 0 <env.__stack_pointer>
// CODE: 41 80 80 80 80 00 {{ *}}| i32.const 0
// CODE-NEXT: R_WASM_MEMORY_ADDR_SLEB 10 <pointers>
// CODE: R_WASM_MEMORY_ADDR_SLEB 8 + 2 <message>
// CODE: fc 0a 00 00 {{ *}}| memory.copy 0 0
// CODE: fc 0b 00 {{ *}}| memory.fill 0
// CODE: R_WASM_TABLE_INDEX_SLEB 2 <callee>
// CODE: 11 80 80 80 80 00 00 {{ *}}| call_indirect 0 {{.*}}(type 0)
// CODE-NEXT: R_WASM_TYPE_INDEX_LEB 0

wasmstack.module {
  wasmstack.import_func "puts" from "env" as @puts : (i32) -> i32
  wasmstack.import_func "hook" from "env" as @hook : () -> () weak
  wasmstack.import_global "__stack_pointer" from "env" as @__stack_pointer : i32 mutable
  wasmstack.import_table "__indirect_function_table" from "env" as @__indirect_function_table min = 0
  wasmstack.data_object @message local constant size = 3 align = 1 "hi\00"
  wasmstack.data_object @zeroes weak retain size = 16 align = 8
  wasmstack.data_object @pointers size = 8 align = 4 "\00\00\00\00\00\00\00\00" relocations [#wasmstack.address_reloc<offset = 0, symbol = @message, addend = 1>, #wasmstack.function_reloc<offset = 4, symbol = @callee>]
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
