// REQUIRES: wabt, wasm_ld
// RUN: wasm-emit %s --mlir-to-wasm --relocatable -o %t.o
// RUN: wasm-validate %t.o
// RUN: wasm-objdump -x %t.o | FileCheck %s
// RUN: wasm-ld --no-entry --global-base=4096 --export=read %t.o -o %t.wasm
// RUN: wasm-validate %t.wasm
// RUN: wasm-objdump -x -d %t.wasm | FileCheck %s --check-prefix=LINKED

// Data segments with a base global and linker-placed objects can share an
// object file. The imported table serves `ref.func`, so no table is defined.

// CHECK-NOT: Table[
// CHECK-LABEL: Data[3]:
// CHECK-NEXT: segment[0] <.data.before> memory=0 size=4 - init i32=0
// CHECK: segment[1] <.data.1> memory=0 size=8 - init i32=1024
// CHECK-NEXT: 6162 6364 0000 0000
// CHECK-NEXT: segment[2] <.bss.after> memory=0 size=4 - init i32=1032
// CHECK: D <before> segment=0 offset=0 size=4 [ binding=global vis=default ]
// CHECK-NEXT: D <.data.1> segment=1 offset=0 size=8 [ binding=local vis=default ]
// CHECK-NEXT: D <after> segment=2 offset=0 size=4 [ binding=global vis=default ]
// CHECK-NOT: __wasmstack.table0

// LINKED: <GOT.data.internal..data.1> - init i32=5120
// LINKED: <read>:
// LINKED: i32.const 4096

wasmstack.module {
  wasmstack.import_table "__indirect_function_table" from "env" as @__indirect_function_table min = 0
  wasmstack.memory @memory min = 1
  wasmstack.global @base : i32 {
    wasmstack.i32.const 1024
  }
  wasmstack.data_object @before size = 4 align = 4 "\07\00\00\00"
  wasmstack.data @memory offset = 1024 "abcd" size = 8 base @base
  wasmstack.data_object @after size = 4 align = 4
  wasmstack.func @read : () -> i32 {
    wasmstack.ref.func @read
    wasmstack.drop : !wasmstack.funcref<@read>
    wasmstack.data_address @before
    wasmstack.i32.load offset = 0 align = 4 : i32
    wasmstack.global.get @base : i32
    wasmstack.i32.load offset = 0 align = 4 : i32
    wasmstack.add : i32
    wasmstack.data_address @after
    wasmstack.i32.load offset = 0 align = 4 : i32
    wasmstack.add : i32
    wasmstack.return
  }
}
