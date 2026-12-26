// REQUIRES: wabt
// RUN: wasm-emit %s --mlir-to-wasm --relocatable -o %t.o
// RUN: wasm-validate %t.o
// RUN: wasm-objdump -x -r %t.o | FileCheck %s

// Objects of one section share a segment that carries the section name
// verbatim, as the linker defines __start_/__stop_ symbols only for whole
// output segments and keeps or drops a segment as a whole. A nonzero object is
// not put in a `.bss*` segment, which the linker would fill with zeros.

// CHECK-LABEL: Data[4]:
// CHECK-NEXT: segment[0] <registry> memory=0 size=20 - init i32=0
// CHECK-NEXT: 0100 0000 0200 0000 0000 0000 0000 0000
// CHECK-NEXT: 0000 0000
// CHECK-NEXT: R_WASM_MEMORY_ADDR_I32 0 <first>
// CHECK-NEXT: segment[1] <.data.between> memory=0 size=1 - init i32=20
// CHECK-NEXT: 07
// CHECK-NEXT: segment[2] <.bss.custom> memory=0 size=4 - init i32=24
// CHECK-NEXT: 0000 0000
// CHECK-NEXT: segment[3] <.data.nonzero> memory=0 size=4 - init i32=28
// CHECK-NEXT: 0900 0000

// CHECK-LABEL: symbol table
// CHECK: D <first> segment=0 offset=0 size=5 [ no_strip binding=local vis=default ]
// CHECK-NEXT: D <between> segment=1 offset=0 size=1
// CHECK-NEXT: D <second> segment=0 offset=8 size=8 [ binding=global vis=default ]
// CHECK-NEXT: D <pointer> segment=0 offset=16 size=4
// CHECK-NEXT: D <zero> segment=2 offset=0 size=4
// CHECK-NEXT: D <nonzero> segment=3 offset=0 size=4
// CHECK-NEXT: D <second_alias> segment=0 offset=8 size=8
// CHECK-NEXT: segment info [count=4]
// CHECK-NEXT: 0: registry p2align=3 [ {{.*}}0x4{{.*}} ]
// CHECK-NEXT: 1: .data.between p2align=0 [ ]
// CHECK-NEXT: 2: .bss.custom p2align=2 [ ]
// CHECK-NEXT: 3: .data.nonzero p2align=2 [ ]

wasmstack.module {
  wasmstack.data_object @first local retain size = 5 align = 4 section = "registry" "\01\00\00\00\02"
  wasmstack.data_object @between size = 1 align = 1 "\07"
  wasmstack.data_object @second size = 8 align = 8 section = "registry"
  wasmstack.data_object @pointer size = 4 align = 4 section = "registry" "\00\00\00\00" relocations [#wasmstack.address_reloc<offset = 0, symbol = @first>]
  wasmstack.data_object @zero size = 4 align = 4 section = ".bss.custom"
  wasmstack.data_object @nonzero size = 4 align = 4 section = ".bss.custom" "\09\00\00\00"
  wasmstack.alias @second_alias = @second
}
