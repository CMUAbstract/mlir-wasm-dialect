// REQUIRES: wabt, wasm_ld
// RUN: wasm-opt %s --wami-convert-all --convert-to-wasmstack | wasm-emit --mlir-to-wasm --relocatable -o %t.o
// RUN: wasm-objdump -x %t.o | FileCheck %s --check-prefix=OBJ
// RUN: wasm-ld --no-entry --global-base=4096 --export=read %t.o -o %t.wasm
// RUN: wasm-validate %t.wasm
// RUN: wasm-objdump -x -d %t.wasm | FileCheck %s

// The linker keeps the data and tells the code where it put them.

// OBJ: .data.0 p2align=4
// OBJ-NEXT: .data.1 p2align=3
// OBJ-NEXT: .bss.2 p2align=2
// OBJ-NOT: reloc.DATA

// CHECK-DAG: global[[[FIRST:[0-9]+]]] i32 mutable=0 <GOT.data.internal..data.0> - init i32=4096
// CHECK-DAG: global[[[SECOND:[0-9]+]]] i32 mutable=0 <GOT.data.internal..data.1> - init i32=4104
// CHECK-DAG: global[[[ZEROS:[0-9]+]]] i32 mutable=0 <GOT.data.internal..data.2> - init i32=4108
// CHECK: segment[0] <.data> memory=0 size=12 - init i32=4096
// CHECK: 0b00 0000 1600 0000 2100 0000
// CHECK-NOT: segment[1]
// CHECK: <read>:
// CHECK-DAG: global.get [[FIRST]]
// CHECK-DAG: global.get [[SECOND]]
// CHECK-DAG: global.get [[ZEROS]]

module {
  memref.global @first : memref<2xi32> = dense<[11, 22]>
  memref.global @second : memref<1xi32> = dense<[33]>
  memref.global @zeros : memref<100xi32> = uninitialized

  func.func @read(%i: index) -> i32 {
    %first = memref.get_global @first : memref<2xi32>
    %second = memref.get_global @second : memref<1xi32>
    %x = memref.load %first[%i] : memref<2xi32>
    %y = memref.load %second[%i] : memref<1xi32>
    %zeros = memref.get_global @zeros : memref<100xi32>
    %sum = arith.addi %x, %y : i32
    memref.store %sum, %zeros[%i] : memref<100xi32>
    return %sum : i32
  }
}
