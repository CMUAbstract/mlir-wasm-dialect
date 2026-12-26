// REQUIRES: wabt, wasm_ld
// RUN: wasm-opt %s --wami-convert-all --convert-to-wasmstack | wasm-emit --mlir-to-wasm --relocatable -o %t.o
// RUN: wasm-objdump -x %t.o | FileCheck %s --check-prefix=OBJ
// RUN: wasm-ld --no-entry --global-base=4096 --export=read %t.o -o %t.wasm
// RUN: wasm-validate %t.wasm
// RUN: sed s/@read/@read_other/ %s | wasm-opt --wami-convert-all --convert-to-wasmstack | wasm-emit --mlir-to-wasm --relocatable -o %t.other.o
// RUN: wasm-ld --no-entry --export=read --export=read_other %t.o %t.other.o -o %t.both.wasm
// RUN: wasm-validate %t.both.wasm
// RUN: wasm-objdump -x -d %t.wasm | FileCheck %s

// The linker keeps the data and tells the code where it put them. Objects may
// use the same names for their data.

// OBJ: .data.0 p2align=10
// OBJ-NEXT: .data.1 p2align=3
// OBJ-NEXT: .bss.2 p2align=2
// OBJ-NEXT: .data.3 p2align=6
// OBJ-NOT: reloc.DATA

// CHECK-DAG: global[[[FIRST:[0-9]+]]] i32 mutable=0 <GOT.data.internal..data.0> - init i32=4096
// CHECK-DAG: global[[[SECOND:[0-9]+]]] i32 mutable=0 <GOT.data.internal..data.1> - init i32=4104
// CHECK-DAG: global[[[ZEROS:[0-9]+]]] i32 mutable=0 <GOT.data.internal..data.2> - init i32=4164
// CHECK-DAG: global[[[ALIGNED:[0-9]+]]] i32 mutable=0 <GOT.data.internal..data.3> - init i32=4160
// CHECK: segment[0] <.data> memory=0 size=68 - init i32=4096
// CHECK: 0b00 0000 1600 0000 2100 0000
// CHECK-NOT: segment[1]
// CHECK: <read>:
// CHECK-DAG: global.get [[FIRST]]
// CHECK-DAG: global.get [[SECOND]]
// CHECK-DAG: global.get [[ZEROS]]
// CHECK-DAG: global.get [[ALIGNED]]

module {
  memref.global @first : memref<2xi32> = dense<[11, 22]>
  memref.global @second : memref<1xi32> = dense<[33]>
  memref.global @zeros : memref<100xi32> = uninitialized
  memref.global @aligned : memref<1xi32> = dense<[44]> alignment = 64

  func.func @read(%i: index) -> i32 {
    %first = memref.get_global @first : memref<2xi32>
    %second = memref.get_global @second : memref<1xi32>
    %x = memref.load %first[%i] : memref<2xi32>
    %y = memref.load %second[%i] : memref<1xi32>
    %zeros = memref.get_global @zeros : memref<100xi32>
    %aligned = memref.get_global @aligned : memref<1xi32>
    %z = memref.load %aligned[%i] : memref<1xi32>
    %xy = arith.addi %x, %y : i32
    %sum = arith.addi %xy, %z : i32
    memref.store %sum, %zeros[%i] : memref<100xi32>
    return %sum : i32
  }
}
