// REQUIRES: wabt
// RUN: wasm-emit %s --mlir-to-wasm -o %t.wasm
// RUN: wasm-validate %t.wasm
// RUN: wasm-objdump -x -d %t.wasm | FileCheck %s
// RUN: wasm-emit %s --mlir-to-wasm --relocatable -o %t.o
// RUN: wasm-validate %t.o
// RUN: wasm-objdump -x -d %t.o | FileCheck %s --check-prefixes=CHECK,RELOC

// The callee signature gets a type even if no function has it, and the module
// gets the table that call_indirect refers to.

// CHECK: Type[2]:
// CHECK-NEXT: type[0] () -> nil
// CHECK-NEXT: type[1] (i64) -> i32
// CHECK: Table[1]:
// CHECK-NEXT: table[0] type=funcref initial=0
// The linker drops or renumbers the table unless a relocation refers to it.
// RELOC: 1: T <__wasmstack.table0> {{.*}}table=0
// RELOC: R_WASM_TABLE_NUMBER_LEB {{.*}} symbol=1 <__wasmstack.table0>
// CHECK: call_indirect 0 {{.*}}(type 1)

wasmstack.module {
  wasmstack.func @f : () -> () {
    wasmstack.i64.const 0
    wasmstack.i32.const 0
    wasmstack.call_indirect @table : (i64) -> i32
    wasmstack.drop : i32
    wasmstack.return
  }
}
