// REQUIRES: wabt
// RUN: wasm-emit %s --mlir-to-wasm -o %t.wasm
// RUN: wasm-validate %t.wasm
// RUN: wasm-objdump -x -d %t.wasm | FileCheck %s

// A call refers to its table, which holds the listed functions. The callee
// signature gets a type even if no function has it.

// CHECK: Type[3]:
// CHECK-NEXT: type[0] () -> nil
// CHECK-NEXT: type[1] () -> i32
// CHECK-NEXT: type[2] (i64) -> i32
// CHECK: Table[2]:
// CHECK-NEXT: table[0] type=funcref initial=1
// CHECK-NEXT: table[1] type=funcref initial=2
// CHECK: Elem[3]:
// CHECK-NEXT: segment[0] flags=2 table=0 count=1 - init i32=0
// CHECK-NEXT: elem[0] = ref.func:0
// CHECK-NEXT: segment[1] flags=2 table=1 count=2 - init i32=0
// CHECK-NEXT: elem[0] = ref.func:1
// CHECK-NEXT: elem[1] = ref.func:0
// CHECK-NEXT: segment[2] flags=3 table=0 count=1
// CHECK-NEXT: elem[0] = ref.func:0
// CHECK: call_indirect 0 {{.*}}(type 2)
// CHECK: call_indirect 1 {{.*}}(type 1)

wasmstack.module {
  wasmstack.table @first [@f]
  wasmstack.table @second [@one, @f]
  wasmstack.func @f : () -> () {
    wasmstack.ref.func @f
    wasmstack.drop : !wasmstack.funcref<@f>
    wasmstack.i64.const 0
    wasmstack.i32.const 0
    wasmstack.call_indirect @first : (i64) -> i32
    wasmstack.drop : i32
    wasmstack.i32.const 0
    wasmstack.call_indirect @second : () -> i32
    wasmstack.drop : i32
    wasmstack.return
  }
  wasmstack.func @one : () -> i32 {
    wasmstack.i32.const 1
    wasmstack.return
  }
}
