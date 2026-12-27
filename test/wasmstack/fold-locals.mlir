// RUN: wasm-opt %s --fold-wasmstack-locals --verify-wasmstack | FileCheck %s

// A local that only ever holds a constant is replaced by it, also in nested
// regions. The remaining locals move up.

// CHECK-LABEL: wasmstack.func @constant
// CHECK-NEXT:    wasmstack.local 1 : i64
// CHECK-NEXT:    wasmstack.i64.const 7
// CHECK-NEXT:    wasmstack.local.set 1 : i64
// CHECK-NEXT:    wasmstack.block @b
// CHECK-NEXT:      wasmstack.local.get 0 : i32
// CHECK-NEXT:      wasmstack.i32.const 5
// CHECK-NEXT:      wasmstack.add : i32
// CHECK-NEXT:      wasmstack.local.set 0 : i32
// CHECK-NEXT:      wasmstack.i64.const 8
// CHECK-NEXT:      wasmstack.local.set 1 : i64
// CHECK-NEXT:    }
// CHECK-NEXT:    wasmstack.i32.const 5
// CHECK-NEXT:    wasmstack.return
// CHECK-NEXT:  }
wasmstack.module {
  wasmstack.func @constant : (i32) -> i32 {
    wasmstack.local 1 : i32
    wasmstack.local 2 : i64
    wasmstack.i32.const 5
    wasmstack.local.set 1 : i32
    wasmstack.i64.const 7
    wasmstack.local.set 2 : i64
    wasmstack.block @b : ([]) -> [] {
      wasmstack.local.get 0 : i32
      wasmstack.local.get 1 : i32
      wasmstack.add : i32
      wasmstack.local.set 0 : i32
      wasmstack.i64.const 8
      wasmstack.local.set 2 : i64
    }
    wasmstack.local.get 1 : i32
    wasmstack.return
  }

// The second iteration reads what the first one wrote, and the first one reads
// zero.

// CHECK-LABEL: wasmstack.func @read_before_write
// CHECK:         wasmstack.loop @l
// CHECK-NEXT:      wasmstack.local.get 0 : i32
// CHECK-NEXT:      wasmstack.i32.const 1
// CHECK-NEXT:      wasmstack.local.set 0 : i32
// CHECK-NEXT:      wasmstack.eqz : i32
// CHECK-NEXT:      wasmstack.br_if @l
  wasmstack.func @read_before_write : () -> () {
    wasmstack.local 0 : i32
    wasmstack.loop @l : ([]) -> [] {
      wasmstack.local.get 0 : i32
      wasmstack.i32.const 1
      wasmstack.local.set 0 : i32
      wasmstack.eqz : i32
      wasmstack.br_if @l
    }
    wasmstack.return
  }

// A write in one arm of an if does not reach the code after it on every path.

// CHECK-LABEL: wasmstack.func @conditional_write
// CHECK:         wasmstack.i32.const 1
// CHECK-NEXT:    wasmstack.local.set 1 : i32
// CHECK:         wasmstack.local.get 1 : i32
  wasmstack.func @conditional_write : (i32) -> i32 {
    wasmstack.local 1 : i32
    wasmstack.local.get 0 : i32
    wasmstack.if : ([]) -> [] then {
      wasmstack.i32.const 1
      wasmstack.local.set 1 : i32
    }
    wasmstack.local.get 1 : i32
    wasmstack.return
  }

// A parameter has a value before its only write.

// CHECK-LABEL: wasmstack.func @parameter
// CHECK-NEXT:    wasmstack.i32.const 1
// CHECK-NEXT:    wasmstack.local.tee 0 : i32
// CHECK-NEXT:    wasmstack.local.get 0 : i32
// CHECK-NEXT:    wasmstack.add : i32
  wasmstack.func @parameter : (i32) -> i32 {
    wasmstack.i32.const 1
    wasmstack.local.set 0 : i32
    wasmstack.local.get 0 : i32
    wasmstack.local.get 0 : i32
    wasmstack.add : i32
    wasmstack.return
  }

// A value read once, right after it was stored, needs no local.

// CHECK-LABEL: wasmstack.func @read_once
// CHECK-NEXT:    wasmstack.local.get 0 : i32
// CHECK-NEXT:    wasmstack.eqz : i32
// CHECK-NEXT:    wasmstack.eqz : i32
// CHECK-NEXT:    wasmstack.return
  wasmstack.func @read_once : (i32) -> i32 {
    wasmstack.local 1 : i32
    wasmstack.local.get 0 : i32
    wasmstack.eqz : i32
    wasmstack.local.set 1 : i32
    wasmstack.local.get 1 : i32
    wasmstack.eqz : i32
    wasmstack.return
  }
}
