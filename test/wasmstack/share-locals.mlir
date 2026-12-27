// RUN: wasm-opt %s --share-wasmstack-locals --verify-wasmstack | FileCheck %s

// Locals are reused once their value has been read for the last time, but only
// for values of the same type.

// CHECK-LABEL: wasmstack.func @one_after_the_other
// CHECK-NEXT:    wasmstack.local 1 : i32
// CHECK-NEXT:    wasmstack.local 2 : i64
// CHECK-NOT:     wasmstack.local {{[0-9]+}}
// CHECK:         wasmstack.local.set 1 : i32
// CHECK-NEXT:    wasmstack.local.get 1 : i32
// CHECK-NEXT:    wasmstack.local.get 1 : i32
// CHECK-NEXT:    wasmstack.add : i32
// CHECK-NEXT:    wasmstack.local.set 1 : i32
// CHECK-NEXT:    wasmstack.i64.const 2
// CHECK-NEXT:    wasmstack.local.set 2 : i64
// CHECK-NEXT:    wasmstack.local.get 1 : i32
wasmstack.module {
  wasmstack.func @one_after_the_other : (i32) -> i32 {
    wasmstack.local 1 : i32
    wasmstack.local 2 : i32
    wasmstack.local 3 : i64
    wasmstack.i32.const 1
    wasmstack.local.set 1 : i32
    wasmstack.local.get 1 : i32
    wasmstack.local.get 1 : i32
    wasmstack.add : i32
    wasmstack.local.set 2 : i32
    wasmstack.i64.const 2
    wasmstack.local.set 3 : i64
    wasmstack.local.get 2 : i32
    wasmstack.return
  }

// A copy of the last read of a local disappears.

// CHECK-LABEL: wasmstack.func @copy
// CHECK-NEXT:    wasmstack.local 0 : i32
// CHECK-NEXT:    wasmstack.i32.const 1
// CHECK-NEXT:    wasmstack.local.set 0 : i32
// CHECK-NEXT:    wasmstack.local.get 0 : i32
// CHECK-NEXT:    wasmstack.local.get 0 : i32
// CHECK-NEXT:    wasmstack.add : i32
  wasmstack.func @copy : () -> i32 {
    wasmstack.local 0 : i32
    wasmstack.local 1 : i32
    wasmstack.i32.const 1
    wasmstack.local.set 0 : i32
    wasmstack.local.get 0 : i32
    wasmstack.local.set 1 : i32
    wasmstack.local.get 1 : i32
    wasmstack.local.get 1 : i32
    wasmstack.add : i32
    wasmstack.return
  }

// Every iteration reads local 0, so it stays live after its last read in the
// loop. Locals 1 and 2 hold values of one iteration.

// CHECK-LABEL: wasmstack.func @read_in_loop
// CHECK-NEXT:    wasmstack.local 0 : i32
// CHECK-NEXT:    wasmstack.local 1 : i32
// CHECK-NEXT:    wasmstack.i32.const 1
// CHECK-NEXT:    wasmstack.local.set 0 : i32
// CHECK-NEXT:    wasmstack.loop @l
// CHECK-NEXT:      wasmstack.local.get 0 : i32
// CHECK-NEXT:      wasmstack.local.tee 1 : i32
// CHECK-NEXT:      wasmstack.local.get 1 : i32
// CHECK-NEXT:      wasmstack.add : i32
// CHECK-NEXT:      wasmstack.local.tee 1 : i32
// CHECK-NEXT:      wasmstack.local.get 1 : i32
// CHECK-NEXT:      wasmstack.add : i32
// CHECK-NEXT:      wasmstack.br_if @l
// CHECK-NEXT:    }
// CHECK-NEXT:    wasmstack.i32.const 3
// CHECK-NEXT:    wasmstack.local.tee {{[01]}} : i32
  wasmstack.func @read_in_loop : () -> i32 {
    wasmstack.local 0 : i32
    wasmstack.local 1 : i32
    wasmstack.local 2 : i32
    wasmstack.local 3 : i32
    wasmstack.i32.const 1
    wasmstack.local.set 0 : i32
    wasmstack.loop @l : ([]) -> [] {
      wasmstack.local.get 0 : i32
      wasmstack.local.tee 1 : i32
      wasmstack.local.get 1 : i32
      wasmstack.add : i32
      wasmstack.local.tee 2 : i32
      wasmstack.local.get 2 : i32
      wasmstack.add : i32
      wasmstack.br_if @l
    }
    wasmstack.i32.const 3
    wasmstack.local.tee 3 : i32
    wasmstack.local.get 3 : i32
    wasmstack.add : i32
    wasmstack.return
  }

// Local 0 is written only if the branch is not taken; otherwise the read yields
// zero, not the value of local 1. Neither may local 2 take over local 0, whose
// value could come from an earlier iteration.

// CHECK-LABEL: wasmstack.func @maybe_unwritten
// CHECK-NEXT:    wasmstack.local 1 : i32
// CHECK-NEXT:    wasmstack.local 2 : i32
// CHECK-NOT:     wasmstack.local {{[0-9]+}}
// CHECK:         wasmstack.loop @l
// CHECK:           wasmstack.local.tee 1 : i32
// CHECK:           wasmstack.block @b
// CHECK:             wasmstack.local.set 2 : i32
// CHECK:           wasmstack.local.get 2 : i32
// CHECK:           wasmstack.local.tee 1 : i32
// CHECK:           wasmstack.local.get 1 : i32
  wasmstack.func @maybe_unwritten : (i32) -> () {
    wasmstack.local 1 : i32
    wasmstack.local 2 : i32
    wasmstack.local 3 : i32
    wasmstack.loop @l : ([]) -> [] {
      wasmstack.local.get 0 : i32
      wasmstack.local.tee 2 : i32
      wasmstack.local.get 2 : i32
      wasmstack.add : i32
      wasmstack.drop : i32
      wasmstack.block @b : ([]) -> [] {
        wasmstack.local.get 0 : i32
        wasmstack.br_if @b
        wasmstack.i32.const 5
        wasmstack.local.set 1 : i32
      }
      wasmstack.local.get 1 : i32
      wasmstack.local.tee 3 : i32
      wasmstack.local.get 3 : i32
      wasmstack.add : i32
      wasmstack.br_if @l
    }
    wasmstack.return
  }
}
