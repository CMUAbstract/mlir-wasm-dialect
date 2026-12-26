// RUN: wasm-emit %s --mlir-to-wasm -o %t.wasm
// RUN: od -An -tx1 -v %t.wasm | tr -d ' \n' | FileCheck %s

// An if is a label of its own, so it adds one to the depth of outer labels.

wasmstack.module {
  // CHECK: 0061736d01000000

  // An unlabeled if in a loop: the branch continues the loop (depth 1).
  // CHECK: 0340410104400c010b0b
  wasmstack.func @continue_from_unlabeled_if : () -> () {
    wasmstack.loop @loop : ([]) -> [] {
      wasmstack.i32.const 1
      wasmstack.if : ([]) -> [] then {
        wasmstack.br @loop
      }
    }
  }

  // Branches to the if itself (depth 0) and to the enclosing block (depth 1).
  // CHECK: 0240410104400c00050c010b0b
  wasmstack.func @branch_to_labeled_if : () -> () {
    wasmstack.block @exit : ([]) -> [] {
      wasmstack.i32.const 1
      wasmstack.if @if : ([]) -> [] then {
        wasmstack.br @if
      } else {
        wasmstack.br @exit
      }
    }
  }
}
