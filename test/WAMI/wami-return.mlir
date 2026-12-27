// RUN: wasm-opt %s | wasm-opt | FileCheck %s --check-prefix=PARSE
// RUN: wasm-opt %s --pass-pipeline='builtin.module(legalize-int-widths, func.func(wami-lower-frame))' | FileCheck %s --check-prefix=FRAME
// RUN: wasm-opt %s --pass-pipeline='builtin.module(legalize-int-widths, func.func(wami-lower-frame), wami-convert-all, convert-to-wasmstack, verify-wasmstack)' | FileCheck %s --check-prefix=STACK

func.func private @use(i32)

// PARSE-LABEL: func.func private @without_results
// PARSE:           wami.return{{$}}
// STACK-LABEL: wasmstack.func @without_results
// STACK:         wasmstack.if @{{.*}} then {
// STACK-NEXT:      wasmstack.return
// STACK-NEXT:    }
func.func private @without_results(%a: i1) {
  scf.if %a {
    wami.return
  }
  %x = arith.constant 1 : i32
  func.call @use(%x) : (i32) -> ()
  return
}

// The stack pointer is restored before each return.

// PARSE-LABEL: func.func private @narrow_result
// PARSE:           wami.return %{{.*}}, %{{.*}} : i8, i64
// FRAME-LABEL: func.func private @narrow_result
// FRAME-SAME:      -> (i32, i64)
// FRAME:         %[[CALLER:.*]] = wami.stack_save
// FRAME:         scf.if
// FRAME:           wami.stack_restore %[[CALLER]]
// FRAME-NEXT:      wami.return %{{.*}}, %{{.*}} : i32, i64
// FRAME:         wami.stack_restore %[[CALLER]]
// FRAME-NEXT:    return
func.func private @narrow_result(%x: i8, %y: i64, %a: i1) -> (i8, i64) {
  %slot = wami.alloca size 4 align 4 : i32
  func.call @use(%slot) : (i32) -> ()
  scf.if %a {
    %sum = arith.addi %x, %x : i8
    wami.return %sum, %y : i8, i64
  }
  return %x, %y : i8, i64
}

// STACK-LABEL: wasmstack.func @index_result
// STACK-SAME:    -> i32
// STACK:           wasmstack.local.get 0 : i32
// STACK-NEXT:      wasmstack.return
func.func @index_result(%x: index, %a: i1) -> index {
  scf.if %a {
    wami.return %x : index
  }
  %zero = arith.constant 0 : index
  return %zero : index
}
