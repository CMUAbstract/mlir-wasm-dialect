// RUN: wasm-opt %s --convert-to-wasmstack --verify-wasmstack | FileCheck %s

// The handler receives the payload of the exception on the stack.

wami.tag @failure external : (i32) -> ()
wasmssa.import_func "work" from "env" as @work : () -> (i32, i32)

// CHECK: wasmstack.import_tag "failure" from "env" as @failure : (i32) -> ()
// CHECK-LABEL: wasmstack.func @results_and_payload
// CHECK: wasmstack.try @[[TRY:try_[0-9]+]] : -> [i32, i32] {
// CHECK-NEXT: wasmstack.call @work : () -> (i32, i32)
// CHECK: } catch @failure {
// CHECK-NEXT: wasmstack.local.set [[CODE:[0-9]+]] : i32
// CHECK: wasmstack.local.get [[CODE]] : i32
// CHECK: }
// CHECK-NEXT: wasmstack.local.set [[SECOND:[0-9]+]] : i32
// CHECK-NEXT: wasmstack.local.set [[FIRST:[0-9]+]] : i32
// CHECK-NEXT: wasmstack.local.get [[FIRST]] : i32
// CHECK-NEXT: wasmstack.local.get [[SECOND]] : i32
// CHECK-NEXT: wasmstack.sub : i32
wasmssa.func @results_and_payload() -> i32 {
  %r:2 = wami.try -> i32, i32 {
    %v:2 = wasmssa.call @work() : () -> (i32, i32)
    wami.try.yield %v#0, %v#1 : i32, i32
  } catch @failure {
  ^bb0(%code: i32):
    %one = wasmssa.const 1 : i32
    wami.try.yield %code, %one : i32, i32
  }
  %d = wasmssa.sub %r#0 %r#1 : i32
  wasmssa.return %d : i32
}

// The end of a try in a loop does not continue the loop.
// CHECK-LABEL: wasmstack.func @try_in_loop
// CHECK: wasmstack.loop
// CHECK: wasmstack.try
// CHECK-NOT: wasmstack.br
// CHECK: } catch @failure {
// CHECK-NEXT: wasmstack.local.set
// CHECK-NEXT: }
// CHECK-NEXT: wasmstack.br @loop
wasmssa.func @try_in_loop() {
  wasmssa.loop : {
    wami.try {
      wami.try.yield
    } catch @failure {
    ^bb0(%code: i32):
      wami.try.yield
    }
    wasmssa.block_return
  } > ^exit
^exit:
  wasmssa.return
}
