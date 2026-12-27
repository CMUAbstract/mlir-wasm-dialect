// RUN: wasm-opt %s --coro-to-wami | FileCheck %s
// RUN: wasm-opt %s --coro-to-wami --convert-to-wasmstack --verify-wasmstack -o /dev/null

// Lowering coro.resume keeps the block of the call whole, so the call may be in
// a single-block region.

// CHECK-LABEL: wasmssa.func exported @main
// CHECK: "wami.barrier"() ({
// CHECK-NOT: ^bb
// CHECK: %[[CONT:.*]] = wasmssa.global_get @coro_slot_1_cont
// CHECK-NOT: ^bb
// CHECK: %[[RESUMED:.*]]:3 = wasmssa.call @coro.rt.resume.oneshot(%[[CONT]],
// CHECK-NOT: ^bb
// CHECK: wami.barrier.yield %[[RESUMED]]#2 : i32

module {
  wasmssa.import_func "coro.spawn.oneshot" from "env" as @coro.spawn.oneshot : () -> i64
  wasmssa.import_func "coro.resume.oneshot" from "env" as @coro.resume.oneshot : (i64, i32) -> (i64, i32, i32)

  wasmssa.func @coro.impl.oneshot(%arg0: !wasmssa<local ref to i32>) -> i32 {
    %x = wasmssa.local_get %arg0 : ref to i32
    wasmssa.return %x : i32
  }

  wasmssa.func exported @main() -> i32 {
    %h = wasmssa.call @coro.spawn.oneshot : () -> i64
    %x = wasmssa.const 5 : i32
    %r = "wami.barrier"() ({
      %resumed:3 = wasmssa.call @coro.resume.oneshot(%h, %x) : (i64, i32) -> (i64, i32, i32)
      wami.barrier.yield %resumed#2 : i32
    }) : () -> i32
    wasmssa.return %r : i32
  }
}
