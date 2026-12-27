// RUN: wasm-opt %s --coro-verify-intrinsics --coro-normalize --wami-convert-all --coro-to-wami | FileCheck %s

module {
  func.func private @coro.spawn.generator() -> i64
  func.func private @coro.resume.generator(%h: i64, %x: i32)
      -> (i64, i1, i32)
  func.func private @coro.is_done.generator(%h: i64) -> i1
  func.func private @coro.cancel.generator(%h: i64)
  func.func private @coro.log(i32)

  func.func @coro.impl.generator(%x: i32) -> i32 {
    %c1 = arith.constant 1 : i32
    %r = arith.addi %x, %c1 : i32
    return %r : i32
  }

  func.func @main() -> i32 {
    %h = func.call @coro.spawn.generator() : () -> i64
    %x0 = arith.constant 20 : i32
    %h1, %d0, %r0 = func.call @coro.resume.generator(%h, %x0)
        : (i64, i32) -> (i64, i1, i32)
    %done = func.call @coro.is_done.generator(%h1) : (i64) -> i1
    func.call @coro.cancel.generator(%h1) : (i64) -> ()
    return %r0 : i32
  }
}

// CHECK: wami.type.func @coro_ft_generator_b0 = (i32) -> i32
// CHECK: wami.type.cont @coro_ct_generator_b0 = cont @coro_ft_generator_b0
// CHECK: wasmssa.global @coro_slot_1_state i32 mutable
// CHECK: wasmssa.global @coro_slot_1_cont !wami.cont<@coro_ct_generator_b0, true> mutable
// CHECK: wami.tag @coro_tag_generator : (i32) -> i32
// CHECK-LABEL: wasmssa.func @coro.rt.resume.generator
// CHECK: wami.resume %{{.*}}(%{{.*}}) @coro_ct_generator_b0 [#wami.on_label<tag = @coro_tag_generator, level = 0>]
// CHECK-NOT: wasmssa.import_func "coro.{{.*}}generator"
// CHECK: wasmssa.import_func "coro.log"
// CHECK-NOT: wasmssa.import_func
// CHECK-LABEL: wasmssa.func @main
// CHECK: wami.ref.func @coro.impl.generator
// CHECK: wami.cont.new
// CHECK: wasmssa.global_set @coro_slot_1_cont

// resume divides by whether the state is Ready to trap otherwise, and marks the
// slot Running during the call.
// CHECK: %[[RESUME_STATE:.*]] = wami.select
// CHECK-NEXT: %[[READY:.*]] = wasmssa.const 1 : i32
// CHECK-NEXT: %[[IS_READY:.*]] = wasmssa.eq %[[RESUME_STATE]] %[[READY]]
// CHECK: wasmssa.div_ui %{{.*}} %[[IS_READY]]
// CHECK-NEXT: %[[CONT:.*]] = wasmssa.global_get @coro_slot_1_cont
// CHECK-NEXT: %[[RUNNING:.*]] = wasmssa.const 2 : i32
// CHECK: wasmssa.global_set @coro_slot_1_state to %[[RUNNING]]
// CHECK: %[[RESUMED:.*]]:3 = wasmssa.call @coro.rt.resume.generator(%[[CONT]],
// CHECK-NEXT: %[[DONE:.*]] = wasmssa.const 3 : i32
// CHECK-NEXT: %[[NEXT_STATE:.*]] = wami.select %[[RESUMED]]#0, %[[DONE]], %[[READY]]
// CHECK-NEXT: wasmssa.global_set @coro_slot_1_state to %[[NEXT_STATE]]
// CHECK-NEXT: wasmssa.global_set @coro_slot_1_cont to %[[RESUMED]]#1

// is_done and cancel divide by the state, which is 0 for an invalid handle, to
// trap. cancel also divides by whether the state is not Running.
// CHECK: %[[EMPTY:.*]] = wasmssa.const 0 : i32
// CHECK: %[[MATCH:.*]] = wasmssa.eq
// CHECK-NEXT: %[[SLOT_STATE:.*]] = wasmssa.global_get @coro_slot_1_state
// CHECK-NEXT: %[[STATE:.*]] = wami.select %[[MATCH]], %[[SLOT_STATE]], %[[EMPTY]]
// CHECK: wasmssa.div_ui %{{.*}} %[[STATE]]
// CHECK-NEXT: %[[FIRST_FINISHED:.*]] = wasmssa.const 3 : i32
// CHECK-NEXT: wasmssa.ge_ui %[[STATE]] %[[FIRST_FINISHED]]
// CHECK: %[[CANCEL_STATE:.*]] = wami.select
// CHECK: wasmssa.div_ui %{{.*}} %[[CANCEL_STATE]]
// CHECK: %[[NOT_RUNNING:.*]] = wasmssa.ne %[[CANCEL_STATE]]
// CHECK: wasmssa.div_ui %{{.*}} %[[NOT_RUNNING]]
// CHECK: wasmssa.global_set @coro_slot_1_state
// CHECK-NEXT: wasmssa.global_set @coro_slot_1_cont
// CHECK-NOT: wasmssa.call @coro.spawn.generator
// CHECK-NOT: wasmssa.call @coro.resume.generator
// CHECK-NOT: wasmssa.call @coro.is_done.generator
// CHECK-NOT: wasmssa.call @coro.cancel.generator
