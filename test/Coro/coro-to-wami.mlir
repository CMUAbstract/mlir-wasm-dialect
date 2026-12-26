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
// CHECK-LABEL: wasmssa.func @coro.rt.cont.generator
// CHECK: %[[MATCHES:.*]] = wasmssa.eq
// CHECK-NEXT: wasmssa.if %[[MATCHES]] : {
// CHECK-NEXT: %[[SLOT_CONT:.*]] = wasmssa.global_get @coro_slot_1_cont
// CHECK-NEXT: wasmssa.return %[[SLOT_CONT]]
// CHECK: %[[NULL:.*]] = wami.ref.null
// CHECK-NEXT: wasmssa.return %[[NULL]]
// CHECK-NOT: wasmssa.import_func "coro.{{.*}}generator"
// CHECK: wasmssa.import_func "coro.log"
// CHECK-NOT: wasmssa.import_func
// CHECK-LABEL: wasmssa.func @main
// CHECK: wami.ref.func @coro.impl.generator
// CHECK: wami.cont.new
// CHECK: wasmssa.global_set @coro_slot_1_cont
// CHECK: %[[CONT:.*]] = wasmssa.call @coro.rt.cont.generator
// CHECK-NEXT: wasmssa.call @coro.rt.resume.generator(%[[CONT]],

// is_done and cancel divide by the state, which is 0 for an invalid handle, to
// trap.
// CHECK: %[[EMPTY:.*]] = wasmssa.const 0 : i32
// CHECK: %[[MATCH:.*]] = wasmssa.eq
// CHECK-NEXT: %[[SLOT_STATE:.*]] = wasmssa.global_get @coro_slot_1_state
// CHECK-NEXT: %[[STATE:.*]] = wami.select %[[MATCH]], %[[SLOT_STATE]], %[[EMPTY]]
// CHECK-NEXT: %[[READY:.*]] = wasmssa.const 1 : i32
// CHECK-NEXT: %[[IS_READY:.*]] = wasmssa.div_ui %[[READY]] %[[STATE]]
// CHECK-NEXT: wasmssa.eqz %[[IS_READY]]
// CHECK: %[[CANCEL_STATE:.*]] = wami.select
// CHECK: wasmssa.div_ui %{{.*}} %[[CANCEL_STATE]]
// CHECK: wasmssa.global_set @coro_slot_1_state
// CHECK-NEXT: wasmssa.global_set @coro_slot_1_cont
// CHECK-NOT: wasmssa.call @coro.spawn.generator
// CHECK-NOT: wasmssa.call @coro.resume.generator
// CHECK-NOT: wasmssa.call @coro.is_done.generator
// CHECK-NOT: wasmssa.call @coro.cancel.generator
