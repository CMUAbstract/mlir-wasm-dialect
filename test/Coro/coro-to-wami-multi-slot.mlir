// RUN: wasm-opt %s --coro-verify-intrinsics --coro-normalize --wami-convert-all --coro-to-wami | FileCheck %s

// With several spawn sites, is_done and cancel divide by the state of the slot
// that the handle selects, so they trap if it selects none.

module {
  func.func private @coro.spawn.task() -> i64
  func.func private @coro.resume.task(%h: i64) -> (i64, i1)
  func.func private @coro.is_done.task(%h: i64) -> i1
  func.func private @coro.cancel.task(%h: i64)

  func.func @coro.impl.task() {
    return
  }

  func.func @spawn_two() -> (i64, i64) {
    %h1 = func.call @coro.spawn.task() : () -> i64
    %h2 = func.call @coro.spawn.task() : () -> i64
    return %h1, %h2 : i64, i64
  }

  // CHECK-LABEL: wasmssa.func @is_done
  // CHECK: %[[EMPTY:.*]] = wasmssa.const 0 : i32
  // CHECK: %[[STATE1:.*]] = wasmssa.global_get @coro_slot_1_state
  // CHECK-NEXT: %[[SELECTED1:.*]] = wami.select %{{.*}}, %[[STATE1]], %[[EMPTY]]
  // CHECK: %[[STATE2:.*]] = wasmssa.global_get @coro_slot_2_state
  // CHECK-NEXT: %[[SELECTED2:.*]] = wami.select %{{.*}}, %[[STATE2]], %[[SELECTED1]]
  // CHECK: %[[IS_READY:.*]] = wasmssa.div_ui %{{.*}} %[[SELECTED2]]
  // CHECK-NEXT: wasmssa.eqz %[[IS_READY]]
  func.func @is_done(%h: i64) -> i1 {
    %done = func.call @coro.is_done.task(%h) : (i64) -> i1
    return %done : i1
  }

  // CHECK-LABEL: wasmssa.func @cancel
  // CHECK: wasmssa.global_get @coro_slot_2_state
  // CHECK-NEXT: %[[SELECTED:.*]] = wami.select
  // CHECK: wasmssa.div_ui %{{.*}} %[[SELECTED]]
  // CHECK: wasmssa.global_set @coro_slot_1_state
  // CHECK: wasmssa.global_set @coro_slot_2_state
  func.func @cancel(%h: i64) {
    func.call @coro.cancel.task(%h) : (i64) -> ()
    return
  }
}
