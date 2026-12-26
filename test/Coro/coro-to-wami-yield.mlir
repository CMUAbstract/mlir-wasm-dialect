// RUN: wasm-opt %s -split-input-file --coro-verify-intrinsics --coro-normalize --wami-convert-all --coro-to-wami | FileCheck %s

module {
  func.func private @coro.spawn.yielder() -> i64
  func.func private @coro.resume.yielder(%h: i64, %x: i32)
      -> (i64, i1, i32)
  func.func private @coro.yield.yielder(%x: i32) -> i32

  func.func @coro.impl.yielder(%x: i32) -> i32 {
    %y = func.call @coro.yield.yielder(%x) : (i32) -> i32
    return %y : i32
  }

  func.func @main() -> i32 {
    %h = func.call @coro.spawn.yielder() : () -> i64
    %x = arith.constant 7 : i32
    %h2, %done, %r = func.call @coro.resume.yielder(%h, %x)
        : (i64, i32) -> (i64, i1, i32)
    return %r : i32
  }
}

// CHECK: wami.tag @coro_tag_yielder : (i32) -> i32
// CHECK-LABEL: wasmssa.func @coro.impl.yielder
// CHECK: wami.suspend @coro_tag_yielder

// -----

// An implementation that is never spawned is still lowered.

// CHECK: wami.tag @coro_tag_unspawned : (i32) -> i64
// CHECK-LABEL: wasmssa.func @coro.impl.unspawned
// CHECK: wami.suspend @coro_tag_unspawned

module {
  func.func private @coro.yield.unspawned(i32) -> i64

  func.func @coro.impl.unspawned(%x: i32, %y: i64) -> i32 {
    %z = func.call @coro.yield.unspawned(%x) : (i32) -> i64
    return %x : i32
  }
}
