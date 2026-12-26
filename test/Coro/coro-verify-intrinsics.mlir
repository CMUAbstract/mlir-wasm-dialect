// RUN: wasm-opt %s -split-input-file --coro-verify-intrinsics | FileCheck %s

module {
  func.func private @coro.spawn.generator() -> i64
  func.func private @coro.resume.generator(%h: i64, %x: i32)
      -> (i64, i1, i32)
  func.func private @coro.is_done.generator(%h: i64) -> i1
  func.func private @coro.cancel.generator(%h: i64)
  func.func private @coro.yield.generator(%x: i32) -> i32

  // CHECK-LABEL: func.func @coro.impl.generator
  func.func @coro.impl.generator(%x: i32) -> i32 {
    %y = func.call @coro.yield.generator(%x) : (i32) -> i32
    return %y : i32
  }

  // CHECK-LABEL: func.func @main
  func.func @main() -> i32 {
    %h = func.call @coro.spawn.generator() : () -> i64
    %x = arith.constant 41 : i32
    %h2, %done, %r = func.call @coro.resume.generator(%h, %x)
        : (i64, i32) -> (i64, i1, i32)
    return %r : i32
  }
}

// -----

// Only the intrinsics that are called constrain the implementation.

module {
  func.func private @coro.spawn.unresumed(i64) -> i64
  func.func private @coro.yield.unresumed(i32) -> i32

  // CHECK-LABEL: func.func @coro.impl.unresumed
  func.func @coro.impl.unresumed(%a: i64, %x: i32) -> i32 {
    %y = func.call @coro.yield.unresumed(%x) : (i32) -> i32
    return %y : i32
  }

  func.func @spawn_only(%a: i64) -> i64 {
    %h = func.call @coro.spawn.unresumed(%a) : (i64) -> i64
    return %h : i64
  }
}

// -----

module {
  func.func private @coro.resume.unspawned(i64, i32) -> (i64, i1, i32)

  // CHECK-LABEL: func.func @coro.impl.unspawned
  func.func @coro.impl.unspawned(%a: i64, %x: i32) -> i32 {
    return %x : i32
  }

  func.func @resume_only(%h: i64, %x: i32) -> i32 {
    %h1, %d, %r = func.call @coro.resume.unspawned(%h, %x)
        : (i64, i32) -> (i64, i1, i32)
    return %r : i32
  }
}
