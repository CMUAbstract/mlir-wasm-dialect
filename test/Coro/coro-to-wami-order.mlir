// RUN: wasm-opt %s --wami-convert-all --coro-to-wami | FileCheck %s

// Per-kind symbols follow the order in which the kinds are first spawned.

// CHECK: wami.tag @coro_tag_k0
// CHECK: wami.tag @coro_tag_k1
// CHECK: wami.tag @coro_tag_k2
// CHECK: wami.tag @coro_tag_k3
// CHECK: wami.tag @coro_tag_k4

module {
  func.func private @coro.spawn.k0() -> i64
  func.func private @coro.spawn.k1() -> i64
  func.func private @coro.spawn.k2() -> i64
  func.func private @coro.spawn.k3() -> i64
  func.func private @coro.spawn.k4() -> i64

  func.func @coro.impl.k0() { return }
  func.func @coro.impl.k1() { return }
  func.func @coro.impl.k2() { return }
  func.func @coro.impl.k3() { return }
  func.func @coro.impl.k4() { return }

  func.func @main() {
    %h0 = func.call @coro.spawn.k0() : () -> i64
    %h1 = func.call @coro.spawn.k1() : () -> i64
    %h2 = func.call @coro.spawn.k2() : () -> i64
    %h3 = func.call @coro.spawn.k3() : () -> i64
    %h4 = func.call @coro.spawn.k4() : () -> i64
    return
  }
}
