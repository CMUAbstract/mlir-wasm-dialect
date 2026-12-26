// RUN: wasm-opt %s -split-input-file --wami-convert-all --coro-to-wami -verify-diagnostics

module {
  func.func private @coro.spawn.missing() -> i64

  func.func @main() -> i64 {
    // expected-error @+1 {{missing implementation symbol @coro.impl.missing}}
    %h = func.call @coro.spawn.missing() : () -> i64
    return %h : i64
  }
}

// -----

module {
  func.func private @coro.yield.missing(i32)

  func.func @main(%x: i32) {
    // expected-error @+1 {{missing implementation symbol @coro.impl.missing}}
    func.call @coro.yield.missing(%x) : (i32) -> ()
    return
  }
}
