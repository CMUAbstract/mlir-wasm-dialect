// RUN: wasm-opt %s --coro-verify-intrinsics -split-input-file -verify-diagnostics

// expected-error @+1 {{missing coroutine implementation symbol @coro.impl.missing}}
module {
  func.func private @coro.spawn.missing() -> i64
  func.func private @coro.resume.missing(%h: i64, %x: i32)
      -> (i64, i1, i32)

  func.func @main() -> i32 {
    %h = func.call @coro.spawn.missing() : () -> i64
    %x = arith.constant 1 : i32
    %h2, %done, %r = func.call @coro.resume.missing(%h, %x)
        : (i64, i32) -> (i64, i1, i32)
    return %r : i32
  }
}

// -----

// expected-error @+1 {{coroutine implementation @coro.impl.bad input types must equal spawn args + resume args for kind 'bad'}}
module {
  func.func private @coro.spawn.bad() -> i64
  func.func private @coro.resume.bad(%h: i64, %x: i32)
      -> (i64, i1, i32)

  func.func @coro.impl.bad(%x: i64) -> i32 {
    %c = arith.constant 0 : i32
    return %c : i32
  }

  func.func @main() -> i32 {
    %h = func.call @coro.spawn.bad() : () -> i64
    %x = arith.constant 1 : i32
    %h2, %done, %r = func.call @coro.resume.bad(%h, %x)
        : (i64, i32) -> (i64, i1, i32)
    return %r : i32
  }
}

// -----

module {
  func.func private @coro.is_done.bad(%h: i64) -> i32

  func.func @main() -> i32 {
    %h = arith.constant 0 : i64
    // expected-error @+1 {{coro.is_done.* must have type (i64) -> i1}}
    %d = func.call @coro.is_done.bad(%h) : (i64) -> i32
    return %d : i32
  }
}

// -----

module {
  func.func private @coro.spawn.bad_done() -> i64
  func.func private @coro.resume.bad_done(%h: i64, %x: i32)
      -> (i64, i32, i32)
  func.func @coro.impl.bad_done(%x: i32) -> i32 {
    return %x : i32
  }

  func.func @main() -> i32 {
    %h = func.call @coro.spawn.bad_done() : () -> i64
    %x = arith.constant 1 : i32
    // expected-error @+1 {{coro.resume.* second result must be i1 done flag}}
    %h2, %done, %r = func.call @coro.resume.bad_done(%h, %x) : (i64, i32) -> (i64, i32, i32)
    return %r : i32
  }
}

// -----

// expected-error @+1 {{coroutine implementation @coro.impl.no_payload result types do not match coro.resume.no_payload}}
module {
  func.func private @coro.spawn.no_payload() -> i64
  func.func private @coro.resume.no_payload(%h: i64) -> (i64, i1)
  func.func @coro.impl.no_payload() -> i32 {
    %c = arith.constant 1 : i32
    return %c : i32
  }

  func.func @main() {
    %h = func.call @coro.spawn.no_payload() : () -> i64
    %h2, %done = func.call @coro.resume.no_payload(%h) : (i64) -> (i64, i1)
    return
  }
}

// -----

// expected-error @+1 {{coroutine implementation @coro.impl.no_args input types must equal spawn args + resume args for kind 'no_args'}}
module {
  func.func private @coro.spawn.no_args() -> i64
  func.func private @coro.resume.no_args(%h: i64) -> (i64, i1)
  func.func @coro.impl.no_args(%x: i32) {
    return
  }

  func.func @main() {
    %h = func.call @coro.spawn.no_args() : () -> i64
    %h2, %done = func.call @coro.resume.no_args(%h) : (i64) -> (i64, i1)
    return
  }
}

// -----

// The kind that is called first is reported first.
// expected-error @+1 {{missing coroutine implementation symbol @coro.impl.k0}}
module {
  func.func private @coro.spawn.k0() -> i64
  func.func private @coro.spawn.k1() -> i64
  func.func private @coro.spawn.k2() -> i64
  func.func private @coro.spawn.k3() -> i64
  func.func private @coro.spawn.k4() -> i64

  func.func @main() {
    %h0 = func.call @coro.spawn.k0() : () -> i64
    %h1 = func.call @coro.spawn.k1() : () -> i64
    %h2 = func.call @coro.spawn.k2() : () -> i64
    %h3 = func.call @coro.spawn.k3() : () -> i64
    %h4 = func.call @coro.spawn.k4() : () -> i64
    return
  }
}
