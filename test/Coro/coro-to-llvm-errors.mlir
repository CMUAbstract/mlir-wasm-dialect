// RUN: wasm-opt %s -split-input-file --coro-to-llvm -verify-diagnostics

module {
  llvm.func @coro.spawn.k() -> i64
  llvm.func @coro.resume.k(i64, i32) -> !llvm.struct<(i64, i1, i32)>

  // expected-error @+1 {{direct uses of @coro.impl.* are not supported in coro-to-llvm; use coro intrinsics only}}
  llvm.func @coro.impl.k(%x: i32) -> i32 {
    llvm.return %x : i32
  }

  llvm.func @main(%x: i32) -> i32 {
    %r = llvm.call @coro.impl.k(%x) : (i32) -> i32
    llvm.return %r : i32
  }
}

// -----

module {
  llvm.func @coro.spawn.k() -> i64
  llvm.func @coro.resume.k(i64, i32) -> !llvm.struct<(i64, i1, i32)>
  llvm.func @coro.yield.k(i32) -> i32

  llvm.func @coro.impl.k(%x: i32) -> i32 {
    llvm.return %x : i32
  }

  llvm.func @helper(%x: i32) -> i32 {
    // expected-error @+1 {{coro.yield.k must be called directly inside @coro.impl.k}}
    %r = llvm.call @coro.yield.k(%x) : (i32) -> i32
    llvm.return %r : i32
  }
}
