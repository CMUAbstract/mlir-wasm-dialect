// RUN: wasm-opt %s --coro-to-llvm | FileCheck %s

// A declaration is kept while something other than a lowered call uses it.

// CHECK-DAG: llvm.func @coro.spawn.k
// CHECK-DAG: llvm.mlir.addressof @coro.spawn.k
// CHECK-NOT: @coro.resume.k

module {
  llvm.func @coro.spawn.k() -> i64
  llvm.func @coro.resume.k(i64) -> !llvm.struct<(i64, i1)>

  llvm.func @coro.impl.k() {
    llvm.return
  }

  llvm.func @spawn_address() -> !llvm.ptr {
    %p = llvm.mlir.addressof @coro.spawn.k : !llvm.ptr
    llvm.return %p : !llvm.ptr
  }
}
