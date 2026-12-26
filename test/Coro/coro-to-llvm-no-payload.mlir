// RUN: wasm-opt %s --coro-to-llvm | FileCheck %s

// CHECK-LABEL: llvm.func @coro.rt.llvm.resume.k
// CHECK: llvm.call @coro.impl.k(%{{.*}}) : (!llvm.ptr) -> ()

module {
  llvm.func @coro.spawn.k() -> i64
  llvm.func @coro.resume.k(i64) -> !llvm.struct<(i64, i1)>
  llvm.func @coro.yield.k()

  llvm.func @coro.impl.k() {
    llvm.call @coro.yield.k() : () -> ()
    llvm.return
  }
}
