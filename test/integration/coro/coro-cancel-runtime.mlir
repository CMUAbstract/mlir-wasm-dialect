// REQUIRES: wizard_exec, llvm_wasm_backend
// RUN: wasm-opt %s --coro-verify-intrinsics --coro-normalize --wami-convert-all --coro-to-wami --convert-to-wasmstack --verify-wasmstack | wasm-emit --mlir-to-wasm -o %t.wami.wasm
// RUN: %run_wizard_bin --input %t.wami.wasm --expect-i32 1 --quiet
// RUN: wasm-opt %s --coro-verify-intrinsics --coro-normalize -o %t.norm.mlir
// RUN: mlir-opt %t.norm.mlir --lower-affine --convert-scf-to-cf --convert-arith-to-llvm="index-bitwidth=32" --convert-func-to-llvm="index-bitwidth=32" --memref-expand --expand-strided-metadata --finalize-memref-to-llvm="index-bitwidth=32" --convert-cf-to-llvm="index-bitwidth=32" --convert-to-llvm --reconcile-unrealized-casts -o %t.prellvm.mlir
// RUN: wasm-opt %t.prellvm.mlir --coro-to-llvm -o %t.coro.llvm.mlir
// RUN: mlir-translate %t.coro.llvm.mlir --mlir-to-llvmir -o %t.llvm.ll
// RUN: opt -passes='coro-early,coro-split,coro-elide,coro-cleanup' %t.llvm.ll -o %t.llvm.opt.ll
// RUN: llc -filetype=obj -mtriple=wasm32-wasi %t.llvm.opt.ll -o %t.llvm.o
// RUN: wasm-ld --no-entry --allow-undefined --export=main --export-memory -o %t.llvm.wasm %t.llvm.o
// RUN: %run_wizard_bin --input %t.llvm.wasm --expect-i32 1 --quiet

// A coroutine canceled before its first resume is done.

module {
  func.func private @coro.spawn.generator() -> i64
  func.func private @coro.resume.generator(%h: i64, %x: i32)
      -> (i64, i1, i32)
  func.func private @coro.yield.generator(%v: i32) -> i32
  func.func private @coro.is_done.generator(%h: i64) -> i1
  func.func private @coro.cancel.generator(%h: i64)

  func.func @coro.impl.generator(%x: i32) -> i32 {
    %y = func.call @coro.yield.generator(%x) : (i32) -> i32
    return %y : i32
  }

  func.func @main() -> i32 attributes { exported } {
    %h = func.call @coro.spawn.generator() : () -> i64
    func.call @coro.cancel.generator(%h) : (i64) -> ()
    %done = func.call @coro.is_done.generator(%h) : (i64) -> i1
    %r = arith.extui %done : i1 to i32
    return %r : i32
  }
}
