// REQUIRES: wizard_exec, llvm_wasm_backend
// RUN: wasm-opt %s --coro-verify-intrinsics --coro-normalize --wami-convert-all --coro-to-wami --convert-to-wasmstack --verify-wasmstack | wasm-emit --mlir-to-wasm -o %t.wami.wasm
// RUN: not %run_wizard_bin --invoke resume_after_return --input %t.wami.wasm 2>&1 | FileCheck %s
// RUN: not %run_wizard_bin --invoke resume_after_cancel --input %t.wami.wasm 2>&1 | FileCheck %s
// RUN: wasm-opt %s --coro-verify-intrinsics --coro-normalize -o %t.norm.mlir
// RUN: mlir-opt %t.norm.mlir --lower-affine --convert-scf-to-cf --convert-arith-to-llvm="index-bitwidth=32" --convert-func-to-llvm="index-bitwidth=32" --memref-expand --expand-strided-metadata --finalize-memref-to-llvm="index-bitwidth=32" --convert-cf-to-llvm="index-bitwidth=32" --convert-to-llvm --reconcile-unrealized-casts -o %t.prellvm.mlir
// RUN: wasm-opt %t.prellvm.mlir --coro-to-llvm -o %t.coro.llvm.mlir
// RUN: mlir-translate %t.coro.llvm.mlir --mlir-to-llvmir -o %t.llvm.ll
// RUN: opt -passes='coro-early,coro-split,coro-elide,coro-cleanup' %t.llvm.ll -o %t.llvm.opt.ll
// RUN: llc -filetype=obj -mtriple=wasm32-wasi %t.llvm.opt.ll -o %t.llvm.o
// RUN: wasm-ld --no-entry --allow-undefined --export=resume_after_return --export=resume_after_cancel --export-memory -o %t.llvm.wasm %t.llvm.o
// RUN: not %run_wizard_bin --invoke resume_after_return --input %t.llvm.wasm 2>&1 | FileCheck %s
// RUN: not %run_wizard_bin --invoke resume_after_cancel --input %t.llvm.wasm 2>&1 | FileCheck %s

// Resuming a finished coroutine, one that returned or was canceled, traps in
// both lowerings.
// CHECK: !trap

module {
  func.func private @coro.spawn.generator() -> i64
  func.func private @coro.resume.generator(%h: i64, %x: i32)
      -> (i64, i1, i32)
  func.func private @coro.yield.generator(%v: i32) -> i32
  func.func private @coro.cancel.generator(%h: i64)

  func.func @coro.impl.generator(%x: i32) -> i32 {
    %y = func.call @coro.yield.generator(%x) : (i32) -> i32
    return %y : i32
  }

  func.func @spawn_and_resume(%x: i32) -> i64 {
    %h = func.call @coro.spawn.generator() : () -> i64
    %h1, %done, %r = func.call @coro.resume.generator(%h, %x)
        : (i64, i32) -> (i64, i1, i32)
    return %h : i64
  }

  func.func @resume_after_return() -> i32 attributes { exported } {
    %x = arith.constant 41 : i32
    %h = func.call @spawn_and_resume(%x) : (i32) -> i64
    %h1, %done1, %r1 = func.call @coro.resume.generator(%h, %x)
        : (i64, i32) -> (i64, i1, i32)
    %h2, %done2, %r2 = func.call @coro.resume.generator(%h, %x)
        : (i64, i32) -> (i64, i1, i32)
    return %r2 : i32
  }

  func.func @resume_after_cancel() -> i32 attributes { exported } {
    %x = arith.constant 41 : i32
    %h = func.call @spawn_and_resume(%x) : (i32) -> i64
    func.call @coro.cancel.generator(%h) : (i64) -> ()
    %h1, %done, %r = func.call @coro.resume.generator(%h, %x)
        : (i64, i32) -> (i64, i1, i32)
    return %r : i32
  }
}
