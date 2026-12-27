// REQUIRES: wizard_exec, llvm_wasm_backend
// RUN: wasm-opt %s --coro-verify-intrinsics --coro-normalize --wami-convert-all --coro-to-wami --convert-to-wasmstack --verify-wasmstack | wasm-emit --mlir-to-wasm -o %t.wami.wasm
// RUN: not %run_wizard_bin --invoke cancel_self --input %t.wami.wasm 2>&1 | FileCheck %s
// RUN: not %run_wizard_bin --invoke cancel_self_among_spawn_sites --input %t.wami.wasm 2>&1 | FileCheck %s
// RUN: not %run_wizard_bin --invoke cancel_resumer --input %t.wami.wasm 2>&1 | FileCheck %s
// RUN: not %run_wizard_bin --invoke resume_self --input %t.wami.wasm 2>&1 | FileCheck %s
// RUN: %run_wizard_bin --invoke is_done_self --input %t.wami.wasm --expect-i32 10 --quiet
// RUN: %run_wizard_bin --invoke is_done_self_among_spawn_sites --input %t.wami.wasm --expect-i32 10 --quiet
// RUN: wasm-opt %s --coro-verify-intrinsics --coro-normalize -o %t.norm.mlir
// RUN: mlir-opt %t.norm.mlir --lower-affine --convert-scf-to-cf --convert-arith-to-llvm="index-bitwidth=32" --convert-func-to-llvm="index-bitwidth=32" --memref-expand --expand-strided-metadata --finalize-memref-to-llvm="index-bitwidth=32" --convert-cf-to-llvm="index-bitwidth=32" --convert-to-llvm --reconcile-unrealized-casts -o %t.prellvm.mlir
// RUN: wasm-opt %t.prellvm.mlir --coro-to-llvm -o %t.coro.llvm.mlir
// RUN: mlir-translate %t.coro.llvm.mlir --mlir-to-llvmir -o %t.llvm.ll
// RUN: opt -passes='coro-early,coro-split,coro-elide,coro-cleanup' %t.llvm.ll -o %t.llvm.opt.ll
// RUN: llc -filetype=obj -mtriple=wasm32-wasi %t.llvm.opt.ll -o %t.llvm.o
// RUN: wasm-ld --no-entry --allow-undefined --export=cancel_self --export=cancel_self_among_spawn_sites --export=cancel_resumer --export=resume_self --export=is_done_self --export=is_done_self_among_spawn_sites --export-memory -o %t.llvm.wasm %t.llvm.o
// RUN: not %run_wizard_bin --invoke cancel_self --input %t.llvm.wasm 2>&1 | FileCheck %s
// RUN: not %run_wizard_bin --invoke cancel_self_among_spawn_sites --input %t.llvm.wasm 2>&1 | FileCheck %s
// RUN: not %run_wizard_bin --invoke cancel_resumer --input %t.llvm.wasm 2>&1 | FileCheck %s
// RUN: not %run_wizard_bin --invoke resume_self --input %t.llvm.wasm 2>&1 | FileCheck %s
// RUN: %run_wizard_bin --invoke is_done_self --input %t.llvm.wasm --expect-i32 10 --quiet
// RUN: %run_wizard_bin --invoke is_done_self_among_spawn_sites --input %t.llvm.wasm --expect-i32 10 --quiet

// A coroutine is running while a resume of it is in progress. Resuming or
// canceling a running coroutine traps, and is_done on it returns false.
// The trap must not be the stack overflow of unbounded self-resumption.
// CHECK: !trap[{{DIV_BY_ZERO|UNREACHABLE}}]

module {
  func.func private @coro.spawn.canceler() -> i64
  func.func private @coro.resume.canceler(%h: i64, %victim: i64)
      -> (i64, i1, i32)
  func.func private @coro.yield.canceler(%v: i32) -> i64
  func.func private @coro.cancel.canceler(%h: i64)

  func.func @coro.impl.canceler(%victim: i64) -> i32 {
    func.call @coro.cancel.canceler(%victim) : (i64) -> ()
    %zero = arith.constant 0 : i32
    %next = func.call @coro.yield.canceler(%zero) : (i32) -> i64
    return %zero : i32
  }

  func.func @cancel_self() -> i32 attributes { exported } {
    %h = func.call @coro.spawn.canceler() : () -> i64
    %h1, %done, %r = func.call @coro.resume.canceler(%h, %h)
        : (i64, i64) -> (i64, i1, i32)
    return %r : i32
  }

  func.func private @coro.spawn.crowded_canceler() -> i64
  func.func private @coro.resume.crowded_canceler(%h: i64, %victim: i64)
      -> (i64, i1, i32)
  func.func private @coro.yield.crowded_canceler(%v: i32) -> i64
  func.func private @coro.cancel.crowded_canceler(%h: i64)

  func.func @coro.impl.crowded_canceler(%victim: i64) -> i32 {
    func.call @coro.cancel.crowded_canceler(%victim) : (i64) -> ()
    %zero = arith.constant 0 : i32
    %next = func.call @coro.yield.crowded_canceler(%zero) : (i32) -> i64
    return %zero : i32
  }

  func.func @cancel_self_among_spawn_sites() -> i32 attributes { exported } {
    %other = func.call @coro.spawn.crowded_canceler() : () -> i64
    %h = func.call @coro.spawn.crowded_canceler() : () -> i64
    %h1, %done, %r = func.call @coro.resume.crowded_canceler(%h, %h)
        : (i64, i64) -> (i64, i1, i32)
    return %r : i32
  }

  func.func private @coro.spawn.outer() -> i64
  func.func private @coro.resume.outer(%h: i64, %self: i64) -> (i64, i1, i32)
  func.func private @coro.yield.outer(%v: i32) -> i64
  func.func private @coro.cancel.outer(%h: i64)
  func.func private @coro.spawn.inner() -> i64
  func.func private @coro.resume.inner(%h: i64, %resumer: i64)
      -> (i64, i1, i32)

  func.func @coro.impl.outer(%self: i64) -> i32 {
    %inner = func.call @coro.spawn.inner() : () -> i64
    %inner1, %done, %r = func.call @coro.resume.inner(%inner, %self)
        : (i64, i64) -> (i64, i1, i32)
    %next = func.call @coro.yield.outer(%r) : (i32) -> i64
    return %r : i32
  }

  func.func @coro.impl.inner(%resumer: i64) -> i32 {
    func.call @coro.cancel.outer(%resumer) : (i64) -> ()
    %zero = arith.constant 0 : i32
    return %zero : i32
  }

  func.func @cancel_resumer() -> i32 attributes { exported } {
    %h = func.call @coro.spawn.outer() : () -> i64
    %h1, %done, %r = func.call @coro.resume.outer(%h, %h)
        : (i64, i64) -> (i64, i1, i32)
    return %r : i32
  }

  func.func private @coro.spawn.resumer() -> i64
  func.func private @coro.resume.resumer(%h: i64, %target: i64)
      -> (i64, i1, i32)

  func.func @coro.impl.resumer(%self: i64) -> i32 {
    %self1, %done, %r = func.call @coro.resume.resumer(%self, %self)
        : (i64, i64) -> (i64, i1, i32)
    return %r : i32
  }

  func.func @resume_self() -> i32 attributes { exported } {
    %h = func.call @coro.spawn.resumer() : () -> i64
    %h1, %done, %r = func.call @coro.resume.resumer(%h, %h)
        : (i64, i64) -> (i64, i1, i32)
    return %r : i32
  }

  func.func private @coro.spawn.observer() -> i64
  func.func private @coro.resume.observer(%h: i64, %self: i64)
      -> (i64, i1, i32)
  func.func private @coro.yield.observer(%v: i32) -> i64
  func.func private @coro.is_done.observer(%h: i64) -> i1

  func.func @coro.impl.observer(%self: i64) -> i32 {
    %done = func.call @coro.is_done.observer(%self) : (i64) -> i1
    %r = arith.extui %done : i1 to i32
    %self1 = func.call @coro.yield.observer(%r) : (i32) -> i64
    %done1 = func.call @coro.is_done.observer(%self1) : (i64) -> i1
    %r1 = arith.extui %done1 : i1 to i32
    return %r1 : i32
  }

  // Returns 10 if is_done was false in both resumes and true after the last.
  func.func @is_done_self() -> i32 attributes { exported } {
    %h = func.call @coro.spawn.observer() : () -> i64
    %h1, %d1, %r1 = func.call @coro.resume.observer(%h, %h)
        : (i64, i64) -> (i64, i1, i32)
    %h2, %d2, %r2 = func.call @coro.resume.observer(%h1, %h1)
        : (i64, i64) -> (i64, i1, i32)
    %done = func.call @coro.is_done.observer(%h2) : (i64) -> i1
    %done_i32 = arith.extui %done : i1 to i32
    %ten = arith.constant 10 : i32
    %score = arith.muli %done_i32, %ten : i32
    %sum = arith.addi %r1, %r2 : i32
    %result = arith.addi %score, %sum : i32
    return %result : i32
  }

  func.func private @coro.spawn.crowded_observer() -> i64
  func.func private @coro.resume.crowded_observer(%h: i64, %self: i64)
      -> (i64, i1, i32)
  func.func private @coro.is_done.crowded_observer(%h: i64) -> i1

  func.func @coro.impl.crowded_observer(%self: i64) -> i32 {
    %done = func.call @coro.is_done.crowded_observer(%self) : (i64) -> i1
    %r = arith.extui %done : i1 to i32
    return %r : i32
  }

  // Returns 10 if is_done was false while running and true afterwards, and the
  // coroutine of the other spawn site is not done.
  func.func @is_done_self_among_spawn_sites() -> i32 attributes { exported } {
    %h = func.call @coro.spawn.crowded_observer() : () -> i64
    %other = func.call @coro.spawn.crowded_observer() : () -> i64
    %h1, %d1, %r1 = func.call @coro.resume.crowded_observer(%h, %h)
        : (i64, i64) -> (i64, i1, i32)
    %done = func.call @coro.is_done.crowded_observer(%h1) : (i64) -> i1
    %done_i32 = arith.extui %done : i1 to i32
    %ten = arith.constant 10 : i32
    %score = arith.muli %done_i32, %ten : i32
    %other_done = func.call @coro.is_done.crowded_observer(%other)
        : (i64) -> i1
    %other_done_i32 = arith.extui %other_done : i1 to i32
    %sum = arith.addi %r1, %other_done_i32 : i32
    %result = arith.addi %score, %sum : i32
    return %result : i32
  }
}
