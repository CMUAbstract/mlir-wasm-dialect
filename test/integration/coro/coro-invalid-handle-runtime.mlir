// REQUIRES: wizard_exec, llvm_wasm_backend
// RUN: wasm-opt %s --coro-verify-intrinsics --coro-normalize --wami-convert-all --coro-to-wami --convert-to-wasmstack --verify-wasmstack | wasm-emit --mlir-to-wasm -o %t.wami.wasm
// RUN: not %run_wizard_bin --invoke resume_invalid --input %t.wami.wasm 2>&1 | FileCheck %s
// RUN: not %run_wizard_bin --invoke is_done_invalid --input %t.wami.wasm 2>&1 | FileCheck %s
// RUN: not %run_wizard_bin --invoke cancel_invalid --input %t.wami.wasm 2>&1 | FileCheck %s
// RUN: not %run_wizard_bin --invoke is_done_beyond_address_space --input %t.wami.wasm 2>&1 | FileCheck %s
// RUN: wasm-opt %s --coro-verify-intrinsics --coro-normalize -o %t.norm.mlir
// RUN: mlir-opt %t.norm.mlir --lower-affine --convert-scf-to-cf --convert-arith-to-llvm="index-bitwidth=32" --convert-func-to-llvm="index-bitwidth=32" --memref-expand --expand-strided-metadata --finalize-memref-to-llvm="index-bitwidth=32" --convert-cf-to-llvm="index-bitwidth=32" --convert-to-llvm --reconcile-unrealized-casts -o %t.prellvm.mlir
// RUN: wasm-opt %t.prellvm.mlir --coro-to-llvm -o %t.coro.llvm.mlir
// RUN: mlir-translate %t.coro.llvm.mlir --mlir-to-llvmir -o %t.llvm.ll
// RUN: opt -passes='coro-early,coro-split,coro-elide,coro-cleanup' %t.llvm.ll -o %t.llvm.opt.ll
// RUN: llc -filetype=obj -mtriple=wasm32-wasi %t.llvm.opt.ll -o %t.llvm.o
// RUN: wasm-ld --no-entry --allow-undefined --export=resume_invalid --export=is_done_invalid --export=cancel_invalid --export=is_done_beyond_address_space --export-memory -o %t.llvm.wasm %t.llvm.o
// RUN: not %run_wizard_bin --invoke resume_invalid --input %t.llvm.wasm 2>&1 | FileCheck %s
// RUN: not %run_wizard_bin --invoke is_done_invalid --input %t.llvm.wasm 2>&1 | FileCheck %s
// RUN: not %run_wizard_bin --invoke cancel_invalid --input %t.llvm.wasm 2>&1 | FileCheck %s
// RUN: not %run_wizard_bin --invoke is_done_beyond_address_space --input %t.llvm.wasm 2>&1 | FileCheck %s

// Every use of a handle that no coro.spawn returned traps in both lowerings.
// CHECK: !trap

module {
  func.func private @coro.spawn.oneshot() -> i64
  func.func private @coro.resume.oneshot(%h: i64, %x: i32)
      -> (i64, i1, i32)
  func.func private @coro.is_done.oneshot(%h: i64) -> i1
  func.func private @coro.cancel.oneshot(%h: i64)

  func.func @coro.impl.oneshot(%x: i32) -> i32 {
    return %x : i32
  }

  func.func @spawn_and_invalidate_handle() -> i64 {
    %h = func.call @coro.spawn.oneshot() : () -> i64
    %c1 = arith.constant 1 : i64
    %invalid = arith.addi %h, %c1 : i64
    return %invalid : i64
  }

  func.func @resume_invalid() -> i32 attributes { exported } {
    %invalid = func.call @spawn_and_invalidate_handle() : () -> i64
    %x = arith.constant 41 : i32
    %h, %done, %r = func.call @coro.resume.oneshot(%invalid, %x)
        : (i64, i32) -> (i64, i1, i32)
    return %r : i32
  }

  func.func @is_done_invalid() -> i32 attributes { exported } {
    %invalid = func.call @spawn_and_invalidate_handle() : () -> i64
    %done = func.call @coro.is_done.oneshot(%invalid) : (i64) -> i1
    %r = arith.extui %done : i1 to i32
    return %r : i32
  }

  func.func @is_done_beyond_address_space() -> i32 attributes { exported } {
    %h = func.call @coro.spawn.oneshot() : () -> i64
    %address_space_size = arith.constant 4294967296 : i64
    %invalid = arith.addi %h, %address_space_size : i64
    %done = func.call @coro.is_done.oneshot(%invalid) : (i64) -> i1
    %r = arith.extui %done : i1 to i32
    return %r : i32
  }

  func.func @cancel_invalid() -> i32 attributes { exported } {
    %invalid = func.call @spawn_and_invalidate_handle() : () -> i64
    func.call @coro.cancel.oneshot(%invalid) : (i64) -> ()
    %r = arith.constant 0 : i32
    return %r : i32
  }
}
