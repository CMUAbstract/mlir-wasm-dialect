// RUN: wasm-opt %s -split-input-file --coro-verify-intrinsics --coro-normalize --wami-convert-all --coro-to-wami | wasm-opt -split-input-file | FileCheck %s --check-prefix=WAMI
// RUN: wasm-opt %s -split-input-file --coro-verify-intrinsics --coro-normalize | mlir-opt -split-input-file --convert-to-llvm --reconcile-unrealized-casts | wasm-opt -split-input-file --coro-to-llvm | FileCheck %s --check-prefix=LLVM

// Kinds that differ only in punctuation must not share generated symbols.

// WAMI-DAG: wami.tag @coro_tag_a.b : (i32) -> i32
// WAMI-DAG: wami.tag @coro_tag_a_b : (i32) -> i32
// WAMI-DAG: wasmssa.func @coro.rt.resume.a.b
// WAMI-DAG: wasmssa.func @coro.rt.resume.a_b

// LLVM-DAG: llvm.func @coro.rt.llvm.resume.a.b
// LLVM-DAG: llvm.func @coro.rt.llvm.resume.a_b

module {
  func.func private @coro.spawn.a.b() -> i64
  func.func private @coro.resume.a.b(i64, i32) -> (i64, i1, i32)
  func.func private @coro.spawn.a_b() -> i64
  func.func private @coro.resume.a_b(i64, i32) -> (i64, i1, i32)

  func.func @coro.impl.a.b(%x: i32) -> i32 {
    return %x : i32
  }
  func.func @coro.impl.a_b(%x: i32) -> i32 {
    %r = arith.addi %x, %x : i32
    return %r : i32
  }

  func.func @main(%x: i32) -> i32 {
    %h0 = func.call @coro.spawn.a.b() : () -> i64
    %h1 = func.call @coro.spawn.a_b() : () -> i64
    %h2, %d0, %r0 = func.call @coro.resume.a.b(%h0, %x)
        : (i64, i32) -> (i64, i1, i32)
    %h3, %d1, %r1 = func.call @coro.resume.a_b(%h1, %x)
        : (i64, i32) -> (i64, i1, i32)
    %sum = arith.addi %r0, %r1 : i32
    return %sum : i32
  }
}

// -----

// Kinds need not be bare identifiers.

// WAMI: wasmssa.global @coro_slot_1_state
// WAMI-LABEL: wasmssa.func @spawn_dashed
// WAMI: wami.ref.func @"coro.impl.a-b" : <@"coro.impl.a-b">

// LLVM-LABEL: llvm.func @spawn_dashed
// LLVM: llvm.call @"coro.rt.llvm.spawn.a-b"()

module {
  func.func private @"coro.spawn.a-b"() -> i64
  func.func private @"coro.resume.a-b"(i64) -> (i64, i1)

  func.func @"coro.impl.a-b"() {
    return
  }

  func.func @spawn_dashed() -> i64 {
    %h = func.call @"coro.spawn.a-b"() : () -> i64
    return %h : i64
  }
}
