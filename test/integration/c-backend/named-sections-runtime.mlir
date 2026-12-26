// REQUIRES: wasi_exec
// RUN: split-file %s %t
// RUN: wasm-opt %t/main.mlir %core_contract_pipeline | wasm-emit --mlir-to-wasm --relocatable -o %t/main.o
// RUN: wasm-opt %t/library.mlir %core_contract_pipeline | wasm-emit --mlir-to-wasm --relocatable -o %t/library.o
// RUN: %wasi_link %t/main.o %t/library.o -o %t.wasm
// RUN: wasm-validate %t.wasm
// RUN: %expect_exit 46 %run_wasi %t.wasm

// A linker set: every object adds entries to the section `numbers`, and one
// of them walks from __start_numbers to __stop_numbers. Only @listed is
// referenced, but it keeps @unlisted of the same section alive.

//--- main.mlir
wami.global private retain @retained size 4 align 4 section "numbers" initializer "\09\00\00\00"
wami.global private @zero size 4 align 4 section "numbers"
wami.global private @__start_numbers external
wami.global private weak @__stop_numbers external
func.func private @first_listed() -> i32

func.func @__main_void() -> i32 {
  %listed = func.call @first_listed() : () -> i32
  %start = wami.symbol_address @__start_numbers : i32
  %stop = wami.symbol_address @__stop_numbers : i32
  %four = arith.constant 4 : i32
  %zero = arith.constant 0 : i32
  %sum, %end = scf.while (%partial = %zero, %entry = %start) : (i32, i32) -> (i32, i32) {
    %more = arith.cmpi ne, %entry, %stop : i32
    scf.condition(%more) %partial, %entry : i32, i32
  } do {
  ^bb0(%partial: i32, %entry: i32):
    %number = wami.load %entry : i32
    %next_partial = arith.addi %partial, %number : i32
    %next_entry = arith.addi %entry, %four : i32
    scf.yield %next_partial, %next_entry : i32, i32
  }
  %result = arith.addi %sum, %listed : i32
  return %result : i32
}

//--- library.mlir
wami.global @listed size 4 align 4 section "numbers" initializer "\0A\00\00\00"
wami.global @unlisted size 4 align 4 section "numbers" initializer "\11\00\00\00"

func.func @first_listed() -> i32 {
  %address = wami.symbol_address @listed : i32
  %number = wami.load %address : i32
  return %number : i32
}
