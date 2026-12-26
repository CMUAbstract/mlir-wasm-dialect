// REQUIRES: wasi_exec
// RUN: split-file %s %t
// RUN: wasm-opt %t/main.mlir --wami-convert-all --reconcile-unrealized-casts --convert-to-wasmstack --verify-wasmstack | wasm-emit --mlir-to-wasm --relocatable -o %t/main.o
// RUN: wasm-opt %t/library.mlir --wami-convert-all --reconcile-unrealized-casts --convert-to-wasmstack --verify-wasmstack | wasm-emit --mlir-to-wasm --relocatable -o %t/library.o
// RUN: wasm-validate %t/main.o
// RUN: wasm-validate %t/library.o
// RUN: %wasi_link %t/main.o %t/library.o -o %t/linked.wasm
// RUN: wasm-validate %t/linked.wasm
// RUN: %expect_exit 42 %run_wasi %t/linked.wasm

// Symbols resolve across two objects produced by wasm-emit: a strong
// definition overrides a weak one, an external data symbol is read through
// its relocated address, both objects keep their own private `helper` and
// `state`, and constructors run in priority order before main.

//--- main.mlir
wami.global private @shared_counter external
wami.global private @state size 4 align 4 initializer "\01\00\00\00"

func.func private @scale(i32) -> i32
func.func private @library_state() -> i32

func.func private @helper() -> i32 {
  %address = wami.symbol_address @state : i32
  %value = wami.load %address : i32
  return %value : i32
}

func.func @pick() -> i32 attributes {wasm.binding = "weak"} {
  %weak_choice = arith.constant 1000 : i32
  return %weak_choice : i32
}

func.func @__main_void() -> i32 {
  %counter_address = wami.symbol_address @shared_counter : i32
  %counter = wami.load %counter_address : i32
  %scaled = func.call @scale(%counter) : (i32) -> i32
  %mine = func.call @helper() : () -> i32
  %theirs = func.call @library_state() : () -> i32
  %states = arith.addi %mine, %theirs : i32
  %status = arith.addi %scaled, %states : i32
  return %status : i32
}

//--- library.mlir
wami.global @shared_counter size 4 align 4
wami.global private @state size 4 align 4 initializer "\02\00\00\00"

func.func private @helper() -> i32 {
  %address = wami.symbol_address @state : i32
  %value = wami.load %address : i32
  return %value : i32
}

func.func @library_state() -> i32 {
  %value = func.call @helper() : () -> i32
  return %value : i32
}

func.func @pick() -> i32 {
  %strong_choice = arith.constant 3 : i32
  return %strong_choice : i32
}

func.func @scale(%x: i32) -> i32 {
  %factor = func.call @pick() : () -> i32
  %scaled = arith.muli %x, %factor : i32
  return %scaled : i32
}

func.func private @start_counter() attributes {wasm.init_priority = 101 : i32} {
  %address = wami.symbol_address @shared_counter : i32
  %five = arith.constant 5 : i32
  wami.store %address, %five : i32
  return
}

func.func private @bump_counter() attributes {wasm.init_priority = 200 : i32} {
  %address = wami.symbol_address @shared_counter : i32
  %value = wami.load %address : i32
  %eight = arith.constant 8 : i32
  %bumped = arith.addi %value, %eight : i32
  wami.store %address, %bumped : i32
  return
}
