// REQUIRES: wasi_exec
// RUN: wasm-opt %s --wami-convert-all --reconcile-unrealized-casts --convert-to-wasmstack --verify-wasmstack | wasm-emit --mlir-to-wasm --relocatable -o %t.o
// RUN: wasm-validate %t.o
// RUN: %wasi_link %t.o -o %t.wasm
// RUN: wasm-validate %t.wasm
// RUN: %expect_exit 0 %run_wasi %t.wasm

// Every width and extension of a load and store, memory.fill and memory.copy, checked against
// values computed by hand. A mismatch traps, which the runner reports as a
// non-zero exit status.

wami.global private @buffer size 64 align 16
wami.global private constant @pattern size 8 align 1 initializer "\01\02\03\04\F0\F1\F2\F3"
wami.global private @wide size 8 align 8 initializer "\FF\FF\FF\FF\00\00\00\80"

func.func private @sum_bytes(%address: i32, %count: i32) -> i32 {
  %zero = arith.constant 0 : i32
  %lower = arith.constant 0 : index
  %upper = arith.index_cast %count : i32 to index
  %step = arith.constant 1 : index
  %sum = scf.for %i = %lower to %upper step %step iter_args(%acc = %zero) -> (i32) {
    %offset = arith.index_cast %i : index to i32
    %element = arith.addi %address, %offset : i32
    %byte = wami.load %element from i8 : i32
    %next = arith.addi %acc, %byte : i32
    scf.yield %next : i32
  }
  return %sum : i32
}

func.func private @check(%actual: i32, %expected: i32) {
  %mismatch = arith.cmpi ne, %actual, %expected : i32
  scf.if %mismatch {
    wami.trap
  }
  return
}

func.func @__main_void() -> i32 {
  %buffer = wami.symbol_address @buffer : i32
  %pattern = wami.symbol_address @pattern : i32
  %eight = arith.constant 8 : i32
  %sixteen = arith.constant 16 : i32
  %fill = arith.constant 0x105 : i32
  %len = arith.constant 64 : i32

  wami.memory_fill %buffer, %fill, %len
  %filled = func.call @sum_bytes(%buffer, %len) : (i32, i32) -> i32
  %expect_filled = arith.constant 320 : i32
  func.call @check(%filled, %expect_filled) : (i32, i32) -> ()

  %destination = arith.addi %buffer, %sixteen : i32
  wami.memory_copy %destination, %pattern, %eight
  %copied = func.call @sum_bytes(%destination, %eight) : (i32, i32) -> i32
  %expect_copied = arith.constant 976 : i32
  func.call @check(%copied, %expect_copied) : (i32, i32) -> ()

  %four = arith.constant 4 : i32
  %high = arith.addi %destination, %four : i32
  %signed_byte = wami.load %high from i8 signed : i32
  %expect_signed_byte = arith.constant -16 : i32
  func.call @check(%signed_byte, %expect_signed_byte) : (i32, i32) -> ()

  %unsigned_half = wami.load %high from i16 align 1 : i32
  %expect_unsigned_half = arith.constant 0xF1F0 : i32
  func.call @check(%unsigned_half, %expect_unsigned_half) : (i32, i32) -> ()

  %signed_half = wami.load %high from i16 signed : i32
  %expect_signed_half = arith.constant -3600 : i32
  func.call @check(%signed_half, %expect_signed_half) : (i32, i32) -> ()

  %wide = wami.symbol_address @wide : i32
  %low = wami.load %wide : i32
  %low_unsigned = arith.extui %low : i32 to i64
  %low_signed = arith.extsi %low : i32 to i64
  %difference = arith.subi %low_unsigned, %low_signed : i64
  %shift = arith.constant 32 : i64
  %difference_high = arith.shrui %difference, %shift : i64
  %difference_word = arith.trunci %difference_high : i64 to i32
  %one = arith.constant 1 : i32
  func.call @check(%difference_word, %one) : (i32, i32) -> ()

  %whole = wami.load %wide : i64
  %whole_word = arith.trunci %whole : i64 to i32
  wami.store %buffer, %whole_word to i8 : i32
  wami.store %destination, %whole_word to i16 : i32
  %stored_byte = wami.load %buffer from i8 : i32
  %stored_half = wami.load %destination from i16 signed : i32
  %stored_word = arith.addi %stored_byte, %stored_half : i32
  %expect_stored = arith.constant 254 : i32
  func.call @check(%stored_word, %expect_stored) : (i32, i32) -> ()

  %word = arith.constant 0x12345678 : i32
  wami.store %buffer, %word to i16 : i32
  %after = wami.load %buffer : i32
  %expect_after = arith.constant 0x05055678 : i32
  func.call @check(%after, %expect_after) : (i32, i32) -> ()

  %ratio = arith.constant 2.5 : f64
  wami.store %destination, %ratio align 1 : f64
  %reloaded = wami.load %destination align 1 : f64
  %scaled = arith.mulf %reloaded, %ratio : f64
  %as_int = arith.fptosi %scaled : f64 to i32
  %expect_as_int = arith.constant 6 : i32
  func.call @check(%as_int, %expect_as_int) : (i32, i32) -> ()

  %status = arith.constant 0 : i32
  return %status : i32
}
