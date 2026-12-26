// REQUIRES: wasi_exec
// RUN: wasm-opt %s %core_contract_pipeline | wasm-emit --mlir-to-wasm --relocatable -o %t.o
// RUN: wasm-validate --enable-exceptions %t.o
// RUN: %wasi_link %t.o -lsetjmp -o %t.wasm
// RUN: wasm-validate --enable-exceptions %t.wasm
// RUN: %run_wasi %t.wasm | FileCheck %s

// setjmp returning twice, in a loop, with variables and a variable length
// array that keep their values, a jump across a frame that has a try region of
// its own, and longjmp turning 0 into 1.

wami.global private constant @format size 14 align 1 initializer "%d: %d %d %d\0A\00"
wami.global private @outer size 164 align 16
wami.global private @inner size 164 align 16

func.func private @setjmp(i32) -> i32
func.func private @longjmp(i32, i32)
func.func private @printf(i32, i32) -> i32

func.func private @report(%step: i32, %a: i32, %b: i32, %c: i32) {
  %format = wami.symbol_address @format : i32
  %arguments = wami.alloca size 16 align 4 : i32
  %four = arith.constant 4 : i32
  %second = arith.addi %arguments, %four : i32
  %third = arith.addi %second, %four : i32
  %fourth = arith.addi %third, %four : i32
  wami.store %arguments, %step : i32
  wami.store %second, %a : i32
  wami.store %third, %b : i32
  wami.store %fourth, %c : i32
  %written = call @printf(%format, %arguments) : (i32, i32) -> i32
  return
}

// Jumps to the frame of its caller past its own setjmp.
func.func private @jump_past_setjmp(%value: i32) -> i32 {
  %inner = wami.symbol_address @inner : i32
  %outer = wami.symbol_address @outer : i32
  %zero = arith.constant 0 : i32
  %returned = call @setjmp(%inner) : (i32) -> i32
  %direct = arith.cmpi eq, %returned, %zero : i32
  cf.cond_br %direct, ^first, ^second
^first:
  %nine = arith.constant 9 : i32
  call @longjmp(%inner, %nine) : (i32, i32) -> ()
  ub.unreachable
^second:
  %step = arith.constant 1 : i32
  call @report(%step, %returned, %value, %zero) : (i32, i32, i32, i32) -> ()
  call @longjmp(%outer, %value) : (i32, i32) -> ()
  ub.unreachable
}

// CHECK:      1: 9 0 0
// CHECK-NEXT: 2: 1 1 40
// CHECK-NEXT: 1: 9 1 0
// CHECK-NEXT: 2: 1 2 41
// CHECK-NEXT: 1: 9 2 0
// CHECK-NEXT: 2: 2 3 42
// CHECK-NEXT: 3: 3 42 0
func.func @__main_void() -> i32 {
  %outer = wami.symbol_address @outer : i32
  %count = wami.alloca size 4 align 4 : i32
  %zero = arith.constant 0 : i32
  %one = arith.constant 1 : i32
  %two = arith.constant 2 : i32
  %three = arith.constant 3 : i32
  %size = arith.constant 100 : i32
  %array = wami.dynamic_alloca %size align 16 : i32
  wami.store %count, %zero : i32
  cf.br ^loop
^loop:
  %start = wami.load %count : i32
  %base = arith.constant 40 : i32
  %element = arith.addi %start, %base : i32
  wami.store %array, %element : i32
  %returned = call @setjmp(%outer) : (i32) -> i32
  %direct = arith.cmpi eq, %returned, %zero : i32
  cf.cond_br %direct, ^jump, ^landed
^jump:
  %before = wami.load %count : i32
  %after = arith.addi %before, %one : i32
  wami.store %count, %after : i32
  %never = call @jump_past_setjmp(%before) : (i32) -> i32
  return %never : i32
^landed:
  %seen = wami.load %count : i32
  %kept = wami.load %array : i32
  call @report(%two, %returned, %seen, %kept) : (i32, i32, i32, i32) -> ()
  %again = arith.cmpi slt, %seen, %three : i32
  cf.cond_br %again, ^loop, ^done
^done:
  call @report(%three, %seen, %element, %zero) : (i32, i32, i32, i32) -> ()
  return %zero : i32
}
