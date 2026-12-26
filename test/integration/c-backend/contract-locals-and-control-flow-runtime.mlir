// REQUIRES: wasi_exec
// RUN: wasm-opt %s %core_contract_pipeline | wasm-emit --mlir-to-wasm --relocatable -o %t.o
// RUN: wasm-validate %t.o
// RUN: %wasi_link %t.o -o %t.wasm
// RUN: wasm-validate %t.wasm
// RUN: %expect_exit 20 %run_wasi %t.wasm | FileCheck %s

// The -O0 shape of a C program after conversion to the core contract: every
// local lives in a wami.alloca slot, control flow is a CFG of cf branches, and
// char/short variables are narrow integers in memory and in SSA values.
//
//   unsigned char acc = 0; for (i = 0; i < 4; i++) acc += bytes[i];   // wraps to 238
//   short s = shorts[0]; s = s * shorts[1];                             // wraps to 5536
//   switch (x) with shared and fall-out cases, a recursive factorial, and a
//   search loop with continue, break and return.

// CHECK:      238 5536 ok 30 50 2 -1
// CHECK-NEXT: done

wami.global private @counter size 4 align 4
wami.global @table size 16 align 4 initializer "\03\00\00\00\01\00\00\00\04\00\00\00\01\00\00\00"
wami.global @bytes size 4 align 1 initializer "\FA\FB\FC\FD"
wami.global @shorts size 4 align 2 initializer "\FE\FF\30\75"
wami.global private constant @format size 22 align 1 initializer "%d %d %s %d %d %d %d\0A\00"
wami.global private constant @ok size 3 align 1 initializer "ok\00"
wami.global private constant @done size 5 align 1 initializer "done\00"

func.func private @printf(i32, i32) -> i32
func.func private @puts(i32) -> i32

func.func private @sum_bytes() -> i32 {
  %acc = wami.alloca size 1 align 1 : i32
  %i = wami.alloca size 4 align 4 : i32
  %zero8 = arith.constant 0 : i8
  %zero = arith.constant 0 : i32
  wami.scalar_store %acc, %zero8 : i8
  wami.store %i, %zero : i32
  cf.br ^cond
^cond:
  %0 = wami.load %i : i32
  %four = arith.constant 4 : i32
  %c = arith.cmpi slt, %0, %four : i32
  cf.cond_br %c, ^body, ^end
^body:
  %base = wami.symbol_address @bytes : i32
  %1 = wami.load %i : i32
  %address = arith.addi %base, %1 : i32
  %byte = wami.scalar_load %address : i8
  %old = wami.scalar_load %acc : i8
  %new = arith.addi %old, %byte : i8
  wami.scalar_store %acc, %new : i8
  %2 = wami.load %i : i32
  %one = arith.constant 1 : i32
  %3 = arith.addi %2, %one : i32
  wami.store %i, %3 : i32
  cf.br ^cond
^end:
  %result8 = wami.scalar_load %acc : i8
  %result = arith.extui %result8 : i8 to i32
  return %result : i32
}

func.func private @signed_shorts() -> i32 {
  %s = wami.alloca size 2 align 2 : i32
  %first = wami.symbol_address @shorts : i32
  %second = wami.symbol_address @shorts + 2 : i32
  %a = wami.scalar_load %first : i16
  wami.scalar_store %s, %a : i16
  %b = wami.scalar_load %s : i16
  %c = wami.scalar_load %second : i16
  %b32 = arith.extsi %b : i16 to i32
  %c32 = arith.extsi %c : i16 to i32
  %product = arith.muli %b32, %c32 : i32
  %narrow = arith.trunci %product : i32 to i16
  wami.scalar_store %s, %narrow : i16
  %d = wami.scalar_load %s : i16
  %result = arith.extsi %d : i16 to i32
  return %result : i32
}

func.func private @classify(%x: i32) -> i32 {
  %retval = wami.alloca size 4 align 4 : i32
  %x.addr = wami.alloca size 4 align 4 : i32
  wami.store %x.addr, %x : i32
  %0 = wami.load %x.addr : i32
  cf.switch %0 : i32, [
    default: ^default,
    0: ^zero,
    1: ^one_or_two,
    2: ^one_or_two,
    -1: ^minus_one,
    100: ^hundred
  ]
^zero:
  %ten = arith.constant 10 : i32
  wami.store %retval, %ten : i32
  cf.br ^return
^one_or_two:
  %twenty = arith.constant 20 : i32
  wami.store %retval, %twenty : i32
  cf.br ^return
^minus_one:
  %thirty = arith.constant 30 : i32
  wami.store %retval, %thirty : i32
  cf.br ^return
^hundred:
  cf.br ^after
^default:
  %forty = arith.constant 40 : i32
  wami.store %retval, %forty : i32
  cf.br ^return
^after:
  %fifty = arith.constant 50 : i32
  wami.store %retval, %fifty : i32
  cf.br ^return
^return:
  %r = wami.load %retval : i32
  return %r : i32
}

func.func private @fact(%n: i32) -> i32 {
  %n.addr = wami.alloca size 4 align 4 : i32
  wami.store %n.addr, %n : i32
  %0 = wami.load %n.addr : i32
  %one = arith.constant 1 : i32
  %c = arith.cmpi sle, %0, %one : i32
  cf.cond_br %c, ^base, ^recurse
^base:
  cf.br ^join(%one : i32)
^recurse:
  %1 = wami.load %n.addr : i32
  %2 = wami.load %n.addr : i32
  %3 = arith.subi %2, %one : i32
  %4 = call @fact(%3) : (i32) -> i32
  %5 = arith.muli %1, %4 : i32
  cf.br ^join(%5 : i32)
^join(%r: i32):
  return %r : i32
}

func.func private @find(%key: i32) -> i32 {
  %retval = wami.alloca size 4 align 4 : i32
  %key.addr = wami.alloca size 4 align 4 : i32
  %i = wami.alloca size 4 align 4 : i32
  wami.store %key.addr, %key : i32
  %zero = arith.constant 0 : i32
  wami.store %i, %zero : i32
  cf.br ^cond
^cond:
  %0 = wami.load %i : i32
  %four = arith.constant 4 : i32
  %c = arith.cmpi slt, %0, %four : i32
  cf.cond_br %c, ^body, ^end
^body:
  %base = wami.symbol_address @table : i32
  %1 = wami.load %i : i32
  %two = arith.constant 2 : i32
  %offset = arith.shli %1, %two : i32
  %address = arith.addi %base, %offset : i32
  %element = wami.load %address : i32
  %three = arith.constant 3 : i32
  %is_three = arith.cmpi eq, %element, %three : i32
  cf.cond_br %is_three, ^step, ^check_key
^check_key:
  %2 = wami.load %key.addr : i32
  %is_key = arith.cmpi eq, %element, %2 : i32
  cf.cond_br %is_key, ^found, ^check_break
^found:
  %3 = wami.load %i : i32
  wami.store %retval, %3 : i32
  cf.br ^return
^check_break:
  %4 = wami.load %i : i32
  %at_two = arith.cmpi eq, %4, %two : i32
  cf.cond_br %at_two, ^end, ^step
^step:
  %5 = wami.load %i : i32
  %one = arith.constant 1 : i32
  %6 = arith.addi %5, %one : i32
  wami.store %i, %6 : i32
  cf.br ^cond
^end:
  %minus_one = arith.constant -1 : i32
  wami.store %retval, %minus_one : i32
  cf.br ^return
^return:
  %r = wami.load %retval : i32
  return %r : i32
}

func.func @__main_void() -> i32 {
  %arguments = wami.alloca size 28 align 4 : i32
  %0 = call @sum_bytes() : () -> i32
  wami.store %arguments, %0 : i32
  %1 = call @signed_shorts() : () -> i32
  %four = arith.constant 4 : i32
  %slot1 = arith.addi %arguments, %four : i32
  wami.store %slot1, %1 : i32
  %eight = arith.constant 8 : i32
  %slot2 = arith.addi %arguments, %eight : i32
  %ok = wami.symbol_address @ok : i32
  wami.store %slot2, %ok : i32
  %minus_one = arith.constant -1 : i32
  %2 = call @classify(%minus_one) : (i32) -> i32
  %twelve = arith.constant 12 : i32
  %slot3 = arith.addi %arguments, %twelve : i32
  wami.store %slot3, %2 : i32
  %hundred = arith.constant 100 : i32
  %3 = call @classify(%hundred) : (i32) -> i32
  %sixteen = arith.constant 16 : i32
  %slot4 = arith.addi %arguments, %sixteen : i32
  wami.store %slot4, %3 : i32
  %4 = call @find(%four) : (i32) -> i32
  %twenty = arith.constant 20 : i32
  %slot5 = arith.addi %arguments, %twenty : i32
  wami.store %slot5, %4 : i32
  %seven = arith.constant 7 : i32
  %5 = call @find(%seven) : (i32) -> i32
  %twentyfour = arith.constant 24 : i32
  %slot6 = arith.addi %arguments, %twentyfour : i32
  wami.store %slot6, %5 : i32
  %format = wami.symbol_address @format : i32
  %6 = call @printf(%format, %arguments) : (i32, i32) -> i32
  %done = wami.symbol_address @done : i32
  %7 = call @puts(%done) : (i32) -> i32
  %five = arith.constant 5 : i32
  %8 = call @fact(%five) : (i32) -> i32
  %9 = arith.subi %8, %hundred : i32
  return %9 : i32
}
