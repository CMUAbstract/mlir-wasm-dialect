// REQUIRES: wasi_exec
// RUN: wasm-opt %s %core_contract_pipeline | wasm-emit --mlir-to-wasm --relocatable -o %t.o
// RUN: wasm-validate %t.o
// RUN: %wasi_link %t.o -o %t.wasm
// RUN: wasm-validate %t.wasm
// RUN: %expect_exit 0 %run_wasi %t.wasm | FileCheck %s

// Scalar arithmetic of every contract type, printed through printf with a
// caller-built variadic buffer. The expected output is what wasi-sdk clang
// prints for the same computations: 64-bit integers, f32/f64 including NaN
// comparisons and saturating conversions, i128 through compiler-rt, long
// double (f128) through the soft-float library, and char/short/bit-field
// sized integers that wrap around.

// CHECK:      i64: 347202392274589015 -124999 18677203374 -986541666 -144115061656102784 1 0
// CHECK-NEXT: float: 1.240 -3.250 0 1 1 1 1 -4.0 244.14
// CHECK-NEXT: conv: 3 2147483647 -3 3 4294967295.0 -9007199254740992.0
// CHECK-NEXT: i128: 00000d13f6370f96865df5dd54000000 00000d13f63708911a01dc4aaf9e960e 1 0 265252859812191068217601719009280
// CHECK-NEXT: f128: 3.500000 1 1 12.250 12
// CHECK-NEXT: narrow: -56 200 0 -1792 1 10000
// CHECK-NEXT: narrow: -56 200 0 -1792 1 829200

wami.global private constant @fmt_i64 size 37 align 1 initializer "i64: %lld %lld %llu %lld %lld %d %d\0A\00"
wami.global private constant @fmt_f size 43 align 1 initializer "float: %.3f %.3f %d %d %d %d %d %.1f %.2f\0A\00"
wami.global private constant @fmt_conv size 31 align 1 initializer "conv: %d %d %lld %u %.1f %.1f\0A\00"
wami.global private constant @fmt_i128 size 48 align 1 initializer "i128: %016llx%016llx %016llx%016llx %d %d %.0f\0A\00"
wami.global private constant @fmt_f128 size 28 align 1 initializer "f128: %.6f %d %d %.3f %lld\0A\00"
wami.global private constant @fmt_narrow size 27 align 1 initializer "narrow: %d %d %d %d %d %d\0A\00"

func.func private @printf(i32, i32) -> i32

func.func private @i64_math() {
  %args = wami.alloca size 48 align 8 : i32
  %a = arith.constant -123456789012345 : i64
  %b = arith.constant 987654321 : i64
  %product = arith.muli %a, %b : i64
  wami.store %args, %product : i64
  %quotient = arith.divsi %a, %b : i64
  %p1 = wami.symbol_address @scratch : i32
  wami.store %p1, %quotient : i64
  %reloaded = wami.load %p1 : i64
  %c8 = arith.constant 8 : i32
  %s1 = arith.addi %args, %c8 : i32
  wami.store %s1, %reloaded : i64
  %uquotient = arith.divui %a, %b : i64
  %c16 = arith.constant 16 : i32
  %s2 = arith.addi %args, %c16 : i32
  wami.store %s2, %uquotient : i64
  %remainder = arith.remsi %a, %b : i64
  %c24 = arith.constant 24 : i32
  %s3 = arith.addi %args, %c24 : i32
  wami.store %s3, %remainder : i64
  %seven = arith.constant 7 : i64
  %ashr = arith.shrsi %a, %seven : i64
  %lshr = arith.shrui %a, %seven : i64
  %shl = arith.shli %b, %seven : i64
  %x1 = arith.xori %ashr, %lshr : i64
  %x2 = arith.addi %x1, %shl : i64
  %c32 = arith.constant 32 : i32
  %s4 = arith.addi %args, %c32 : i32
  wami.store %s4, %x2 : i64
  %slt = arith.cmpi slt, %a, %b : i64
  %slt32 = arith.extui %slt : i1 to i32
  %c40 = arith.constant 40 : i32
  %s5 = arith.addi %args, %c40 : i32
  wami.store %s5, %slt32 : i32
  %ult = arith.cmpi ult, %a, %b : i64
  %ult32 = arith.extui %ult : i1 to i32
  %c44 = arith.constant 44 : i32
  %s6 = arith.addi %args, %c44 : i32
  wami.store %s6, %ult32 : i32
  %fmt = wami.symbol_address @fmt_i64 : i32
  %r = call @printf(%fmt, %args) : (i32, i32) -> i32
  return
}

func.func private @float_math(%x: f64, %y: f32) {
  %args = wami.alloca size 56 align 8 : i32
  %y64 = arith.extf %y : f32 to f64
  %sum = arith.addf %x, %y64 : f64
  %quotient = arith.divf %sum, %x : f64
  wami.store %args, %quotient : f64
  %half = arith.constant 0.5 : f32
  %scaled = arith.mulf %y, %half : f32
  %negated = arith.negf %scaled : f32
  %root = math.sqrt %x : f64
  %root32 = arith.truncf %root : f64 to f32
  %difference = arith.subf %negated, %root32 : f32
  %difference64 = arith.extf %difference : f32 to f64
  %c8 = arith.constant 8 : i32
  %s1 = arith.addi %args, %c8 : i32
  wami.store %s1, %difference64 : f64
  %zero = arith.constant 0.0 : f64
  %nan = arith.divf %zero, %zero : f64
  %olt = arith.cmpf olt, %nan, %x : f64
  %olt32 = arith.extui %olt : i1 to i32
  %c16 = arith.constant 16 : i32
  %s2 = arith.addi %args, %c16 : i32
  wami.store %s2, %olt32 : i32
  %une = arith.cmpf une, %nan, %nan : f64
  %une32 = arith.extui %une : i1 to i32
  %c20 = arith.constant 20 : i32
  %s3 = arith.addi %args, %c20 : i32
  wami.store %s3, %une32 : i32
  %ult = arith.cmpf ult, %nan, %x : f64
  %ult32 = arith.extui %ult : i1 to i32
  %c24 = arith.constant 24 : i32
  %s4 = arith.addi %args, %c24 : i32
  wami.store %s4, %ult32 : i32
  %oeq = arith.cmpf oeq, %x, %x : f64
  %oeq32 = arith.extui %oeq : i1 to i32
  %c28 = arith.constant 28 : i32
  %s5 = arith.addi %args, %c28 : i32
  wami.store %s5, %oeq32 : i32
  %ogt = arith.cmpf ogt, %y, %half : f32
  %ogt32 = arith.extui %ogt : i1 to i32
  %c32 = arith.constant 32 : i32
  %s6 = arith.addi %args, %c32 : i32
  wami.store %s6, %ogt32 : i32
  %floor = math.floor %difference64 : f64
  %c40 = arith.constant 40 : i32
  %s7 = arith.addi %args, %c40 : i32
  wami.store %s7, %floor : f64
  %three = arith.constant 3.0 : f64
  %power = math.powf %x, %three : f64
  %c48 = arith.constant 48 : i32
  %s8 = arith.addi %args, %c48 : i32
  wami.store %s8, %power : f64
  %fmt = wami.symbol_address @fmt_f : i32
  %r = call @printf(%fmt, %args) : (i32, i32) -> i32
  return
}

func.func private @conversions(%x: f64) {
  %args = wami.alloca size 40 align 8 : i32
  %as_int = arith.fptosi %x : f64 to i32
  wami.store %args, %as_int : i32
  %huge = arith.constant 1.0e30 : f64
  %saturated = arith.fptosi %huge : f64 to i32
  %c4 = arith.constant 4 : i32
  %s1 = arith.addi %args, %c4 : i32
  wami.store %s1, %saturated : i32
  %negative = arith.negf %x : f64
  %as_i64 = arith.fptosi %negative : f64 to i64
  %c8 = arith.constant 8 : i32
  %s2 = arith.addi %args, %c8 : i32
  wami.store %s2, %as_i64 : i64
  %as_unsigned = arith.fptoui %x : f64 to i32
  %c16 = arith.constant 16 : i32
  %s3 = arith.addi %args, %c16 : i32
  wami.store %s3, %as_unsigned : i32
  %minus_one = arith.constant -1 : i32
  %from_unsigned = arith.uitofp %minus_one : i32 to f64
  %c24 = arith.constant 24 : i32
  %s4 = arith.addi %args, %c24 : i32
  wami.store %s4, %from_unsigned : f64
  %big = arith.constant -9007199254740993 : i64
  %from_signed = arith.sitofp %big : i64 to f32
  %from_signed64 = arith.extf %from_signed : f32 to f64
  %c32 = arith.constant 32 : i32
  %s5 = arith.addi %args, %c32 : i32
  wami.store %s5, %from_signed64 : f64
  %fmt = wami.symbol_address @fmt_conv : i32
  %r = call @printf(%fmt, %args) : (i32, i32) -> i32
  return
}

func.func private @wide_factorial(%n: i32, %result: i32) {
  %one = arith.constant 1 : i128
  cf.br ^cond(%n, %one : i32, i128)
^cond(%i: i32, %acc: i128):
  %zero = arith.constant 0 : i32
  %more = arith.cmpi sgt, %i, %zero : i32
  cf.cond_br %more, ^body, ^end
^body:
  %i128 = arith.extui %i : i32 to i128
  %next = arith.muli %acc, %i128 : i128
  %c1 = arith.constant 1 : i32
  %i_next = arith.subi %i, %c1 : i32
  cf.br ^cond(%i_next, %next : i32, i128)
^end:
  wami.scalar_store %result, %acc : i128
  return
}

func.func private @wide_math() {
  %args = wami.alloca size 48 align 8 : i32
  %factorial = wami.alloca size 16 align 16 : i32
  %thirty = arith.constant 30 : i32
  call @wide_factorial(%thirty, %factorial) : (i32, i32) -> ()
  %f = wami.scalar_load %factorial : i128
  %sixty_four = arith.constant 64 : i128
  %high = arith.shrui %f, %sixty_four : i128
  %high64 = arith.trunci %high : i128 to i64
  %low64 = arith.trunci %f : i128 to i64
  wami.store %args, %high64 : i64
  %c8 = arith.constant 8 : i32
  %s1 = arith.addi %args, %c8 : i32
  wami.store %s1, %low64 : i64
  %divisor = arith.constant 1000000007 : i128
  %quotient = arith.divui %f, %divisor : i128
  %minus_one = arith.constant -1 : i128
  %negated = arith.muli %quotient, %minus_one : i128
  %three = arith.constant 3 : i128
  %shifted = arith.shrsi %negated, %three : i128
  %sum = arith.addi %shifted, %f : i128
  %sum_high = arith.shrui %sum, %sixty_four : i128
  %sum_high64 = arith.trunci %sum_high : i128 to i64
  %sum_low64 = arith.trunci %sum : i128 to i64
  %c16 = arith.constant 16 : i32
  %s2 = arith.addi %args, %c16 : i32
  wami.store %s2, %sum_high64 : i64
  %c24 = arith.constant 24 : i32
  %s3 = arith.addi %args, %c24 : i32
  wami.store %s3, %sum_low64 : i64
  %is_negative = arith.cmpi slt, %negated, %f : i128
  %is_negative32 = arith.extui %is_negative : i1 to i32
  %c32 = arith.constant 32 : i32
  %s4 = arith.addi %args, %c32 : i32
  wami.store %s4, %is_negative32 : i32
  %is_below = arith.cmpi ult, %negated, %f : i128
  %is_below32 = arith.extui %is_below : i1 to i32
  %c36 = arith.constant 36 : i32
  %s5 = arith.addi %args, %c36 : i32
  wami.store %s5, %is_below32 : i32
  %as_double = arith.uitofp %f : i128 to f64
  %c40 = arith.constant 40 : i32
  %s6 = arith.addi %args, %c40 : i32
  wami.store %s6, %as_double : f64
  %fmt = wami.symbol_address @fmt_i128 : i32
  %r = call @printf(%fmt, %args) : (i32, i32) -> i32
  return
}

func.func private @long_double_math(%x: f128, %n: i32) {
  %args = wami.alloca size 40 align 8 : i32
  %third = wami.alloca size 16 align 16 : i32
  %three = arith.constant 3.0 : f128
  %quotient = arith.divf %x, %three : f128
  wami.scalar_store %third, %quotient : f128
  cf.br ^cond(%n, %x : i32, f128)
^cond(%i: i32, %acc: f128):
  %zero = arith.constant 0 : i32
  %more = arith.cmpi sgt, %i, %zero : i32
  cf.cond_br %more, ^body, ^end
^body:
  %step = wami.scalar_load %third : f128
  %next = arith.addf %acc, %step : f128
  %c1 = arith.constant 1 : i32
  %i_next = arith.subi %i, %c1 : i32
  cf.br ^cond(%i_next, %next : i32, f128)
^end:
  %acc_double = arith.truncf %acc : f128 to f64
  wami.store %args, %acc_double : f64
  %greater = arith.cmpf ogt, %acc, %x : f128
  %greater32 = arith.extui %greater : i1 to i32
  %c8 = arith.constant 8 : i32
  %s1 = arith.addi %args, %c8 : i32
  wami.store %s1, %greater32 : i32
  %fzero = arith.constant 0.0 : f128
  %nan = arith.divf %fzero, %fzero : f128
  %unordered = arith.cmpf uno, %nan, %acc : f128
  %unordered32 = arith.extui %unordered : i1 to i32
  %c12 = arith.constant 12 : i32
  %s2 = arith.addi %args, %c12 : i32
  wami.store %s2, %unordered32 : i32
  %product = arith.mulf %acc, %acc : f128
  %as_double = arith.truncf %product : f128 to f64
  %c16 = arith.constant 16 : i32
  %s3 = arith.addi %args, %c16 : i32
  wami.store %s3, %as_double : f64
  %as_i64 = arith.fptosi %product : f128 to i64
  %c24 = arith.constant 24 : i32
  %s4 = arith.addi %args, %c24 : i32
  wami.store %s4, %as_i64 : i64
  %fmt = wami.symbol_address @fmt_f128 : i32
  %r = call @printf(%fmt, %args) : (i32, i32) -> i32
  return
}

func.func private @narrow_math(%a: i32, %b: i32) {
  %args = wami.alloca size 24 align 4 : i32
  %a8 = arith.trunci %a : i32 to i8
  %b8 = arith.trunci %b : i32 to i8
  %sum8 = arith.addi %a8, %b8 : i8
  %signed_sum = arith.extsi %sum8 : i8 to i32
  wami.store %args, %signed_sum : i32
  %unsigned_sum = arith.extui %sum8 : i8 to i32
  %c4 = arith.constant 4 : i32
  %s1 = arith.addi %args, %c4 : i32
  wami.store %s1, %unsigned_sum : i32
  %quotient8 = arith.divsi %sum8, %b8 : i8
  %quotient = arith.extsi %quotient8 : i8 to i32
  %c8 = arith.constant 8 : i32
  %s2 = arith.addi %args, %c8 : i32
  wami.store %s2, %quotient : i32
  %a16 = arith.trunci %a : i32 to i16
  %c9 = arith.constant 9 : i16
  %shifted16 = arith.shli %a16, %c9 : i16
  %c3 = arith.constant 3 : i16
  %arithmetic16 = arith.shrsi %shifted16, %c3 : i16
  %shift_result = arith.extsi %arithmetic16 : i16 to i32
  %c12 = arith.constant 12 : i32
  %s3 = arith.addi %args, %c12 : i32
  wami.store %s3, %shift_result : i32
  %less = arith.cmpi slt, %sum8, %b8 : i8
  %above = arith.cmpi ugt, %sum8, %b8 : i8
  %both = arith.andi %less, %above : i1
  %both32 = arith.extui %both : i1 to i32
  %c16 = arith.constant 16 : i32
  %s4 = arith.addi %args, %c16 : i32
  wami.store %s4, %both32 : i32
  %a24 = arith.trunci %a : i32 to i24
  %squared24 = arith.muli %a24, %a24 : i24
  %bitfield = arith.extsi %squared24 : i24 to i32
  %c20 = arith.constant 20 : i32
  %s5 = arith.addi %args, %c20 : i32
  wami.store %s5, %bitfield : i32
  %fmt = wami.symbol_address @fmt_narrow : i32
  %r = call @printf(%fmt, %args) : (i32, i32) -> i32
  return
}

wami.global private @scratch size 8 align 8

func.func @__main_void() -> i32 {
  call @i64_math() : () -> ()
  %x = arith.constant 6.25 : f64
  %y = arith.constant 1.5 : f32
  call @float_math(%x, %y) : (f64, f32) -> ()
  %z = arith.constant 3.99 : f64
  call @conversions(%z) : (f64) -> ()
  call @wide_math() : () -> ()
  %ld = arith.constant 1.5 : f128
  %four = arith.constant 4 : i32
  call @long_double_math(%ld, %four) : (f128, i32) -> ()
  %a = arith.constant 100 : i32
  %b = arith.constant 4196 : i32
  call @narrow_math(%a, %a) : (i32, i32) -> ()
  call @narrow_math(%b, %a) : (i32, i32) -> ()
  %zero = arith.constant 0 : i32
  return %zero : i32
}
