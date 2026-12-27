// RUN: wasm-opt %s --legalize-int-widths --canonicalize | FileCheck %s
// RUN: wasm-opt %s --canonicalize | FileCheck %s

// Each function computes one narrow operation on constants and returns the
// result widened to a legal type. The expected value is what C computes for
// the corresponding fixed-width type. Folding the legalized function has to
// produce it, and so has folding the original narrow operation directly (the
// second RUN line), which ties the expectation to the semantics of arith.

//===----------------------------------------------------------------------===//
// i8 arithmetic wraps like int8_t / uint8_t
//===----------------------------------------------------------------------===//

// (int8_t)(127 + 1) == -128
// CHECK-LABEL: func.func @add_i8_overflow
// CHECK-NEXT:    %[[RESULT:.*]] = arith.constant -128 : i64
// CHECK-NEXT:    return %[[RESULT]]
func.func @add_i8_overflow() -> i64 {
  %a = arith.constant 127 : i8
  %b = arith.constant 1 : i8
  %r = arith.addi %a, %b : i8
  %widened = arith.extsi %r : i8 to i64
  return %widened : i64
}

// (uint8_t)(0 - 1) == 255
// CHECK-LABEL: func.func @sub_i8_borrow
// CHECK-NEXT:    %[[RESULT:.*]] = arith.constant 255 : i64
// CHECK-NEXT:    return %[[RESULT]]
func.func @sub_i8_borrow() -> i64 {
  %a = arith.constant 0 : i8
  %b = arith.constant 1 : i8
  %r = arith.subi %a, %b : i8
  %widened = arith.extui %r : i8 to i64
  return %widened : i64
}

// (uint8_t)(100 * 3) == 44
// CHECK-LABEL: func.func @mul_i8_overflow
// CHECK-NEXT:    %[[RESULT:.*]] = arith.constant 44 : i64
// CHECK-NEXT:    return %[[RESULT]]
func.func @mul_i8_overflow() -> i64 {
  %a = arith.constant 100 : i8
  %b = arith.constant 3 : i8
  %r = arith.muli %a, %b : i8
  %widened = arith.extui %r : i8 to i64
  return %widened : i64
}

// (int8_t)(1 << 7) == -128
// CHECK-LABEL: func.func @shl_i8_into_sign_bit
// CHECK-NEXT:    %[[RESULT:.*]] = arith.constant -128 : i64
// CHECK-NEXT:    return %[[RESULT]]
func.func @shl_i8_into_sign_bit() -> i64 {
  %a = arith.constant 1 : i8
  %b = arith.constant 7 : i8
  %r = arith.shli %a, %b : i8
  %widened = arith.extsi %r : i8 to i64
  return %widened : i64
}

// (uint8_t)(0xFF << 4) == 0xF0
// CHECK-LABEL: func.func @shl_i8_out_of_range
// CHECK-NEXT:    %[[RESULT:.*]] = arith.constant 240 : i64
// CHECK-NEXT:    return %[[RESULT]]
func.func @shl_i8_out_of_range() -> i64 {
  %a = arith.constant -1 : i8
  %b = arith.constant 4 : i8
  %r = arith.shli %a, %b : i8
  %widened = arith.extui %r : i8 to i64
  return %widened : i64
}

//===----------------------------------------------------------------------===//
// Signed i8 operations see the sign bit at bit 7
//===----------------------------------------------------------------------===//

// (int8_t)-128 / 2 == -64
// CHECK-LABEL: func.func @divsi_i8
// CHECK-NEXT:    %[[RESULT:.*]] = arith.constant -64 : i64
// CHECK-NEXT:    return %[[RESULT]]
func.func @divsi_i8() -> i64 {
  %a = arith.constant -128 : i8
  %b = arith.constant 2 : i8
  %r = arith.divsi %a, %b : i8
  %widened = arith.extsi %r : i8 to i64
  return %widened : i64
}

// (int8_t)-7 / 2 == -3
// CHECK-LABEL: func.func @divsi_i8_rounds_toward_zero
// CHECK-NEXT:    %[[RESULT:.*]] = arith.constant -3 : i64
// CHECK-NEXT:    return %[[RESULT]]
func.func @divsi_i8_rounds_toward_zero() -> i64 {
  %a = arith.constant -7 : i8
  %b = arith.constant 2 : i8
  %r = arith.divsi %a, %b : i8
  %widened = arith.extsi %r : i8 to i64
  return %widened : i64
}

// (int8_t)-7 % 2 == -1, stored as 255
// CHECK-LABEL: func.func @remsi_i8
// CHECK-NEXT:    %[[RESULT:.*]] = arith.constant 255 : i64
// CHECK-NEXT:    return %[[RESULT]]
func.func @remsi_i8() -> i64 {
  %a = arith.constant -7 : i8
  %b = arith.constant 2 : i8
  %r = arith.remsi %a, %b : i8
  %widened = arith.extui %r : i8 to i64
  return %widened : i64
}

// (uint8_t)255 / 2 == 127
// CHECK-LABEL: func.func @divui_i8
// CHECK-NEXT:    %[[RESULT:.*]] = arith.constant 127 : i64
// CHECK-NEXT:    return %[[RESULT]]
func.func @divui_i8() -> i64 {
  %a = arith.constant -1 : i8
  %b = arith.constant 2 : i8
  %r = arith.divui %a, %b : i8
  %widened = arith.extui %r : i8 to i64
  return %widened : i64
}

// (int8_t)-128 >> 7 == -1
// CHECK-LABEL: func.func @shrsi_i8
// CHECK-NEXT:    %[[RESULT:.*]] = arith.constant -1 : i64
// CHECK-NEXT:    return %[[RESULT]]
func.func @shrsi_i8() -> i64 {
  %a = arith.constant -128 : i8
  %b = arith.constant 7 : i8
  %r = arith.shrsi %a, %b : i8
  %widened = arith.extsi %r : i8 to i64
  return %widened : i64
}

// (uint8_t)0x80 >> 7 == 1
// CHECK-LABEL: func.func @shrui_i8
// CHECK-NEXT:    %[[RESULT:.*]] = arith.constant 1 : i64
// CHECK-NEXT:    return %[[RESULT]]
func.func @shrui_i8() -> i64 {
  %a = arith.constant -128 : i8
  %b = arith.constant 7 : i8
  %r = arith.shrui %a, %b : i8
  %widened = arith.extui %r : i8 to i64
  return %widened : i64
}

// (int8_t)-128 < (int8_t)127
// CHECK-LABEL: func.func @slt_i8
// CHECK-NEXT:    %[[RESULT:.*]] = arith.constant 1 : i64
// CHECK-NEXT:    return %[[RESULT]]
func.func @slt_i8() -> i64 {
  %a = arith.constant -128 : i8
  %b = arith.constant 127 : i8
  %r = arith.cmpi slt, %a, %b : i8
  %widened = arith.extui %r : i1 to i64
  return %widened : i64
}

// !((uint8_t)0x80 < (uint8_t)0x7F)
// CHECK-LABEL: func.func @ult_i8
// CHECK-NEXT:    %[[RESULT:.*]] = arith.constant 0 : i64
// CHECK-NEXT:    return %[[RESULT]]
func.func @ult_i8() -> i64 {
  %a = arith.constant -128 : i8
  %b = arith.constant 127 : i8
  %r = arith.cmpi ult, %a, %b : i8
  %widened = arith.extui %r : i1 to i64
  return %widened : i64
}

// min((int8_t)-1, (int8_t)1) == -1
// CHECK-LABEL: func.func @minsi_i8
// CHECK-NEXT:    %[[RESULT:.*]] = arith.constant -1 : i64
// CHECK-NEXT:    return %[[RESULT]]
func.func @minsi_i8() -> i64 {
  %a = arith.constant -1 : i8
  %b = arith.constant 1 : i8
  %r = arith.minsi %a, %b : i8
  %widened = arith.extsi %r : i8 to i64
  return %widened : i64
}

// min((uint8_t)255, (uint8_t)1) == 1
// CHECK-LABEL: func.func @minui_i8
// CHECK-NEXT:    %[[RESULT:.*]] = arith.constant 1 : i64
// CHECK-NEXT:    return %[[RESULT]]
func.func @minui_i8() -> i64 {
  %a = arith.constant -1 : i8
  %b = arith.constant 1 : i8
  %r = arith.minui %a, %b : i8
  %widened = arith.extui %r : i8 to i64
  return %widened : i64
}

// abs((int8_t)-5) == 5
// CHECK-LABEL: func.func @absi_i8
// CHECK-NEXT:    %[[RESULT:.*]] = arith.constant 5 : i64
// CHECK-NEXT:    return %[[RESULT]]
func.func @absi_i8() -> i64 {
  %a = arith.constant -5 : i8
  %r = math.absi %a : i8
  %widened = arith.extui %r : i8 to i64
  return %widened : i64
}

//===----------------------------------------------------------------------===//
// Casts
//===----------------------------------------------------------------------===//

// (uint16_t)(int16_t)(int8_t)-1 == 0xFFFF
// CHECK-LABEL: func.func @extsi_i8_to_i16
// CHECK-NEXT:    %[[RESULT:.*]] = arith.constant 65535 : i64
// CHECK-NEXT:    return %[[RESULT]]
func.func @extsi_i8_to_i16() -> i64 {
  %a = arith.constant -1 : i8
  %r = arith.extsi %a : i8 to i16
  %widened = arith.extui %r : i16 to i64
  return %widened : i64
}

// (uint16_t)(uint8_t)255 == 255
// CHECK-LABEL: func.func @extui_i8_to_i16
// CHECK-NEXT:    %[[RESULT:.*]] = arith.constant 255 : i64
// CHECK-NEXT:    return %[[RESULT]]
func.func @extui_i8_to_i16() -> i64 {
  %a = arith.constant -1 : i8
  %r = arith.extui %a : i8 to i16
  %widened = arith.extui %r : i16 to i64
  return %widened : i64
}

// (int64_t)(int16_t)-32768 == -32768
// CHECK-LABEL: func.func @extsi_i16_to_i64
// CHECK-NEXT:    %[[RESULT:.*]] = arith.constant -32768 : i64
// CHECK-NEXT:    return %[[RESULT]]
func.func @extsi_i16_to_i64() -> i64 {
  %a = arith.constant -32768 : i16
  %r = arith.extsi %a : i16 to i64
  return %r : i64
}

// (uint8_t)0x1234 == 0x34
// CHECK-LABEL: func.func @trunci_i32_to_i8
// CHECK-NEXT:    %[[RESULT:.*]] = arith.constant 52 : i64
// CHECK-NEXT:    return %[[RESULT]]
func.func @trunci_i32_to_i8() -> i64 {
  %a = arith.constant 4660 : i32
  %r = arith.trunci %a : i32 to i8
  %widened = arith.extui %r : i8 to i64
  return %widened : i64
}

// (int8_t)-2 == -2
// CHECK-LABEL: func.func @trunci_i64_to_i8_negative
// CHECK-NEXT:    %[[RESULT:.*]] = arith.constant -2 : i64
// CHECK-NEXT:    return %[[RESULT]]
func.func @trunci_i64_to_i8_negative() -> i64 {
  %a = arith.constant -2 : i64
  %r = arith.trunci %a : i64 to i8
  %widened = arith.extsi %r : i8 to i64
  return %widened : i64
}

// 2 & 1 == 0, unlike (_Bool)2
// CHECK-LABEL: func.func @trunci_i32_to_i1_keeps_low_bit
// CHECK-NEXT:    %[[RESULT:.*]] = arith.constant 0 : i64
// CHECK-NEXT:    return %[[RESULT]]
func.func @trunci_i32_to_i1_keeps_low_bit() -> i64 {
  %a = arith.constant 2 : i32
  %r = arith.trunci %a : i32 to i1
  %widened = arith.extui %r : i1 to i64
  return %widened : i64
}

// (double)(int8_t)-128 == -128.0
// CHECK-LABEL: func.func @sitofp_i8
// CHECK-NEXT:    %[[RESULT:.*]] = arith.constant -1.280000e+02 : f64
// CHECK-NEXT:    return %[[RESULT]]
func.func @sitofp_i8() -> f64 {
  %a = arith.constant -128 : i8
  %r = arith.sitofp %a : i8 to f64
  return %r : f64
}

// (double)(uint8_t)255 == 255.0
// CHECK-LABEL: func.func @uitofp_i8
// CHECK-NEXT:    %[[RESULT:.*]] = arith.constant 2.550000e+02 : f64
// CHECK-NEXT:    return %[[RESULT]]
func.func @uitofp_i8() -> f64 {
  %a = arith.constant -1 : i8
  %r = arith.uitofp %a : i8 to f64
  return %r : f64
}

// (uint8_t)(int8_t)-3.7 == 253
// CHECK-LABEL: func.func @fptosi_i8
// CHECK-NEXT:    %[[RESULT:.*]] = arith.constant 253 : i64
// CHECK-NEXT:    return %[[RESULT]]
func.func @fptosi_i8() -> i64 {
  %a = arith.constant -3.7 : f64
  %r = arith.fptosi %a : f64 to i8
  %widened = arith.extui %r : i8 to i64
  return %widened : i64
}

// (uint16_t)65535.5 == 65535
// CHECK-LABEL: func.func @fptoui_i16
// CHECK-NEXT:    %[[RESULT:.*]] = arith.constant 65535 : i64
// CHECK-NEXT:    return %[[RESULT]]
func.func @fptoui_i16() -> i64 {
  %a = arith.constant 65535.5 : f64
  %r = arith.fptoui %a : f64 to i16
  %widened = arith.extui %r : i16 to i64
  return %widened : i64
}

//===----------------------------------------------------------------------===//
// Bit counting counts within the narrow width
//===----------------------------------------------------------------------===//

// leading zeros of (uint8_t)1 == 7
// CHECK-LABEL: func.func @ctlz_i8
// CHECK-NEXT:    %[[RESULT:.*]] = arith.constant 7 : i64
// CHECK-NEXT:    return %[[RESULT]]
func.func @ctlz_i8() -> i64 {
  %a = arith.constant 1 : i8
  %r = math.ctlz %a : i8
  %widened = arith.extui %r : i8 to i64
  return %widened : i64
}

// leading zeros of (uint8_t)0 == 8
// CHECK-LABEL: func.func @ctlz_i8_zero
// CHECK-NEXT:    %[[RESULT:.*]] = arith.constant 8 : i64
// CHECK-NEXT:    return %[[RESULT]]
func.func @ctlz_i8_zero() -> i64 {
  %a = arith.constant 0 : i8
  %r = math.ctlz %a : i8
  %widened = arith.extui %r : i8 to i64
  return %widened : i64
}

// trailing zeros of (uint8_t)0x80 == 7
// CHECK-LABEL: func.func @cttz_i8
// CHECK-NEXT:    %[[RESULT:.*]] = arith.constant 7 : i64
// CHECK-NEXT:    return %[[RESULT]]
func.func @cttz_i8() -> i64 {
  %a = arith.constant -128 : i8
  %r = math.cttz %a : i8
  %widened = arith.extui %r : i8 to i64
  return %widened : i64
}

// trailing zeros of (uint8_t)0 == 8
// CHECK-LABEL: func.func @cttz_i8_zero
// CHECK-NEXT:    %[[RESULT:.*]] = arith.constant 8 : i64
// CHECK-NEXT:    return %[[RESULT]]
func.func @cttz_i8_zero() -> i64 {
  %a = arith.constant 0 : i8
  %r = math.cttz %a : i8
  %widened = arith.extui %r : i8 to i64
  return %widened : i64
}

// popcount((uint8_t)255) == 8
// The bit of an i1 is a leading and a trailing zero if it is not set.
// CHECK-LABEL: func.func @zero_counts_i1
// CHECK-NEXT:    %[[SET:.*]] = arith.constant 0 : i64
// CHECK-NEXT:    %[[CLEAR:.*]] = arith.constant 1 : i64
// CHECK-NEXT:    return %[[SET]], %[[SET]], %[[CLEAR]], %[[CLEAR]]
func.func @zero_counts_i1() -> (i64, i64, i64, i64) {
  %true = arith.constant true
  %false = arith.constant false
  %a = math.ctlz %true : i1
  %b = math.cttz %true : i1
  %c = math.ctlz %false : i1
  %d = math.cttz %false : i1
  %e = arith.extui %a : i1 to i64
  %f = arith.extui %b : i1 to i64
  %g = arith.extui %c : i1 to i64
  %h = arith.extui %d : i1 to i64
  return %e, %f, %g, %h : i64, i64, i64, i64
}

// CHECK-LABEL: func.func @ctpop_i8
// CHECK-NEXT:    %[[RESULT:.*]] = arith.constant 8 : i64
// CHECK-NEXT:    return %[[RESULT]]
func.func @ctpop_i8() -> i64 {
  %a = arith.constant -1 : i8
  %r = math.ctpop %a : i8
  %widened = arith.extui %r : i8 to i64
  return %widened : i64
}

// CHECK-LABEL: func.func @ctpop_i1
// CHECK-NEXT:    %[[RESULT:.*]] = arith.constant 1 : i64
// CHECK-NEXT:    return %[[RESULT]]
func.func @ctpop_i1() -> i64 {
  %a = arith.constant true
  %r = math.ctpop %a : i1
  %widened = arith.extui %r : i1 to i64
  return %widened : i64
}

//===----------------------------------------------------------------------===//
// Other widths: i16 and i24 in i32, i48 in i64
//===----------------------------------------------------------------------===//

// (int16_t)(-32768 - 1) == 32767
// CHECK-LABEL: func.func @sub_i16_overflow
// CHECK-NEXT:    %[[RESULT:.*]] = arith.constant 32767 : i64
// CHECK-NEXT:    return %[[RESULT]]
func.func @sub_i16_overflow() -> i64 {
  %a = arith.constant -32768 : i16
  %b = arith.constant 1 : i16
  %r = arith.subi %a, %b : i16
  %widened = arith.extsi %r : i16 to i64
  return %widened : i64
}

// 0x7FFFFF + 1 wraps to -8388608 in 24 bits
// CHECK-LABEL: func.func @add_i24_overflow
// CHECK-NEXT:    %[[RESULT:.*]] = arith.constant -8388608 : i64
// CHECK-NEXT:    return %[[RESULT]]
func.func @add_i24_overflow() -> i64 {
  %a = arith.constant 8388607 : i24
  %b = arith.constant 1 : i24
  %r = arith.addi %a, %b : i24
  %widened = arith.extsi %r : i24 to i64
  return %widened : i64
}

// 4096 * 4096 == 2^24 wraps to 0
// CHECK-LABEL: func.func @mul_i24_overflow
// CHECK-NEXT:    %[[RESULT:.*]] = arith.constant 0 : i64
// CHECK-NEXT:    return %[[RESULT]]
func.func @mul_i24_overflow() -> i64 {
  %a = arith.constant 4096 : i24
  %b = arith.constant 4096 : i24
  %r = arith.muli %a, %b : i24
  %widened = arith.extui %r : i24 to i64
  return %widened : i64
}

// 0x800000 is negative in 24 bits
// CHECK-LABEL: func.func @sgt_i24
// CHECK-NEXT:    %[[RESULT:.*]] = arith.constant 0 : i64
// CHECK-NEXT:    return %[[RESULT]]
func.func @sgt_i24() -> i64 {
  %a = arith.constant -8388608 : i24
  %b = arith.constant 0 : i24
  %r = arith.cmpi sgt, %a, %b : i24
  %widened = arith.extui %r : i1 to i64
  return %widened : i64
}

// (2^48 - 1) + 1 wraps to 0
// CHECK-LABEL: func.func @add_i48_overflow
// CHECK-NEXT:    %[[RESULT:.*]] = arith.constant 0 : i64
// CHECK-NEXT:    return %[[RESULT]]
func.func @add_i48_overflow() -> i64 {
  %a = arith.constant -1 : i48
  %b = arith.constant 1 : i48
  %r = arith.addi %a, %b : i48
  %widened = arith.extui %r : i48 to i64
  return %widened : i64
}

// 1 << 47 is the most negative 48-bit value
// CHECK-LABEL: func.func @shl_i48_into_sign_bit
// CHECK-NEXT:    %[[RESULT:.*]] = arith.constant -140737488355328 : i64
// CHECK-NEXT:    return %[[RESULT]]
func.func @shl_i48_into_sign_bit() -> i64 {
  %a = arith.constant 1 : i48
  %b = arith.constant 47 : i48
  %r = arith.shli %a, %b : i48
  %widened = arith.extsi %r : i48 to i64
  return %widened : i64
}

// -2^47 / 3 == -46912496118442 (toward zero)
// CHECK-LABEL: func.func @divsi_i48
// CHECK-NEXT:    %[[RESULT:.*]] = arith.constant -46912496118442 : i64
// CHECK-NEXT:    return %[[RESULT]]
func.func @divsi_i48() -> i64 {
  %a = arith.constant -140737488355328 : i48
  %b = arith.constant 3 : i48
  %r = arith.divsi %a, %b : i48
  %widened = arith.extsi %r : i48 to i64
  return %widened : i64
}

// leading zeros of 1 in 48 bits == 47
// CHECK-LABEL: func.func @ctlz_i48
// CHECK-NEXT:    %[[RESULT:.*]] = arith.constant 47 : i64
// CHECK-NEXT:    return %[[RESULT]]
func.func @ctlz_i48() -> i64 {
  %a = arith.constant 1 : i48
  %r = math.ctlz %a : i48
  %widened = arith.extui %r : i48 to i64
  return %widened : i64
}

// low byte of 0x123456789ABC == 0xBC
// CHECK-LABEL: func.func @trunci_i48_to_i8
// CHECK-NEXT:    %[[RESULT:.*]] = arith.constant 188 : i64
// CHECK-NEXT:    return %[[RESULT]]
func.func @trunci_i48_to_i8() -> i64 {
  %a = arith.constant 20015998343868 : i48
  %r = arith.trunci %a : i48 to i8
  %widened = arith.extui %r : i8 to i64
  return %widened : i64
}

//===----------------------------------------------------------------------===//
// Extended arithmetic
//===----------------------------------------------------------------------===//

// (uint8_t)(200 + 100) == 44
// CHECK-LABEL: func.func @addui_extended_i8_sum
// CHECK-NEXT:    %[[RESULT:.*]] = arith.constant 44 : i64
// CHECK-NEXT:    return %[[RESULT]]
func.func @addui_extended_i8_sum() -> i64 {
  %a = arith.constant -56 : i8
  %b = arith.constant 100 : i8
  %r, %overflow = arith.addui_extended %a, %b : i8, i1
  %widened = arith.extui %r : i8 to i64
  return %widened : i64
}

// 200 + 100 > 255
// CHECK-LABEL: func.func @addui_extended_i8_overflow
// CHECK-NEXT:    %[[RESULT:.*]] = arith.constant 1 : i64
// CHECK-NEXT:    return %[[RESULT]]
func.func @addui_extended_i8_overflow() -> i64 {
  %a = arith.constant -56 : i8
  %b = arith.constant 100 : i8
  %sum, %r = arith.addui_extended %a, %b : i8, i1
  %widened = arith.extui %r : i1 to i64
  return %widened : i64
}

// 100 - 200 borrows
// CHECK-LABEL: func.func @subui_extended_i8_borrow
// CHECK-NEXT:    %[[RESULT:.*]] = arith.constant 1 : i64
// CHECK-NEXT:    return %[[RESULT]]
func.func @subui_extended_i8_borrow() -> i64 {
  %a = arith.constant 100 : i8
  %b = arith.constant -56 : i8
  %diff, %r = arith.subui_extended %a, %b : i8, i1
  %widened = arith.extui %r : i1 to i64
  return %widened : i64
}

// 0xFFFFFF * 0xFFFFFF == 0xFFFFFE_000001
// CHECK-LABEL: func.func @mului_extended_i24_high
// CHECK-NEXT:    %[[RESULT:.*]] = arith.constant 16777214 : i64
// CHECK-NEXT:    return %[[RESULT]]
func.func @mului_extended_i24_high() -> i64 {
  %a = arith.constant -1 : i24
  %low, %r = arith.mului_extended %a, %a : i24
  %widened = arith.extui %r : i24 to i64
  return %widened : i64
}

// -128 * -128 == 0x4000
// CHECK-LABEL: func.func @mulsi_extended_i8_high
// CHECK-NEXT:    %[[RESULT:.*]] = arith.constant 64 : i64
// CHECK-NEXT:    return %[[RESULT]]
func.func @mulsi_extended_i8_high() -> i64 {
  %a = arith.constant -128 : i8
  %low, %r = arith.mulsi_extended %a, %a : i8
  %widened = arith.extui %r : i8 to i64
  return %widened : i64
}

// -128 * 127 == -16256 == 0xC080
// CHECK-LABEL: func.func @mulsi_extended_i8_negative_high
// CHECK-NEXT:    %[[RESULT:.*]] = arith.constant 192 : i64
// CHECK-NEXT:    return %[[RESULT]]
func.func @mulsi_extended_i8_negative_high() -> i64 {
  %a = arith.constant -128 : i8
  %b = arith.constant 127 : i8
  %low, %r = arith.mulsi_extended %a, %b : i8
  %widened = arith.extui %r : i8 to i64
  return %widened : i64
}

//===----------------------------------------------------------------------===//
// i1: `true` is -1 when read as signed
//===----------------------------------------------------------------------===//

// 1 + 1 wraps to 0 in one bit
// CHECK-LABEL: func.func @add_i1_wraps
// CHECK-NEXT:    %[[RESULT:.*]] = arith.constant 0 : i64
// CHECK-NEXT:    return %[[RESULT]]
func.func @add_i1_wraps() -> i64 {
  %a = arith.constant true
  %r = arith.addi %a, %a : i1
  %widened = arith.extui %r : i1 to i64
  return %widened : i64
}

// sign extension of true is -1
// CHECK-LABEL: func.func @extsi_i1
// CHECK-NEXT:    %[[RESULT:.*]] = arith.constant -1 : i64
// CHECK-NEXT:    return %[[RESULT]]
func.func @extsi_i1() -> i64 {
  %a = arith.constant true
  %r = arith.extsi %a : i1 to i64
  return %r : i64
}

// sign extension of true to 8 bits is 0xFF
// CHECK-LABEL: func.func @extsi_i1_to_i8
// CHECK-NEXT:    %[[RESULT:.*]] = arith.constant 255 : i64
// CHECK-NEXT:    return %[[RESULT]]
func.func @extsi_i1_to_i8() -> i64 {
  %a = arith.constant true
  %r = arith.extsi %a : i1 to i8
  %widened = arith.extui %r : i8 to i64
  return %widened : i64
}

// true converts to -1.0
// CHECK-LABEL: func.func @sitofp_i1
// CHECK-NEXT:    %[[RESULT:.*]] = arith.constant -1.000000e+00 : f64
// CHECK-NEXT:    return %[[RESULT]]
func.func @sitofp_i1() -> f64 {
  %a = arith.constant true
  %r = arith.sitofp %a : i1 to f64
  return %r : f64
}

// true (-1) < false (0)
// CHECK-LABEL: func.func @slt_i1
// CHECK-NEXT:    %[[RESULT:.*]] = arith.constant 1 : i64
// CHECK-NEXT:    return %[[RESULT]]
func.func @slt_i1() -> i64 {
  %a = arith.constant true
  %b = arith.constant false
  %r = arith.cmpi slt, %a, %b : i1
  %widened = arith.extui %r : i1 to i64
  return %widened : i64
}

// !(true (-1) > false (0))
// CHECK-LABEL: func.func @sgt_i1
// CHECK-NEXT:    %[[RESULT:.*]] = arith.constant 0 : i64
// CHECK-NEXT:    return %[[RESULT]]
func.func @sgt_i1() -> i64 {
  %a = arith.constant true
  %b = arith.constant false
  %r = arith.cmpi sgt, %a, %b : i1
  %widened = arith.extui %r : i1 to i64
  return %widened : i64
}

// min(true (-1), false (0)) == true
// CHECK-LABEL: func.func @minsi_i1
// CHECK-NEXT:    %[[RESULT:.*]] = arith.constant 1 : i64
// CHECK-NEXT:    return %[[RESULT]]
func.func @minsi_i1() -> i64 {
  %a = arith.constant true
  %b = arith.constant false
  %r = arith.minsi %a, %b : i1
  %widened = arith.extui %r : i1 to i64
  return %widened : i64
}
