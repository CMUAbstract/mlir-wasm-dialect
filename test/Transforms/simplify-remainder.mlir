// RUN: wasm-opt %s --simplify-remainder | FileCheck %s

func.func private @use_i32(i32) -> ()

//===----------------------------------------------------------------------===//
// Power-of-2 AND: remui(x, 2^k) -> andi(x, 2^k - 1)
//===----------------------------------------------------------------------===//

// CHECK-LABEL: func.func @remui_power_of_2
// CHECK-SAME:    (%[[X:.*]]: i32)
// CHECK:         %[[MASK:.*]] = arith.constant 3 : i32
// CHECK:         %[[AND:.*]] = arith.andi %[[X]], %[[MASK]] : i32
// CHECK:         return %[[AND]] : i32
func.func @remui_power_of_2(%x: i32) -> i32 {
  %c4 = arith.constant 4 : i32
  %rem = arith.remui %x, %c4 : i32
  return %rem : i32
}

// CHECK-LABEL: func.func @remui_power_of_2_larger
// CHECK-SAME:    (%[[X:.*]]: i32)
// CHECK:         %[[MASK:.*]] = arith.constant 7 : i32
// CHECK:         %[[AND:.*]] = arith.andi %[[X]], %[[MASK]] : i32
// CHECK:         return %[[AND]] : i32
func.func @remui_power_of_2_larger(%x: i32) -> i32 {
  %c8 = arith.constant 8 : i32
  %rem = arith.remui %x, %c8 : i32
  return %rem : i32
}

//===----------------------------------------------------------------------===//
// Power-of-2 AND: remsi(x, 2^k) -> andi(x, 2^k - 1) when x >= 0
//===----------------------------------------------------------------------===//

// CHECK-LABEL: func.func @remsi_nonneg_loop_iv
// CHECK:         scf.for
// CHECK-NOT:       arith.remsi
// CHECK:           arith.andi
// CHECK:         }
func.func @remsi_nonneg_loop_iv() {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c500 = arith.constant 500 : index
  %c4 = arith.constant 4 : i32
  scf.for %i = %c0 to %c500 step %c1 {
    %cast = arith.index_cast %i : index to i32
    %rem = arith.remsi %cast, %c4 : i32
    func.call @use_i32(%rem) : (i32) -> ()
  }
  return
}

// CHECK-LABEL: func.func @remsi_nonneg_iv_plus_offset
// CHECK:         scf.for
// CHECK-NOT:       arith.remsi
// CHECK:           arith.andi
// CHECK:         }
func.func @remsi_nonneg_iv_plus_offset() {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c500 = arith.constant 500 : index
  %c1_i32 = arith.constant 1 : i32
  %c4 = arith.constant 4 : i32
  scf.for %i = %c0 to %c500 step %c1 {
    %cast = arith.index_cast %i : index to i32
    %plus1 = arith.addi %cast, %c1_i32 : i32
    %rem = arith.remsi %plus1, %c4 : i32
    func.call @use_i32(%rem) : (i32) -> ()
  }
  return
}

//===----------------------------------------------------------------------===//
// Eliminate: remsi(x, N) -> x when 0 <= x < N
//===----------------------------------------------------------------------===//

// CHECK-LABEL: func.func @remsi_eliminate
// CHECK:         scf.for
// CHECK-NOT:       arith.remsi
// CHECK-NOT:       arith.remui
// CHECK-NOT:       arith.select
// CHECK:           %[[CAST:.*]] = arith.index_cast
// CHECK:           func.call @use_i32(%[[CAST]])
// CHECK:         }
func.func @remsi_eliminate() {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c400 = arith.constant 400 : index
  %c400_i32 = arith.constant 400 : i32
  scf.for %i = %c0 to %c400 step %c1 {
    // IV range is [0, 399], so remsi(iv, 400) == iv
    %cast = arith.index_cast %i : index to i32
    %rem = arith.remsi %cast, %c400_i32 : i32
    func.call @use_i32(%rem) : (i32) -> ()
  }
  return
}

//===----------------------------------------------------------------------===//
// Select: remsi(x, N) -> select(x < N, x, x - N) when 0 <= x < 2N
//===----------------------------------------------------------------------===//

// CHECK-LABEL: func.func @remsi_select
// CHECK:         scf.for
// CHECK-NOT:       arith.remsi
// CHECK-NOT:       arith.remui
// CHECK:           %[[VAL:.*]] = arith.addi
// CHECK:           %[[CMP:.*]] = arith.cmpi slt, %[[VAL]]
// CHECK:           %[[SUB:.*]] = arith.subi %[[VAL]]
// CHECK:           %[[SEL:.*]] = arith.select %[[CMP]], %[[VAL]], %[[SUB]]
// CHECK:           func.call @use_i32(%[[SEL]])
// CHECK:         }
func.func @remsi_select() {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c400 = arith.constant 400 : index
  %c3_i32 = arith.constant 3 : i32
  %c400_i32 = arith.constant 400 : i32
  scf.for %i = %c0 to %c400 step %c1 {
    // IV range is [0, 399], so (iv + 3) range is [3, 402].
    // 402 < 2*400 = 800, so select pattern applies.
    %cast = arith.index_cast %i : index to i32
    %plus3 = arith.addi %cast, %c3_i32 : i32
    %rem = arith.remsi %plus3, %c400_i32 : i32
    func.call @use_i32(%rem) : (i32) -> ()
  }
  return
}

//===----------------------------------------------------------------------===//
// Signed->unsigned: remsi(x, N) -> remui(x, N) when x >= 0
//===----------------------------------------------------------------------===//

// CHECK-LABEL: func.func @remsi_to_remui
// CHECK:         scf.for
// CHECK-NOT:       arith.remsi
// CHECK:           arith.remui
// CHECK:         }
func.func @remsi_to_remui() {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c1000 = arith.constant 1000 : index
  %c3_i32 = arith.constant 3 : i32
  %c400_i32 = arith.constant 400 : i32
  scf.for %i = %c0 to %c1000 step %c1 {
    // IV range is [0, 999], so (iv * 3) range is [0, 2997].
    // 2997 >= 2*400 = 800, so select doesn't apply. But smin >= 0, so
    // signed->unsigned conversion applies.
    %cast = arith.index_cast %i : index to i32
    %mul = arith.muli %cast, %c3_i32 : i32
    %rem = arith.remsi %mul, %c400_i32 : i32
    func.call @use_i32(%rem) : (i32) -> ()
  }
  return
}

//===----------------------------------------------------------------------===//
// Negative: remsi with unknown-sign LHS -> NOT converted
//===----------------------------------------------------------------------===//

// CHECK-LABEL: func.func @remsi_unknown_sign
// CHECK:         arith.remsi
// CHECK:         return
func.func @remsi_unknown_sign(%x: i32) -> i32 {
  %c4 = arith.constant 4 : i32
  %rem = arith.remsi %x, %c4 : i32
  return %rem : i32
}

//===----------------------------------------------------------------------===//
// Negative: non-power-of-2 remui -> NOT converted
//===----------------------------------------------------------------------===//

// CHECK-LABEL: func.func @remui_non_power_of_2
// CHECK:         arith.remui
// CHECK:         return
func.func @remui_non_power_of_2(%x: i32) -> i32 {
  %c5 = arith.constant 5 : i32
  %rem = arith.remui %x, %c5 : i32
  return %rem : i32
}

// CHECK-LABEL: func.func @remsi_non_power_of_2_unknown
// CHECK:         arith.remsi
// CHECK:         return
func.func @remsi_non_power_of_2_unknown(%x: i32) -> i32 {
  %c3 = arith.constant 3 : i32
  %rem = arith.remsi %x, %c3 : i32
  return %rem : i32
}

//===----------------------------------------------------------------------===//
// Negative: divisor is 1 -> NOT converted (leave for constant fold)
//===----------------------------------------------------------------------===//

// CHECK-LABEL: func.func @remui_by_one
// CHECK:         arith.remui
// CHECK:         return
func.func @remui_by_one(%x: i32) -> i32 {
  %c1 = arith.constant 1 : i32
  %rem = arith.remui %x, %c1 : i32
  return %rem : i32
}

// CHECK-LABEL: func.func @remsi_by_one
// CHECK:         arith.remsi
// CHECK:         return
func.func @remsi_by_one(%x: i32) -> i32 {
  %c1 = arith.constant 1 : i32
  %rem = arith.remsi %x, %c1 : i32
  return %rem : i32
}

//===----------------------------------------------------------------------===//
// A remainder of a rewritten remainder keeps its range
//===----------------------------------------------------------------------===//

// CHECK-LABEL: func.func @remsi_of_rewritten_rem
// CHECK-NOT:     arith.rem
// CHECK:         %[[AND:.*]] = arith.andi
// CHECK-NOT:     arith.rem
// CHECK:         return %[[AND]]
func.func @remsi_of_rewritten_rem(%x: i32) -> i32 {
  %c8 = arith.constant 8 : i32
  %c12 = arith.constant 12 : i32
  %inner = arith.remui %x, %c8 : i32
  %outer = arith.remsi %inner, %c12 : i32
  return %outer : i32
}

//===----------------------------------------------------------------------===//
// Values that do not fit in int64_t
//===----------------------------------------------------------------------===//

// CHECK-LABEL: func.func @remsi_i128
// CHECK:         arith.remsi
func.func @remsi_i128(%x: i128) -> i128 {
  %c3 = arith.constant 3 : i128
  %rem = arith.remsi %x, %c3 : i128
  return %rem : i128
}

// Twice the divisor exceeds the i64 range, so x < 2 * divisor holds.
// CHECK-LABEL: func.func @remsi_large_divisor
// CHECK-NOT:     arith.rem
// CHECK:         arith.select
func.func @remsi_large_divisor(%x: i64) -> i64 {
  %max = arith.constant 9223372036854775807 : i64
  %divisor = arith.constant 6000000000000000001 : i64
  %nonneg = arith.andi %x, %max : i64
  %rem = arith.remsi %nonneg, %divisor : i64
  return %rem : i64
}

// The sum of two non-negative indices may wrap around to a negative one.
// CHECK-LABEL: func.func @remsi_of_wrapping_sum
// CHECK:         arith.remsi
func.func @remsi_of_wrapping_sum(%a_i32: i32, %b_i32: i32) -> index {
  %c1 = arith.constant 1 : i32
  %c7 = arith.constant 7 : index
  %a_i31 = arith.shrui %a_i32, %c1 : i32
  %b_i31 = arith.shrui %b_i32, %c1 : i32
  %a = arith.index_cast %a_i31 : i32 to index
  %b = arith.index_cast %b_i31 : i32 to index
  %sum = arith.addi %a, %b : index
  %r = arith.remsi %sum, %c7 : index
  return %r : index
}

//===----------------------------------------------------------------------===//
// The unsigned remainder of a negative index depends on the index width: -5 is
// 2^32 - 5 in WebAssembly, whose remainder by 7 is 6, but upstream range
// inference computes 4 from 2^64 - 5.
//===----------------------------------------------------------------------===//

// CHECK-LABEL: func.func @remui_of_negative_index_has_unknown_range
// CHECK:         %[[REMUI:.*]] = arith.remui
// CHECK:         arith.remsi %[[REMUI]]
func.func @remui_of_negative_index_has_unknown_range() {
  %lb = arith.constant -5 : index
  %ub = arith.constant -3 : index
  %c1 = arith.constant 1 : index
  %c6 = arith.constant 6 : index
  %c7 = arith.constant 7 : index
  scf.for %i = %lb to %ub step %c1 {
    %wrapped = arith.remui %i, %c7 : index
    %rem = arith.remsi %wrapped, %c6 : index
    %rem_i32 = arith.index_cast %rem : index to i32
    func.call @use_i32(%rem_i32) : (i32) -> ()
  }
  return
}
