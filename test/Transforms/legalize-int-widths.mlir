// RUN: wasm-opt %s --legalize-int-widths | FileCheck %s

// A value of type iN (N other than 1, 32, 64; N < 64) is kept zero-extended
// in i32 (N < 32) or i64 (N > 32). Each function below pins the rewrite of
// one operation; legalize-int-widths-semantics.mlir checks the values.

//===----------------------------------------------------------------------===//
// Constants and poison
//===----------------------------------------------------------------------===//

// CHECK-LABEL:   func.func private @constants() -> (i32, i32, i32, i64, i64) {
// CHECK:           %[[CONSTANT_0:[a-z0-9_-]+]] = arith.constant 255 : i32
// CHECK:           %[[CONSTANT_1:[a-z0-9_-]+]] = arith.constant 32768 : i32
// CHECK:           %[[CONSTANT_2:[a-z0-9_-]+]] = arith.constant 5 : i32
// CHECK:           %[[CONSTANT_3:[a-z0-9_-]+]] = arith.constant 281474976710654 : i64
// CHECK:           %[[CONSTANT_4:[a-z0-9_-]+]] = arith.constant 9223372036854775807 : i64
// CHECK:           return %[[CONSTANT_0]], %[[CONSTANT_1]], %[[CONSTANT_2]], %[[CONSTANT_3]], %[[CONSTANT_4]] : i32, i32, i32, i64, i64
// CHECK:         }
func.func private @constants() -> (i8, i16, i24, i48, i63) {
  %a = arith.constant -1 : i8
  %b = arith.constant -32768 : i16
  %c = arith.constant 5 : i24
  %d = arith.constant -2 : i48
  %e = arith.constant -1 : i63
  return %a, %b, %c, %d, %e : i8, i16, i24, i48, i63
}

// CHECK-LABEL:   func.func private @poison() -> (i32, i64) {
// CHECK:           %[[POISON_0:[a-z0-9_-]+]] = ub.poison : i32
// CHECK:           %[[POISON_1:[a-z0-9_-]+]] = ub.poison : i64
// CHECK:           return %[[POISON_0]], %[[POISON_1]] : i32, i64
// CHECK:         }
func.func private @poison() -> (i8, i48) {
  %a = ub.poison : i8
  %b = ub.poison : i48
  return %a, %b : i8, i48
}

//===----------------------------------------------------------------------===//
// Results that can leave the narrow range are masked
//===----------------------------------------------------------------------===//

// CHECK-LABEL:   func.func private @addi(
// CHECK-SAME:      %[[ARG0:[a-z0-9_-]+]]: i32,
// CHECK-SAME:      %[[ARG1:[a-z0-9_-]+]]: i32) -> i32 {
// CHECK:           %[[ADDI_0:[a-z0-9_-]+]] = arith.addi %[[ARG0]], %[[ARG1]] : i32
// CHECK:           %[[CONSTANT_0:[a-z0-9_-]+]] = arith.constant 255 : i32
// CHECK:           %[[ANDI_0:[a-z0-9_-]+]] = arith.andi %[[ADDI_0]], %[[CONSTANT_0]] : i32
// CHECK:           return %[[ANDI_0]] : i32
// CHECK:         }
func.func private @addi(%a: i8, %b: i8) -> i8 {
  %r = arith.addi %a, %b overflow<nsw, nuw> : i8
  return %r : i8
}

// CHECK-LABEL:   func.func private @subi(
// CHECK-SAME:      %[[ARG0:[a-z0-9_-]+]]: i32,
// CHECK-SAME:      %[[ARG1:[a-z0-9_-]+]]: i32) -> i32 {
// CHECK:           %[[SUBI_0:[a-z0-9_-]+]] = arith.subi %[[ARG0]], %[[ARG1]] : i32
// CHECK:           %[[CONSTANT_0:[a-z0-9_-]+]] = arith.constant 65535 : i32
// CHECK:           %[[ANDI_0:[a-z0-9_-]+]] = arith.andi %[[SUBI_0]], %[[CONSTANT_0]] : i32
// CHECK:           return %[[ANDI_0]] : i32
// CHECK:         }
func.func private @subi(%a: i16, %b: i16) -> i16 {
  %r = arith.subi %a, %b : i16
  return %r : i16
}

// CHECK-LABEL:   func.func private @muli(
// CHECK-SAME:      %[[ARG0:[a-z0-9_-]+]]: i64,
// CHECK-SAME:      %[[ARG1:[a-z0-9_-]+]]: i64) -> i64 {
// CHECK:           %[[MULI_0:[a-z0-9_-]+]] = arith.muli %[[ARG0]], %[[ARG1]] : i64
// CHECK:           %[[CONSTANT_0:[a-z0-9_-]+]] = arith.constant 281474976710655 : i64
// CHECK:           %[[ANDI_0:[a-z0-9_-]+]] = arith.andi %[[MULI_0]], %[[CONSTANT_0]] : i64
// CHECK:           return %[[ANDI_0]] : i64
// CHECK:         }
func.func private @muli(%a: i48, %b: i48) -> i48 {
  %r = arith.muli %a, %b : i48
  return %r : i48
}

// CHECK-LABEL:   func.func private @shli(
// CHECK-SAME:      %[[ARG0:[a-z0-9_-]+]]: i32,
// CHECK-SAME:      %[[ARG1:[a-z0-9_-]+]]: i32) -> i32 {
// CHECK:           %[[SHLI_0:[a-z0-9_-]+]] = arith.shli %[[ARG0]], %[[ARG1]] : i32
// CHECK:           %[[CONSTANT_0:[a-z0-9_-]+]] = arith.constant 16777215 : i32
// CHECK:           %[[ANDI_0:[a-z0-9_-]+]] = arith.andi %[[SHLI_0]], %[[CONSTANT_0]] : i32
// CHECK:           return %[[ANDI_0]] : i32
// CHECK:         }
func.func private @shli(%a: i24, %b: i24) -> i24 {
  %r = arith.shli %a, %b : i24
  return %r : i24
}

//===----------------------------------------------------------------------===//
// Signed operations sign-extend their operands inside the container
//===----------------------------------------------------------------------===//

// CHECK-LABEL:   func.func private @divsi(
// CHECK-SAME:      %[[ARG0:[a-z0-9_-]+]]: i32,
// CHECK-SAME:      %[[ARG1:[a-z0-9_-]+]]: i32) -> i32 {
// CHECK:           %[[CONSTANT_0:[a-z0-9_-]+]] = arith.constant 24 : i32
// CHECK:           %[[SHLI_0:[a-z0-9_-]+]] = arith.shli %[[ARG0]], %[[CONSTANT_0]] : i32
// CHECK:           %[[SHRSI_0:[a-z0-9_-]+]] = arith.shrsi %[[SHLI_0]], %[[CONSTANT_0]] : i32
// CHECK:           %[[CONSTANT_1:[a-z0-9_-]+]] = arith.constant 24 : i32
// CHECK:           %[[SHLI_1:[a-z0-9_-]+]] = arith.shli %[[ARG1]], %[[CONSTANT_1]] : i32
// CHECK:           %[[SHRSI_1:[a-z0-9_-]+]] = arith.shrsi %[[SHLI_1]], %[[CONSTANT_1]] : i32
// CHECK:           %[[DIVSI_0:[a-z0-9_-]+]] = arith.divsi %[[SHRSI_0]], %[[SHRSI_1]] : i32
// CHECK:           %[[CONSTANT_2:[a-z0-9_-]+]] = arith.constant 255 : i32
// CHECK:           %[[ANDI_0:[a-z0-9_-]+]] = arith.andi %[[DIVSI_0]], %[[CONSTANT_2]] : i32
// CHECK:           return %[[ANDI_0]] : i32
// CHECK:         }
func.func private @divsi(%a: i8, %b: i8) -> i8 {
  %r = arith.divsi %a, %b : i8
  return %r : i8
}

// CHECK-LABEL:   func.func private @remsi(
// CHECK-SAME:      %[[ARG0:[a-z0-9_-]+]]: i64,
// CHECK-SAME:      %[[ARG1:[a-z0-9_-]+]]: i64) -> i64 {
// CHECK:           %[[CONSTANT_0:[a-z0-9_-]+]] = arith.constant 16 : i64
// CHECK:           %[[SHLI_0:[a-z0-9_-]+]] = arith.shli %[[ARG0]], %[[CONSTANT_0]] : i64
// CHECK:           %[[SHRSI_0:[a-z0-9_-]+]] = arith.shrsi %[[SHLI_0]], %[[CONSTANT_0]] : i64
// CHECK:           %[[CONSTANT_1:[a-z0-9_-]+]] = arith.constant 16 : i64
// CHECK:           %[[SHLI_1:[a-z0-9_-]+]] = arith.shli %[[ARG1]], %[[CONSTANT_1]] : i64
// CHECK:           %[[SHRSI_1:[a-z0-9_-]+]] = arith.shrsi %[[SHLI_1]], %[[CONSTANT_1]] : i64
// CHECK:           %[[REMSI_0:[a-z0-9_-]+]] = arith.remsi %[[SHRSI_0]], %[[SHRSI_1]] : i64
// CHECK:           %[[CONSTANT_2:[a-z0-9_-]+]] = arith.constant 281474976710655 : i64
// CHECK:           %[[ANDI_0:[a-z0-9_-]+]] = arith.andi %[[REMSI_0]], %[[CONSTANT_2]] : i64
// CHECK:           return %[[ANDI_0]] : i64
// CHECK:         }
func.func private @remsi(%a: i48, %b: i48) -> i48 {
  %r = arith.remsi %a, %b : i48
  return %r : i48
}

// CHECK-LABEL:   func.func private @ceildivsi(
// CHECK-SAME:      %[[ARG0:[a-z0-9_-]+]]: i32,
// CHECK-SAME:      %[[ARG1:[a-z0-9_-]+]]: i32) -> i32 {
// CHECK:           %[[CONSTANT_0:[a-z0-9_-]+]] = arith.constant 24 : i32
// CHECK:           %[[SHLI_0:[a-z0-9_-]+]] = arith.shli %[[ARG0]], %[[CONSTANT_0]] : i32
// CHECK:           %[[SHRSI_0:[a-z0-9_-]+]] = arith.shrsi %[[SHLI_0]], %[[CONSTANT_0]] : i32
// CHECK:           %[[CONSTANT_1:[a-z0-9_-]+]] = arith.constant 24 : i32
// CHECK:           %[[SHLI_1:[a-z0-9_-]+]] = arith.shli %[[ARG1]], %[[CONSTANT_1]] : i32
// CHECK:           %[[SHRSI_1:[a-z0-9_-]+]] = arith.shrsi %[[SHLI_1]], %[[CONSTANT_1]] : i32
// CHECK:           %[[CEILDIVSI_0:[a-z0-9_-]+]] = arith.ceildivsi %[[SHRSI_0]], %[[SHRSI_1]] : i32
// CHECK:           %[[CONSTANT_2:[a-z0-9_-]+]] = arith.constant 255 : i32
// CHECK:           %[[ANDI_0:[a-z0-9_-]+]] = arith.andi %[[CEILDIVSI_0]], %[[CONSTANT_2]] : i32
// CHECK:           return %[[ANDI_0]] : i32
// CHECK:         }
func.func private @ceildivsi(%a: i8, %b: i8) -> i8 {
  %r = arith.ceildivsi %a, %b : i8
  return %r : i8
}

// CHECK-LABEL:   func.func private @floordivsi(
// CHECK-SAME:      %[[ARG0:[a-z0-9_-]+]]: i32,
// CHECK-SAME:      %[[ARG1:[a-z0-9_-]+]]: i32) -> i32 {
// CHECK:           %[[CONSTANT_0:[a-z0-9_-]+]] = arith.constant 24 : i32
// CHECK:           %[[SHLI_0:[a-z0-9_-]+]] = arith.shli %[[ARG0]], %[[CONSTANT_0]] : i32
// CHECK:           %[[SHRSI_0:[a-z0-9_-]+]] = arith.shrsi %[[SHLI_0]], %[[CONSTANT_0]] : i32
// CHECK:           %[[CONSTANT_1:[a-z0-9_-]+]] = arith.constant 24 : i32
// CHECK:           %[[SHLI_1:[a-z0-9_-]+]] = arith.shli %[[ARG1]], %[[CONSTANT_1]] : i32
// CHECK:           %[[SHRSI_1:[a-z0-9_-]+]] = arith.shrsi %[[SHLI_1]], %[[CONSTANT_1]] : i32
// CHECK:           %[[FLOORDIVSI_0:[a-z0-9_-]+]] = arith.floordivsi %[[SHRSI_0]], %[[SHRSI_1]] : i32
// CHECK:           %[[CONSTANT_2:[a-z0-9_-]+]] = arith.constant 255 : i32
// CHECK:           %[[ANDI_0:[a-z0-9_-]+]] = arith.andi %[[FLOORDIVSI_0]], %[[CONSTANT_2]] : i32
// CHECK:           return %[[ANDI_0]] : i32
// CHECK:         }
func.func private @floordivsi(%a: i8, %b: i8) -> i8 {
  %r = arith.floordivsi %a, %b : i8
  return %r : i8
}

// CHECK-LABEL:   func.func private @minsi(
// CHECK-SAME:      %[[ARG0:[a-z0-9_-]+]]: i32,
// CHECK-SAME:      %[[ARG1:[a-z0-9_-]+]]: i32) -> i32 {
// CHECK:           %[[CONSTANT_0:[a-z0-9_-]+]] = arith.constant 16 : i32
// CHECK:           %[[SHLI_0:[a-z0-9_-]+]] = arith.shli %[[ARG0]], %[[CONSTANT_0]] : i32
// CHECK:           %[[SHRSI_0:[a-z0-9_-]+]] = arith.shrsi %[[SHLI_0]], %[[CONSTANT_0]] : i32
// CHECK:           %[[CONSTANT_1:[a-z0-9_-]+]] = arith.constant 16 : i32
// CHECK:           %[[SHLI_1:[a-z0-9_-]+]] = arith.shli %[[ARG1]], %[[CONSTANT_1]] : i32
// CHECK:           %[[SHRSI_1:[a-z0-9_-]+]] = arith.shrsi %[[SHLI_1]], %[[CONSTANT_1]] : i32
// CHECK:           %[[MINSI_0:[a-z0-9_-]+]] = arith.minsi %[[SHRSI_0]], %[[SHRSI_1]] : i32
// CHECK:           %[[CONSTANT_2:[a-z0-9_-]+]] = arith.constant 65535 : i32
// CHECK:           %[[ANDI_0:[a-z0-9_-]+]] = arith.andi %[[MINSI_0]], %[[CONSTANT_2]] : i32
// CHECK:           return %[[ANDI_0]] : i32
// CHECK:         }
func.func private @minsi(%a: i16, %b: i16) -> i16 {
  %r = arith.minsi %a, %b : i16
  return %r : i16
}

// CHECK-LABEL:   func.func private @maxsi(
// CHECK-SAME:      %[[ARG0:[a-z0-9_-]+]]: i32,
// CHECK-SAME:      %[[ARG1:[a-z0-9_-]+]]: i32) -> i32 {
// CHECK:           %[[CONSTANT_0:[a-z0-9_-]+]] = arith.constant 16 : i32
// CHECK:           %[[SHLI_0:[a-z0-9_-]+]] = arith.shli %[[ARG0]], %[[CONSTANT_0]] : i32
// CHECK:           %[[SHRSI_0:[a-z0-9_-]+]] = arith.shrsi %[[SHLI_0]], %[[CONSTANT_0]] : i32
// CHECK:           %[[CONSTANT_1:[a-z0-9_-]+]] = arith.constant 16 : i32
// CHECK:           %[[SHLI_1:[a-z0-9_-]+]] = arith.shli %[[ARG1]], %[[CONSTANT_1]] : i32
// CHECK:           %[[SHRSI_1:[a-z0-9_-]+]] = arith.shrsi %[[SHLI_1]], %[[CONSTANT_1]] : i32
// CHECK:           %[[MAXSI_0:[a-z0-9_-]+]] = arith.maxsi %[[SHRSI_0]], %[[SHRSI_1]] : i32
// CHECK:           %[[CONSTANT_2:[a-z0-9_-]+]] = arith.constant 65535 : i32
// CHECK:           %[[ANDI_0:[a-z0-9_-]+]] = arith.andi %[[MAXSI_0]], %[[CONSTANT_2]] : i32
// CHECK:           return %[[ANDI_0]] : i32
// CHECK:         }
func.func private @maxsi(%a: i16, %b: i16) -> i16 {
  %r = arith.maxsi %a, %b : i16
  return %r : i16
}

// The shift amount is a count, not a signed quantity.
// CHECK-LABEL:   func.func private @shrsi(
// CHECK-SAME:      %[[ARG0:[a-z0-9_-]+]]: i32,
// CHECK-SAME:      %[[ARG1:[a-z0-9_-]+]]: i32) -> i32 {
// CHECK:           %[[CONSTANT_0:[a-z0-9_-]+]] = arith.constant 24 : i32
// CHECK:           %[[SHLI_0:[a-z0-9_-]+]] = arith.shli %[[ARG0]], %[[CONSTANT_0]] : i32
// CHECK:           %[[SHRSI_0:[a-z0-9_-]+]] = arith.shrsi %[[SHLI_0]], %[[CONSTANT_0]] : i32
// CHECK:           %[[SHRSI_1:[a-z0-9_-]+]] = arith.shrsi %[[SHRSI_0]], %[[ARG1]] : i32
// CHECK:           %[[CONSTANT_1:[a-z0-9_-]+]] = arith.constant 255 : i32
// CHECK:           %[[ANDI_0:[a-z0-9_-]+]] = arith.andi %[[SHRSI_1]], %[[CONSTANT_1]] : i32
// CHECK:           return %[[ANDI_0]] : i32
// CHECK:         }
func.func private @shrsi(%a: i8, %b: i8) -> i8 {
  %r = arith.shrsi %a, %b : i8
  return %r : i8
}

// CHECK-LABEL:   func.func private @cmpi_signed(
// CHECK-SAME:      %[[ARG0:[a-z0-9_-]+]]: i32,
// CHECK-SAME:      %[[ARG1:[a-z0-9_-]+]]: i32) -> (i1, i1, i1, i1) {
// CHECK:           %[[CONSTANT_0:[a-z0-9_-]+]] = arith.constant 24 : i32
// CHECK:           %[[SHLI_0:[a-z0-9_-]+]] = arith.shli %[[ARG0]], %[[CONSTANT_0]] : i32
// CHECK:           %[[SHRSI_0:[a-z0-9_-]+]] = arith.shrsi %[[SHLI_0]], %[[CONSTANT_0]] : i32
// CHECK:           %[[CONSTANT_1:[a-z0-9_-]+]] = arith.constant 24 : i32
// CHECK:           %[[SHLI_1:[a-z0-9_-]+]] = arith.shli %[[ARG1]], %[[CONSTANT_1]] : i32
// CHECK:           %[[SHRSI_1:[a-z0-9_-]+]] = arith.shrsi %[[SHLI_1]], %[[CONSTANT_1]] : i32
// CHECK:           %[[CMPI_0:[a-z0-9_-]+]] = arith.cmpi slt, %[[SHRSI_0]], %[[SHRSI_1]] : i32
// CHECK:           %[[CONSTANT_2:[a-z0-9_-]+]] = arith.constant 24 : i32
// CHECK:           %[[SHLI_2:[a-z0-9_-]+]] = arith.shli %[[ARG0]], %[[CONSTANT_2]] : i32
// CHECK:           %[[SHRSI_2:[a-z0-9_-]+]] = arith.shrsi %[[SHLI_2]], %[[CONSTANT_2]] : i32
// CHECK:           %[[CONSTANT_3:[a-z0-9_-]+]] = arith.constant 24 : i32
// CHECK:           %[[SHLI_3:[a-z0-9_-]+]] = arith.shli %[[ARG1]], %[[CONSTANT_3]] : i32
// CHECK:           %[[SHRSI_3:[a-z0-9_-]+]] = arith.shrsi %[[SHLI_3]], %[[CONSTANT_3]] : i32
// CHECK:           %[[CMPI_1:[a-z0-9_-]+]] = arith.cmpi sle, %[[SHRSI_2]], %[[SHRSI_3]] : i32
// CHECK:           %[[CONSTANT_4:[a-z0-9_-]+]] = arith.constant 24 : i32
// CHECK:           %[[SHLI_4:[a-z0-9_-]+]] = arith.shli %[[ARG0]], %[[CONSTANT_4]] : i32
// CHECK:           %[[SHRSI_4:[a-z0-9_-]+]] = arith.shrsi %[[SHLI_4]], %[[CONSTANT_4]] : i32
// CHECK:           %[[CONSTANT_5:[a-z0-9_-]+]] = arith.constant 24 : i32
// CHECK:           %[[SHLI_5:[a-z0-9_-]+]] = arith.shli %[[ARG1]], %[[CONSTANT_5]] : i32
// CHECK:           %[[SHRSI_5:[a-z0-9_-]+]] = arith.shrsi %[[SHLI_5]], %[[CONSTANT_5]] : i32
// CHECK:           %[[CMPI_2:[a-z0-9_-]+]] = arith.cmpi sgt, %[[SHRSI_4]], %[[SHRSI_5]] : i32
// CHECK:           %[[CONSTANT_6:[a-z0-9_-]+]] = arith.constant 24 : i32
// CHECK:           %[[SHLI_6:[a-z0-9_-]+]] = arith.shli %[[ARG0]], %[[CONSTANT_6]] : i32
// CHECK:           %[[SHRSI_6:[a-z0-9_-]+]] = arith.shrsi %[[SHLI_6]], %[[CONSTANT_6]] : i32
// CHECK:           %[[CONSTANT_7:[a-z0-9_-]+]] = arith.constant 24 : i32
// CHECK:           %[[SHLI_7:[a-z0-9_-]+]] = arith.shli %[[ARG1]], %[[CONSTANT_7]] : i32
// CHECK:           %[[SHRSI_7:[a-z0-9_-]+]] = arith.shrsi %[[SHLI_7]], %[[CONSTANT_7]] : i32
// CHECK:           %[[CMPI_3:[a-z0-9_-]+]] = arith.cmpi sge, %[[SHRSI_6]], %[[SHRSI_7]] : i32
// CHECK:           return %[[CMPI_0]], %[[CMPI_1]], %[[CMPI_2]], %[[CMPI_3]] : i1, i1, i1, i1
// CHECK:         }
func.func private @cmpi_signed(%a: i8, %b: i8) -> (i1, i1, i1, i1) {
  %lt = arith.cmpi slt, %a, %b : i8
  %le = arith.cmpi sle, %a, %b : i8
  %gt = arith.cmpi sgt, %a, %b : i8
  %ge = arith.cmpi sge, %a, %b : i8
  return %lt, %le, %gt, %ge : i1, i1, i1, i1
}

// CHECK-LABEL:   func.func private @absi(
// CHECK-SAME:      %[[ARG0:[a-z0-9_-]+]]: i32) -> i32 {
// CHECK:           %[[CONSTANT_0:[a-z0-9_-]+]] = arith.constant 24 : i32
// CHECK:           %[[SHLI_0:[a-z0-9_-]+]] = arith.shli %[[ARG0]], %[[CONSTANT_0]] : i32
// CHECK:           %[[SHRSI_0:[a-z0-9_-]+]] = arith.shrsi %[[SHLI_0]], %[[CONSTANT_0]] : i32
// CHECK:           %[[ABSI_0:[a-z0-9_-]+]] = math.absi %[[SHRSI_0]] : i32
// CHECK:           %[[CONSTANT_1:[a-z0-9_-]+]] = arith.constant 255 : i32
// CHECK:           %[[ANDI_0:[a-z0-9_-]+]] = arith.andi %[[ABSI_0]], %[[CONSTANT_1]] : i32
// CHECK:           return %[[ANDI_0]] : i32
// CHECK:         }
func.func private @absi(%a: i8) -> i8 {
  %r = math.absi %a : i8
  return %r : i8
}

//===----------------------------------------------------------------------===//
// Operations that are already correct on zero-extended containers
//===----------------------------------------------------------------------===//

// CHECK-LABEL:   func.func private @bitwise(
// CHECK-SAME:      %[[ARG0:[a-z0-9_-]+]]: i32,
// CHECK-SAME:      %[[ARG1:[a-z0-9_-]+]]: i32) -> (i32, i32, i32) {
// CHECK:           %[[ANDI_0:[a-z0-9_-]+]] = arith.andi %[[ARG0]], %[[ARG1]] : i32
// CHECK:           %[[ORI_0:[a-z0-9_-]+]] = arith.ori %[[ARG0]], %[[ARG1]] : i32
// CHECK:           %[[XORI_0:[a-z0-9_-]+]] = arith.xori %[[ARG0]], %[[ARG1]] : i32
// CHECK:           return %[[ANDI_0]], %[[ORI_0]], %[[XORI_0]] : i32, i32, i32
// CHECK:         }
func.func private @bitwise(%a: i8, %b: i8) -> (i8, i8, i8) {
  %and = arith.andi %a, %b : i8
  %or = arith.ori %a, %b : i8
  %xor = arith.xori %a, %b : i8
  return %and, %or, %xor : i8, i8, i8
}

// CHECK-LABEL:   func.func private @unsigned_arithmetic(
// CHECK-SAME:      %[[ARG0:[a-z0-9_-]+]]: i32,
// CHECK-SAME:      %[[ARG1:[a-z0-9_-]+]]: i32) -> (i32, i32, i32, i32, i32, i32) {
// CHECK:           %[[DIVUI_0:[a-z0-9_-]+]] = arith.divui %[[ARG0]], %[[ARG1]] : i32
// CHECK:           %[[CEILDIVUI_0:[a-z0-9_-]+]] = arith.ceildivui %[[ARG0]], %[[ARG1]] : i32
// CHECK:           %[[REMUI_0:[a-z0-9_-]+]] = arith.remui %[[ARG0]], %[[ARG1]] : i32
// CHECK:           %[[SHRUI_0:[a-z0-9_-]+]] = arith.shrui %[[ARG0]], %[[ARG1]] : i32
// CHECK:           %[[MINUI_0:[a-z0-9_-]+]] = arith.minui %[[ARG0]], %[[ARG1]] : i32
// CHECK:           %[[MAXUI_0:[a-z0-9_-]+]] = arith.maxui %[[ARG0]], %[[ARG1]] : i32
// CHECK:           return %[[DIVUI_0]], %[[CEILDIVUI_0]], %[[REMUI_0]], %[[SHRUI_0]], %[[MINUI_0]], %[[MAXUI_0]] : i32, i32, i32, i32, i32, i32
// CHECK:         }
func.func private @unsigned_arithmetic(%a: i24, %b: i24)
    -> (i24, i24, i24, i24, i24, i24) {
  %div = arith.divui %a, %b : i24
  %ceildiv = arith.ceildivui %a, %b : i24
  %rem = arith.remui %a, %b : i24
  %shr = arith.shrui %a, %b : i24
  %min = arith.minui %a, %b : i24
  %max = arith.maxui %a, %b : i24
  return %div, %ceildiv, %rem, %shr, %min, %max : i24, i24, i24, i24, i24, i24
}

// CHECK-LABEL:   func.func private @cmpi_unsigned_and_equality(
// CHECK-SAME:      %[[ARG0:[a-z0-9_-]+]]: i64,
// CHECK-SAME:      %[[ARG1:[a-z0-9_-]+]]: i64) -> (i1, i1, i1, i1, i1, i1) {
// CHECK:           %[[CMPI_0:[a-z0-9_-]+]] = arith.cmpi eq, %[[ARG0]], %[[ARG1]] : i64
// CHECK:           %[[CMPI_1:[a-z0-9_-]+]] = arith.cmpi ne, %[[ARG0]], %[[ARG1]] : i64
// CHECK:           %[[CMPI_2:[a-z0-9_-]+]] = arith.cmpi ult, %[[ARG0]], %[[ARG1]] : i64
// CHECK:           %[[CMPI_3:[a-z0-9_-]+]] = arith.cmpi ule, %[[ARG0]], %[[ARG1]] : i64
// CHECK:           %[[CMPI_4:[a-z0-9_-]+]] = arith.cmpi ugt, %[[ARG0]], %[[ARG1]] : i64
// CHECK:           %[[CMPI_5:[a-z0-9_-]+]] = arith.cmpi uge, %[[ARG0]], %[[ARG1]] : i64
// CHECK:           return %[[CMPI_0]], %[[CMPI_1]], %[[CMPI_2]], %[[CMPI_3]], %[[CMPI_4]], %[[CMPI_5]] : i1, i1, i1, i1, i1, i1
// CHECK:         }
func.func private @cmpi_unsigned_and_equality(%a: i48, %b: i48)
    -> (i1, i1, i1, i1, i1, i1) {
  %eq = arith.cmpi eq, %a, %b : i48
  %ne = arith.cmpi ne, %a, %b : i48
  %lt = arith.cmpi ult, %a, %b : i48
  %le = arith.cmpi ule, %a, %b : i48
  %gt = arith.cmpi ugt, %a, %b : i48
  %ge = arith.cmpi uge, %a, %b : i48
  return %eq, %ne, %lt, %le, %gt, %ge : i1, i1, i1, i1, i1, i1
}

// CHECK-LABEL:   func.func private @select(
// CHECK-SAME:      %[[ARG0:[a-z0-9_-]+]]: i1,
// CHECK-SAME:      %[[ARG1:[a-z0-9_-]+]]: i32,
// CHECK-SAME:      %[[ARG2:[a-z0-9_-]+]]: i32) -> i32 {
// CHECK:           %[[SELECT_0:[a-z0-9_-]+]] = arith.select %[[ARG0]], %[[ARG1]], %[[ARG2]] : i32
// CHECK:           return %[[SELECT_0]] : i32
// CHECK:         }
func.func private @select(%c: i1, %a: i8, %b: i8) -> i8 {
  %r = arith.select %c, %a, %b : i8
  return %r : i8
}

// CHECK-LABEL:   func.func private @ctpop(
// CHECK-SAME:      %[[ARG0:[a-z0-9_-]+]]: i32) -> i32 {
// CHECK:           %[[CTPOP_0:[a-z0-9_-]+]] = math.ctpop %[[ARG0]] : i32
// CHECK:           return %[[CTPOP_0]] : i32
// CHECK:         }
func.func private @ctpop(%a: i8) -> i8 {
  %r = math.ctpop %a : i8
  return %r : i8
}

//===----------------------------------------------------------------------===//
// Bit counts are corrected for the container width
//===----------------------------------------------------------------------===//

// CHECK-LABEL:   func.func private @ctlz(
// CHECK-SAME:      %[[ARG0:[a-z0-9_-]+]]: i32,
// CHECK-SAME:      %[[ARG1:[a-z0-9_-]+]]: i64) -> (i32, i64) {
// CHECK:           %[[CTLZ_0:[a-z0-9_-]+]] = math.ctlz %[[ARG0]] : i32
// CHECK:           %[[CONSTANT_0:[a-z0-9_-]+]] = arith.constant 24 : i32
// CHECK:           %[[SUBI_0:[a-z0-9_-]+]] = arith.subi %[[CTLZ_0]], %[[CONSTANT_0]] : i32
// CHECK:           %[[CTLZ_1:[a-z0-9_-]+]] = math.ctlz %[[ARG1]] : i64
// CHECK:           %[[CONSTANT_1:[a-z0-9_-]+]] = arith.constant 16 : i64
// CHECK:           %[[SUBI_1:[a-z0-9_-]+]] = arith.subi %[[CTLZ_1]], %[[CONSTANT_1]] : i64
// CHECK:           return %[[SUBI_0]], %[[SUBI_1]] : i32, i64
// CHECK:         }
func.func private @ctlz(%a: i8, %b: i48) -> (i8, i48) {
  %r = math.ctlz %a : i8
  %s = math.ctlz %b : i48
  return %r, %s : i8, i48
}

// CHECK-LABEL:   func.func private @cttz(
// CHECK-SAME:      %[[ARG0:[a-z0-9_-]+]]: i32,
// CHECK-SAME:      %[[ARG1:[a-z0-9_-]+]]: i64) -> (i32, i64) {
// CHECK:           %[[CONSTANT_0:[a-z0-9_-]+]] = arith.constant 256 : i32
// CHECK:           %[[ORI_0:[a-z0-9_-]+]] = arith.ori %[[ARG0]], %[[CONSTANT_0]] : i32
// CHECK:           %[[CTTZ_0:[a-z0-9_-]+]] = math.cttz %[[ORI_0]] : i32
// CHECK:           %[[CONSTANT_1:[a-z0-9_-]+]] = arith.constant 281474976710656 : i64
// CHECK:           %[[ORI_1:[a-z0-9_-]+]] = arith.ori %[[ARG1]], %[[CONSTANT_1]] : i64
// CHECK:           %[[CTTZ_1:[a-z0-9_-]+]] = math.cttz %[[ORI_1]] : i64
// CHECK:           return %[[CTTZ_0]], %[[CTTZ_1]] : i32, i64
// CHECK:         }
func.func private @cttz(%a: i8, %b: i48) -> (i8, i48) {
  %r = math.cttz %a : i8
  %s = math.cttz %b : i48
  return %r, %s : i8, i48
}

//===----------------------------------------------------------------------===//
// Extended arithmetic
//===----------------------------------------------------------------------===//

// CHECK-LABEL:   func.func private @addui_extended(
// CHECK-SAME:      %[[ARG0:[a-z0-9_-]+]]: i32,
// CHECK-SAME:      %[[ARG1:[a-z0-9_-]+]]: i32) -> (i32, i1) {
// CHECK:           %[[ADDI_0:[a-z0-9_-]+]] = arith.addi %[[ARG0]], %[[ARG1]] : i32
// CHECK:           %[[CONSTANT_0:[a-z0-9_-]+]] = arith.constant 255 : i32
// CHECK:           %[[CMPI_0:[a-z0-9_-]+]] = arith.cmpi ugt, %[[ADDI_0]], %[[CONSTANT_0]] : i32
// CHECK:           %[[CONSTANT_1:[a-z0-9_-]+]] = arith.constant 255 : i32
// CHECK:           %[[ANDI_0:[a-z0-9_-]+]] = arith.andi %[[ADDI_0]], %[[CONSTANT_1]] : i32
// CHECK:           return %[[ANDI_0]], %[[CMPI_0]] : i32, i1
// CHECK:         }
func.func private @addui_extended(%a: i8, %b: i8) -> (i8, i1) {
  %sum, %overflow = arith.addui_extended %a, %b : i8, i1
  return %sum, %overflow : i8, i1
}

// CHECK-LABEL:   func.func private @subui_extended(
// CHECK-SAME:      %[[ARG0:[a-z0-9_-]+]]: i32,
// CHECK-SAME:      %[[ARG1:[a-z0-9_-]+]]: i32) -> (i32, i1) {
// CHECK:           %[[SUBI_0:[a-z0-9_-]+]] = arith.subi %[[ARG0]], %[[ARG1]] : i32
// CHECK:           %[[CMPI_0:[a-z0-9_-]+]] = arith.cmpi ult, %[[ARG0]], %[[ARG1]] : i32
// CHECK:           %[[CONSTANT_0:[a-z0-9_-]+]] = arith.constant 255 : i32
// CHECK:           %[[ANDI_0:[a-z0-9_-]+]] = arith.andi %[[SUBI_0]], %[[CONSTANT_0]] : i32
// CHECK:           return %[[ANDI_0]], %[[CMPI_0]] : i32, i1
// CHECK:         }
func.func private @subui_extended(%a: i8, %b: i8) -> (i8, i1) {
  %diff, %borrow = arith.subui_extended %a, %b : i8, i1
  return %diff, %borrow : i8, i1
}

// CHECK-LABEL:   func.func private @mului_extended(
// CHECK-SAME:      %[[ARG0:[a-z0-9_-]+]]: i32,
// CHECK-SAME:      %[[ARG1:[a-z0-9_-]+]]: i32) -> (i32, i32) {
// CHECK:           %[[VAL_0:[a-z0-9_-]+]], %[[MULUI_EXTENDED_0:[a-z0-9_-]+]] = arith.mului_extended %[[ARG0]], %[[ARG1]] : i32
// CHECK:           %[[CONSTANT_0:[a-z0-9_-]+]] = arith.constant 24 : i32
// CHECK:           %[[CONSTANT_1:[a-z0-9_-]+]] = arith.constant 8 : i32
// CHECK:           %[[SHRUI_0:[a-z0-9_-]+]] = arith.shrui %[[VAL_0]], %[[CONSTANT_0]] : i32
// CHECK:           %[[SHLI_0:[a-z0-9_-]+]] = arith.shli %[[MULUI_EXTENDED_0]], %[[CONSTANT_1]] : i32
// CHECK:           %[[ORI_0:[a-z0-9_-]+]] = arith.ori %[[SHRUI_0]], %[[SHLI_0]] : i32
// CHECK:           %[[CONSTANT_2:[a-z0-9_-]+]] = arith.constant 16777215 : i32
// CHECK:           %[[ANDI_0:[a-z0-9_-]+]] = arith.andi %[[VAL_0]], %[[CONSTANT_2]] : i32
// CHECK:           %[[CONSTANT_3:[a-z0-9_-]+]] = arith.constant 16777215 : i32
// CHECK:           %[[ANDI_1:[a-z0-9_-]+]] = arith.andi %[[ORI_0]], %[[CONSTANT_3]] : i32
// CHECK:           return %[[ANDI_0]], %[[ANDI_1]] : i32, i32
// CHECK:         }
func.func private @mului_extended(%a: i24, %b: i24) -> (i24, i24) {
  %low, %high = arith.mului_extended %a, %b : i24
  return %low, %high : i24, i24
}

// CHECK-LABEL:   func.func private @mulsi_extended(
// CHECK-SAME:      %[[ARG0:[a-z0-9_-]+]]: i32,
// CHECK-SAME:      %[[ARG1:[a-z0-9_-]+]]: i32) -> (i32, i32) {
// CHECK:           %[[CONSTANT_0:[a-z0-9_-]+]] = arith.constant 8 : i32
// CHECK:           %[[SHLI_0:[a-z0-9_-]+]] = arith.shli %[[ARG0]], %[[CONSTANT_0]] : i32
// CHECK:           %[[SHRSI_0:[a-z0-9_-]+]] = arith.shrsi %[[SHLI_0]], %[[CONSTANT_0]] : i32
// CHECK:           %[[CONSTANT_1:[a-z0-9_-]+]] = arith.constant 8 : i32
// CHECK:           %[[SHLI_1:[a-z0-9_-]+]] = arith.shli %[[ARG1]], %[[CONSTANT_1]] : i32
// CHECK:           %[[SHRSI_1:[a-z0-9_-]+]] = arith.shrsi %[[SHLI_1]], %[[CONSTANT_1]] : i32
// CHECK:           %[[VAL_0:[a-z0-9_-]+]], %[[MULSI_EXTENDED_0:[a-z0-9_-]+]] = arith.mulsi_extended %[[SHRSI_0]], %[[SHRSI_1]] : i32
// CHECK:           %[[CONSTANT_2:[a-z0-9_-]+]] = arith.constant 24 : i32
// CHECK:           %[[CONSTANT_3:[a-z0-9_-]+]] = arith.constant 8 : i32
// CHECK:           %[[SHRUI_0:[a-z0-9_-]+]] = arith.shrui %[[VAL_0]], %[[CONSTANT_2]] : i32
// CHECK:           %[[SHLI_2:[a-z0-9_-]+]] = arith.shli %[[MULSI_EXTENDED_0]], %[[CONSTANT_3]] : i32
// CHECK:           %[[ORI_0:[a-z0-9_-]+]] = arith.ori %[[SHRUI_0]], %[[SHLI_2]] : i32
// CHECK:           %[[CONSTANT_4:[a-z0-9_-]+]] = arith.constant 16777215 : i32
// CHECK:           %[[ANDI_0:[a-z0-9_-]+]] = arith.andi %[[VAL_0]], %[[CONSTANT_4]] : i32
// CHECK:           %[[CONSTANT_5:[a-z0-9_-]+]] = arith.constant 16777215 : i32
// CHECK:           %[[ANDI_1:[a-z0-9_-]+]] = arith.andi %[[ORI_0]], %[[CONSTANT_5]] : i32
// CHECK:           return %[[ANDI_0]], %[[ANDI_1]] : i32, i32
// CHECK:         }
func.func private @mulsi_extended(%a: i24, %b: i24) -> (i24, i24) {
  %low, %high = arith.mulsi_extended %a, %b : i24
  return %low, %high : i24, i24
}

//===----------------------------------------------------------------------===//
// Integer casts
//===----------------------------------------------------------------------===//

// Zero extension within one container is the identity.
// CHECK-LABEL:   func.func private @extui(
// CHECK-SAME:      %[[ARG0:[a-z0-9_-]+]]: i32,
// CHECK-SAME:      %[[ARG1:[a-z0-9_-]+]]: i1) -> (i32, i32, i64, i64, i128, i32, i64) {
// CHECK:           %[[EXTUI_0:[a-z0-9_-]+]] = arith.extui %[[ARG0]] : i32 to i64
// CHECK:           %[[EXTUI_1:[a-z0-9_-]+]] = arith.extui %[[ARG0]] : i32 to i64
// CHECK:           %[[EXTUI_2:[a-z0-9_-]+]] = arith.extui %[[ARG0]] : i32 to i128
// CHECK:           %[[EXTUI_3:[a-z0-9_-]+]] = arith.extui %[[ARG1]] : i1 to i32
// CHECK:           %[[EXTUI_4:[a-z0-9_-]+]] = arith.extui %[[ARG1]] : i1 to i64
// CHECK:           return %[[ARG0]], %[[ARG0]], %[[EXTUI_0]], %[[EXTUI_1]], %[[EXTUI_2]], %[[EXTUI_3]], %[[EXTUI_4]] : i32, i32, i64, i64, i128, i32, i64
// CHECK:         }
func.func private @extui(%a: i8, %b: i1)
    -> (i16, i32, i48, i64, i128, i8, i48) {
  %0 = arith.extui %a : i8 to i16
  %1 = arith.extui %a : i8 to i32
  %2 = arith.extui %a : i8 to i48
  %3 = arith.extui %a : i8 to i64
  %4 = arith.extui %a : i8 to i128
  %5 = arith.extui %b : i1 to i8
  %6 = arith.extui %b : i1 to i48
  return %0, %1, %2, %3, %4, %5, %6 : i16, i32, i48, i64, i128, i8, i48
}

// CHECK-LABEL:   func.func private @extsi_narrow_source(
// CHECK-SAME:      %[[ARG0:[a-z0-9_-]+]]: i32) -> (i32, i32, i64, i64, i128) {
// CHECK:           %[[CONSTANT_0:[a-z0-9_-]+]] = arith.constant 24 : i32
// CHECK:           %[[SHLI_0:[a-z0-9_-]+]] = arith.shli %[[ARG0]], %[[CONSTANT_0]] : i32
// CHECK:           %[[SHRSI_0:[a-z0-9_-]+]] = arith.shrsi %[[SHLI_0]], %[[CONSTANT_0]] : i32
// CHECK:           %[[CONSTANT_1:[a-z0-9_-]+]] = arith.constant 65535 : i32
// CHECK:           %[[ANDI_0:[a-z0-9_-]+]] = arith.andi %[[SHRSI_0]], %[[CONSTANT_1]] : i32
// CHECK:           %[[CONSTANT_2:[a-z0-9_-]+]] = arith.constant 24 : i32
// CHECK:           %[[SHLI_1:[a-z0-9_-]+]] = arith.shli %[[ARG0]], %[[CONSTANT_2]] : i32
// CHECK:           %[[SHRSI_1:[a-z0-9_-]+]] = arith.shrsi %[[SHLI_1]], %[[CONSTANT_2]] : i32
// CHECK:           %[[CONSTANT_3:[a-z0-9_-]+]] = arith.constant 24 : i32
// CHECK:           %[[SHLI_2:[a-z0-9_-]+]] = arith.shli %[[ARG0]], %[[CONSTANT_3]] : i32
// CHECK:           %[[SHRSI_2:[a-z0-9_-]+]] = arith.shrsi %[[SHLI_2]], %[[CONSTANT_3]] : i32
// CHECK:           %[[EXTSI_0:[a-z0-9_-]+]] = arith.extsi %[[SHRSI_2]] : i32 to i64
// CHECK:           %[[CONSTANT_4:[a-z0-9_-]+]] = arith.constant 281474976710655 : i64
// CHECK:           %[[ANDI_1:[a-z0-9_-]+]] = arith.andi %[[EXTSI_0]], %[[CONSTANT_4]] : i64
// CHECK:           %[[CONSTANT_5:[a-z0-9_-]+]] = arith.constant 24 : i32
// CHECK:           %[[SHLI_3:[a-z0-9_-]+]] = arith.shli %[[ARG0]], %[[CONSTANT_5]] : i32
// CHECK:           %[[SHRSI_3:[a-z0-9_-]+]] = arith.shrsi %[[SHLI_3]], %[[CONSTANT_5]] : i32
// CHECK:           %[[EXTSI_1:[a-z0-9_-]+]] = arith.extsi %[[SHRSI_3]] : i32 to i64
// CHECK:           %[[CONSTANT_6:[a-z0-9_-]+]] = arith.constant 24 : i32
// CHECK:           %[[SHLI_4:[a-z0-9_-]+]] = arith.shli %[[ARG0]], %[[CONSTANT_6]] : i32
// CHECK:           %[[SHRSI_4:[a-z0-9_-]+]] = arith.shrsi %[[SHLI_4]], %[[CONSTANT_6]] : i32
// CHECK:           %[[EXTSI_2:[a-z0-9_-]+]] = arith.extsi %[[SHRSI_4]] : i32 to i128
// CHECK:           return %[[ANDI_0]], %[[SHRSI_1]], %[[ANDI_1]], %[[EXTSI_1]], %[[EXTSI_2]] : i32, i32, i64, i64, i128
// CHECK:         }
func.func private @extsi_narrow_source(%a: i8)
    -> (i16, i32, i48, i64, i128) {
  %0 = arith.extsi %a : i8 to i16
  %1 = arith.extsi %a : i8 to i32
  %2 = arith.extsi %a : i8 to i48
  %3 = arith.extsi %a : i8 to i64
  %4 = arith.extsi %a : i8 to i128
  return %0, %1, %2, %3, %4 : i16, i32, i48, i64, i128
}

// CHECK-LABEL:   func.func private @extsi_narrow_result(
// CHECK-SAME:      %[[ARG0:[a-z0-9_-]+]]: i32,
// CHECK-SAME:      %[[ARG1:[a-z0-9_-]+]]: i64) -> (i64, i64) {
// CHECK:           %[[EXTSI_0:[a-z0-9_-]+]] = arith.extsi %[[ARG0]] : i32 to i64
// CHECK:           %[[CONSTANT_0:[a-z0-9_-]+]] = arith.constant 281474976710655 : i64
// CHECK:           %[[ANDI_0:[a-z0-9_-]+]] = arith.andi %[[EXTSI_0]], %[[CONSTANT_0]] : i64
// CHECK:           %[[CONSTANT_1:[a-z0-9_-]+]] = arith.constant 16 : i64
// CHECK:           %[[SHLI_0:[a-z0-9_-]+]] = arith.shli %[[ARG1]], %[[CONSTANT_1]] : i64
// CHECK:           %[[SHRSI_0:[a-z0-9_-]+]] = arith.shrsi %[[SHLI_0]], %[[CONSTANT_1]] : i64
// CHECK:           return %[[ANDI_0]], %[[SHRSI_0]] : i64, i64
// CHECK:         }
func.func private @extsi_narrow_result(%a: i32, %b: i48) -> (i48, i64) {
  %0 = arith.extsi %a : i32 to i48
  %1 = arith.extsi %b : i48 to i64
  return %0, %1 : i48, i64
}

// CHECK-LABEL:   func.func private @trunci(
// CHECK-SAME:      %[[ARG0:[a-z0-9_-]+]]: i128,
// CHECK-SAME:      %[[ARG1:[a-z0-9_-]+]]: i64,
// CHECK-SAME:      %[[ARG2:[a-z0-9_-]+]]: i64,
// CHECK-SAME:      %[[ARG3:[a-z0-9_-]+]]: i32,
// CHECK-SAME:      %[[ARG4:[a-z0-9_-]+]]: i32) -> (i32, i64, i32, i32, i64, i32, i32) {
// CHECK:           %[[TRUNCI_0:[a-z0-9_-]+]] = arith.trunci %[[ARG0]] : i128 to i32
// CHECK:           %[[CONSTANT_0:[a-z0-9_-]+]] = arith.constant 255 : i32
// CHECK:           %[[ANDI_0:[a-z0-9_-]+]] = arith.andi %[[TRUNCI_0]], %[[CONSTANT_0]] : i32
// CHECK:           %[[CONSTANT_1:[a-z0-9_-]+]] = arith.constant 281474976710655 : i64
// CHECK:           %[[ANDI_1:[a-z0-9_-]+]] = arith.andi %[[ARG1]], %[[CONSTANT_1]] : i64
// CHECK:           %[[TRUNCI_1:[a-z0-9_-]+]] = arith.trunci %[[ARG2]] : i64 to i32
// CHECK:           %[[CONSTANT_2:[a-z0-9_-]+]] = arith.constant 255 : i32
// CHECK:           %[[ANDI_2:[a-z0-9_-]+]] = arith.andi %[[TRUNCI_1]], %[[CONSTANT_2]] : i32
// CHECK:           %[[TRUNCI_2:[a-z0-9_-]+]] = arith.trunci %[[ARG2]] : i64 to i32
// CHECK:           %[[CONSTANT_3:[a-z0-9_-]+]] = arith.constant 1099511627775 : i64
// CHECK:           %[[ANDI_3:[a-z0-9_-]+]] = arith.andi %[[ARG2]], %[[CONSTANT_3]] : i64
// CHECK:           %[[CONSTANT_4:[a-z0-9_-]+]] = arith.constant 16777215 : i32
// CHECK:           %[[ANDI_4:[a-z0-9_-]+]] = arith.andi %[[ARG3]], %[[CONSTANT_4]] : i32
// CHECK:           %[[CONSTANT_5:[a-z0-9_-]+]] = arith.constant 255 : i32
// CHECK:           %[[ANDI_5:[a-z0-9_-]+]] = arith.andi %[[ARG4]], %[[CONSTANT_5]] : i32
// CHECK:           return %[[ANDI_0]], %[[ANDI_1]], %[[ANDI_2]], %[[TRUNCI_2]], %[[ANDI_3]], %[[ANDI_4]], %[[ANDI_5]] : i32, i64, i32, i32, i64, i32, i32
// CHECK:         }
func.func private @trunci(%a: i128, %b: i64, %c: i48, %d: i32, %e: i16)
    -> (i8, i48, i8, i32, i40, i24, i8) {
  %0 = arith.trunci %a : i128 to i8
  %1 = arith.trunci %b : i64 to i48
  %2 = arith.trunci %c : i48 to i8
  %3 = arith.trunci %c : i48 to i32
  %4 = arith.trunci %c : i48 to i40
  %5 = arith.trunci %d : i32 to i24
  %6 = arith.trunci %e : i16 to i8
  return %0, %1, %2, %3, %4, %5, %6 : i8, i48, i8, i32, i40, i24, i8
}

// CHECK-LABEL:   func.func private @index_cast(
// CHECK-SAME:      %[[ARG0:[a-z0-9_-]+]]: i32,
// CHECK-SAME:      %[[ARG1:[a-z0-9_-]+]]: index) -> (index, i32, index, i64) {
// CHECK:           %[[CONSTANT_0:[a-z0-9_-]+]] = arith.constant 24 : i32
// CHECK:           %[[SHLI_0:[a-z0-9_-]+]] = arith.shli %[[ARG0]], %[[CONSTANT_0]] : i32
// CHECK:           %[[SHRSI_0:[a-z0-9_-]+]] = arith.shrsi %[[SHLI_0]], %[[CONSTANT_0]] : i32
// CHECK:           %[[INDEX_CAST_0:[a-z0-9_-]+]] = arith.index_cast %[[SHRSI_0]] : i32 to index
// CHECK:           %[[INDEX_CAST_1:[a-z0-9_-]+]] = arith.index_cast %[[ARG1]] : index to i32
// CHECK:           %[[CONSTANT_1:[a-z0-9_-]+]] = arith.constant 255 : i32
// CHECK:           %[[ANDI_0:[a-z0-9_-]+]] = arith.andi %[[INDEX_CAST_1]], %[[CONSTANT_1]] : i32
// CHECK:           %[[INDEX_CASTUI_0:[a-z0-9_-]+]] = arith.index_castui %[[ARG0]] : i32 to index
// CHECK:           %[[INDEX_CASTUI_1:[a-z0-9_-]+]] = arith.index_castui %[[ARG1]] : index to i64
// CHECK:           %[[CONSTANT_2:[a-z0-9_-]+]] = arith.constant 281474976710655 : i64
// CHECK:           %[[ANDI_1:[a-z0-9_-]+]] = arith.andi %[[INDEX_CASTUI_1]], %[[CONSTANT_2]] : i64
// CHECK:           return %[[INDEX_CAST_0]], %[[ANDI_0]], %[[INDEX_CASTUI_0]], %[[ANDI_1]] : index, i32, index, i64
// CHECK:         }
func.func private @index_cast(%a: i8, %i: index) -> (index, i8, index, i48) {
  %0 = arith.index_cast %a : i8 to index
  %1 = arith.index_cast %i : index to i8
  %2 = arith.index_castui %a : i8 to index
  %3 = arith.index_castui %i : index to i48
  return %0, %1, %2, %3 : index, i8, index, i48
}

//===----------------------------------------------------------------------===//
// Integer <-> floating point
//===----------------------------------------------------------------------===//

// CHECK-LABEL:   func.func private @int_to_fp(
// CHECK-SAME:      %[[ARG0:[a-z0-9_-]+]]: i32,
// CHECK-SAME:      %[[ARG1:[a-z0-9_-]+]]: i64) -> (f32, f64, f32, f64) {
// CHECK:           %[[CONSTANT_0:[a-z0-9_-]+]] = arith.constant 24 : i32
// CHECK:           %[[SHLI_0:[a-z0-9_-]+]] = arith.shli %[[ARG0]], %[[CONSTANT_0]] : i32
// CHECK:           %[[SHRSI_0:[a-z0-9_-]+]] = arith.shrsi %[[SHLI_0]], %[[CONSTANT_0]] : i32
// CHECK:           %[[SITOFP_0:[a-z0-9_-]+]] = arith.sitofp %[[SHRSI_0]] : i32 to f32
// CHECK:           %[[CONSTANT_1:[a-z0-9_-]+]] = arith.constant 16 : i64
// CHECK:           %[[SHLI_1:[a-z0-9_-]+]] = arith.shli %[[ARG1]], %[[CONSTANT_1]] : i64
// CHECK:           %[[SHRSI_1:[a-z0-9_-]+]] = arith.shrsi %[[SHLI_1]], %[[CONSTANT_1]] : i64
// CHECK:           %[[SITOFP_1:[a-z0-9_-]+]] = arith.sitofp %[[SHRSI_1]] : i64 to f64
// CHECK:           %[[UITOFP_0:[a-z0-9_-]+]] = arith.uitofp %[[ARG0]] : i32 to f32
// CHECK:           %[[UITOFP_1:[a-z0-9_-]+]] = arith.uitofp %[[ARG1]] : i64 to f64
// CHECK:           return %[[SITOFP_0]], %[[SITOFP_1]], %[[UITOFP_0]], %[[UITOFP_1]] : f32, f64, f32, f64
// CHECK:         }
func.func private @int_to_fp(%a: i8, %b: i48) -> (f32, f64, f32, f64) {
  %0 = arith.sitofp %a : i8 to f32
  %1 = arith.sitofp %b : i48 to f64
  %2 = arith.uitofp %a : i8 to f32
  %3 = arith.uitofp %b : i48 to f64
  return %0, %1, %2, %3 : f32, f64, f32, f64
}

// CHECK-LABEL:   func.func private @fp_to_int(
// CHECK-SAME:      %[[ARG0:[a-z0-9_-]+]]: f32,
// CHECK-SAME:      %[[ARG1:[a-z0-9_-]+]]: f64) -> (i32, i64, i32, i64) {
// CHECK:           %[[FPTOSI_0:[a-z0-9_-]+]] = arith.fptosi %[[ARG0]] : f32 to i32
// CHECK:           %[[CONSTANT_0:[a-z0-9_-]+]] = arith.constant 255 : i32
// CHECK:           %[[ANDI_0:[a-z0-9_-]+]] = arith.andi %[[FPTOSI_0]], %[[CONSTANT_0]] : i32
// CHECK:           %[[FPTOSI_1:[a-z0-9_-]+]] = arith.fptosi %[[ARG1]] : f64 to i64
// CHECK:           %[[CONSTANT_1:[a-z0-9_-]+]] = arith.constant 281474976710655 : i64
// CHECK:           %[[ANDI_1:[a-z0-9_-]+]] = arith.andi %[[FPTOSI_1]], %[[CONSTANT_1]] : i64
// CHECK:           %[[FPTOUI_0:[a-z0-9_-]+]] = arith.fptoui %[[ARG0]] : f32 to i32
// CHECK:           %[[CONSTANT_2:[a-z0-9_-]+]] = arith.constant 65535 : i32
// CHECK:           %[[ANDI_2:[a-z0-9_-]+]] = arith.andi %[[FPTOUI_0]], %[[CONSTANT_2]] : i32
// CHECK:           %[[FPTOUI_1:[a-z0-9_-]+]] = arith.fptoui %[[ARG1]] : f64 to i64
// CHECK:           %[[CONSTANT_3:[a-z0-9_-]+]] = arith.constant 1099511627775 : i64
// CHECK:           %[[ANDI_3:[a-z0-9_-]+]] = arith.andi %[[FPTOUI_1]], %[[CONSTANT_3]] : i64
// CHECK:           return %[[ANDI_0]], %[[ANDI_1]], %[[ANDI_2]], %[[ANDI_3]] : i32, i64, i32, i64
// CHECK:         }
func.func private @fp_to_int(%a: f32, %b: f64) -> (i8, i48, i16, i40) {
  %0 = arith.fptosi %a : f32 to i8
  %1 = arith.fptosi %b : f64 to i48
  %2 = arith.fptoui %a : f32 to i16
  %3 = arith.fptoui %b : f64 to i40
  return %0, %1, %2, %3 : i8, i48, i16, i40
}

//===----------------------------------------------------------------------===//
// i1 stays i1, but operations that read `true` as -1 or wrap at one bit are
// replaced by ones that hold for a 0/1 representation
//===----------------------------------------------------------------------===//

// CHECK-LABEL:   func.func @i1_arithmetic(
// CHECK-SAME:      %[[ARG0:[a-z0-9_-]+]]: i1,
// CHECK-SAME:      %[[ARG1:[a-z0-9_-]+]]: i1) -> (i1, i1, i1, i1, i1) {
// CHECK:           %[[XORI_0:[a-z0-9_-]+]] = arith.xori %[[ARG0]], %[[ARG1]] : i1
// CHECK:           %[[XORI_1:[a-z0-9_-]+]] = arith.xori %[[ARG0]], %[[ARG1]] : i1
// CHECK:           %[[ANDI_0:[a-z0-9_-]+]] = arith.andi %[[ARG0]], %[[ARG1]] : i1
// CHECK:           %[[ORI_0:[a-z0-9_-]+]] = arith.ori %[[ARG0]], %[[ARG1]] : i1
// CHECK:           %[[ANDI_1:[a-z0-9_-]+]] = arith.andi %[[ARG0]], %[[ARG1]] : i1
// CHECK:           return %[[XORI_0]], %[[XORI_1]], %[[ANDI_0]], %[[ORI_0]], %[[ANDI_1]] : i1, i1, i1, i1, i1
// CHECK:         }
func.func @i1_arithmetic(%a: i1, %b: i1) -> (i1, i1, i1, i1, i1) {
  %add = arith.addi %a, %b : i1
  %sub = arith.subi %a, %b : i1
  %mul = arith.muli %a, %b : i1
  %min = arith.minsi %a, %b : i1
  %max = arith.maxsi %a, %b : i1
  return %add, %sub, %mul, %min, %max : i1, i1, i1, i1, i1
}

// CHECK-LABEL:   func.func @i1_cmpi_signed(
// CHECK-SAME:      %[[ARG0:[a-z0-9_-]+]]: i1,
// CHECK-SAME:      %[[ARG1:[a-z0-9_-]+]]: i1) -> (i1, i1, i1, i1) {
// CHECK:           %[[CMPI_0:[a-z0-9_-]+]] = arith.cmpi ugt, %[[ARG0]], %[[ARG1]] : i1
// CHECK:           %[[CMPI_1:[a-z0-9_-]+]] = arith.cmpi uge, %[[ARG0]], %[[ARG1]] : i1
// CHECK:           %[[CMPI_2:[a-z0-9_-]+]] = arith.cmpi ult, %[[ARG0]], %[[ARG1]] : i1
// CHECK:           %[[CMPI_3:[a-z0-9_-]+]] = arith.cmpi ule, %[[ARG0]], %[[ARG1]] : i1
// CHECK:           return %[[CMPI_0]], %[[CMPI_1]], %[[CMPI_2]], %[[CMPI_3]] : i1, i1, i1, i1
// CHECK:         }
func.func @i1_cmpi_signed(%a: i1, %b: i1) -> (i1, i1, i1, i1) {
  %lt = arith.cmpi slt, %a, %b : i1
  %le = arith.cmpi sle, %a, %b : i1
  %gt = arith.cmpi sgt, %a, %b : i1
  %ge = arith.cmpi sge, %a, %b : i1
  return %lt, %le, %gt, %ge : i1, i1, i1, i1
}

// CHECK-LABEL:   func.func private @i1_extsi(
// CHECK-SAME:      %[[ARG0:[a-z0-9_-]+]]: i1) -> (i32, i32, i64, i64) {
// CHECK:           %[[CONSTANT_0:[a-z0-9_-]+]] = arith.constant 255 : i32
// CHECK:           %[[CONSTANT_1:[a-z0-9_-]+]] = arith.constant 0 : i32
// CHECK:           %[[SELECT_0:[a-z0-9_-]+]] = arith.select %[[ARG0]], %[[CONSTANT_0]], %[[CONSTANT_1]] : i32
// CHECK:           %[[CONSTANT_2:[a-z0-9_-]+]] = arith.constant -1 : i32
// CHECK:           %[[CONSTANT_3:[a-z0-9_-]+]] = arith.constant 0 : i32
// CHECK:           %[[SELECT_1:[a-z0-9_-]+]] = arith.select %[[ARG0]], %[[CONSTANT_2]], %[[CONSTANT_3]] : i32
// CHECK:           %[[CONSTANT_4:[a-z0-9_-]+]] = arith.constant 281474976710655 : i64
// CHECK:           %[[CONSTANT_5:[a-z0-9_-]+]] = arith.constant 0 : i64
// CHECK:           %[[SELECT_2:[a-z0-9_-]+]] = arith.select %[[ARG0]], %[[CONSTANT_4]], %[[CONSTANT_5]] : i64
// CHECK:           %[[CONSTANT_6:[a-z0-9_-]+]] = arith.constant -1 : i64
// CHECK:           %[[CONSTANT_7:[a-z0-9_-]+]] = arith.constant 0 : i64
// CHECK:           %[[SELECT_3:[a-z0-9_-]+]] = arith.select %[[ARG0]], %[[CONSTANT_6]], %[[CONSTANT_7]] : i64
// CHECK:           return %[[SELECT_0]], %[[SELECT_1]], %[[SELECT_2]], %[[SELECT_3]] : i32, i32, i64, i64
// CHECK:         }
func.func private @i1_extsi(%a: i1) -> (i8, i32, i48, i64) {
  %0 = arith.extsi %a : i1 to i8
  %1 = arith.extsi %a : i1 to i32
  %2 = arith.extsi %a : i1 to i48
  %3 = arith.extsi %a : i1 to i64
  return %0, %1, %2, %3 : i8, i32, i48, i64
}

// CHECK-LABEL:   func.func private @trunci_to_i1(
// CHECK-SAME:      %[[ARG0:[a-z0-9_-]+]]: i32,
// CHECK-SAME:      %[[ARG1:[a-z0-9_-]+]]: i32,
// CHECK-SAME:      %[[ARG2:[a-z0-9_-]+]]: i64) -> (i1, i1, i1) {
// CHECK:           %[[CONSTANT_0:[a-z0-9_-]+]] = arith.constant 1 : i32
// CHECK:           %[[ANDI_0:[a-z0-9_-]+]] = arith.andi %[[ARG0]], %[[CONSTANT_0]] : i32
// CHECK:           %[[CONSTANT_1:[a-z0-9_-]+]] = arith.constant 0 : i32
// CHECK:           %[[CMPI_0:[a-z0-9_-]+]] = arith.cmpi ne, %[[ANDI_0]], %[[CONSTANT_1]] : i32
// CHECK:           %[[CONSTANT_2:[a-z0-9_-]+]] = arith.constant 1 : i32
// CHECK:           %[[ANDI_1:[a-z0-9_-]+]] = arith.andi %[[ARG1]], %[[CONSTANT_2]] : i32
// CHECK:           %[[CONSTANT_3:[a-z0-9_-]+]] = arith.constant 0 : i32
// CHECK:           %[[CMPI_1:[a-z0-9_-]+]] = arith.cmpi ne, %[[ANDI_1]], %[[CONSTANT_3]] : i32
// CHECK:           %[[CONSTANT_4:[a-z0-9_-]+]] = arith.constant 1 : i64
// CHECK:           %[[ANDI_2:[a-z0-9_-]+]] = arith.andi %[[ARG2]], %[[CONSTANT_4]] : i64
// CHECK:           %[[CONSTANT_5:[a-z0-9_-]+]] = arith.constant 0 : i64
// CHECK:           %[[CMPI_2:[a-z0-9_-]+]] = arith.cmpi ne, %[[ANDI_2]], %[[CONSTANT_5]] : i64
// CHECK:           return %[[CMPI_0]], %[[CMPI_1]], %[[CMPI_2]] : i1, i1, i1
// CHECK:         }
func.func private @trunci_to_i1(%a: i8, %b: i32, %c: i64) -> (i1, i1, i1) {
  %0 = arith.trunci %a : i8 to i1
  %1 = arith.trunci %b : i32 to i1
  %2 = arith.trunci %c : i64 to i1
  return %0, %1, %2 : i1, i1, i1
}

// CHECK-LABEL:   func.func @i1_fp(
// CHECK-SAME:                     %[[ARG0:[a-z0-9_-]+]]: i1,
// CHECK-SAME:                     %[[ARG1:[a-z0-9_-]+]]: f64) -> (f64, i1, i1) {
// CHECK:           %[[CONSTANT_0:[a-z0-9_-]+]] = arith.constant -1.000000e+00 : f64
// CHECK:           %[[CONSTANT_1:[a-z0-9_-]+]] = arith.constant 0.000000e+00 : f64
// CHECK:           %[[SELECT_0:[a-z0-9_-]+]] = arith.select %[[ARG0]], %[[CONSTANT_0]], %[[CONSTANT_1]] : f64
// CHECK:           %[[FPTOSI_0:[a-z0-9_-]+]] = arith.fptosi %[[ARG1]] : f64 to i32
// CHECK:           %[[CONSTANT_2:[a-z0-9_-]+]] = arith.constant 1 : i32
// CHECK:           %[[ANDI_0:[a-z0-9_-]+]] = arith.andi %[[FPTOSI_0]], %[[CONSTANT_2]] : i32
// CHECK:           %[[CONSTANT_3:[a-z0-9_-]+]] = arith.constant 0 : i32
// CHECK:           %[[CMPI_0:[a-z0-9_-]+]] = arith.cmpi ne, %[[ANDI_0]], %[[CONSTANT_3]] : i32
// CHECK:           %[[FPTOUI_0:[a-z0-9_-]+]] = arith.fptoui %[[ARG1]] : f64 to i32
// CHECK:           %[[CONSTANT_4:[a-z0-9_-]+]] = arith.constant 1 : i32
// CHECK:           %[[ANDI_1:[a-z0-9_-]+]] = arith.andi %[[FPTOUI_0]], %[[CONSTANT_4]] : i32
// CHECK:           %[[CONSTANT_5:[a-z0-9_-]+]] = arith.constant 0 : i32
// CHECK:           %[[CMPI_1:[a-z0-9_-]+]] = arith.cmpi ne, %[[ANDI_1]], %[[CONSTANT_5]] : i32
// CHECK:           return %[[SELECT_0]], %[[CMPI_0]], %[[CMPI_1]] : f64, i1, i1
// CHECK:         }
func.func @i1_fp(%a: i1, %f: f64) -> (f64, i1, i1) {
  %0 = arith.sitofp %a : i1 to f64
  %1 = arith.fptosi %f : f64 to i1
  %2 = arith.fptoui %f : f64 to i1
  return %0, %1, %2 : f64, i1, i1
}

// CHECK-LABEL:   func.func @i1_index_cast(
// CHECK-SAME:      %[[ARG0:[a-z0-9_-]+]]: i1,
// CHECK-SAME:      %[[ARG1:[a-z0-9_-]+]]: index) -> (index, i1, i1) {
// CHECK:           %[[CONSTANT_0:[a-z0-9_-]+]] = arith.constant -1 : index
// CHECK:           %[[CONSTANT_1:[a-z0-9_-]+]] = arith.constant 0 : index
// CHECK:           %[[SELECT_0:[a-z0-9_-]+]] = arith.select %[[ARG0]], %[[CONSTANT_0]], %[[CONSTANT_1]] : index
// CHECK:           %[[CONSTANT_2:[a-z0-9_-]+]] = arith.constant 1 : index
// CHECK:           %[[ANDI_0:[a-z0-9_-]+]] = arith.andi %[[ARG1]], %[[CONSTANT_2]] : index
// CHECK:           %[[CONSTANT_3:[a-z0-9_-]+]] = arith.constant 0 : index
// CHECK:           %[[CMPI_0:[a-z0-9_-]+]] = arith.cmpi ne, %[[ANDI_0]], %[[CONSTANT_3]] : index
// CHECK:           %[[CONSTANT_4:[a-z0-9_-]+]] = arith.constant 1 : index
// CHECK:           %[[ANDI_1:[a-z0-9_-]+]] = arith.andi %[[ARG1]], %[[CONSTANT_4]] : index
// CHECK:           %[[CONSTANT_5:[a-z0-9_-]+]] = arith.constant 0 : index
// CHECK:           %[[CMPI_1:[a-z0-9_-]+]] = arith.cmpi ne, %[[ANDI_1]], %[[CONSTANT_5]] : index
// CHECK:           return %[[SELECT_0]], %[[CMPI_0]], %[[CMPI_1]] : index, i1, i1
// CHECK:         }
func.func @i1_index_cast(%a: i1, %i: index) -> (index, i1, i1) {
  %0 = arith.index_cast %a : i1 to index
  %1 = arith.index_cast %i : index to i1
  %2 = arith.index_castui %i : index to i1
  return %0, %1, %2 : index, i1, i1
}

//===----------------------------------------------------------------------===//
// Left alone: legal widths, i1 operations that do not depend on the
// representation, wide integers, and integers nested in other types
//===----------------------------------------------------------------------===//

// CHECK-LABEL:   func.func @untouched(
// CHECK-SAME:      %[[ARG0:[a-z0-9_-]+]]: i32,
// CHECK-SAME:      %[[ARG1:[a-z0-9_-]+]]: i64,
// CHECK-SAME:      %[[ARG2:[a-z0-9_-]+]]: i1,
// CHECK-SAME:      %[[ARG3:[a-z0-9_-]+]]: i128,
// CHECK-SAME:      %[[ARG4:[a-z0-9_-]+]]: vector<4xi8>,
// CHECK-SAME:      %[[ARG5:[a-z0-9_-]+]]: memref<4xi8>,
// CHECK-SAME:      %[[ARG6:[a-z0-9_-]+]]: f32) -> (i32, i64, i1, i128, vector<4xi8>, i64, i32, f32, i32, i32) {
// CHECK:           %[[ADDI_0:[a-z0-9_-]+]] = arith.addi %[[ARG0]], %[[ARG0]] overflow<nsw> : i32
// CHECK:           %[[DIVSI_0:[a-z0-9_-]+]] = arith.divsi %[[ARG1]], %[[ARG1]] : i64
// CHECK:           %[[XORI_0:[a-z0-9_-]+]] = arith.xori %[[ARG2]], %[[ARG2]] : i1
// CHECK:           %[[MULI_0:[a-z0-9_-]+]] = arith.muli %[[ARG3]], %[[ARG3]] : i128
// CHECK:           %[[ADDI_1:[a-z0-9_-]+]] = arith.addi %[[ARG4]], %[[ARG4]] : vector<4xi8>
// CHECK:           %[[EXTSI_0:[a-z0-9_-]+]] = arith.extsi %[[ARG0]] : i32 to i64
// CHECK:           %[[TRUNCI_0:[a-z0-9_-]+]] = arith.trunci %[[ARG1]] : i64 to i32
// CHECK:           %[[SITOFP_0:[a-z0-9_-]+]] = arith.sitofp %[[ARG0]] : i32 to f32
// CHECK:           %[[BITCAST_0:[a-z0-9_-]+]] = arith.bitcast %[[ARG6]] : f32 to i32
// CHECK:           %[[EXTUI_0:[a-z0-9_-]+]] = arith.extui %[[ARG2]] : i1 to i32
// CHECK:           memref.dealloc %[[ARG5]] : memref<4xi8>
// CHECK:           return %[[ADDI_0]], %[[DIVSI_0]], %[[XORI_0]], %[[MULI_0]], %[[ADDI_1]], %[[EXTSI_0]], %[[TRUNCI_0]], %[[SITOFP_0]], %[[BITCAST_0]], %[[EXTUI_0]] : i32, i64, i1, i128, vector<4xi8>, i64, i32, f32, i32, i32
// CHECK:         }
func.func @untouched(%a: i32, %b: i64, %c: i1, %d: i128, %v: vector<4xi8>,
                     %m: memref<4xi8>, %f: f32)
    -> (i32, i64, i1, i128, vector<4xi8>, i64, i32, f32, i32, i32) {
  %0 = arith.addi %a, %a overflow<nsw> : i32
  %1 = arith.divsi %b, %b : i64
  %2 = arith.xori %c, %c : i1
  %3 = arith.muli %d, %d : i128
  %4 = arith.addi %v, %v : vector<4xi8>
  %5 = arith.extsi %a : i32 to i64
  %6 = arith.trunci %b : i64 to i32
  %7 = arith.sitofp %a : i32 to f32
  %8 = arith.bitcast %f : f32 to i32
  %9 = arith.extui %c : i1 to i32
  memref.dealloc %m : memref<4xi8>
  return %0, %1, %2, %3, %4, %5, %6, %7, %8, %9
      : i32, i64, i1, i128, vector<4xi8>, i64, i32, f32, i32, i32
}
