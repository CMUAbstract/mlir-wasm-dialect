// RUN: wasm-opt %s --expand-wide-ints | FileCheck %s
//
// An integer of 65 to 127 bits becomes two i64 values (lo, hi) whose bits above
// the integer's width are zero: operations that could set them clear them
// again, and signed operations sign-extend their operands first.

// CHECK-LABEL:   func.func @constant(
// CHECK-SAME:      %[[ARG0:[^ ,:)]+]]: i32) {
// CHECK:           %[[CONSTANT_0:[^ ,:)]+]] = arith.constant -1 : i64
// CHECK:           %[[CONSTANT_1:[^ ,:)]+]] = arith.constant 4294967295 : i64
// CHECK:           wami.store %[[ARG0]], %[[CONSTANT_0]] : i64
// CHECK:           %[[CONSTANT_2:[^ ,:)]+]] = arith.constant 8 : i32
// CHECK:           %[[ADDI_0:[^ ,:)]+]] = arith.addi %[[ARG0]], %[[CONSTANT_2]] : i32
// CHECK:           wami.store %[[ADDI_0]], %[[CONSTANT_1]] : i64
// CHECK:           return
// CHECK:         }
func.func @constant(%p: i32) {
  %k = arith.constant -1 : i96
  %w = arith.extui %k : i96 to i128
  wami.scalar_store %p, %w : i128
  return
}
// CHECK-LABEL:   func.func @add_clears_bits_above_width(
// CHECK-SAME:      %[[ARG0:[^ ,:)]+]]: i64,
// CHECK-SAME:      %[[ARG1:[^ ,:)]+]]: i64,
// CHECK-SAME:      %[[ARG2:[^ ,:)]+]]: i64,
// CHECK-SAME:      %[[ARG3:[^ ,:)]+]]: i64,
// CHECK-SAME:      %[[ARG4:[^ ,:)]+]]: i32) {
// CHECK:           %[[CONSTANT_0:[^ ,:)]+]] = arith.constant 4294967295 : i64
// CHECK:           %[[ANDI_0:[^ ,:)]+]] = arith.andi %[[ARG1]], %[[CONSTANT_0]] : i64
// CHECK:           %[[CONSTANT_1:[^ ,:)]+]] = arith.constant 4294967295 : i64
// CHECK:           %[[ANDI_1:[^ ,:)]+]] = arith.andi %[[ARG3]], %[[CONSTANT_1]] : i64
// CHECK:           %[[ADDI_0:[^ ,:)]+]] = arith.addi %[[ARG0]], %[[ARG2]] : i64
// CHECK:           %[[CMPI_0:[^ ,:)]+]] = arith.cmpi ult, %[[ADDI_0]], %[[ARG0]] : i64
// CHECK:           %[[EXTUI_0:[^ ,:)]+]] = arith.extui %[[CMPI_0]] : i1 to i64
// CHECK:           %[[ADDI_1:[^ ,:)]+]] = arith.addi %[[ANDI_0]], %[[ANDI_1]] : i64
// CHECK:           %[[ADDI_2:[^ ,:)]+]] = arith.addi %[[ADDI_1]], %[[EXTUI_0]] : i64
// CHECK:           %[[CONSTANT_2:[^ ,:)]+]] = arith.constant 4294967295 : i64
// CHECK:           %[[ANDI_2:[^ ,:)]+]] = arith.andi %[[ADDI_2]], %[[CONSTANT_2]] : i64
// CHECK:           wami.store %[[ARG4]], %[[ADDI_0]] : i64
// CHECK:           %[[CONSTANT_3:[^ ,:)]+]] = arith.constant 8 : i32
// CHECK:           %[[ADDI_3:[^ ,:)]+]] = arith.addi %[[ARG4]], %[[CONSTANT_3]] : i32
// CHECK:           wami.store %[[ADDI_3]], %[[ANDI_2]] : i64
// CHECK:           return
// CHECK:         }
func.func @add_clears_bits_above_width(%a: i128, %b: i128, %p: i32) {
  %x = arith.trunci %a : i128 to i96
  %y = arith.trunci %b : i128 to i96
  %s = arith.addi %x, %y : i96
  %w = arith.extui %s : i96 to i128
  wami.scalar_store %p, %w : i128
  return
}
// CHECK-LABEL:   func.func @signed_compare_sign_extends(
// CHECK-SAME:      %[[ARG0:[^ ,:)]+]]: i64,
// CHECK-SAME:      %[[ARG1:[^ ,:)]+]]: i64,
// CHECK-SAME:      %[[ARG2:[^ ,:)]+]]: i64,
// CHECK-SAME:      %[[ARG3:[^ ,:)]+]]: i64) -> i1 {
// CHECK:           %[[CONSTANT_0:[^ ,:)]+]] = arith.constant 63 : i64
// CHECK:           %[[SHLI_0:[^ ,:)]+]] = arith.shli %[[ARG1]], %[[CONSTANT_0]] : i64
// CHECK:           %[[CONSTANT_1:[^ ,:)]+]] = arith.constant 63 : i64
// CHECK:           %[[SHRSI_0:[^ ,:)]+]] = arith.shrsi %[[SHLI_0]], %[[CONSTANT_1]] : i64
// CHECK:           %[[CONSTANT_2:[^ ,:)]+]] = arith.constant 63 : i64
// CHECK:           %[[SHLI_1:[^ ,:)]+]] = arith.shli %[[ARG3]], %[[CONSTANT_2]] : i64
// CHECK:           %[[CONSTANT_3:[^ ,:)]+]] = arith.constant 63 : i64
// CHECK:           %[[SHRSI_1:[^ ,:)]+]] = arith.shrsi %[[SHLI_1]], %[[CONSTANT_3]] : i64
// CHECK:           %[[CMPI_0:[^ ,:)]+]] = arith.cmpi eq, %[[SHRSI_0]], %[[SHRSI_1]] : i64
// CHECK:           %[[CMPI_1:[^ ,:)]+]] = arith.cmpi ult, %[[ARG0]], %[[ARG2]] : i64
// CHECK:           %[[CMPI_2:[^ ,:)]+]] = arith.cmpi slt, %[[SHRSI_0]], %[[SHRSI_1]] : i64
// CHECK:           %[[SELECT_0:[^ ,:)]+]] = arith.select %[[CMPI_0]], %[[CMPI_1]], %[[CMPI_2]] : i1
// CHECK:           return %[[SELECT_0]] : i1
// CHECK:         }
func.func @signed_compare_sign_extends(%x: i65, %y: i65) -> i1 {
  %c = arith.cmpi slt, %x, %y : i65
  return %c : i1
}
// CHECK-LABEL:   func.func @unsigned_compare(
// CHECK-SAME:      %[[ARG0:[^ ,:)]+]]: i64,
// CHECK-SAME:      %[[ARG1:[^ ,:)]+]]: i64,
// CHECK-SAME:      %[[ARG2:[^ ,:)]+]]: i64,
// CHECK-SAME:      %[[ARG3:[^ ,:)]+]]: i64) -> i1 {
// CHECK:           %[[CMPI_0:[^ ,:)]+]] = arith.cmpi eq, %[[ARG1]], %[[ARG3]] : i64
// CHECK:           %[[CMPI_1:[^ ,:)]+]] = arith.cmpi ult, %[[ARG0]], %[[ARG2]] : i64
// CHECK:           %[[CMPI_2:[^ ,:)]+]] = arith.cmpi ult, %[[ARG1]], %[[ARG3]] : i64
// CHECK:           %[[SELECT_0:[^ ,:)]+]] = arith.select %[[CMPI_0]], %[[CMPI_1]], %[[CMPI_2]] : i1
// CHECK:           return %[[SELECT_0]] : i1
// CHECK:         }
func.func @unsigned_compare(%x: i65, %y: i65) -> i1 {
  %c = arith.cmpi ult, %x, %y : i65
  return %c : i1
}
// CHECK-LABEL:   func.func @signed_division_sign_extends(
// CHECK-SAME:      %[[ARG0:[^ ,:)]+]]: i64,
// CHECK-SAME:      %[[ARG1:[^ ,:)]+]]: i64,
// CHECK-SAME:      %[[ARG2:[^ ,:)]+]]: i64,
// CHECK-SAME:      %[[ARG3:[^ ,:)]+]]: i64) -> i64 {
// CHECK:           %[[CONSTANT_0:[^ ,:)]+]] = arith.constant 32 : i64
// CHECK:           %[[SHLI_0:[^ ,:)]+]] = arith.shli %[[ARG1]], %[[CONSTANT_0]] : i64
// CHECK:           %[[CONSTANT_1:[^ ,:)]+]] = arith.constant 32 : i64
// CHECK:           %[[SHRSI_0:[^ ,:)]+]] = arith.shrsi %[[SHLI_0]], %[[CONSTANT_1]] : i64
// CHECK:           %[[CONSTANT_2:[^ ,:)]+]] = arith.constant 32 : i64
// CHECK:           %[[SHLI_1:[^ ,:)]+]] = arith.shli %[[ARG3]], %[[CONSTANT_2]] : i64
// CHECK:           %[[CONSTANT_3:[^ ,:)]+]] = arith.constant 32 : i64
// CHECK:           %[[SHRSI_1:[^ ,:)]+]] = arith.shrsi %[[SHLI_1]], %[[CONSTANT_3]] : i64
// CHECK:           %[[ALLOCA_0:[^ ,:)]+]] = wami.alloca size 16 align 16 : i32
// CHECK:           call @__divti3(%[[ALLOCA_0]], %[[ARG0]], %[[SHRSI_0]], %[[ARG2]], %[[SHRSI_1]]) : (i32, i64, i64, i64, i64) -> ()
// CHECK:           %[[LOAD_0:[^ ,:)]+]] = wami.load %[[ALLOCA_0]] : i64
// CHECK:           %[[CONSTANT_4:[^ ,:)]+]] = arith.constant 8 : i32
// CHECK:           %[[ADDI_0:[^ ,:)]+]] = arith.addi %[[ALLOCA_0]], %[[CONSTANT_4]] : i32
// CHECK:           %[[LOAD_1:[^ ,:)]+]] = wami.load %[[ADDI_0]] : i64
// CHECK:           %[[CONSTANT_5:[^ ,:)]+]] = arith.constant 4294967295 : i64
// CHECK:           %[[ANDI_0:[^ ,:)]+]] = arith.andi %[[LOAD_1]], %[[CONSTANT_5]] : i64
// CHECK:           return %[[LOAD_0]] : i64
// CHECK:         }
func.func @signed_division_sign_extends(%x: i96, %y: i96) -> i64 {
  %q = arith.divsi %x, %y : i96
  %r = arith.trunci %q : i96 to i64
  return %r : i64
}
// CHECK-LABEL:   func.func @unsigned_division(
// CHECK-SAME:      %[[ARG0:[^ ,:)]+]]: i64,
// CHECK-SAME:      %[[ARG1:[^ ,:)]+]]: i64,
// CHECK-SAME:      %[[ARG2:[^ ,:)]+]]: i64,
// CHECK-SAME:      %[[ARG3:[^ ,:)]+]]: i64) -> i64 {
// CHECK:           %[[ALLOCA_0:[^ ,:)]+]] = wami.alloca size 16 align 16 : i32
// CHECK:           call @__udivti3(%[[ALLOCA_0]], %[[ARG0]], %[[ARG1]], %[[ARG2]], %[[ARG3]]) : (i32, i64, i64, i64, i64) -> ()
// CHECK:           %[[LOAD_0:[^ ,:)]+]] = wami.load %[[ALLOCA_0]] : i64
// CHECK:           %[[CONSTANT_0:[^ ,:)]+]] = arith.constant 8 : i32
// CHECK:           %[[ADDI_0:[^ ,:)]+]] = arith.addi %[[ALLOCA_0]], %[[CONSTANT_0]] : i32
// CHECK:           %[[LOAD_1:[^ ,:)]+]] = wami.load %[[ADDI_0]] : i64
// CHECK:           %[[CONSTANT_1:[^ ,:)]+]] = arith.constant 4294967295 : i64
// CHECK:           %[[ANDI_0:[^ ,:)]+]] = arith.andi %[[LOAD_1]], %[[CONSTANT_1]] : i64
// CHECK:           return %[[LOAD_0]] : i64
// CHECK:         }
func.func @unsigned_division(%x: i96, %y: i96) -> i64 {
  %q = arith.divui %x, %y : i96
  %r = arith.trunci %q : i96 to i64
  return %r : i64
}
// CHECK-LABEL:   func.func @shift_left_by_constant(
// CHECK-SAME:      %[[ARG0:[^ ,:)]+]]: i64,
// CHECK-SAME:      %[[ARG1:[^ ,:)]+]]: i64) -> i1 {
// CHECK:           %[[CONSTANT_0:[^ ,:)]+]] = arith.constant 40 : i64
// CHECK:           %[[CONSTANT_1:[^ ,:)]+]] = arith.constant 0 : i64
// CHECK:           %[[CONSTANT_2:[^ ,:)]+]] = arith.constant 40 : i64
// CHECK:           %[[SHLI_0:[^ ,:)]+]] = arith.shli %[[ARG0]], %[[CONSTANT_2]] : i64
// CHECK:           %[[CONSTANT_3:[^ ,:)]+]] = arith.constant 40 : i64
// CHECK:           %[[SHLI_1:[^ ,:)]+]] = arith.shli %[[ARG1]], %[[CONSTANT_3]] : i64
// CHECK:           %[[CONSTANT_4:[^ ,:)]+]] = arith.constant 24 : i64
// CHECK:           %[[SHRUI_0:[^ ,:)]+]] = arith.shrui %[[ARG0]], %[[CONSTANT_4]] : i64
// CHECK:           %[[ORI_0:[^ ,:)]+]] = arith.ori %[[SHLI_1]], %[[SHRUI_0]] : i64
// CHECK:           %[[CONSTANT_5:[^ ,:)]+]] = arith.constant 4294967295 : i64
// CHECK:           %[[ANDI_0:[^ ,:)]+]] = arith.andi %[[ORI_0]], %[[CONSTANT_5]] : i64
// CHECK:           %[[TRUNCI_0:[^ ,:)]+]] = arith.trunci %[[SHLI_0]] : i64 to i1
// CHECK:           return %[[TRUNCI_0]] : i1
// CHECK:         }
func.func @shift_left_by_constant(%x: i96) -> i1 {
  %n = arith.constant 40 : i96
  %s = arith.shli %x, %n : i96
  %r = arith.trunci %s : i96 to i1
  return %r : i1
}
// CHECK-LABEL:   func.func @arithmetic_shift_right(
// CHECK-SAME:      %[[ARG0:[^ ,:)]+]]: i64,
// CHECK-SAME:      %[[ARG1:[^ ,:)]+]]: i64,
// CHECK-SAME:      %[[ARG2:[^ ,:)]+]]: i64,
// CHECK-SAME:      %[[ARG3:[^ ,:)]+]]: i64) -> i64 {
// CHECK:           %[[CONSTANT_0:[^ ,:)]+]] = arith.constant 32 : i64
// CHECK:           %[[SHLI_0:[^ ,:)]+]] = arith.shli %[[ARG1]], %[[CONSTANT_0]] : i64
// CHECK:           %[[CONSTANT_1:[^ ,:)]+]] = arith.constant 32 : i64
// CHECK:           %[[SHRSI_0:[^ ,:)]+]] = arith.shrsi %[[SHLI_0]], %[[CONSTANT_1]] : i64
// CHECK:           %[[TRUNCI_0:[^ ,:)]+]] = arith.trunci %[[ARG2]] : i64 to i32
// CHECK:           %[[ALLOCA_0:[^ ,:)]+]] = wami.alloca size 16 align 16 : i32
// CHECK:           call @__ashrti3(%[[ALLOCA_0]], %[[ARG0]], %[[SHRSI_0]], %[[TRUNCI_0]]) : (i32, i64, i64, i32) -> ()
// CHECK:           %[[LOAD_0:[^ ,:)]+]] = wami.load %[[ALLOCA_0]] : i64
// CHECK:           %[[CONSTANT_2:[^ ,:)]+]] = arith.constant 8 : i32
// CHECK:           %[[ADDI_0:[^ ,:)]+]] = arith.addi %[[ALLOCA_0]], %[[CONSTANT_2]] : i32
// CHECK:           %[[LOAD_1:[^ ,:)]+]] = wami.load %[[ADDI_0]] : i64
// CHECK:           %[[CONSTANT_3:[^ ,:)]+]] = arith.constant 4294967295 : i64
// CHECK:           %[[ANDI_0:[^ ,:)]+]] = arith.andi %[[LOAD_1]], %[[CONSTANT_3]] : i64
// CHECK:           return %[[LOAD_0]] : i64
// CHECK:         }
func.func @arithmetic_shift_right(%x: i96, %n: i96) -> i64 {
  %s = arith.shrsi %x, %n : i96
  %r = arith.trunci %s : i96 to i64
  return %r : i64
}
// CHECK-LABEL:   func.func @sign_extension_from_narrow(
// CHECK-SAME:      %[[ARG0:[^ ,:)]+]]: i32) -> i1 {
// CHECK:           %[[EXTSI_0:[^ ,:)]+]] = arith.extsi %[[ARG0]] : i32 to i64
// CHECK:           %[[CONSTANT_0:[^ ,:)]+]] = arith.constant 63 : i64
// CHECK:           %[[SHRSI_0:[^ ,:)]+]] = arith.shrsi %[[EXTSI_0]], %[[CONSTANT_0]] : i64
// CHECK:           %[[CONSTANT_1:[^ ,:)]+]] = arith.constant 1 : i64
// CHECK:           %[[ANDI_0:[^ ,:)]+]] = arith.andi %[[SHRSI_0]], %[[CONSTANT_1]] : i64
// CHECK:           %[[CONSTANT_2:[^ ,:)]+]] = arith.constant 0 : i64
// CHECK:           %[[CONSTANT_3:[^ ,:)]+]] = arith.constant 0 : i64
// CHECK:           %[[XORI_0:[^ ,:)]+]] = arith.xori %[[EXTSI_0]], %[[CONSTANT_2]] : i64
// CHECK:           %[[XORI_1:[^ ,:)]+]] = arith.xori %[[ANDI_0]], %[[CONSTANT_3]] : i64
// CHECK:           %[[ORI_0:[^ ,:)]+]] = arith.ori %[[XORI_0]], %[[XORI_1]] : i64
// CHECK:           %[[CONSTANT_4:[^ ,:)]+]] = arith.constant 0 : i64
// CHECK:           %[[CMPI_0:[^ ,:)]+]] = arith.cmpi eq, %[[ORI_0]], %[[CONSTANT_4]] : i64
// CHECK:           return %[[CMPI_0]] : i1
// CHECK:         }
func.func @sign_extension_from_narrow(%x: i32) -> i1 {
  %e = arith.extsi %x : i32 to i65
  %k = arith.constant 0 : i65
  %c = arith.cmpi eq, %e, %k : i65
  return %c : i1
}
// CHECK-LABEL:   func.func @sign_extension_between_wide_types(
// CHECK-SAME:      %[[ARG0:[^ ,:)]+]]: i64,
// CHECK-SAME:      %[[ARG1:[^ ,:)]+]]: i64,
// CHECK-SAME:      %[[ARG2:[^ ,:)]+]]: i32) {
// CHECK:           %[[CONSTANT_0:[^ ,:)]+]] = arith.constant 63 : i64
// CHECK:           %[[SHLI_0:[^ ,:)]+]] = arith.shli %[[ARG1]], %[[CONSTANT_0]] : i64
// CHECK:           %[[CONSTANT_1:[^ ,:)]+]] = arith.constant 63 : i64
// CHECK:           %[[SHRSI_0:[^ ,:)]+]] = arith.shrsi %[[SHLI_0]], %[[CONSTANT_1]] : i64
// CHECK:           wami.store %[[ARG2]], %[[ARG0]] : i64
// CHECK:           %[[CONSTANT_2:[^ ,:)]+]] = arith.constant 8 : i32
// CHECK:           %[[ADDI_0:[^ ,:)]+]] = arith.addi %[[ARG2]], %[[CONSTANT_2]] : i32
// CHECK:           wami.store %[[ADDI_0]], %[[SHRSI_0]] : i64
// CHECK:           return
// CHECK:         }
func.func @sign_extension_between_wide_types(%x: i65, %p: i32) {
  %e = arith.extsi %x : i65 to i128
  wami.scalar_store %p, %e : i128
  return
}
// CHECK-LABEL:   func.func @zero_extension_between_wide_types(
// CHECK-SAME:      %[[ARG0:[^ ,:)]+]]: i64,
// CHECK-SAME:      %[[ARG1:[^ ,:)]+]]: i64,
// CHECK-SAME:      %[[ARG2:[^ ,:)]+]]: i32) {
// CHECK:           wami.store %[[ARG2]], %[[ARG0]] : i64
// CHECK:           %[[CONSTANT_0:[^ ,:)]+]] = arith.constant 8 : i32
// CHECK:           %[[ADDI_0:[^ ,:)]+]] = arith.addi %[[ARG2]], %[[CONSTANT_0]] : i32
// CHECK:           wami.store %[[ADDI_0]], %[[ARG1]] : i64
// CHECK:           return
// CHECK:         }
func.func @zero_extension_between_wide_types(%x: i65, %p: i32) {
  %e = arith.extui %x : i65 to i128
  wami.scalar_store %p, %e : i128
  return
}
// CHECK-LABEL:   func.func @truncation_between_wide_types(
// CHECK-SAME:      %[[ARG0:[^ ,:)]+]]: i64,
// CHECK-SAME:      %[[ARG1:[^ ,:)]+]]: i64,
// CHECK-SAME:      %[[ARG2:[^ ,:)]+]]: i64,
// CHECK-SAME:      %[[ARG3:[^ ,:)]+]]: i64) -> i1 {
// CHECK:           %[[CONSTANT_0:[^ ,:)]+]] = arith.constant 1 : i64
// CHECK:           %[[ANDI_0:[^ ,:)]+]] = arith.andi %[[ARG1]], %[[CONSTANT_0]] : i64
// CHECK:           %[[XORI_0:[^ ,:)]+]] = arith.xori %[[ARG0]], %[[ARG2]] : i64
// CHECK:           %[[XORI_1:[^ ,:)]+]] = arith.xori %[[ANDI_0]], %[[ARG3]] : i64
// CHECK:           %[[ORI_0:[^ ,:)]+]] = arith.ori %[[XORI_0]], %[[XORI_1]] : i64
// CHECK:           %[[CONSTANT_1:[^ ,:)]+]] = arith.constant 0 : i64
// CHECK:           %[[CMPI_0:[^ ,:)]+]] = arith.cmpi eq, %[[ORI_0]], %[[CONSTANT_1]] : i64
// CHECK:           return %[[CMPI_0]] : i1
// CHECK:         }
func.func @truncation_between_wide_types(%x: i128, %y: i65) -> i1 {
  %t = arith.trunci %x : i128 to i65
  %c = arith.cmpi eq, %t, %y : i65
  return %c : i1
}
// CHECK-LABEL:   func.func @leading_zeros(
// CHECK-SAME:      %[[ARG0:[^ ,:)]+]]: i64,
// CHECK-SAME:      %[[ARG1:[^ ,:)]+]]: i64) -> i64 {
// CHECK:           %[[CONSTANT_0:[^ ,:)]+]] = arith.constant 0 : i64
// CHECK:           %[[CMPI_0:[^ ,:)]+]] = arith.cmpi eq, %[[ARG1]], %[[CONSTANT_0]] : i64
// CHECK:           %[[CTLZ_0:[^ ,:)]+]] = math.ctlz %[[ARG0]] : i64
// CHECK:           %[[CONSTANT_1:[^ ,:)]+]] = arith.constant 64 : i64
// CHECK:           %[[ADDI_0:[^ ,:)]+]] = arith.addi %[[CTLZ_0]], %[[CONSTANT_1]] : i64
// CHECK:           %[[CTLZ_1:[^ ,:)]+]] = math.ctlz %[[ARG1]] : i64
// CHECK:           %[[SELECT_0:[^ ,:)]+]] = arith.select %[[CMPI_0]], %[[ADDI_0]], %[[CTLZ_1]] : i64
// CHECK:           %[[CONSTANT_2:[^ ,:)]+]] = arith.constant 32 : i64
// CHECK:           %[[SUBI_0:[^ ,:)]+]] = arith.subi %[[SELECT_0]], %[[CONSTANT_2]] : i64
// CHECK:           %[[CONSTANT_3:[^ ,:)]+]] = arith.constant 0 : i64
// CHECK:           return %[[SUBI_0]] : i64
// CHECK:         }
func.func @leading_zeros(%x: i96) -> i64 {
  %n = math.ctlz %x : i96
  %r = arith.trunci %n : i96 to i64
  return %r : i64
}
// CHECK-LABEL:   func.func @trailing_zeros(
// CHECK-SAME:      %[[ARG0:[^ ,:)]+]]: i64,
// CHECK-SAME:      %[[ARG1:[^ ,:)]+]]: i64) -> i64 {
// CHECK:           %[[CONSTANT_0:[^ ,:)]+]] = arith.constant 4294967296 : i64
// CHECK:           %[[ORI_0:[^ ,:)]+]] = arith.ori %[[ARG1]], %[[CONSTANT_0]] : i64
// CHECK:           %[[CONSTANT_1:[^ ,:)]+]] = arith.constant 0 : i64
// CHECK:           %[[CMPI_0:[^ ,:)]+]] = arith.cmpi eq, %[[ARG0]], %[[CONSTANT_1]] : i64
// CHECK:           %[[CTTZ_0:[^ ,:)]+]] = math.cttz %[[ORI_0]] : i64
// CHECK:           %[[CONSTANT_2:[^ ,:)]+]] = arith.constant 64 : i64
// CHECK:           %[[ADDI_0:[^ ,:)]+]] = arith.addi %[[CTTZ_0]], %[[CONSTANT_2]] : i64
// CHECK:           %[[CTTZ_1:[^ ,:)]+]] = math.cttz %[[ARG0]] : i64
// CHECK:           %[[SELECT_0:[^ ,:)]+]] = arith.select %[[CMPI_0]], %[[ADDI_0]], %[[CTTZ_1]] : i64
// CHECK:           %[[CONSTANT_3:[^ ,:)]+]] = arith.constant 0 : i64
// CHECK:           return %[[SELECT_0]] : i64
// CHECK:         }
func.func @trailing_zeros(%x: i96) -> i64 {
  %n = math.cttz %x : i96
  %r = arith.trunci %n : i96 to i64
  return %r : i64
}
// CHECK-LABEL:   func.func @signed_to_float(
// CHECK-SAME:      %[[ARG0:[^ ,:)]+]]: i64,
// CHECK-SAME:      %[[ARG1:[^ ,:)]+]]: i64) -> f64 {
// CHECK:           %[[CONSTANT_0:[^ ,:)]+]] = arith.constant 32 : i64
// CHECK:           %[[SHLI_0:[^ ,:)]+]] = arith.shli %[[ARG1]], %[[CONSTANT_0]] : i64
// CHECK:           %[[CONSTANT_1:[^ ,:)]+]] = arith.constant 32 : i64
// CHECK:           %[[SHRSI_0:[^ ,:)]+]] = arith.shrsi %[[SHLI_0]], %[[CONSTANT_1]] : i64
// CHECK:           %[[VAL_0:[^ ,:)]+]] = call @__floattidf(%[[ARG0]], %[[SHRSI_0]]) : (i64, i64) -> f64
// CHECK:           return %[[VAL_0]] : f64
// CHECK:         }
func.func @signed_to_float(%x: i96) -> f64 {
  %f = arith.sitofp %x : i96 to f64
  return %f : f64
}
// CHECK-LABEL:   func.func @float_to_signed(
// CHECK-SAME:      %[[ARG0:[^ ,:)]+]]: f64) -> i64 {
// CHECK:           %[[ALLOCA_0:[^ ,:)]+]] = wami.alloca size 16 align 16 : i32
// CHECK:           call @__fixdfti(%[[ALLOCA_0]], %[[ARG0]]) : (i32, f64) -> ()
// CHECK:           %[[LOAD_0:[^ ,:)]+]] = wami.load %[[ALLOCA_0]] : i64
// CHECK:           %[[CONSTANT_0:[^ ,:)]+]] = arith.constant 8 : i32
// CHECK:           %[[ADDI_0:[^ ,:)]+]] = arith.addi %[[ALLOCA_0]], %[[CONSTANT_0]] : i32
// CHECK:           %[[LOAD_1:[^ ,:)]+]] = wami.load %[[ADDI_0]] : i64
// CHECK:           %[[CONSTANT_1:[^ ,:)]+]] = arith.constant 4294967295 : i64
// CHECK:           %[[ANDI_0:[^ ,:)]+]] = arith.andi %[[LOAD_1]], %[[CONSTANT_1]] : i64
// CHECK:           return %[[LOAD_0]] : i64
// CHECK:         }
func.func @float_to_signed(%f: f64) -> i64 {
  %x = arith.fptosi %f : f64 to i96
  %r = arith.trunci %x : i96 to i64
  return %r : i64
}
// CHECK-LABEL:   func.func @overflow_check_of_64_bit_multiplication(
// CHECK-SAME:      %[[ARG0:[^ ,:)]+]]: i64,
// CHECK-SAME:      %[[ARG1:[^ ,:)]+]]: i64) -> (i64, i1) {
// CHECK:           %[[CONSTANT_0:[^ ,:)]+]] = arith.constant 63 : i64
// CHECK:           %[[SHRSI_0:[^ ,:)]+]] = arith.shrsi %[[ARG0]], %[[CONSTANT_0]] : i64
// CHECK:           %[[CONSTANT_1:[^ ,:)]+]] = arith.constant 63 : i64
// CHECK:           %[[SHRSI_1:[^ ,:)]+]] = arith.shrsi %[[ARG1]], %[[CONSTANT_1]] : i64
// CHECK:           %[[ALLOCA_0:[^ ,:)]+]] = wami.alloca size 16 align 16 : i32
// CHECK:           call @__multi3(%[[ALLOCA_0]], %[[ARG0]], %[[SHRSI_0]], %[[ARG1]], %[[SHRSI_1]]) : (i32, i64, i64, i64, i64) -> ()
// CHECK:           %[[LOAD_0:[^ ,:)]+]] = wami.load %[[ALLOCA_0]] : i64
// CHECK:           %[[CONSTANT_2:[^ ,:)]+]] = arith.constant 8 : i32
// CHECK:           %[[ADDI_0:[^ ,:)]+]] = arith.addi %[[ALLOCA_0]], %[[CONSTANT_2]] : i32
// CHECK:           %[[LOAD_1:[^ ,:)]+]] = wami.load %[[ADDI_0]] : i64
// CHECK:           %[[CONSTANT_3:[^ ,:)]+]] = arith.constant 63 : i64
// CHECK:           %[[SHRSI_2:[^ ,:)]+]] = arith.shrsi %[[LOAD_0]], %[[CONSTANT_3]] : i64
// CHECK:           %[[XORI_0:[^ ,:)]+]] = arith.xori %[[LOAD_0]], %[[LOAD_0]] : i64
// CHECK:           %[[XORI_1:[^ ,:)]+]] = arith.xori %[[LOAD_1]], %[[SHRSI_2]] : i64
// CHECK:           %[[ORI_0:[^ ,:)]+]] = arith.ori %[[XORI_0]], %[[XORI_1]] : i64
// CHECK:           %[[CONSTANT_4:[^ ,:)]+]] = arith.constant 0 : i64
// CHECK:           %[[CMPI_0:[^ ,:)]+]] = arith.cmpi ne, %[[ORI_0]], %[[CONSTANT_4]] : i64
// CHECK:           return %[[LOAD_0]], %[[CMPI_0]] : i64, i1
// CHECK:         }
func.func @overflow_check_of_64_bit_multiplication(%x: i64, %y: i64) -> (i64, i1) {
  %wx = arith.extsi %x : i64 to i128
  %wy = arith.extsi %y : i64 to i128
  %product = arith.muli %wx, %wy : i128
  %low = arith.trunci %product : i128 to i64
  %round_trip = arith.extsi %low : i64 to i128
  %overflow = arith.cmpi ne, %product, %round_trip : i128
  return %low, %overflow : i64, i1
}
// CHECK-LABEL:   func.func @overflow_check_of_64_bit_addition(
// CHECK-SAME:      %[[ARG0:[^ ,:)]+]]: i64,
// CHECK-SAME:      %[[ARG1:[^ ,:)]+]]: i64) -> (i64, i1) {
// CHECK:           %[[CONSTANT_0:[^ ,:)]+]] = arith.constant 0 : i64
// CHECK:           %[[CONSTANT_1:[^ ,:)]+]] = arith.constant 0 : i64
// CHECK:           %[[ADDI_0:[^ ,:)]+]] = arith.addi %[[ARG0]], %[[ARG1]] : i64
// CHECK:           %[[CMPI_0:[^ ,:)]+]] = arith.cmpi ult, %[[ADDI_0]], %[[ARG0]] : i64
// CHECK:           %[[EXTUI_0:[^ ,:)]+]] = arith.extui %[[CMPI_0]] : i1 to i64
// CHECK:           %[[ADDI_1:[^ ,:)]+]] = arith.addi %[[CONSTANT_0]], %[[CONSTANT_1]] : i64
// CHECK:           %[[ADDI_2:[^ ,:)]+]] = arith.addi %[[ADDI_1]], %[[EXTUI_0]] : i64
// CHECK:           %[[CONSTANT_2:[^ ,:)]+]] = arith.constant 1 : i64
// CHECK:           %[[ANDI_0:[^ ,:)]+]] = arith.andi %[[ADDI_2]], %[[CONSTANT_2]] : i64
// CHECK:           %[[CONSTANT_3:[^ ,:)]+]] = arith.constant -1 : i64
// CHECK:           %[[CONSTANT_4:[^ ,:)]+]] = arith.constant 0 : i64
// CHECK:           %[[CMPI_1:[^ ,:)]+]] = arith.cmpi eq, %[[ANDI_0]], %[[CONSTANT_4]] : i64
// CHECK:           %[[CMPI_2:[^ ,:)]+]] = arith.cmpi ugt, %[[ADDI_0]], %[[CONSTANT_3]] : i64
// CHECK:           %[[CMPI_3:[^ ,:)]+]] = arith.cmpi ugt, %[[ANDI_0]], %[[CONSTANT_4]] : i64
// CHECK:           %[[SELECT_0:[^ ,:)]+]] = arith.select %[[CMPI_1]], %[[CMPI_2]], %[[CMPI_3]] : i1
// CHECK:           return %[[ADDI_0]], %[[SELECT_0]] : i64, i1
// CHECK:         }
// CHECK:         func.func private @__divti3(i32, i64, i64, i64, i64)
// CHECK:         func.func private @__udivti3(i32, i64, i64, i64, i64)
// CHECK:         func.func private @__ashrti3(i32, i64, i64, i32)
// CHECK:         func.func private @__floattidf(i64, i64) -> f64
// CHECK:         func.func private @__fixdfti(i32, f64)
// CHECK:         func.func private @__multi3(i32, i64, i64, i64, i64)
func.func @overflow_check_of_64_bit_addition(%x: i64, %y: i64) -> (i64, i1) {
  %wx = arith.extui %x : i64 to i65
  %wy = arith.extui %y : i64 to i65
  %sum = arith.addi %wx, %wy : i65
  %low = arith.trunci %sum : i65 to i64
  %limit = arith.constant 18446744073709551615 : i65
  %overflow = arith.cmpi ugt, %sum, %limit : i65
  return %low, %overflow : i64, i1
}
