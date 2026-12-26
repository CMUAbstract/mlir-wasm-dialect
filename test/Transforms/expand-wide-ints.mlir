// RUN: wasm-opt %s --expand-wide-ints | FileCheck %s
//
// An i128 becomes two i64 values in the order (lo, hi).

// CHECK-LABEL:   func.func @constant() -> i64 {
// CHECK:           %[[CONSTANT_0:[^ ,:)]+]] = arith.constant 5 : i64
// CHECK:           %[[CONSTANT_1:[^ ,:)]+]] = arith.constant 7 : i64
// CHECK:           %[[CONSTANT_2:[^ ,:)]+]] = arith.constant -2 : i64
// CHECK:           %[[CONSTANT_3:[^ ,:)]+]] = arith.constant -1 : i64
// CHECK:           %[[XORI_0:[^ ,:)]+]] = arith.xori %[[CONSTANT_0]], %[[CONSTANT_2]] : i64
// CHECK:           %[[XORI_1:[^ ,:)]+]] = arith.xori %[[CONSTANT_1]], %[[CONSTANT_3]] : i64
// CHECK:           return %[[XORI_0]] : i64
// CHECK:         }
func.func @constant() -> i64 {
  %k = arith.constant 0x00000000000000070000000000000005 : i128
  %m = arith.constant -2 : i128
  %x = arith.xori %k, %m : i128
  %r = arith.trunci %x : i128 to i64
  return %r : i64
}
// CHECK-LABEL:   func.func @bitwise(
// CHECK-SAME:      %[[ARG0:[^ ,:)]+]]: i64,
// CHECK-SAME:      %[[ARG1:[^ ,:)]+]]: i64,
// CHECK-SAME:      %[[ARG2:[^ ,:)]+]]: i64,
// CHECK-SAME:      %[[ARG3:[^ ,:)]+]]: i64,
// CHECK-SAME:      %[[ARG4:[^ ,:)]+]]: i32) {
// CHECK:           %[[ANDI_0:[^ ,:)]+]] = arith.andi %[[ARG0]], %[[ARG2]] : i64
// CHECK:           %[[ANDI_1:[^ ,:)]+]] = arith.andi %[[ARG1]], %[[ARG3]] : i64
// CHECK:           %[[ORI_0:[^ ,:)]+]] = arith.ori %[[ANDI_0]], %[[ARG2]] : i64
// CHECK:           %[[ORI_1:[^ ,:)]+]] = arith.ori %[[ANDI_1]], %[[ARG3]] : i64
// CHECK:           %[[XORI_0:[^ ,:)]+]] = arith.xori %[[ORI_0]], %[[ARG0]] : i64
// CHECK:           %[[XORI_1:[^ ,:)]+]] = arith.xori %[[ORI_1]], %[[ARG1]] : i64
// CHECK:           wami.store %[[ARG4]], %[[XORI_0]] : i64
// CHECK:           %[[CONSTANT_0:[^ ,:)]+]] = arith.constant 8 : i32
// CHECK:           %[[ADDI_0:[^ ,:)]+]] = arith.addi %[[ARG4]], %[[CONSTANT_0]] : i32
// CHECK:           wami.store %[[ADDI_0]], %[[XORI_1]] : i64
// CHECK:           return
// CHECK:         }
func.func @bitwise(%a: i128, %b: i128, %p: i32) {
  %0 = arith.andi %a, %b : i128
  %1 = arith.ori %0, %b : i128
  %2 = arith.xori %1, %a : i128
  wami.scalar_store %p, %2 : i128
  return
}
// CHECK-LABEL:   func.func @add(
// CHECK-SAME:                   %[[ARG0:[^ ,:)]+]]: i64,
// CHECK-SAME:                   %[[ARG1:[^ ,:)]+]]: i64,
// CHECK-SAME:                   %[[ARG2:[^ ,:)]+]]: i64,
// CHECK-SAME:                   %[[ARG3:[^ ,:)]+]]: i64,
// CHECK-SAME:                   %[[ARG4:[^ ,:)]+]]: i32) {
// CHECK:           %[[ADDI_0:[^ ,:)]+]] = arith.addi %[[ARG0]], %[[ARG2]] : i64
// CHECK:           %[[CMPI_0:[^ ,:)]+]] = arith.cmpi ult, %[[ADDI_0]], %[[ARG0]] : i64
// CHECK:           %[[EXTUI_0:[^ ,:)]+]] = arith.extui %[[CMPI_0]] : i1 to i64
// CHECK:           %[[ADDI_1:[^ ,:)]+]] = arith.addi %[[ARG1]], %[[ARG3]] : i64
// CHECK:           %[[ADDI_2:[^ ,:)]+]] = arith.addi %[[ADDI_1]], %[[EXTUI_0]] : i64
// CHECK:           wami.store %[[ARG4]], %[[ADDI_0]] : i64
// CHECK:           %[[CONSTANT_0:[^ ,:)]+]] = arith.constant 8 : i32
// CHECK:           %[[ADDI_3:[^ ,:)]+]] = arith.addi %[[ARG4]], %[[CONSTANT_0]] : i32
// CHECK:           wami.store %[[ADDI_3]], %[[ADDI_2]] : i64
// CHECK:           return
// CHECK:         }
func.func @add(%a: i128, %b: i128, %p: i32) {
  %0 = arith.addi %a, %b : i128
  wami.scalar_store %p, %0 : i128
  return
}
// CHECK-LABEL:   func.func @sub(
// CHECK-SAME:                   %[[ARG0:[^ ,:)]+]]: i64,
// CHECK-SAME:                   %[[ARG1:[^ ,:)]+]]: i64,
// CHECK-SAME:                   %[[ARG2:[^ ,:)]+]]: i64,
// CHECK-SAME:                   %[[ARG3:[^ ,:)]+]]: i64,
// CHECK-SAME:                   %[[ARG4:[^ ,:)]+]]: i32) {
// CHECK:           %[[CMPI_0:[^ ,:)]+]] = arith.cmpi ult, %[[ARG0]], %[[ARG2]] : i64
// CHECK:           %[[EXTUI_0:[^ ,:)]+]] = arith.extui %[[CMPI_0]] : i1 to i64
// CHECK:           %[[SUBI_0:[^ ,:)]+]] = arith.subi %[[ARG0]], %[[ARG2]] : i64
// CHECK:           %[[SUBI_1:[^ ,:)]+]] = arith.subi %[[ARG1]], %[[ARG3]] : i64
// CHECK:           %[[SUBI_2:[^ ,:)]+]] = arith.subi %[[SUBI_1]], %[[EXTUI_0]] : i64
// CHECK:           wami.store %[[ARG4]], %[[SUBI_0]] : i64
// CHECK:           %[[CONSTANT_0:[^ ,:)]+]] = arith.constant 8 : i32
// CHECK:           %[[ADDI_0:[^ ,:)]+]] = arith.addi %[[ARG4]], %[[CONSTANT_0]] : i32
// CHECK:           wami.store %[[ADDI_0]], %[[SUBI_2]] : i64
// CHECK:           return
// CHECK:         }
func.func @sub(%a: i128, %b: i128, %p: i32) {
  %0 = arith.subi %a, %b : i128
  wami.scalar_store %p, %0 : i128
  return
}
// CHECK-LABEL:   func.func @mul_div_rem(
// CHECK-SAME:      %[[ARG0:[^ ,:)]+]]: i64,
// CHECK-SAME:      %[[ARG1:[^ ,:)]+]]: i64,
// CHECK-SAME:      %[[ARG2:[^ ,:)]+]]: i64,
// CHECK-SAME:      %[[ARG3:[^ ,:)]+]]: i64,
// CHECK-SAME:      %[[ARG4:[^ ,:)]+]]: i32) {
// CHECK:           %[[ALLOCA_0:[^ ,:)]+]] = wami.alloca size 16 align 16 : i32
// CHECK:           call @__multi3(%[[ALLOCA_0]], %[[ARG0]], %[[ARG1]], %[[ARG2]], %[[ARG3]]) : (i32, i64, i64, i64, i64) -> ()
// CHECK:           %[[LOAD_0:[^ ,:)]+]] = wami.load %[[ALLOCA_0]] : i64
// CHECK:           %[[CONSTANT_0:[^ ,:)]+]] = arith.constant 8 : i32
// CHECK:           %[[ADDI_0:[^ ,:)]+]] = arith.addi %[[ALLOCA_0]], %[[CONSTANT_0]] : i32
// CHECK:           %[[LOAD_1:[^ ,:)]+]] = wami.load %[[ADDI_0]] : i64
// CHECK:           %[[ALLOCA_1:[^ ,:)]+]] = wami.alloca size 16 align 16 : i32
// CHECK:           call @__divti3(%[[ALLOCA_1]], %[[LOAD_0]], %[[LOAD_1]], %[[ARG2]], %[[ARG3]]) : (i32, i64, i64, i64, i64) -> ()
// CHECK:           %[[LOAD_2:[^ ,:)]+]] = wami.load %[[ALLOCA_1]] : i64
// CHECK:           %[[CONSTANT_1:[^ ,:)]+]] = arith.constant 8 : i32
// CHECK:           %[[ADDI_1:[^ ,:)]+]] = arith.addi %[[ALLOCA_1]], %[[CONSTANT_1]] : i32
// CHECK:           %[[LOAD_3:[^ ,:)]+]] = wami.load %[[ADDI_1]] : i64
// CHECK:           %[[ALLOCA_2:[^ ,:)]+]] = wami.alloca size 16 align 16 : i32
// CHECK:           call @__udivti3(%[[ALLOCA_2]], %[[LOAD_2]], %[[LOAD_3]], %[[ARG2]], %[[ARG3]]) : (i32, i64, i64, i64, i64) -> ()
// CHECK:           %[[LOAD_4:[^ ,:)]+]] = wami.load %[[ALLOCA_2]] : i64
// CHECK:           %[[CONSTANT_2:[^ ,:)]+]] = arith.constant 8 : i32
// CHECK:           %[[ADDI_2:[^ ,:)]+]] = arith.addi %[[ALLOCA_2]], %[[CONSTANT_2]] : i32
// CHECK:           %[[LOAD_5:[^ ,:)]+]] = wami.load %[[ADDI_2]] : i64
// CHECK:           %[[ALLOCA_3:[^ ,:)]+]] = wami.alloca size 16 align 16 : i32
// CHECK:           call @__modti3(%[[ALLOCA_3]], %[[LOAD_4]], %[[LOAD_5]], %[[ARG2]], %[[ARG3]]) : (i32, i64, i64, i64, i64) -> ()
// CHECK:           %[[LOAD_6:[^ ,:)]+]] = wami.load %[[ALLOCA_3]] : i64
// CHECK:           %[[CONSTANT_3:[^ ,:)]+]] = arith.constant 8 : i32
// CHECK:           %[[ADDI_3:[^ ,:)]+]] = arith.addi %[[ALLOCA_3]], %[[CONSTANT_3]] : i32
// CHECK:           %[[LOAD_7:[^ ,:)]+]] = wami.load %[[ADDI_3]] : i64
// CHECK:           %[[ALLOCA_4:[^ ,:)]+]] = wami.alloca size 16 align 16 : i32
// CHECK:           call @__umodti3(%[[ALLOCA_4]], %[[LOAD_6]], %[[LOAD_7]], %[[ARG2]], %[[ARG3]]) : (i32, i64, i64, i64, i64) -> ()
// CHECK:           %[[LOAD_8:[^ ,:)]+]] = wami.load %[[ALLOCA_4]] : i64
// CHECK:           %[[CONSTANT_4:[^ ,:)]+]] = arith.constant 8 : i32
// CHECK:           %[[ADDI_4:[^ ,:)]+]] = arith.addi %[[ALLOCA_4]], %[[CONSTANT_4]] : i32
// CHECK:           %[[LOAD_9:[^ ,:)]+]] = wami.load %[[ADDI_4]] : i64
// CHECK:           wami.store %[[ARG4]], %[[LOAD_8]] : i64
// CHECK:           %[[CONSTANT_5:[^ ,:)]+]] = arith.constant 8 : i32
// CHECK:           %[[ADDI_5:[^ ,:)]+]] = arith.addi %[[ARG4]], %[[CONSTANT_5]] : i32
// CHECK:           wami.store %[[ADDI_5]], %[[LOAD_9]] : i64
// CHECK:           return
// CHECK:         }
func.func @mul_div_rem(%a: i128, %b: i128, %p: i32) {
  %0 = arith.muli %a, %b : i128
  %1 = arith.divsi %0, %b : i128
  %2 = arith.divui %1, %b : i128
  %3 = arith.remsi %2, %b : i128
  %4 = arith.remui %3, %b : i128
  wami.scalar_store %p, %4 : i128
  return
}
// CHECK-LABEL:   func.func @variable_shifts(
// CHECK-SAME:      %[[ARG0:[^ ,:)]+]]: i64,
// CHECK-SAME:      %[[ARG1:[^ ,:)]+]]: i64,
// CHECK-SAME:      %[[ARG2:[^ ,:)]+]]: i64,
// CHECK-SAME:      %[[ARG3:[^ ,:)]+]]: i64,
// CHECK-SAME:      %[[ARG4:[^ ,:)]+]]: i32) {
// CHECK:           %[[TRUNCI_0:[^ ,:)]+]] = arith.trunci %[[ARG2]] : i64 to i32
// CHECK:           %[[ALLOCA_0:[^ ,:)]+]] = wami.alloca size 16 align 16 : i32
// CHECK:           call @__ashlti3(%[[ALLOCA_0]], %[[ARG0]], %[[ARG1]], %[[TRUNCI_0]]) : (i32, i64, i64, i32) -> ()
// CHECK:           %[[LOAD_0:[^ ,:)]+]] = wami.load %[[ALLOCA_0]] : i64
// CHECK:           %[[CONSTANT_0:[^ ,:)]+]] = arith.constant 8 : i32
// CHECK:           %[[ADDI_0:[^ ,:)]+]] = arith.addi %[[ALLOCA_0]], %[[CONSTANT_0]] : i32
// CHECK:           %[[LOAD_1:[^ ,:)]+]] = wami.load %[[ADDI_0]] : i64
// CHECK:           %[[TRUNCI_1:[^ ,:)]+]] = arith.trunci %[[ARG2]] : i64 to i32
// CHECK:           %[[ALLOCA_1:[^ ,:)]+]] = wami.alloca size 16 align 16 : i32
// CHECK:           call @__lshrti3(%[[ALLOCA_1]], %[[LOAD_0]], %[[LOAD_1]], %[[TRUNCI_1]]) : (i32, i64, i64, i32) -> ()
// CHECK:           %[[LOAD_2:[^ ,:)]+]] = wami.load %[[ALLOCA_1]] : i64
// CHECK:           %[[CONSTANT_1:[^ ,:)]+]] = arith.constant 8 : i32
// CHECK:           %[[ADDI_1:[^ ,:)]+]] = arith.addi %[[ALLOCA_1]], %[[CONSTANT_1]] : i32
// CHECK:           %[[LOAD_3:[^ ,:)]+]] = wami.load %[[ADDI_1]] : i64
// CHECK:           %[[TRUNCI_2:[^ ,:)]+]] = arith.trunci %[[ARG2]] : i64 to i32
// CHECK:           %[[ALLOCA_2:[^ ,:)]+]] = wami.alloca size 16 align 16 : i32
// CHECK:           call @__ashrti3(%[[ALLOCA_2]], %[[LOAD_2]], %[[LOAD_3]], %[[TRUNCI_2]]) : (i32, i64, i64, i32) -> ()
// CHECK:           %[[LOAD_4:[^ ,:)]+]] = wami.load %[[ALLOCA_2]] : i64
// CHECK:           %[[CONSTANT_2:[^ ,:)]+]] = arith.constant 8 : i32
// CHECK:           %[[ADDI_2:[^ ,:)]+]] = arith.addi %[[ALLOCA_2]], %[[CONSTANT_2]] : i32
// CHECK:           %[[LOAD_5:[^ ,:)]+]] = wami.load %[[ADDI_2]] : i64
// CHECK:           wami.store %[[ARG4]], %[[LOAD_4]] : i64
// CHECK:           %[[CONSTANT_3:[^ ,:)]+]] = arith.constant 8 : i32
// CHECK:           %[[ADDI_3:[^ ,:)]+]] = arith.addi %[[ARG4]], %[[CONSTANT_3]] : i32
// CHECK:           wami.store %[[ADDI_3]], %[[LOAD_5]] : i64
// CHECK:           return
// CHECK:         }
func.func @variable_shifts(%a: i128, %n: i128, %p: i32) {
  %0 = arith.shli %a, %n : i128
  %1 = arith.shrui %0, %n : i128
  %2 = arith.shrsi %1, %n : i128
  wami.scalar_store %p, %2 : i128
  return
}
// CHECK-LABEL:   func.func @shl_by_3(
// CHECK-SAME:      %[[ARG0:[^ ,:)]+]]: i64,
// CHECK-SAME:      %[[ARG1:[^ ,:)]+]]: i64,
// CHECK-SAME:      %[[ARG2:[^ ,:)]+]]: i32) {
// CHECK:           %[[CONSTANT_0:[^ ,:)]+]] = arith.constant 3 : i64
// CHECK:           %[[CONSTANT_1:[^ ,:)]+]] = arith.constant 0 : i64
// CHECK:           %[[CONSTANT_2:[^ ,:)]+]] = arith.constant 3 : i64
// CHECK:           %[[SHLI_0:[^ ,:)]+]] = arith.shli %[[ARG0]], %[[CONSTANT_2]] : i64
// CHECK:           %[[CONSTANT_3:[^ ,:)]+]] = arith.constant 3 : i64
// CHECK:           %[[SHLI_1:[^ ,:)]+]] = arith.shli %[[ARG1]], %[[CONSTANT_3]] : i64
// CHECK:           %[[CONSTANT_4:[^ ,:)]+]] = arith.constant 61 : i64
// CHECK:           %[[SHRUI_0:[^ ,:)]+]] = arith.shrui %[[ARG0]], %[[CONSTANT_4]] : i64
// CHECK:           %[[ORI_0:[^ ,:)]+]] = arith.ori %[[SHLI_1]], %[[SHRUI_0]] : i64
// CHECK:           wami.store %[[ARG2]], %[[SHLI_0]] : i64
// CHECK:           %[[CONSTANT_5:[^ ,:)]+]] = arith.constant 8 : i32
// CHECK:           %[[ADDI_0:[^ ,:)]+]] = arith.addi %[[ARG2]], %[[CONSTANT_5]] : i32
// CHECK:           wami.store %[[ADDI_0]], %[[ORI_0]] : i64
// CHECK:           return
// CHECK:         }
func.func @shl_by_3(%a: i128, %p: i32) {
  %n = arith.constant 3 : i128
  %0 = arith.shli %a, %n : i128
  wami.scalar_store %p, %0 : i128
  return
}
// CHECK-LABEL:   func.func @shl_by_64(
// CHECK-SAME:      %[[ARG0:[^ ,:)]+]]: i64,
// CHECK-SAME:      %[[ARG1:[^ ,:)]+]]: i64,
// CHECK-SAME:      %[[ARG2:[^ ,:)]+]]: i32) {
// CHECK:           %[[CONSTANT_0:[^ ,:)]+]] = arith.constant 64 : i64
// CHECK:           %[[CONSTANT_1:[^ ,:)]+]] = arith.constant 0 : i64
// CHECK:           %[[CONSTANT_2:[^ ,:)]+]] = arith.constant 0 : i64
// CHECK:           wami.store %[[ARG2]], %[[CONSTANT_2]] : i64
// CHECK:           %[[CONSTANT_3:[^ ,:)]+]] = arith.constant 8 : i32
// CHECK:           %[[ADDI_0:[^ ,:)]+]] = arith.addi %[[ARG2]], %[[CONSTANT_3]] : i32
// CHECK:           wami.store %[[ADDI_0]], %[[ARG0]] : i64
// CHECK:           return
// CHECK:         }
func.func @shl_by_64(%a: i128, %p: i32) {
  %n = arith.constant 64 : i128
  %0 = arith.shli %a, %n : i128
  wami.scalar_store %p, %0 : i128
  return
}
// CHECK-LABEL:   func.func @shl_by_100(
// CHECK-SAME:      %[[ARG0:[^ ,:)]+]]: i64,
// CHECK-SAME:      %[[ARG1:[^ ,:)]+]]: i64,
// CHECK-SAME:      %[[ARG2:[^ ,:)]+]]: i32) {
// CHECK:           %[[CONSTANT_0:[^ ,:)]+]] = arith.constant 100 : i64
// CHECK:           %[[CONSTANT_1:[^ ,:)]+]] = arith.constant 0 : i64
// CHECK:           %[[CONSTANT_2:[^ ,:)]+]] = arith.constant 0 : i64
// CHECK:           %[[CONSTANT_3:[^ ,:)]+]] = arith.constant 36 : i64
// CHECK:           %[[SHLI_0:[^ ,:)]+]] = arith.shli %[[ARG0]], %[[CONSTANT_3]] : i64
// CHECK:           wami.store %[[ARG2]], %[[CONSTANT_2]] : i64
// CHECK:           %[[CONSTANT_4:[^ ,:)]+]] = arith.constant 8 : i32
// CHECK:           %[[ADDI_0:[^ ,:)]+]] = arith.addi %[[ARG2]], %[[CONSTANT_4]] : i32
// CHECK:           wami.store %[[ADDI_0]], %[[SHLI_0]] : i64
// CHECK:           return
// CHECK:         }
func.func @shl_by_100(%a: i128, %p: i32) {
  %n = arith.constant 100 : i128
  %0 = arith.shli %a, %n : i128
  wami.scalar_store %p, %0 : i128
  return
}
// CHECK-LABEL:   func.func @shrui_by_3(
// CHECK-SAME:      %[[ARG0:[^ ,:)]+]]: i64,
// CHECK-SAME:      %[[ARG1:[^ ,:)]+]]: i64,
// CHECK-SAME:      %[[ARG2:[^ ,:)]+]]: i32) {
// CHECK:           %[[CONSTANT_0:[^ ,:)]+]] = arith.constant 3 : i64
// CHECK:           %[[CONSTANT_1:[^ ,:)]+]] = arith.constant 0 : i64
// CHECK:           %[[CONSTANT_2:[^ ,:)]+]] = arith.constant 3 : i64
// CHECK:           %[[SHRUI_0:[^ ,:)]+]] = arith.shrui %[[ARG0]], %[[CONSTANT_2]] : i64
// CHECK:           %[[CONSTANT_3:[^ ,:)]+]] = arith.constant 61 : i64
// CHECK:           %[[SHLI_0:[^ ,:)]+]] = arith.shli %[[ARG1]], %[[CONSTANT_3]] : i64
// CHECK:           %[[ORI_0:[^ ,:)]+]] = arith.ori %[[SHRUI_0]], %[[SHLI_0]] : i64
// CHECK:           %[[CONSTANT_4:[^ ,:)]+]] = arith.constant 3 : i64
// CHECK:           %[[SHRUI_1:[^ ,:)]+]] = arith.shrui %[[ARG1]], %[[CONSTANT_4]] : i64
// CHECK:           wami.store %[[ARG2]], %[[ORI_0]] : i64
// CHECK:           %[[CONSTANT_5:[^ ,:)]+]] = arith.constant 8 : i32
// CHECK:           %[[ADDI_0:[^ ,:)]+]] = arith.addi %[[ARG2]], %[[CONSTANT_5]] : i32
// CHECK:           wami.store %[[ADDI_0]], %[[SHRUI_1]] : i64
// CHECK:           return
// CHECK:         }
func.func @shrui_by_3(%a: i128, %p: i32) {
  %n = arith.constant 3 : i128
  %0 = arith.shrui %a, %n : i128
  wami.scalar_store %p, %0 : i128
  return
}
// CHECK-LABEL:   func.func @shrui_by_100(
// CHECK-SAME:      %[[ARG0:[^ ,:)]+]]: i64,
// CHECK-SAME:      %[[ARG1:[^ ,:)]+]]: i64,
// CHECK-SAME:      %[[ARG2:[^ ,:)]+]]: i32) {
// CHECK:           %[[CONSTANT_0:[^ ,:)]+]] = arith.constant 100 : i64
// CHECK:           %[[CONSTANT_1:[^ ,:)]+]] = arith.constant 0 : i64
// CHECK:           %[[CONSTANT_2:[^ ,:)]+]] = arith.constant 36 : i64
// CHECK:           %[[SHRUI_0:[^ ,:)]+]] = arith.shrui %[[ARG1]], %[[CONSTANT_2]] : i64
// CHECK:           %[[CONSTANT_3:[^ ,:)]+]] = arith.constant 0 : i64
// CHECK:           wami.store %[[ARG2]], %[[SHRUI_0]] : i64
// CHECK:           %[[CONSTANT_4:[^ ,:)]+]] = arith.constant 8 : i32
// CHECK:           %[[ADDI_0:[^ ,:)]+]] = arith.addi %[[ARG2]], %[[CONSTANT_4]] : i32
// CHECK:           wami.store %[[ADDI_0]], %[[CONSTANT_3]] : i64
// CHECK:           return
// CHECK:         }
func.func @shrui_by_100(%a: i128, %p: i32) {
  %n = arith.constant 100 : i128
  %0 = arith.shrui %a, %n : i128
  wami.scalar_store %p, %0 : i128
  return
}
// CHECK-LABEL:   func.func @shrsi_by_3(
// CHECK-SAME:      %[[ARG0:[^ ,:)]+]]: i64,
// CHECK-SAME:      %[[ARG1:[^ ,:)]+]]: i64,
// CHECK-SAME:      %[[ARG2:[^ ,:)]+]]: i32) {
// CHECK:           %[[CONSTANT_0:[^ ,:)]+]] = arith.constant 3 : i64
// CHECK:           %[[CONSTANT_1:[^ ,:)]+]] = arith.constant 0 : i64
// CHECK:           %[[CONSTANT_2:[^ ,:)]+]] = arith.constant 3 : i64
// CHECK:           %[[SHRUI_0:[^ ,:)]+]] = arith.shrui %[[ARG0]], %[[CONSTANT_2]] : i64
// CHECK:           %[[CONSTANT_3:[^ ,:)]+]] = arith.constant 61 : i64
// CHECK:           %[[SHLI_0:[^ ,:)]+]] = arith.shli %[[ARG1]], %[[CONSTANT_3]] : i64
// CHECK:           %[[ORI_0:[^ ,:)]+]] = arith.ori %[[SHRUI_0]], %[[SHLI_0]] : i64
// CHECK:           %[[CONSTANT_4:[^ ,:)]+]] = arith.constant 3 : i64
// CHECK:           %[[SHRSI_0:[^ ,:)]+]] = arith.shrsi %[[ARG1]], %[[CONSTANT_4]] : i64
// CHECK:           wami.store %[[ARG2]], %[[ORI_0]] : i64
// CHECK:           %[[CONSTANT_5:[^ ,:)]+]] = arith.constant 8 : i32
// CHECK:           %[[ADDI_0:[^ ,:)]+]] = arith.addi %[[ARG2]], %[[CONSTANT_5]] : i32
// CHECK:           wami.store %[[ADDI_0]], %[[SHRSI_0]] : i64
// CHECK:           return
// CHECK:         }
func.func @shrsi_by_3(%a: i128, %p: i32) {
  %n = arith.constant 3 : i128
  %0 = arith.shrsi %a, %n : i128
  wami.scalar_store %p, %0 : i128
  return
}
// CHECK-LABEL:   func.func @shrsi_by_64(
// CHECK-SAME:      %[[ARG0:[^ ,:)]+]]: i64,
// CHECK-SAME:      %[[ARG1:[^ ,:)]+]]: i64,
// CHECK-SAME:      %[[ARG2:[^ ,:)]+]]: i32) {
// CHECK:           %[[CONSTANT_0:[^ ,:)]+]] = arith.constant 64 : i64
// CHECK:           %[[CONSTANT_1:[^ ,:)]+]] = arith.constant 0 : i64
// CHECK:           %[[CONSTANT_2:[^ ,:)]+]] = arith.constant 63 : i64
// CHECK:           %[[SHRSI_0:[^ ,:)]+]] = arith.shrsi %[[ARG1]], %[[CONSTANT_2]] : i64
// CHECK:           wami.store %[[ARG2]], %[[ARG1]] : i64
// CHECK:           %[[CONSTANT_3:[^ ,:)]+]] = arith.constant 8 : i32
// CHECK:           %[[ADDI_0:[^ ,:)]+]] = arith.addi %[[ARG2]], %[[CONSTANT_3]] : i32
// CHECK:           wami.store %[[ADDI_0]], %[[SHRSI_0]] : i64
// CHECK:           return
// CHECK:         }
func.func @shrsi_by_64(%a: i128, %p: i32) {
  %n = arith.constant 64 : i128
  %0 = arith.shrsi %a, %n : i128
  wami.scalar_store %p, %0 : i128
  return
}
// CHECK-LABEL:   func.func @shrsi_by_100(
// CHECK-SAME:      %[[ARG0:[^ ,:)]+]]: i64,
// CHECK-SAME:      %[[ARG1:[^ ,:)]+]]: i64,
// CHECK-SAME:      %[[ARG2:[^ ,:)]+]]: i32) {
// CHECK:           %[[CONSTANT_0:[^ ,:)]+]] = arith.constant 100 : i64
// CHECK:           %[[CONSTANT_1:[^ ,:)]+]] = arith.constant 0 : i64
// CHECK:           %[[CONSTANT_2:[^ ,:)]+]] = arith.constant 36 : i64
// CHECK:           %[[SHRSI_0:[^ ,:)]+]] = arith.shrsi %[[ARG1]], %[[CONSTANT_2]] : i64
// CHECK:           %[[CONSTANT_3:[^ ,:)]+]] = arith.constant 63 : i64
// CHECK:           %[[SHRSI_1:[^ ,:)]+]] = arith.shrsi %[[ARG1]], %[[CONSTANT_3]] : i64
// CHECK:           wami.store %[[ARG2]], %[[SHRSI_0]] : i64
// CHECK:           %[[CONSTANT_4:[^ ,:)]+]] = arith.constant 8 : i32
// CHECK:           %[[ADDI_0:[^ ,:)]+]] = arith.addi %[[ARG2]], %[[CONSTANT_4]] : i32
// CHECK:           wami.store %[[ADDI_0]], %[[SHRSI_1]] : i64
// CHECK:           return
// CHECK:         }
func.func @shrsi_by_100(%a: i128, %p: i32) {
  %n = arith.constant 100 : i128
  %0 = arith.shrsi %a, %n : i128
  wami.scalar_store %p, %0 : i128
  return
}
// CHECK-LABEL:   func.func @shift_by_0(
// CHECK-SAME:      %[[ARG0:[^ ,:)]+]]: i64,
// CHECK-SAME:      %[[ARG1:[^ ,:)]+]]: i64,
// CHECK-SAME:      %[[ARG2:[^ ,:)]+]]: i32) {
// CHECK:           %[[CONSTANT_0:[^ ,:)]+]] = arith.constant 0 : i64
// CHECK:           %[[CONSTANT_1:[^ ,:)]+]] = arith.constant 0 : i64
// CHECK:           wami.store %[[ARG2]], %[[ARG0]] : i64
// CHECK:           %[[CONSTANT_2:[^ ,:)]+]] = arith.constant 8 : i32
// CHECK:           %[[ADDI_0:[^ ,:)]+]] = arith.addi %[[ARG2]], %[[CONSTANT_2]] : i32
// CHECK:           wami.store %[[ADDI_0]], %[[ARG1]] : i64
// CHECK:           return
// CHECK:         }
func.func @shift_by_0(%a: i128, %p: i32) {
  %n = arith.constant 0 : i128
  %0 = arith.shli %a, %n : i128
  wami.scalar_store %p, %0 : i128
  return
}
// CHECK-LABEL:   func.func @shift_by_width(
// CHECK-SAME:      %[[ARG0:[^ ,:)]+]]: i64,
// CHECK-SAME:      %[[ARG1:[^ ,:)]+]]: i64,
// CHECK-SAME:      %[[ARG2:[^ ,:)]+]]: i32) {
// CHECK:           %[[CONSTANT_0:[^ ,:)]+]] = arith.constant 128 : i64
// CHECK:           %[[CONSTANT_1:[^ ,:)]+]] = arith.constant 0 : i64
// CHECK:           %[[CONSTANT_2:[^ ,:)]+]] = arith.constant 0 : i64
// CHECK:           %[[CONSTANT_3:[^ ,:)]+]] = arith.constant 0 : i64
// CHECK:           wami.store %[[ARG2]], %[[CONSTANT_2]] : i64
// CHECK:           %[[CONSTANT_4:[^ ,:)]+]] = arith.constant 8 : i32
// CHECK:           %[[ADDI_0:[^ ,:)]+]] = arith.addi %[[ARG2]], %[[CONSTANT_4]] : i32
// CHECK:           wami.store %[[ADDI_0]], %[[CONSTANT_3]] : i64
// CHECK:           return
// CHECK:         }
func.func @shift_by_width(%a: i128, %p: i32) {
  %n = arith.constant 128 : i128
  %0 = arith.shrui %a, %n : i128
  wami.scalar_store %p, %0 : i128
  return
}
// CHECK-LABEL:   func.func @cmp_eq(
// CHECK-SAME:                      %[[ARG0:[^ ,:)]+]]: i64,
// CHECK-SAME:                      %[[ARG1:[^ ,:)]+]]: i64,
// CHECK-SAME:                      %[[ARG2:[^ ,:)]+]]: i64,
// CHECK-SAME:                      %[[ARG3:[^ ,:)]+]]: i64) -> i1 {
// CHECK:           %[[XORI_0:[^ ,:)]+]] = arith.xori %[[ARG0]], %[[ARG2]] : i64
// CHECK:           %[[XORI_1:[^ ,:)]+]] = arith.xori %[[ARG1]], %[[ARG3]] : i64
// CHECK:           %[[ORI_0:[^ ,:)]+]] = arith.ori %[[XORI_0]], %[[XORI_1]] : i64
// CHECK:           %[[CONSTANT_0:[^ ,:)]+]] = arith.constant 0 : i64
// CHECK:           %[[CMPI_0:[^ ,:)]+]] = arith.cmpi eq, %[[ORI_0]], %[[CONSTANT_0]] : i64
// CHECK:           return %[[CMPI_0]] : i1
// CHECK:         }
func.func @cmp_eq(%a: i128, %b: i128) -> i1 {
  %0 = arith.cmpi eq, %a, %b : i128
  return %0 : i1
}
// CHECK-LABEL:   func.func @cmp_ne(
// CHECK-SAME:                      %[[ARG0:[^ ,:)]+]]: i64,
// CHECK-SAME:                      %[[ARG1:[^ ,:)]+]]: i64,
// CHECK-SAME:                      %[[ARG2:[^ ,:)]+]]: i64,
// CHECK-SAME:                      %[[ARG3:[^ ,:)]+]]: i64) -> i1 {
// CHECK:           %[[XORI_0:[^ ,:)]+]] = arith.xori %[[ARG0]], %[[ARG2]] : i64
// CHECK:           %[[XORI_1:[^ ,:)]+]] = arith.xori %[[ARG1]], %[[ARG3]] : i64
// CHECK:           %[[ORI_0:[^ ,:)]+]] = arith.ori %[[XORI_0]], %[[XORI_1]] : i64
// CHECK:           %[[CONSTANT_0:[^ ,:)]+]] = arith.constant 0 : i64
// CHECK:           %[[CMPI_0:[^ ,:)]+]] = arith.cmpi ne, %[[ORI_0]], %[[CONSTANT_0]] : i64
// CHECK:           return %[[CMPI_0]] : i1
// CHECK:         }
func.func @cmp_ne(%a: i128, %b: i128) -> i1 {
  %0 = arith.cmpi ne, %a, %b : i128
  return %0 : i1
}
// CHECK-LABEL:   func.func @cmp_ult(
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
func.func @cmp_ult(%a: i128, %b: i128) -> i1 {
  %0 = arith.cmpi ult, %a, %b : i128
  return %0 : i1
}
// CHECK-LABEL:   func.func @cmp_sge(
// CHECK-SAME:      %[[ARG0:[^ ,:)]+]]: i64,
// CHECK-SAME:      %[[ARG1:[^ ,:)]+]]: i64,
// CHECK-SAME:      %[[ARG2:[^ ,:)]+]]: i64,
// CHECK-SAME:      %[[ARG3:[^ ,:)]+]]: i64) -> i1 {
// CHECK:           %[[CMPI_0:[^ ,:)]+]] = arith.cmpi eq, %[[ARG1]], %[[ARG3]] : i64
// CHECK:           %[[CMPI_1:[^ ,:)]+]] = arith.cmpi uge, %[[ARG0]], %[[ARG2]] : i64
// CHECK:           %[[CMPI_2:[^ ,:)]+]] = arith.cmpi sge, %[[ARG1]], %[[ARG3]] : i64
// CHECK:           %[[SELECT_0:[^ ,:)]+]] = arith.select %[[CMPI_0]], %[[CMPI_1]], %[[CMPI_2]] : i1
// CHECK:           return %[[SELECT_0]] : i1
// CHECK:         }
func.func @cmp_sge(%a: i128, %b: i128) -> i1 {
  %0 = arith.cmpi sge, %a, %b : i128
  return %0 : i1
}
// CHECK-LABEL:   func.func @select(
// CHECK-SAME:                      %[[ARG0:[^ ,:)]+]]: i1,
// CHECK-SAME:                      %[[ARG1:[^ ,:)]+]]: i64,
// CHECK-SAME:                      %[[ARG2:[^ ,:)]+]]: i64,
// CHECK-SAME:                      %[[ARG3:[^ ,:)]+]]: i64,
// CHECK-SAME:                      %[[ARG4:[^ ,:)]+]]: i64,
// CHECK-SAME:                      %[[ARG5:[^ ,:)]+]]: i32) {
// CHECK:           %[[SELECT_0:[^ ,:)]+]] = arith.select %[[ARG0]], %[[ARG1]], %[[ARG3]] : i64
// CHECK:           %[[SELECT_1:[^ ,:)]+]] = arith.select %[[ARG0]], %[[ARG2]], %[[ARG4]] : i64
// CHECK:           wami.store %[[ARG5]], %[[SELECT_0]] : i64
// CHECK:           %[[CONSTANT_0:[^ ,:)]+]] = arith.constant 8 : i32
// CHECK:           %[[ADDI_0:[^ ,:)]+]] = arith.addi %[[ARG5]], %[[CONSTANT_0]] : i32
// CHECK:           wami.store %[[ADDI_0]], %[[SELECT_1]] : i64
// CHECK:           return
// CHECK:         }
func.func @select(%c: i1, %a: i128, %b: i128, %p: i32) {
  %0 = arith.select %c, %a, %b : i128
  wami.scalar_store %p, %0 : i128
  return
}
// CHECK-LABEL:   func.func @min_max(
// CHECK-SAME:      %[[ARG0:[^ ,:)]+]]: i64,
// CHECK-SAME:      %[[ARG1:[^ ,:)]+]]: i64,
// CHECK-SAME:      %[[ARG2:[^ ,:)]+]]: i64,
// CHECK-SAME:      %[[ARG3:[^ ,:)]+]]: i64,
// CHECK-SAME:      %[[ARG4:[^ ,:)]+]]: i32) {
// CHECK:           %[[CMPI_0:[^ ,:)]+]] = arith.cmpi eq, %[[ARG1]], %[[ARG3]] : i64
// CHECK:           %[[CMPI_1:[^ ,:)]+]] = arith.cmpi ugt, %[[ARG0]], %[[ARG2]] : i64
// CHECK:           %[[CMPI_2:[^ ,:)]+]] = arith.cmpi sgt, %[[ARG1]], %[[ARG3]] : i64
// CHECK:           %[[SELECT_0:[^ ,:)]+]] = arith.select %[[CMPI_0]], %[[CMPI_1]], %[[CMPI_2]] : i1
// CHECK:           %[[SELECT_1:[^ ,:)]+]] = arith.select %[[SELECT_0]], %[[ARG0]], %[[ARG2]] : i64
// CHECK:           %[[SELECT_2:[^ ,:)]+]] = arith.select %[[SELECT_0]], %[[ARG1]], %[[ARG3]] : i64
// CHECK:           %[[CMPI_3:[^ ,:)]+]] = arith.cmpi eq, %[[SELECT_2]], %[[ARG3]] : i64
// CHECK:           %[[CMPI_4:[^ ,:)]+]] = arith.cmpi ult, %[[SELECT_1]], %[[ARG2]] : i64
// CHECK:           %[[CMPI_5:[^ ,:)]+]] = arith.cmpi ult, %[[SELECT_2]], %[[ARG3]] : i64
// CHECK:           %[[SELECT_3:[^ ,:)]+]] = arith.select %[[CMPI_3]], %[[CMPI_4]], %[[CMPI_5]] : i1
// CHECK:           %[[SELECT_4:[^ ,:)]+]] = arith.select %[[SELECT_3]], %[[SELECT_1]], %[[ARG2]] : i64
// CHECK:           %[[SELECT_5:[^ ,:)]+]] = arith.select %[[SELECT_3]], %[[SELECT_2]], %[[ARG3]] : i64
// CHECK:           wami.store %[[ARG4]], %[[SELECT_4]] : i64
// CHECK:           %[[CONSTANT_0:[^ ,:)]+]] = arith.constant 8 : i32
// CHECK:           %[[ADDI_0:[^ ,:)]+]] = arith.addi %[[ARG4]], %[[CONSTANT_0]] : i32
// CHECK:           wami.store %[[ADDI_0]], %[[SELECT_5]] : i64
// CHECK:           return
// CHECK:         }
func.func @min_max(%a: i128, %b: i128, %p: i32) {
  %0 = arith.maxsi %a, %b : i128
  %1 = arith.minui %0, %b : i128
  wami.scalar_store %p, %1 : i128
  return
}
// CHECK-LABEL:   func.func @trunc(
// CHECK-SAME:                     %[[ARG0:[^ ,:)]+]]: i64,
// CHECK-SAME:                     %[[ARG1:[^ ,:)]+]]: i64) -> (i64, i32) {
// CHECK:           %[[TRUNCI_0:[^ ,:)]+]] = arith.trunci %[[ARG0]] : i64 to i32
// CHECK:           return %[[ARG0]], %[[TRUNCI_0]] : i64, i32
// CHECK:         }
func.func @trunc(%a: i128) -> (i64, i32) {
  %0 = arith.trunci %a : i128 to i64
  %1 = arith.trunci %a : i128 to i32
  return %0, %1 : i64, i32
}
// CHECK-LABEL:   func.func @extui(
// CHECK-SAME:                     %[[ARG0:[^ ,:)]+]]: i32,
// CHECK-SAME:                     %[[ARG1:[^ ,:)]+]]: i64,
// CHECK-SAME:                     %[[ARG2:[^ ,:)]+]]: i32) {
// CHECK:           %[[EXTUI_0:[^ ,:)]+]] = arith.extui %[[ARG0]] : i32 to i64
// CHECK:           %[[CONSTANT_0:[^ ,:)]+]] = arith.constant 0 : i64
// CHECK:           %[[CONSTANT_1:[^ ,:)]+]] = arith.constant 0 : i64
// CHECK:           wami.store %[[ARG2]], %[[EXTUI_0]] : i64
// CHECK:           %[[CONSTANT_2:[^ ,:)]+]] = arith.constant 8 : i32
// CHECK:           %[[ADDI_0:[^ ,:)]+]] = arith.addi %[[ARG2]], %[[CONSTANT_2]] : i32
// CHECK:           wami.store %[[ADDI_0]], %[[CONSTANT_0]] : i64
// CHECK:           wami.store %[[ARG2]], %[[ARG1]] : i64
// CHECK:           %[[CONSTANT_3:[^ ,:)]+]] = arith.constant 8 : i32
// CHECK:           %[[ADDI_1:[^ ,:)]+]] = arith.addi %[[ARG2]], %[[CONSTANT_3]] : i32
// CHECK:           wami.store %[[ADDI_1]], %[[CONSTANT_1]] : i64
// CHECK:           return
// CHECK:         }
func.func @extui(%a: i32, %b: i64, %p: i32) {
  %0 = arith.extui %a : i32 to i128
  %1 = arith.extui %b : i64 to i128
  wami.scalar_store %p, %0 : i128
  wami.scalar_store %p, %1 : i128
  return
}
// CHECK-LABEL:   func.func @extsi(
// CHECK-SAME:                     %[[ARG0:[^ ,:)]+]]: i32,
// CHECK-SAME:                     %[[ARG1:[^ ,:)]+]]: i64,
// CHECK-SAME:                     %[[ARG2:[^ ,:)]+]]: i32) {
// CHECK:           %[[EXTSI_0:[^ ,:)]+]] = arith.extsi %[[ARG0]] : i32 to i64
// CHECK:           %[[CONSTANT_0:[^ ,:)]+]] = arith.constant 63 : i64
// CHECK:           %[[SHRSI_0:[^ ,:)]+]] = arith.shrsi %[[EXTSI_0]], %[[CONSTANT_0]] : i64
// CHECK:           %[[CONSTANT_1:[^ ,:)]+]] = arith.constant 63 : i64
// CHECK:           %[[SHRSI_1:[^ ,:)]+]] = arith.shrsi %[[ARG1]], %[[CONSTANT_1]] : i64
// CHECK:           wami.store %[[ARG2]], %[[EXTSI_0]] : i64
// CHECK:           %[[CONSTANT_2:[^ ,:)]+]] = arith.constant 8 : i32
// CHECK:           %[[ADDI_0:[^ ,:)]+]] = arith.addi %[[ARG2]], %[[CONSTANT_2]] : i32
// CHECK:           wami.store %[[ADDI_0]], %[[SHRSI_0]] : i64
// CHECK:           wami.store %[[ARG2]], %[[ARG1]] : i64
// CHECK:           %[[CONSTANT_3:[^ ,:)]+]] = arith.constant 8 : i32
// CHECK:           %[[ADDI_1:[^ ,:)]+]] = arith.addi %[[ARG2]], %[[CONSTANT_3]] : i32
// CHECK:           wami.store %[[ADDI_1]], %[[SHRSI_1]] : i64
// CHECK:           return
// CHECK:         }
func.func @extsi(%a: i32, %b: i64, %p: i32) {
  %0 = arith.extsi %a : i32 to i128
  %1 = arith.extsi %b : i64 to i128
  wami.scalar_store %p, %0 : i128
  wami.scalar_store %p, %1 : i128
  return
}
// CHECK-LABEL:   func.func @bit_counts(
// CHECK-SAME:      %[[ARG0:[^ ,:)]+]]: i64,
// CHECK-SAME:      %[[ARG1:[^ ,:)]+]]: i64,
// CHECK-SAME:      %[[ARG2:[^ ,:)]+]]: i32) {
// CHECK:           %[[CTPOP_0:[^ ,:)]+]] = math.ctpop %[[ARG0]] : i64
// CHECK:           %[[CTPOP_1:[^ ,:)]+]] = math.ctpop %[[ARG1]] : i64
// CHECK:           %[[ADDI_0:[^ ,:)]+]] = arith.addi %[[CTPOP_0]], %[[CTPOP_1]] : i64
// CHECK:           %[[CONSTANT_0:[^ ,:)]+]] = arith.constant 0 : i64
// CHECK:           %[[CONSTANT_1:[^ ,:)]+]] = arith.constant 0 : i64
// CHECK:           %[[CMPI_0:[^ ,:)]+]] = arith.cmpi eq, %[[ARG1]], %[[CONSTANT_1]] : i64
// CHECK:           %[[CTLZ_0:[^ ,:)]+]] = math.ctlz %[[ARG0]] : i64
// CHECK:           %[[CONSTANT_2:[^ ,:)]+]] = arith.constant 64 : i64
// CHECK:           %[[ADDI_1:[^ ,:)]+]] = arith.addi %[[CTLZ_0]], %[[CONSTANT_2]] : i64
// CHECK:           %[[CTLZ_1:[^ ,:)]+]] = math.ctlz %[[ARG1]] : i64
// CHECK:           %[[SELECT_0:[^ ,:)]+]] = arith.select %[[CMPI_0]], %[[ADDI_1]], %[[CTLZ_1]] : i64
// CHECK:           %[[CONSTANT_3:[^ ,:)]+]] = arith.constant 0 : i64
// CHECK:           %[[SUBI_0:[^ ,:)]+]] = arith.subi %[[SELECT_0]], %[[CONSTANT_3]] : i64
// CHECK:           %[[CONSTANT_4:[^ ,:)]+]] = arith.constant 0 : i64
// CHECK:           %[[CONSTANT_5:[^ ,:)]+]] = arith.constant 0 : i64
// CHECK:           %[[CMPI_1:[^ ,:)]+]] = arith.cmpi eq, %[[ARG0]], %[[CONSTANT_5]] : i64
// CHECK:           %[[CTTZ_0:[^ ,:)]+]] = math.cttz %[[ARG1]] : i64
// CHECK:           %[[CONSTANT_6:[^ ,:)]+]] = arith.constant 64 : i64
// CHECK:           %[[ADDI_2:[^ ,:)]+]] = arith.addi %[[CTTZ_0]], %[[CONSTANT_6]] : i64
// CHECK:           %[[CTTZ_1:[^ ,:)]+]] = math.cttz %[[ARG0]] : i64
// CHECK:           %[[SELECT_1:[^ ,:)]+]] = arith.select %[[CMPI_1]], %[[ADDI_2]], %[[CTTZ_1]] : i64
// CHECK:           %[[CONSTANT_7:[^ ,:)]+]] = arith.constant 0 : i64
// CHECK:           wami.store %[[ARG2]], %[[ADDI_0]] : i64
// CHECK:           %[[CONSTANT_8:[^ ,:)]+]] = arith.constant 8 : i32
// CHECK:           %[[ADDI_3:[^ ,:)]+]] = arith.addi %[[ARG2]], %[[CONSTANT_8]] : i32
// CHECK:           wami.store %[[ADDI_3]], %[[CONSTANT_0]] : i64
// CHECK:           wami.store %[[ARG2]], %[[SUBI_0]] : i64
// CHECK:           %[[CONSTANT_9:[^ ,:)]+]] = arith.constant 8 : i32
// CHECK:           %[[ADDI_4:[^ ,:)]+]] = arith.addi %[[ARG2]], %[[CONSTANT_9]] : i32
// CHECK:           wami.store %[[ADDI_4]], %[[CONSTANT_4]] : i64
// CHECK:           wami.store %[[ARG2]], %[[SELECT_1]] : i64
// CHECK:           %[[CONSTANT_10:[^ ,:)]+]] = arith.constant 8 : i32
// CHECK:           %[[ADDI_5:[^ ,:)]+]] = arith.addi %[[ARG2]], %[[CONSTANT_10]] : i32
// CHECK:           wami.store %[[ADDI_5]], %[[CONSTANT_7]] : i64
// CHECK:           return
// CHECK:         }
func.func @bit_counts(%a: i128, %p: i32) {
  %0 = math.ctpop %a : i128
  %1 = math.ctlz %a : i128
  %2 = math.cttz %a : i128
  wami.scalar_store %p, %0 : i128
  wami.scalar_store %p, %1 : i128
  wami.scalar_store %p, %2 : i128
  return
}
// CHECK-LABEL:   func.func @abs(
// CHECK-SAME:                   %[[ARG0:[^ ,:)]+]]: i64,
// CHECK-SAME:                   %[[ARG1:[^ ,:)]+]]: i64,
// CHECK-SAME:                   %[[ARG2:[^ ,:)]+]]: i32) {
// CHECK:           %[[CONSTANT_0:[^ ,:)]+]] = arith.constant 63 : i64
// CHECK:           %[[SHRSI_0:[^ ,:)]+]] = arith.shrsi %[[ARG1]], %[[CONSTANT_0]] : i64
// CHECK:           %[[XORI_0:[^ ,:)]+]] = arith.xori %[[ARG0]], %[[SHRSI_0]] : i64
// CHECK:           %[[XORI_1:[^ ,:)]+]] = arith.xori %[[ARG1]], %[[SHRSI_0]] : i64
// CHECK:           %[[CMPI_0:[^ ,:)]+]] = arith.cmpi ult, %[[XORI_0]], %[[SHRSI_0]] : i64
// CHECK:           %[[EXTUI_0:[^ ,:)]+]] = arith.extui %[[CMPI_0]] : i1 to i64
// CHECK:           %[[SUBI_0:[^ ,:)]+]] = arith.subi %[[XORI_0]], %[[SHRSI_0]] : i64
// CHECK:           %[[SUBI_1:[^ ,:)]+]] = arith.subi %[[XORI_1]], %[[SHRSI_0]] : i64
// CHECK:           %[[SUBI_2:[^ ,:)]+]] = arith.subi %[[SUBI_1]], %[[EXTUI_0]] : i64
// CHECK:           wami.store %[[ARG2]], %[[SUBI_0]] : i64
// CHECK:           %[[CONSTANT_1:[^ ,:)]+]] = arith.constant 8 : i32
// CHECK:           %[[ADDI_0:[^ ,:)]+]] = arith.addi %[[ARG2]], %[[CONSTANT_1]] : i32
// CHECK:           wami.store %[[ADDI_0]], %[[SUBI_2]] : i64
// CHECK:           return
// CHECK:         }
func.func @abs(%a: i128, %p: i32) {
  %0 = math.absi %a : i128
  wami.scalar_store %p, %0 : i128
  return
}
// CHECK-LABEL:   func.func @int_to_float(
// CHECK-SAME:      %[[ARG0:[^ ,:)]+]]: i64,
// CHECK-SAME:      %[[ARG1:[^ ,:)]+]]: i64) -> (f32, f64, f32, f64) {
// CHECK:           %[[VAL_0:[^ ,:)]+]] = call @__floattisf(%[[ARG0]], %[[ARG1]]) : (i64, i64) -> f32
// CHECK:           %[[VAL_1:[^ ,:)]+]] = call @__floattidf(%[[ARG0]], %[[ARG1]]) : (i64, i64) -> f64
// CHECK:           %[[VAL_2:[^ ,:)]+]] = call @__floatuntisf(%[[ARG0]], %[[ARG1]]) : (i64, i64) -> f32
// CHECK:           %[[VAL_3:[^ ,:)]+]] = call @__floatuntidf(%[[ARG0]], %[[ARG1]]) : (i64, i64) -> f64
// CHECK:           return %[[VAL_0]], %[[VAL_1]], %[[VAL_2]], %[[VAL_3]] : f32, f64, f32, f64
// CHECK:         }
func.func @int_to_float(%a: i128) -> (f32, f64, f32, f64) {
  %0 = arith.sitofp %a : i128 to f32
  %1 = arith.sitofp %a : i128 to f64
  %2 = arith.uitofp %a : i128 to f32
  %3 = arith.uitofp %a : i128 to f64
  return %0, %1, %2, %3 : f32, f64, f32, f64
}
// CHECK-LABEL:   func.func @float_to_int(
// CHECK-SAME:      %[[ARG0:[^ ,:)]+]]: f32,
// CHECK-SAME:      %[[ARG1:[^ ,:)]+]]: f64,
// CHECK-SAME:      %[[ARG2:[^ ,:)]+]]: i32) {
// CHECK:           %[[ALLOCA_0:[^ ,:)]+]] = wami.alloca size 16 align 16 : i32
// CHECK:           call @__fixsfti(%[[ALLOCA_0]], %[[ARG0]]) : (i32, f32) -> ()
// CHECK:           %[[LOAD_0:[^ ,:)]+]] = wami.load %[[ALLOCA_0]] : i64
// CHECK:           %[[CONSTANT_0:[^ ,:)]+]] = arith.constant 8 : i32
// CHECK:           %[[ADDI_0:[^ ,:)]+]] = arith.addi %[[ALLOCA_0]], %[[CONSTANT_0]] : i32
// CHECK:           %[[LOAD_1:[^ ,:)]+]] = wami.load %[[ADDI_0]] : i64
// CHECK:           %[[ALLOCA_1:[^ ,:)]+]] = wami.alloca size 16 align 16 : i32
// CHECK:           call @__fixdfti(%[[ALLOCA_1]], %[[ARG1]]) : (i32, f64) -> ()
// CHECK:           %[[LOAD_2:[^ ,:)]+]] = wami.load %[[ALLOCA_1]] : i64
// CHECK:           %[[CONSTANT_1:[^ ,:)]+]] = arith.constant 8 : i32
// CHECK:           %[[ADDI_1:[^ ,:)]+]] = arith.addi %[[ALLOCA_1]], %[[CONSTANT_1]] : i32
// CHECK:           %[[LOAD_3:[^ ,:)]+]] = wami.load %[[ADDI_1]] : i64
// CHECK:           %[[ALLOCA_2:[^ ,:)]+]] = wami.alloca size 16 align 16 : i32
// CHECK:           call @__fixunssfti(%[[ALLOCA_2]], %[[ARG0]]) : (i32, f32) -> ()
// CHECK:           %[[LOAD_4:[^ ,:)]+]] = wami.load %[[ALLOCA_2]] : i64
// CHECK:           %[[CONSTANT_2:[^ ,:)]+]] = arith.constant 8 : i32
// CHECK:           %[[ADDI_2:[^ ,:)]+]] = arith.addi %[[ALLOCA_2]], %[[CONSTANT_2]] : i32
// CHECK:           %[[LOAD_5:[^ ,:)]+]] = wami.load %[[ADDI_2]] : i64
// CHECK:           %[[ALLOCA_3:[^ ,:)]+]] = wami.alloca size 16 align 16 : i32
// CHECK:           call @__fixunsdfti(%[[ALLOCA_3]], %[[ARG1]]) : (i32, f64) -> ()
// CHECK:           %[[LOAD_6:[^ ,:)]+]] = wami.load %[[ALLOCA_3]] : i64
// CHECK:           %[[CONSTANT_3:[^ ,:)]+]] = arith.constant 8 : i32
// CHECK:           %[[ADDI_3:[^ ,:)]+]] = arith.addi %[[ALLOCA_3]], %[[CONSTANT_3]] : i32
// CHECK:           %[[LOAD_7:[^ ,:)]+]] = wami.load %[[ADDI_3]] : i64
// CHECK:           wami.store %[[ARG2]], %[[LOAD_0]] : i64
// CHECK:           %[[CONSTANT_4:[^ ,:)]+]] = arith.constant 8 : i32
// CHECK:           %[[ADDI_4:[^ ,:)]+]] = arith.addi %[[ARG2]], %[[CONSTANT_4]] : i32
// CHECK:           wami.store %[[ADDI_4]], %[[LOAD_1]] : i64
// CHECK:           wami.store %[[ARG2]], %[[LOAD_2]] : i64
// CHECK:           %[[CONSTANT_5:[^ ,:)]+]] = arith.constant 8 : i32
// CHECK:           %[[ADDI_5:[^ ,:)]+]] = arith.addi %[[ARG2]], %[[CONSTANT_5]] : i32
// CHECK:           wami.store %[[ADDI_5]], %[[LOAD_3]] : i64
// CHECK:           wami.store %[[ARG2]], %[[LOAD_4]] : i64
// CHECK:           %[[CONSTANT_6:[^ ,:)]+]] = arith.constant 8 : i32
// CHECK:           %[[ADDI_6:[^ ,:)]+]] = arith.addi %[[ARG2]], %[[CONSTANT_6]] : i32
// CHECK:           wami.store %[[ADDI_6]], %[[LOAD_5]] : i64
// CHECK:           wami.store %[[ARG2]], %[[LOAD_6]] : i64
// CHECK:           %[[CONSTANT_7:[^ ,:)]+]] = arith.constant 8 : i32
// CHECK:           %[[ADDI_7:[^ ,:)]+]] = arith.addi %[[ARG2]], %[[CONSTANT_7]] : i32
// CHECK:           wami.store %[[ADDI_7]], %[[LOAD_7]] : i64
// CHECK:           return
// CHECK:         }
func.func @float_to_int(%a: f32, %b: f64, %p: i32) {
  %0 = arith.fptosi %a : f32 to i128
  %1 = arith.fptosi %b : f64 to i128
  %2 = arith.fptoui %a : f32 to i128
  %3 = arith.fptoui %b : f64 to i128
  wami.scalar_store %p, %0 : i128
  wami.scalar_store %p, %1 : i128
  wami.scalar_store %p, %2 : i128
  wami.scalar_store %p, %3 : i128
  return
}
// CHECK-LABEL:   func.func @f128_conversions(
// CHECK-SAME:      %[[ARG0:[^ ,:)]+]]: i64,
// CHECK-SAME:      %[[ARG1:[^ ,:)]+]]: i64,
// CHECK-SAME:      %[[ARG2:[^ ,:)]+]]: f128,
// CHECK-SAME:      %[[ARG3:[^ ,:)]+]]: i32) {
// CHECK:           %[[ALLOCA_0:[^ ,:)]+]] = wami.alloca size 16 align 16 : i32
// CHECK:           call @__floattitf(%[[ALLOCA_0]], %[[ARG0]], %[[ARG1]]) : (i32, i64, i64) -> ()
// CHECK:           %[[LOAD_0:[^ ,:)]+]] = wami.scalar_load %[[ALLOCA_0]] : f128
// CHECK:           %[[ALLOCA_1:[^ ,:)]+]] = wami.alloca size 16 align 16 : i32
// CHECK:           call @__floatuntitf(%[[ALLOCA_1]], %[[ARG0]], %[[ARG1]]) : (i32, i64, i64) -> ()
// CHECK:           %[[LOAD_1:[^ ,:)]+]] = wami.scalar_load %[[ALLOCA_1]] : f128
// CHECK:           %[[ALLOCA_2:[^ ,:)]+]] = wami.alloca size 16 align 16 : i32
// CHECK:           wami.scalar_store %[[ALLOCA_2]], %[[ARG2]] : f128
// CHECK:           %[[LOAD_2:[^ ,:)]+]] = wami.load %[[ALLOCA_2]] : i64
// CHECK:           %[[CONSTANT_0:[^ ,:)]+]] = arith.constant 8 : i32
// CHECK:           %[[ADDI_0:[^ ,:)]+]] = arith.addi %[[ALLOCA_2]], %[[CONSTANT_0]] : i32
// CHECK:           %[[LOAD_3:[^ ,:)]+]] = wami.load %[[ADDI_0]] : i64
// CHECK:           %[[ALLOCA_3:[^ ,:)]+]] = wami.alloca size 16 align 16 : i32
// CHECK:           call @__fixtfti(%[[ALLOCA_3]], %[[LOAD_2]], %[[LOAD_3]]) : (i32, i64, i64) -> ()
// CHECK:           %[[LOAD_4:[^ ,:)]+]] = wami.load %[[ALLOCA_3]] : i64
// CHECK:           %[[CONSTANT_1:[^ ,:)]+]] = arith.constant 8 : i32
// CHECK:           %[[ADDI_1:[^ ,:)]+]] = arith.addi %[[ALLOCA_3]], %[[CONSTANT_1]] : i32
// CHECK:           %[[LOAD_5:[^ ,:)]+]] = wami.load %[[ADDI_1]] : i64
// CHECK:           %[[ALLOCA_4:[^ ,:)]+]] = wami.alloca size 16 align 16 : i32
// CHECK:           wami.scalar_store %[[ALLOCA_4]], %[[ARG2]] : f128
// CHECK:           %[[LOAD_6:[^ ,:)]+]] = wami.load %[[ALLOCA_4]] : i64
// CHECK:           %[[CONSTANT_2:[^ ,:)]+]] = arith.constant 8 : i32
// CHECK:           %[[ADDI_2:[^ ,:)]+]] = arith.addi %[[ALLOCA_4]], %[[CONSTANT_2]] : i32
// CHECK:           %[[LOAD_7:[^ ,:)]+]] = wami.load %[[ADDI_2]] : i64
// CHECK:           %[[ALLOCA_5:[^ ,:)]+]] = wami.alloca size 16 align 16 : i32
// CHECK:           call @__fixunstfti(%[[ALLOCA_5]], %[[LOAD_6]], %[[LOAD_7]]) : (i32, i64, i64) -> ()
// CHECK:           %[[LOAD_8:[^ ,:)]+]] = wami.load %[[ALLOCA_5]] : i64
// CHECK:           %[[CONSTANT_3:[^ ,:)]+]] = arith.constant 8 : i32
// CHECK:           %[[ADDI_3:[^ ,:)]+]] = arith.addi %[[ALLOCA_5]], %[[CONSTANT_3]] : i32
// CHECK:           %[[LOAD_9:[^ ,:)]+]] = wami.load %[[ADDI_3]] : i64
// CHECK:           wami.scalar_store %[[ARG3]], %[[LOAD_0]] : f128
// CHECK:           wami.scalar_store %[[ARG3]], %[[LOAD_1]] : f128
// CHECK:           wami.store %[[ARG3]], %[[LOAD_4]] : i64
// CHECK:           %[[CONSTANT_4:[^ ,:)]+]] = arith.constant 8 : i32
// CHECK:           %[[ADDI_4:[^ ,:)]+]] = arith.addi %[[ARG3]], %[[CONSTANT_4]] : i32
// CHECK:           wami.store %[[ADDI_4]], %[[LOAD_5]] : i64
// CHECK:           wami.store %[[ARG3]], %[[LOAD_8]] : i64
// CHECK:           %[[CONSTANT_5:[^ ,:)]+]] = arith.constant 8 : i32
// CHECK:           %[[ADDI_5:[^ ,:)]+]] = arith.addi %[[ARG3]], %[[CONSTANT_5]] : i32
// CHECK:           wami.store %[[ADDI_5]], %[[LOAD_9]] : i64
// CHECK:           return
// CHECK:         }
func.func @f128_conversions(%a: i128, %f: f128, %p: i32) {
  %0 = arith.sitofp %a : i128 to f128
  %1 = arith.uitofp %a : i128 to f128
  %2 = arith.fptosi %f : f128 to i128
  %3 = arith.fptoui %f : f128 to i128
  wami.scalar_store %p, %0 : f128
  wami.scalar_store %p, %1 : f128
  wami.scalar_store %p, %2 : i128
  wami.scalar_store %p, %3 : i128
  return
}
// CHECK-LABEL:   func.func @bitcasts(
// CHECK-SAME:      %[[ARG0:[^ ,:)]+]]: i64,
// CHECK-SAME:      %[[ARG1:[^ ,:)]+]]: i64,
// CHECK-SAME:      %[[ARG2:[^ ,:)]+]]: f128,
// CHECK-SAME:      %[[ARG3:[^ ,:)]+]]: i32) {
// CHECK:           %[[ALLOCA_0:[^ ,:)]+]] = wami.alloca size 16 align 16 : i32
// CHECK:           wami.store %[[ALLOCA_0]], %[[ARG0]] : i64
// CHECK:           %[[CONSTANT_0:[^ ,:)]+]] = arith.constant 8 : i32
// CHECK:           %[[ADDI_0:[^ ,:)]+]] = arith.addi %[[ALLOCA_0]], %[[CONSTANT_0]] : i32
// CHECK:           wami.store %[[ADDI_0]], %[[ARG1]] : i64
// CHECK:           %[[LOAD_0:[^ ,:)]+]] = wami.scalar_load %[[ALLOCA_0]] : f128
// CHECK:           %[[ALLOCA_1:[^ ,:)]+]] = wami.alloca size 16 align 16 : i32
// CHECK:           wami.scalar_store %[[ALLOCA_1]], %[[ARG2]] : f128
// CHECK:           %[[LOAD_1:[^ ,:)]+]] = wami.load %[[ALLOCA_1]] : i64
// CHECK:           %[[CONSTANT_1:[^ ,:)]+]] = arith.constant 8 : i32
// CHECK:           %[[ADDI_1:[^ ,:)]+]] = arith.addi %[[ALLOCA_1]], %[[CONSTANT_1]] : i32
// CHECK:           %[[LOAD_2:[^ ,:)]+]] = wami.load %[[ADDI_1]] : i64
// CHECK:           wami.scalar_store %[[ARG3]], %[[LOAD_0]] : f128
// CHECK:           wami.store %[[ARG3]], %[[LOAD_1]] : i64
// CHECK:           %[[CONSTANT_2:[^ ,:)]+]] = arith.constant 8 : i32
// CHECK:           %[[ADDI_2:[^ ,:)]+]] = arith.addi %[[ARG3]], %[[CONSTANT_2]] : i32
// CHECK:           wami.store %[[ADDI_2]], %[[LOAD_2]] : i64
// CHECK:           return
// CHECK:         }
func.func @bitcasts(%a: i128, %f: f128, %p: i32) {
  %0 = arith.bitcast %a : i128 to f128
  %1 = arith.bitcast %f : f128 to i128
  wami.scalar_store %p, %0 : f128
  wami.scalar_store %p, %1 : i128
  return
}
// CHECK-LABEL:   func.func @poison(
// CHECK-SAME:                      %[[ARG0:[^ ,:)]+]]: i32) {
// CHECK:           %[[POISON_0:[^ ,:)]+]] = ub.poison : i64
// CHECK:           %[[POISON_1:[^ ,:)]+]] = ub.poison : i64
// CHECK:           wami.store %[[ARG0]], %[[POISON_0]] : i64
// CHECK:           %[[CONSTANT_0:[^ ,:)]+]] = arith.constant 8 : i32
// CHECK:           %[[ADDI_0:[^ ,:)]+]] = arith.addi %[[ARG0]], %[[CONSTANT_0]] : i32
// CHECK:           wami.store %[[ADDI_0]], %[[POISON_1]] : i64
// CHECK:           return
// CHECK:         }
func.func @poison(%p: i32) {
  %0 = ub.poison : i128
  wami.scalar_store %p, %0 : i128
  return
}
// CHECK-LABEL:   func.func @memory(
// CHECK-SAME:                      %[[ARG0:[^ ,:)]+]]: i32,
// CHECK-SAME:                      %[[ARG1:[^ ,:)]+]]: i32) {
// CHECK:           %[[LOAD_0:[^ ,:)]+]] = wami.load %[[ARG0]] : i64
// CHECK:           %[[CONSTANT_0:[^ ,:)]+]] = arith.constant 8 : i32
// CHECK:           %[[ADDI_0:[^ ,:)]+]] = arith.addi %[[ARG0]], %[[CONSTANT_0]] : i32
// CHECK:           %[[LOAD_1:[^ ,:)]+]] = wami.load %[[ADDI_0]] : i64
// CHECK:           wami.store %[[ARG1]], %[[LOAD_0]] : i64
// CHECK:           %[[CONSTANT_1:[^ ,:)]+]] = arith.constant 8 : i32
// CHECK:           %[[ADDI_1:[^ ,:)]+]] = arith.addi %[[ARG1]], %[[CONSTANT_1]] : i32
// CHECK:           wami.store %[[ADDI_1]], %[[LOAD_1]] : i64
// CHECK:           %[[LOAD_2:[^ ,:)]+]] = wami.load %[[ARG0]] volatile align 1 : i64
// CHECK:           %[[CONSTANT_2:[^ ,:)]+]] = arith.constant 8 : i32
// CHECK:           %[[ADDI_2:[^ ,:)]+]] = arith.addi %[[ARG0]], %[[CONSTANT_2]] : i32
// CHECK:           %[[LOAD_3:[^ ,:)]+]] = wami.load %[[ADDI_2]] volatile align 1 : i64
// CHECK:           wami.store %[[ARG1]], %[[LOAD_2]] volatile align 4 : i64
// CHECK:           %[[CONSTANT_3:[^ ,:)]+]] = arith.constant 8 : i32
// CHECK:           %[[ADDI_3:[^ ,:)]+]] = arith.addi %[[ARG1]], %[[CONSTANT_3]] : i32
// CHECK:           wami.store %[[ADDI_3]], %[[LOAD_3]] volatile align 4 : i64
// CHECK:           %[[LOAD_4:[^ ,:)]+]] = wami.load %[[ARG0]] : i64
// CHECK:           %[[CONSTANT_4:[^ ,:)]+]] = arith.constant 8 : i32
// CHECK:           %[[ADDI_4:[^ ,:)]+]] = arith.addi %[[ARG0]], %[[CONSTANT_4]] : i32
// CHECK:           %[[LOAD_5:[^ ,:)]+]] = wami.load %[[ADDI_4]] : i64
// CHECK:           wami.store %[[ARG1]], %[[LOAD_4]] : i64
// CHECK:           %[[CONSTANT_5:[^ ,:)]+]] = arith.constant 8 : i32
// CHECK:           %[[ADDI_5:[^ ,:)]+]] = arith.addi %[[ARG1]], %[[CONSTANT_5]] : i32
// CHECK:           wami.store %[[ADDI_5]], %[[LOAD_5]] : i64
// CHECK:           return
// CHECK:         }
// CHECK:         func.func private @callee(i32, i64, i64, i64)
func.func @memory(%p: i32, %q: i32) {
  %0 = wami.scalar_load %p : i128
  wami.scalar_store %q, %0 : i128
  %1 = wami.scalar_load %p volatile align 1 : i128
  wami.scalar_store %q, %1 volatile align 4 : i128
  %2 = wami.scalar_load %p align 16 : i128
  wami.scalar_store %q, %2 align 8 : i128
  return
}
func.func private @callee(i32, i128, i64)
// CHECK-LABEL:   func.func @calls(
// CHECK-SAME:                     %[[ARG0:[^ ,:)]+]]: i64,
// CHECK-SAME:                     %[[ARG1:[^ ,:)]+]]: i64,
// CHECK-SAME:                     %[[ARG2:[^ ,:)]+]]: i32) {
// CHECK:           %[[CONSTANT_0:[^ ,:)]+]] = arith.constant 7 : i64
// CHECK:           call @callee(%[[ARG2]], %[[ARG0]], %[[ARG1]], %[[CONSTANT_0]]) : (i32, i64, i64, i64) -> ()
// CHECK:           %[[CALL_INDIRECT_0:[^ ,:)]+]] = wami.call_indirect %[[ARG2]](%[[ARG0]], %[[ARG1]], %[[CONSTANT_0]]) : (i64, i64, i64) -> i32
// CHECK:           return
// CHECK:         }
func.func @calls(%a: i128, %f: i32) {
  %n = arith.constant 7 : i64
  call @callee(%f, %a, %n) : (i32, i128, i64) -> ()
  %r = wami.call_indirect %f(%a, %n) : (i128, i64) -> i32
  return
}
// CHECK-LABEL:   func.func @structured(
// CHECK-SAME:      %[[ARG0:[^ ,:)]+]]: i1,
// CHECK-SAME:      %[[ARG1:[^ ,:)]+]]: i64,
// CHECK-SAME:      %[[ARG2:[^ ,:)]+]]: i64,
// CHECK-SAME:      %[[ARG3:[^ ,:)]+]]: i64,
// CHECK-SAME:      %[[ARG4:[^ ,:)]+]]: i64,
// CHECK-SAME:      %[[ARG5:[^ ,:)]+]]: index,
// CHECK-SAME:      %[[ARG6:[^ ,:)]+]]: i32) {
// CHECK:           %[[IF_0:[^ ,:)]+]]:2 = scf.if %[[ARG0]] -> (i64, i64) {
// CHECK:             scf.yield %[[ARG1]], %[[ARG2]] : i64, i64
// CHECK:           } else {
// CHECK:             scf.yield %[[ARG3]], %[[ARG4]] : i64, i64
// CHECK:           }
// CHECK:           %[[INDEX_SWITCH_0:[^ ,:)]+]]:2 = scf.index_switch %[[ARG5]] -> i64, i64
// CHECK:           case 1 {
// CHECK:             scf.yield %[[VAL_0:[^ ,:)]+]]#0, %[[VAL_0]]#1 : i64, i64
// CHECK:           }
// CHECK:           default {
// CHECK:             scf.yield %[[ARG3]], %[[ARG4]] : i64, i64
// CHECK:           }
// CHECK:           %[[WHILE_0:[^ ,:)]+]]:4 = scf.while (%[[VAL_1:[^ ,:)]+]] = %[[INDEX_SWITCH_0]]#0, %[[VAL_2:[^ ,:)]+]] = %[[INDEX_SWITCH_0]]#1, %[[VAL_3:[^ ,:)]+]] = %[[ARG3]], %[[VAL_4:[^ ,:)]+]] = %[[ARG4]]) : (i64, i64, i64, i64) -> (i64, i64, i64, i64) {
// CHECK:             %[[XORI_0:[^ ,:)]+]] = arith.xori %[[VAL_1]], %[[VAL_3]] : i64
// CHECK:             %[[XORI_1:[^ ,:)]+]] = arith.xori %[[VAL_2]], %[[VAL_4]] : i64
// CHECK:             %[[ORI_0:[^ ,:)]+]] = arith.ori %[[XORI_0]], %[[XORI_1]] : i64
// CHECK:             %[[CONSTANT_0:[^ ,:)]+]] = arith.constant 0 : i64
// CHECK:             %[[CMPI_0:[^ ,:)]+]] = arith.cmpi ne, %[[ORI_0]], %[[CONSTANT_0]] : i64
// CHECK:             scf.condition(%[[CMPI_0]]) %[[VAL_1]], %[[VAL_2]], %[[VAL_3]], %[[VAL_4]] : i64, i64, i64, i64
// CHECK:           } do {
// CHECK:           ^bb0(%[[VAL_5:[^ ,:)]+]]: i64, %[[VAL_6:[^ ,:)]+]]: i64, %[[VAL_7:[^ ,:)]+]]: i64, %[[VAL_8:[^ ,:)]+]]: i64):
// CHECK:             %[[ANDI_0:[^ ,:)]+]] = arith.andi %[[VAL_5]], %[[VAL_7]] : i64
// CHECK:             %[[ANDI_1:[^ ,:)]+]] = arith.andi %[[VAL_6]], %[[VAL_8]] : i64
// CHECK:             scf.yield %[[ANDI_0]], %[[ANDI_1]], %[[VAL_7]], %[[VAL_8]] : i64, i64, i64, i64
// CHECK:           }
// CHECK:           wami.store %[[ARG6]], %[[VAL_9:[^ ,:)]+]]#0 : i64
// CHECK:           %[[CONSTANT_1:[^ ,:)]+]] = arith.constant 8 : i32
// CHECK:           %[[ADDI_0:[^ ,:)]+]] = arith.addi %[[ARG6]], %[[CONSTANT_1]] : i32
// CHECK:           wami.store %[[ADDI_0]], %[[VAL_9]]#1 : i64
// CHECK:           return
// CHECK:         }
// CHECK:         func.func private @__multi3(i32, i64, i64, i64, i64)
func.func @structured(%c: i1, %a: i128, %b: i128, %i: index, %p: i32) {
  %0 = scf.if %c -> (i128) {
    scf.yield %a : i128
  } else {
    scf.yield %b : i128
  }
  %1 = scf.index_switch %i -> i128
  case 1 {
    scf.yield %0 : i128
  }
  default {
    scf.yield %b : i128
  }
  %2, %3 = scf.while (%x = %1, %n = %b) : (i128, i128) -> (i128, i128) {
    %more = arith.cmpi ne, %x, %n : i128
    scf.condition(%more) %x, %n : i128, i128
  } do {
  ^bb0(%x: i128, %n: i128):
    %next = arith.andi %x, %n : i128
    scf.yield %next, %n : i128, i128
  }
  wami.scalar_store %p, %2 : i128
  return
}
func.func private @__multi3(i32, i128, i128)
// CHECK-LABEL:   func.func @reuses_existing_declaration(
// CHECK-SAME:      %[[ARG0:[^ ,:)]+]]: i64,
// CHECK-SAME:      %[[ARG1:[^ ,:)]+]]: i64,
// CHECK-SAME:      %[[ARG2:[^ ,:)]+]]: i32) {
// CHECK:           %[[ALLOCA_0:[^ ,:)]+]] = wami.alloca size 16 align 16 : i32
// CHECK:           call @__multi3(%[[ALLOCA_0]], %[[ARG0]], %[[ARG1]], %[[ARG0]], %[[ARG1]]) : (i32, i64, i64, i64, i64) -> ()
// CHECK:           %[[LOAD_0:[^ ,:)]+]] = wami.load %[[ALLOCA_0]] : i64
// CHECK:           %[[CONSTANT_0:[^ ,:)]+]] = arith.constant 8 : i32
// CHECK:           %[[ADDI_0:[^ ,:)]+]] = arith.addi %[[ALLOCA_0]], %[[CONSTANT_0]] : i32
// CHECK:           %[[LOAD_1:[^ ,:)]+]] = wami.load %[[ADDI_0]] : i64
// CHECK:           wami.store %[[ARG2]], %[[LOAD_0]] : i64
// CHECK:           %[[CONSTANT_1:[^ ,:)]+]] = arith.constant 8 : i32
// CHECK:           %[[ADDI_1:[^ ,:)]+]] = arith.addi %[[ARG2]], %[[CONSTANT_1]] : i32
// CHECK:           wami.store %[[ADDI_1]], %[[LOAD_1]] : i64
// CHECK:           return
// CHECK:         }
// CHECK:         func.func private @__divti3(i32, i64, i64, i64, i64)
// CHECK:         func.func private @__udivti3(i32, i64, i64, i64, i64)
// CHECK:         func.func private @__modti3(i32, i64, i64, i64, i64)
// CHECK:         func.func private @__umodti3(i32, i64, i64, i64, i64)
// CHECK:         func.func private @__ashlti3(i32, i64, i64, i32)
// CHECK:         func.func private @__lshrti3(i32, i64, i64, i32)
// CHECK:         func.func private @__ashrti3(i32, i64, i64, i32)
// CHECK:         func.func private @__floattisf(i64, i64) -> f32
// CHECK:         func.func private @__floattidf(i64, i64) -> f64
// CHECK:         func.func private @__floatuntisf(i64, i64) -> f32
// CHECK:         func.func private @__floatuntidf(i64, i64) -> f64
// CHECK:         func.func private @__fixsfti(i32, f32)
// CHECK:         func.func private @__fixdfti(i32, f64)
// CHECK:         func.func private @__fixunssfti(i32, f32)
// CHECK:         func.func private @__fixunsdfti(i32, f64)
// CHECK:         func.func private @__floattitf(i32, i64, i64)
// CHECK:         func.func private @__floatuntitf(i32, i64, i64)
// CHECK:         func.func private @__fixtfti(i32, i64, i64)
// CHECK:         func.func private @__fixunstfti(i32, i64, i64)
func.func @reuses_existing_declaration(%a: i128, %p: i32) {
  %0 = arith.muli %a, %a : i128
  wami.scalar_store %p, %0 : i128
  return
}
// CHECK-NOT:     func.func private @__multi3
