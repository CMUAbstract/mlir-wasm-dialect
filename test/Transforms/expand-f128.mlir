// RUN: wasm-opt %s --expand-f128 | FileCheck %s
//
// An f128 becomes the two i64 words (lo, hi) of its IEEE binary128 bit pattern.

// CHECK-LABEL:   func.func @constant(
// CHECK-SAME:      %[[ARG0:[^ ,:)]+]]: i32) {
// CHECK:           %[[CONSTANT_0:[^ ,:)]+]] = arith.constant 0 : i64
// CHECK:           %[[CONSTANT_1:[^ ,:)]+]] = arith.constant 4611404543450677248 : i64
// CHECK:           %[[CONSTANT_2:[^ ,:)]+]] = arith.constant -8905435550453399112 : i64
// CHECK:           %[[CONSTANT_3:[^ ,:)]+]] = arith.constant 4611846683310179025 : i64
// CHECK:           wami.store %[[ARG0]], %[[CONSTANT_0]] : i64
// CHECK:           %[[CONSTANT_4:[^ ,:)]+]] = arith.constant 8 : i32
// CHECK:           %[[ADDI_0:[^ ,:)]+]] = arith.addi %[[ARG0]], %[[CONSTANT_4]] : i32
// CHECK:           wami.store %[[ADDI_0]], %[[CONSTANT_1]] : i64
// CHECK:           wami.store %[[ARG0]], %[[CONSTANT_2]] : i64
// CHECK:           %[[CONSTANT_5:[^ ,:)]+]] = arith.constant 8 : i32
// CHECK:           %[[ADDI_1:[^ ,:)]+]] = arith.addi %[[ARG0]], %[[CONSTANT_5]] : i32
// CHECK:           wami.store %[[ADDI_1]], %[[CONSTANT_3]] : i64
// CHECK:           return
// CHECK:         }
func.func @constant(%p: i32) {
  %one = arith.constant 1.0 : f128
  %pi = arith.constant 0x4000921FB54442D18469898CC51701B8 : f128
  wami.scalar_store %p, %one : f128
  wami.scalar_store %p, %pi : f128
  return
}
// CHECK-LABEL:   func.func @arithmetic(
// CHECK-SAME:      %[[ARG0:[^ ,:)]+]]: i64,
// CHECK-SAME:      %[[ARG1:[^ ,:)]+]]: i64,
// CHECK-SAME:      %[[ARG2:[^ ,:)]+]]: i64,
// CHECK-SAME:      %[[ARG3:[^ ,:)]+]]: i64,
// CHECK-SAME:      %[[ARG4:[^ ,:)]+]]: i32) {
// CHECK:           %[[ALLOCA_0:[^ ,:)]+]] = wami.alloca size 16 align 16 : i32
// CHECK:           call @__addtf3(%[[ALLOCA_0]], %[[ARG0]], %[[ARG1]], %[[ARG2]], %[[ARG3]]) : (i32, i64, i64, i64, i64) -> ()
// CHECK:           %[[LOAD_0:[^ ,:)]+]] = wami.load %[[ALLOCA_0]] : i64
// CHECK:           %[[CONSTANT_0:[^ ,:)]+]] = arith.constant 8 : i32
// CHECK:           %[[ADDI_0:[^ ,:)]+]] = arith.addi %[[ALLOCA_0]], %[[CONSTANT_0]] : i32
// CHECK:           %[[LOAD_1:[^ ,:)]+]] = wami.load %[[ADDI_0]] : i64
// CHECK:           %[[ALLOCA_1:[^ ,:)]+]] = wami.alloca size 16 align 16 : i32
// CHECK:           call @__subtf3(%[[ALLOCA_1]], %[[LOAD_0]], %[[LOAD_1]], %[[ARG2]], %[[ARG3]]) : (i32, i64, i64, i64, i64) -> ()
// CHECK:           %[[LOAD_2:[^ ,:)]+]] = wami.load %[[ALLOCA_1]] : i64
// CHECK:           %[[CONSTANT_1:[^ ,:)]+]] = arith.constant 8 : i32
// CHECK:           %[[ADDI_1:[^ ,:)]+]] = arith.addi %[[ALLOCA_1]], %[[CONSTANT_1]] : i32
// CHECK:           %[[LOAD_3:[^ ,:)]+]] = wami.load %[[ADDI_1]] : i64
// CHECK:           %[[ALLOCA_2:[^ ,:)]+]] = wami.alloca size 16 align 16 : i32
// CHECK:           call @__multf3(%[[ALLOCA_2]], %[[LOAD_2]], %[[LOAD_3]], %[[ARG2]], %[[ARG3]]) : (i32, i64, i64, i64, i64) -> ()
// CHECK:           %[[LOAD_4:[^ ,:)]+]] = wami.load %[[ALLOCA_2]] : i64
// CHECK:           %[[CONSTANT_2:[^ ,:)]+]] = arith.constant 8 : i32
// CHECK:           %[[ADDI_2:[^ ,:)]+]] = arith.addi %[[ALLOCA_2]], %[[CONSTANT_2]] : i32
// CHECK:           %[[LOAD_5:[^ ,:)]+]] = wami.load %[[ADDI_2]] : i64
// CHECK:           %[[ALLOCA_3:[^ ,:)]+]] = wami.alloca size 16 align 16 : i32
// CHECK:           call @__divtf3(%[[ALLOCA_3]], %[[LOAD_4]], %[[LOAD_5]], %[[ARG2]], %[[ARG3]]) : (i32, i64, i64, i64, i64) -> ()
// CHECK:           %[[LOAD_6:[^ ,:)]+]] = wami.load %[[ALLOCA_3]] : i64
// CHECK:           %[[CONSTANT_3:[^ ,:)]+]] = arith.constant 8 : i32
// CHECK:           %[[ADDI_3:[^ ,:)]+]] = arith.addi %[[ALLOCA_3]], %[[CONSTANT_3]] : i32
// CHECK:           %[[LOAD_7:[^ ,:)]+]] = wami.load %[[ADDI_3]] : i64
// CHECK:           wami.store %[[ARG4]], %[[LOAD_6]] : i64
// CHECK:           %[[CONSTANT_4:[^ ,:)]+]] = arith.constant 8 : i32
// CHECK:           %[[ADDI_4:[^ ,:)]+]] = arith.addi %[[ARG4]], %[[CONSTANT_4]] : i32
// CHECK:           wami.store %[[ADDI_4]], %[[LOAD_7]] : i64
// CHECK:           return
// CHECK:         }
func.func @arithmetic(%a: f128, %b: f128, %p: i32) {
  %0 = arith.addf %a, %b : f128
  %1 = arith.subf %0, %b : f128
  %2 = arith.mulf %1, %b : f128
  %3 = arith.divf %2, %b : f128
  wami.scalar_store %p, %3 : f128
  return
}
// CHECK-LABEL:   func.func @sign_operations(
// CHECK-SAME:      %[[ARG0:[^ ,:)]+]]: i64,
// CHECK-SAME:      %[[ARG1:[^ ,:)]+]]: i64,
// CHECK-SAME:      %[[ARG2:[^ ,:)]+]]: i64,
// CHECK-SAME:      %[[ARG3:[^ ,:)]+]]: i64,
// CHECK-SAME:      %[[ARG4:[^ ,:)]+]]: i32) {
// CHECK:           %[[CONSTANT_0:[^ ,:)]+]] = arith.constant -9223372036854775808 : i64
// CHECK:           %[[XORI_0:[^ ,:)]+]] = arith.xori %[[ARG1]], %[[CONSTANT_0]] : i64
// CHECK:           %[[CONSTANT_1:[^ ,:)]+]] = arith.constant 9223372036854775807 : i64
// CHECK:           %[[ANDI_0:[^ ,:)]+]] = arith.andi %[[ARG1]], %[[CONSTANT_1]] : i64
// CHECK:           %[[CONSTANT_2:[^ ,:)]+]] = arith.constant 9223372036854775807 : i64
// CHECK:           %[[ANDI_1:[^ ,:)]+]] = arith.andi %[[ARG1]], %[[CONSTANT_2]] : i64
// CHECK:           %[[CONSTANT_3:[^ ,:)]+]] = arith.constant -9223372036854775808 : i64
// CHECK:           %[[ANDI_2:[^ ,:)]+]] = arith.andi %[[ARG3]], %[[CONSTANT_3]] : i64
// CHECK:           %[[ORI_0:[^ ,:)]+]] = arith.ori %[[ANDI_1]], %[[ANDI_2]] : i64
// CHECK:           wami.store %[[ARG4]], %[[ARG0]] : i64
// CHECK:           %[[CONSTANT_4:[^ ,:)]+]] = arith.constant 8 : i32
// CHECK:           %[[ADDI_0:[^ ,:)]+]] = arith.addi %[[ARG4]], %[[CONSTANT_4]] : i32
// CHECK:           wami.store %[[ADDI_0]], %[[XORI_0]] : i64
// CHECK:           wami.store %[[ARG4]], %[[ARG0]] : i64
// CHECK:           %[[CONSTANT_5:[^ ,:)]+]] = arith.constant 8 : i32
// CHECK:           %[[ADDI_1:[^ ,:)]+]] = arith.addi %[[ARG4]], %[[CONSTANT_5]] : i32
// CHECK:           wami.store %[[ADDI_1]], %[[ANDI_0]] : i64
// CHECK:           wami.store %[[ARG4]], %[[ARG0]] : i64
// CHECK:           %[[CONSTANT_6:[^ ,:)]+]] = arith.constant 8 : i32
// CHECK:           %[[ADDI_2:[^ ,:)]+]] = arith.addi %[[ARG4]], %[[CONSTANT_6]] : i32
// CHECK:           wami.store %[[ADDI_2]], %[[ORI_0]] : i64
// CHECK:           return
// CHECK:         }
func.func @sign_operations(%a: f128, %b: f128, %p: i32) {
  %0 = arith.negf %a : f128
  %1 = math.absf %a : f128
  %2 = math.copysign %a, %b : f128
  wami.scalar_store %p, %0 : f128
  wami.scalar_store %p, %1 : f128
  wami.scalar_store %p, %2 : f128
  return
}
// CHECK-LABEL:   func.func @ordered_comparisons(
// CHECK-SAME:      %[[ARG0:[^ ,:)]+]]: i64,
// CHECK-SAME:      %[[ARG1:[^ ,:)]+]]: i64,
// CHECK-SAME:      %[[ARG2:[^ ,:)]+]]: i64,
// CHECK-SAME:      %[[ARG3:[^ ,:)]+]]: i64) -> (i1, i1, i1, i1, i1, i1, i1) {
// CHECK:           %[[VAL_0:[^ ,:)]+]] = call @__eqtf2(%[[ARG0]], %[[ARG1]], %[[ARG2]], %[[ARG3]]) : (i64, i64, i64, i64) -> i32
// CHECK:           %[[CONSTANT_0:[^ ,:)]+]] = arith.constant 0 : i32
// CHECK:           %[[CMPI_0:[^ ,:)]+]] = arith.cmpi eq, %[[VAL_0]], %[[CONSTANT_0]] : i32
// CHECK:           %[[VAL_1:[^ ,:)]+]] = call @__gttf2(%[[ARG0]], %[[ARG1]], %[[ARG2]], %[[ARG3]]) : (i64, i64, i64, i64) -> i32
// CHECK:           %[[CONSTANT_1:[^ ,:)]+]] = arith.constant 0 : i32
// CHECK:           %[[CMPI_1:[^ ,:)]+]] = arith.cmpi sgt, %[[VAL_1]], %[[CONSTANT_1]] : i32
// CHECK:           %[[VAL_2:[^ ,:)]+]] = call @__getf2(%[[ARG0]], %[[ARG1]], %[[ARG2]], %[[ARG3]]) : (i64, i64, i64, i64) -> i32
// CHECK:           %[[CONSTANT_2:[^ ,:)]+]] = arith.constant 0 : i32
// CHECK:           %[[CMPI_2:[^ ,:)]+]] = arith.cmpi sge, %[[VAL_2]], %[[CONSTANT_2]] : i32
// CHECK:           %[[VAL_3:[^ ,:)]+]] = call @__lttf2(%[[ARG0]], %[[ARG1]], %[[ARG2]], %[[ARG3]]) : (i64, i64, i64, i64) -> i32
// CHECK:           %[[CONSTANT_3:[^ ,:)]+]] = arith.constant 0 : i32
// CHECK:           %[[CMPI_3:[^ ,:)]+]] = arith.cmpi slt, %[[VAL_3]], %[[CONSTANT_3]] : i32
// CHECK:           %[[VAL_4:[^ ,:)]+]] = call @__letf2(%[[ARG0]], %[[ARG1]], %[[ARG2]], %[[ARG3]]) : (i64, i64, i64, i64) -> i32
// CHECK:           %[[CONSTANT_4:[^ ,:)]+]] = arith.constant 0 : i32
// CHECK:           %[[CMPI_4:[^ ,:)]+]] = arith.cmpi sle, %[[VAL_4]], %[[CONSTANT_4]] : i32
// CHECK:           %[[VAL_5:[^ ,:)]+]] = call @__unordtf2(%[[ARG0]], %[[ARG1]], %[[ARG2]], %[[ARG3]]) : (i64, i64, i64, i64) -> i32
// CHECK:           %[[CONSTANT_5:[^ ,:)]+]] = arith.constant 0 : i32
// CHECK:           %[[CMPI_5:[^ ,:)]+]] = arith.cmpi eq, %[[VAL_5]], %[[CONSTANT_5]] : i32
// CHECK:           %[[VAL_6:[^ ,:)]+]] = call @__eqtf2(%[[ARG0]], %[[ARG1]], %[[ARG2]], %[[ARG3]]) : (i64, i64, i64, i64) -> i32
// CHECK:           %[[CONSTANT_6:[^ ,:)]+]] = arith.constant 0 : i32
// CHECK:           %[[CMPI_6:[^ ,:)]+]] = arith.cmpi ne, %[[VAL_6]], %[[CONSTANT_6]] : i32
// CHECK:           %[[ANDI_0:[^ ,:)]+]] = arith.andi %[[CMPI_5]], %[[CMPI_6]] : i1
// CHECK:           %[[VAL_7:[^ ,:)]+]] = call @__unordtf2(%[[ARG0]], %[[ARG1]], %[[ARG2]], %[[ARG3]]) : (i64, i64, i64, i64) -> i32
// CHECK:           %[[CONSTANT_7:[^ ,:)]+]] = arith.constant 0 : i32
// CHECK:           %[[CMPI_7:[^ ,:)]+]] = arith.cmpi eq, %[[VAL_7]], %[[CONSTANT_7]] : i32
// CHECK:           return %[[CMPI_0]], %[[CMPI_1]], %[[CMPI_2]], %[[CMPI_3]], %[[CMPI_4]], %[[ANDI_0]], %[[CMPI_7]] : i1, i1, i1, i1, i1, i1, i1
// CHECK:         }
func.func @ordered_comparisons(%a: f128, %b: f128) -> (i1, i1, i1, i1, i1, i1, i1) {
  %oeq = arith.cmpf oeq, %a, %b : f128
  %ogt = arith.cmpf ogt, %a, %b : f128
  %oge = arith.cmpf oge, %a, %b : f128
  %olt = arith.cmpf olt, %a, %b : f128
  %ole = arith.cmpf ole, %a, %b : f128
  %one = arith.cmpf one, %a, %b : f128
  %ord = arith.cmpf ord, %a, %b : f128
  return %oeq, %ogt, %oge, %olt, %ole, %one, %ord : i1, i1, i1, i1, i1, i1, i1
}
// CHECK-LABEL:   func.func @unordered_comparisons(
// CHECK-SAME:      %[[ARG0:[^ ,:)]+]]: i64,
// CHECK-SAME:      %[[ARG1:[^ ,:)]+]]: i64,
// CHECK-SAME:      %[[ARG2:[^ ,:)]+]]: i64,
// CHECK-SAME:      %[[ARG3:[^ ,:)]+]]: i64) -> (i1, i1, i1, i1, i1, i1, i1) {
// CHECK:           %[[VAL_0:[^ ,:)]+]] = call @__unordtf2(%[[ARG0]], %[[ARG1]], %[[ARG2]], %[[ARG3]]) : (i64, i64, i64, i64) -> i32
// CHECK:           %[[CONSTANT_0:[^ ,:)]+]] = arith.constant 0 : i32
// CHECK:           %[[CMPI_0:[^ ,:)]+]] = arith.cmpi ne, %[[VAL_0]], %[[CONSTANT_0]] : i32
// CHECK:           %[[VAL_1:[^ ,:)]+]] = call @__eqtf2(%[[ARG0]], %[[ARG1]], %[[ARG2]], %[[ARG3]]) : (i64, i64, i64, i64) -> i32
// CHECK:           %[[CONSTANT_1:[^ ,:)]+]] = arith.constant 0 : i32
// CHECK:           %[[CMPI_1:[^ ,:)]+]] = arith.cmpi eq, %[[VAL_1]], %[[CONSTANT_1]] : i32
// CHECK:           %[[ORI_0:[^ ,:)]+]] = arith.ori %[[CMPI_0]], %[[CMPI_1]] : i1
// CHECK:           %[[VAL_2:[^ ,:)]+]] = call @__letf2(%[[ARG0]], %[[ARG1]], %[[ARG2]], %[[ARG3]]) : (i64, i64, i64, i64) -> i32
// CHECK:           %[[CONSTANT_2:[^ ,:)]+]] = arith.constant 0 : i32
// CHECK:           %[[CMPI_2:[^ ,:)]+]] = arith.cmpi sgt, %[[VAL_2]], %[[CONSTANT_2]] : i32
// CHECK:           %[[VAL_3:[^ ,:)]+]] = call @__lttf2(%[[ARG0]], %[[ARG1]], %[[ARG2]], %[[ARG3]]) : (i64, i64, i64, i64) -> i32
// CHECK:           %[[CONSTANT_3:[^ ,:)]+]] = arith.constant 0 : i32
// CHECK:           %[[CMPI_3:[^ ,:)]+]] = arith.cmpi sge, %[[VAL_3]], %[[CONSTANT_3]] : i32
// CHECK:           %[[VAL_4:[^ ,:)]+]] = call @__getf2(%[[ARG0]], %[[ARG1]], %[[ARG2]], %[[ARG3]]) : (i64, i64, i64, i64) -> i32
// CHECK:           %[[CONSTANT_4:[^ ,:)]+]] = arith.constant 0 : i32
// CHECK:           %[[CMPI_4:[^ ,:)]+]] = arith.cmpi slt, %[[VAL_4]], %[[CONSTANT_4]] : i32
// CHECK:           %[[VAL_5:[^ ,:)]+]] = call @__gttf2(%[[ARG0]], %[[ARG1]], %[[ARG2]], %[[ARG3]]) : (i64, i64, i64, i64) -> i32
// CHECK:           %[[CONSTANT_5:[^ ,:)]+]] = arith.constant 0 : i32
// CHECK:           %[[CMPI_5:[^ ,:)]+]] = arith.cmpi sle, %[[VAL_5]], %[[CONSTANT_5]] : i32
// CHECK:           %[[VAL_6:[^ ,:)]+]] = call @__netf2(%[[ARG0]], %[[ARG1]], %[[ARG2]], %[[ARG3]]) : (i64, i64, i64, i64) -> i32
// CHECK:           %[[CONSTANT_6:[^ ,:)]+]] = arith.constant 0 : i32
// CHECK:           %[[CMPI_6:[^ ,:)]+]] = arith.cmpi ne, %[[VAL_6]], %[[CONSTANT_6]] : i32
// CHECK:           %[[VAL_7:[^ ,:)]+]] = call @__unordtf2(%[[ARG0]], %[[ARG1]], %[[ARG2]], %[[ARG3]]) : (i64, i64, i64, i64) -> i32
// CHECK:           %[[CONSTANT_7:[^ ,:)]+]] = arith.constant 0 : i32
// CHECK:           %[[CMPI_7:[^ ,:)]+]] = arith.cmpi ne, %[[VAL_7]], %[[CONSTANT_7]] : i32
// CHECK:           return %[[ORI_0]], %[[CMPI_2]], %[[CMPI_3]], %[[CMPI_4]], %[[CMPI_5]], %[[CMPI_6]], %[[CMPI_7]] : i1, i1, i1, i1, i1, i1, i1
// CHECK:         }
func.func @unordered_comparisons(%a: f128, %b: f128) -> (i1, i1, i1, i1, i1, i1, i1) {
  %ueq = arith.cmpf ueq, %a, %b : f128
  %ugt = arith.cmpf ugt, %a, %b : f128
  %uge = arith.cmpf uge, %a, %b : f128
  %ult = arith.cmpf ult, %a, %b : f128
  %ule = arith.cmpf ule, %a, %b : f128
  %une = arith.cmpf une, %a, %b : f128
  %uno = arith.cmpf uno, %a, %b : f128
  return %ueq, %ugt, %uge, %ult, %ule, %une, %uno : i1, i1, i1, i1, i1, i1, i1
}
// CHECK-LABEL:   func.func @constant_comparisons(
// CHECK-SAME:      %[[ARG0:[^ ,:)]+]]: i64,
// CHECK-SAME:      %[[ARG1:[^ ,:)]+]]: i64,
// CHECK-SAME:      %[[ARG2:[^ ,:)]+]]: i64,
// CHECK-SAME:      %[[ARG3:[^ ,:)]+]]: i64) -> (i1, i1) {
// CHECK:           %[[CONSTANT_0:[^ ,:)]+]] = arith.constant false
// CHECK:           %[[CONSTANT_1:[^ ,:)]+]] = arith.constant true
// CHECK:           return %[[CONSTANT_0]], %[[CONSTANT_1]] : i1, i1
// CHECK:         }
func.func @constant_comparisons(%a: f128, %b: f128) -> (i1, i1) {
  %false = arith.cmpf false, %a, %b : f128
  %true = arith.cmpf true, %a, %b : f128
  return %false, %true : i1, i1
}
// CHECK-LABEL:   func.func @classification(
// CHECK-SAME:      %[[ARG0:[^ ,:)]+]]: i64,
// CHECK-SAME:      %[[ARG1:[^ ,:)]+]]: i64) -> (i1, i1, i1) {
// CHECK:           %[[CONSTANT_0:[^ ,:)]+]] = arith.constant 9223372036854775807 : i64
// CHECK:           %[[ANDI_0:[^ ,:)]+]] = arith.andi %[[ARG1]], %[[CONSTANT_0]] : i64
// CHECK:           %[[CONSTANT_1:[^ ,:)]+]] = arith.constant 9223090561878065152 : i64
// CHECK:           %[[CMPI_0:[^ ,:)]+]] = arith.cmpi eq, %[[ANDI_0]], %[[CONSTANT_1]] : i64
// CHECK:           %[[CONSTANT_2:[^ ,:)]+]] = arith.constant 0 : i64
// CHECK:           %[[CMPI_1:[^ ,:)]+]] = arith.cmpi ne, %[[ARG0]], %[[CONSTANT_2]] : i64
// CHECK:           %[[ANDI_1:[^ ,:)]+]] = arith.andi %[[CMPI_0]], %[[CMPI_1]] : i1
// CHECK:           %[[CONSTANT_3:[^ ,:)]+]] = arith.constant 9223372036854775807 : i64
// CHECK:           %[[ANDI_2:[^ ,:)]+]] = arith.andi %[[ARG1]], %[[CONSTANT_3]] : i64
// CHECK:           %[[CONSTANT_4:[^ ,:)]+]] = arith.constant 9223090561878065152 : i64
// CHECK:           %[[CMPI_2:[^ ,:)]+]] = arith.cmpi ugt, %[[ANDI_2]], %[[CONSTANT_4]] : i64
// CHECK:           %[[ORI_0:[^ ,:)]+]] = arith.ori %[[CMPI_2]], %[[ANDI_1]] : i1
// CHECK:           %[[CONSTANT_5:[^ ,:)]+]] = arith.constant 9223372036854775807 : i64
// CHECK:           %[[ANDI_3:[^ ,:)]+]] = arith.andi %[[ARG1]], %[[CONSTANT_5]] : i64
// CHECK:           %[[CONSTANT_6:[^ ,:)]+]] = arith.constant 9223090561878065152 : i64
// CHECK:           %[[CMPI_3:[^ ,:)]+]] = arith.cmpi eq, %[[ANDI_3]], %[[CONSTANT_6]] : i64
// CHECK:           %[[CONSTANT_7:[^ ,:)]+]] = arith.constant 0 : i64
// CHECK:           %[[CMPI_4:[^ ,:)]+]] = arith.cmpi eq, %[[ARG0]], %[[CONSTANT_7]] : i64
// CHECK:           %[[ANDI_4:[^ ,:)]+]] = arith.andi %[[CMPI_3]], %[[CMPI_4]] : i1
// CHECK:           %[[CONSTANT_8:[^ ,:)]+]] = arith.constant 9223372036854775807 : i64
// CHECK:           %[[ANDI_5:[^ ,:)]+]] = arith.andi %[[ARG1]], %[[CONSTANT_8]] : i64
// CHECK:           %[[CONSTANT_9:[^ ,:)]+]] = arith.constant 9223090561878065152 : i64
// CHECK:           %[[CMPI_5:[^ ,:)]+]] = arith.cmpi ult, %[[ANDI_5]], %[[CONSTANT_9]] : i64
// CHECK:           return %[[ORI_0]], %[[ANDI_4]], %[[CMPI_5]] : i1, i1, i1
// CHECK:         }
func.func @classification(%a: f128) -> (i1, i1, i1) {
  %nan = math.isnan %a : f128
  %inf = math.isinf %a : f128
  %finite = math.isfinite %a : f128
  return %nan, %inf, %finite : i1, i1, i1
}
// CHECK-LABEL:   func.func @float_conversions(
// CHECK-SAME:      %[[ARG0:[^ ,:)]+]]: f32,
// CHECK-SAME:      %[[ARG1:[^ ,:)]+]]: f64,
// CHECK-SAME:      %[[ARG2:[^ ,:)]+]]: i64,
// CHECK-SAME:      %[[ARG3:[^ ,:)]+]]: i64,
// CHECK-SAME:      %[[ARG4:[^ ,:)]+]]: i32) -> (f32, f64) {
// CHECK:           %[[ALLOCA_0:[^ ,:)]+]] = wami.alloca size 16 align 16 : i32
// CHECK:           call @__extendsftf2(%[[ALLOCA_0]], %[[ARG0]]) : (i32, f32) -> ()
// CHECK:           %[[LOAD_0:[^ ,:)]+]] = wami.load %[[ALLOCA_0]] : i64
// CHECK:           %[[CONSTANT_0:[^ ,:)]+]] = arith.constant 8 : i32
// CHECK:           %[[ADDI_0:[^ ,:)]+]] = arith.addi %[[ALLOCA_0]], %[[CONSTANT_0]] : i32
// CHECK:           %[[LOAD_1:[^ ,:)]+]] = wami.load %[[ADDI_0]] : i64
// CHECK:           %[[ALLOCA_1:[^ ,:)]+]] = wami.alloca size 16 align 16 : i32
// CHECK:           call @__extenddftf2(%[[ALLOCA_1]], %[[ARG1]]) : (i32, f64) -> ()
// CHECK:           %[[LOAD_2:[^ ,:)]+]] = wami.load %[[ALLOCA_1]] : i64
// CHECK:           %[[CONSTANT_1:[^ ,:)]+]] = arith.constant 8 : i32
// CHECK:           %[[ADDI_1:[^ ,:)]+]] = arith.addi %[[ALLOCA_1]], %[[CONSTANT_1]] : i32
// CHECK:           %[[LOAD_3:[^ ,:)]+]] = wami.load %[[ADDI_1]] : i64
// CHECK:           wami.store %[[ARG4]], %[[LOAD_0]] : i64
// CHECK:           %[[CONSTANT_2:[^ ,:)]+]] = arith.constant 8 : i32
// CHECK:           %[[ADDI_2:[^ ,:)]+]] = arith.addi %[[ARG4]], %[[CONSTANT_2]] : i32
// CHECK:           wami.store %[[ADDI_2]], %[[LOAD_1]] : i64
// CHECK:           wami.store %[[ARG4]], %[[LOAD_2]] : i64
// CHECK:           %[[CONSTANT_3:[^ ,:)]+]] = arith.constant 8 : i32
// CHECK:           %[[ADDI_3:[^ ,:)]+]] = arith.addi %[[ARG4]], %[[CONSTANT_3]] : i32
// CHECK:           wami.store %[[ADDI_3]], %[[LOAD_3]] : i64
// CHECK:           %[[VAL_0:[^ ,:)]+]] = call @__trunctfsf2(%[[ARG2]], %[[ARG3]]) : (i64, i64) -> f32
// CHECK:           %[[VAL_1:[^ ,:)]+]] = call @__trunctfdf2(%[[ARG2]], %[[ARG3]]) : (i64, i64) -> f64
// CHECK:           return %[[VAL_0]], %[[VAL_1]] : f32, f64
// CHECK:         }
func.func @float_conversions(%s: f32, %d: f64, %a: f128, %p: i32) -> (f32, f64) {
  %0 = arith.extf %s : f32 to f128
  %1 = arith.extf %d : f64 to f128
  wami.scalar_store %p, %0 : f128
  wami.scalar_store %p, %1 : f128
  %2 = arith.truncf %a : f128 to f32
  %3 = arith.truncf %a : f128 to f64
  return %2, %3 : f32, f64
}
// CHECK-LABEL:   func.func @signed_int_to_float(
// CHECK-SAME:      %[[ARG0:[^ ,:)]+]]: i8,
// CHECK-SAME:      %[[ARG1:[^ ,:)]+]]: i32,
// CHECK-SAME:      %[[ARG2:[^ ,:)]+]]: i64,
// CHECK-SAME:      %[[ARG3:[^ ,:)]+]]: i32) {
// CHECK:           %[[EXTSI_0:[^ ,:)]+]] = arith.extsi %[[ARG0]] : i8 to i32
// CHECK:           %[[ALLOCA_0:[^ ,:)]+]] = wami.alloca size 16 align 16 : i32
// CHECK:           call @__floatsitf(%[[ALLOCA_0]], %[[EXTSI_0]]) : (i32, i32) -> ()
// CHECK:           %[[LOAD_0:[^ ,:)]+]] = wami.load %[[ALLOCA_0]] : i64
// CHECK:           %[[CONSTANT_0:[^ ,:)]+]] = arith.constant 8 : i32
// CHECK:           %[[ADDI_0:[^ ,:)]+]] = arith.addi %[[ALLOCA_0]], %[[CONSTANT_0]] : i32
// CHECK:           %[[LOAD_1:[^ ,:)]+]] = wami.load %[[ADDI_0]] : i64
// CHECK:           %[[ALLOCA_1:[^ ,:)]+]] = wami.alloca size 16 align 16 : i32
// CHECK:           call @__floatsitf(%[[ALLOCA_1]], %[[ARG1]]) : (i32, i32) -> ()
// CHECK:           %[[LOAD_2:[^ ,:)]+]] = wami.load %[[ALLOCA_1]] : i64
// CHECK:           %[[CONSTANT_1:[^ ,:)]+]] = arith.constant 8 : i32
// CHECK:           %[[ADDI_1:[^ ,:)]+]] = arith.addi %[[ALLOCA_1]], %[[CONSTANT_1]] : i32
// CHECK:           %[[LOAD_3:[^ ,:)]+]] = wami.load %[[ADDI_1]] : i64
// CHECK:           %[[ALLOCA_2:[^ ,:)]+]] = wami.alloca size 16 align 16 : i32
// CHECK:           call @__floatditf(%[[ALLOCA_2]], %[[ARG2]]) : (i32, i64) -> ()
// CHECK:           %[[LOAD_4:[^ ,:)]+]] = wami.load %[[ALLOCA_2]] : i64
// CHECK:           %[[CONSTANT_2:[^ ,:)]+]] = arith.constant 8 : i32
// CHECK:           %[[ADDI_2:[^ ,:)]+]] = arith.addi %[[ALLOCA_2]], %[[CONSTANT_2]] : i32
// CHECK:           %[[LOAD_5:[^ ,:)]+]] = wami.load %[[ADDI_2]] : i64
// CHECK:           wami.store %[[ARG3]], %[[LOAD_0]] : i64
// CHECK:           %[[CONSTANT_3:[^ ,:)]+]] = arith.constant 8 : i32
// CHECK:           %[[ADDI_3:[^ ,:)]+]] = arith.addi %[[ARG3]], %[[CONSTANT_3]] : i32
// CHECK:           wami.store %[[ADDI_3]], %[[LOAD_1]] : i64
// CHECK:           wami.store %[[ARG3]], %[[LOAD_2]] : i64
// CHECK:           %[[CONSTANT_4:[^ ,:)]+]] = arith.constant 8 : i32
// CHECK:           %[[ADDI_4:[^ ,:)]+]] = arith.addi %[[ARG3]], %[[CONSTANT_4]] : i32
// CHECK:           wami.store %[[ADDI_4]], %[[LOAD_3]] : i64
// CHECK:           wami.store %[[ARG3]], %[[LOAD_4]] : i64
// CHECK:           %[[CONSTANT_5:[^ ,:)]+]] = arith.constant 8 : i32
// CHECK:           %[[ADDI_5:[^ ,:)]+]] = arith.addi %[[ARG3]], %[[CONSTANT_5]] : i32
// CHECK:           wami.store %[[ADDI_5]], %[[LOAD_5]] : i64
// CHECK:           return
// CHECK:         }
func.func @signed_int_to_float(%b: i8, %i: i32, %l: i64, %p: i32) {
  %0 = arith.sitofp %b : i8 to f128
  %1 = arith.sitofp %i : i32 to f128
  %2 = arith.sitofp %l : i64 to f128
  wami.scalar_store %p, %0 : f128
  wami.scalar_store %p, %1 : f128
  wami.scalar_store %p, %2 : f128
  return
}
// CHECK-LABEL:   func.func @unsigned_int_to_float(
// CHECK-SAME:      %[[ARG0:[^ ,:)]+]]: i1,
// CHECK-SAME:      %[[ARG1:[^ ,:)]+]]: i32,
// CHECK-SAME:      %[[ARG2:[^ ,:)]+]]: i64,
// CHECK-SAME:      %[[ARG3:[^ ,:)]+]]: i32) {
// CHECK:           %[[EXTUI_0:[^ ,:)]+]] = arith.extui %[[ARG0]] : i1 to i32
// CHECK:           %[[ALLOCA_0:[^ ,:)]+]] = wami.alloca size 16 align 16 : i32
// CHECK:           call @__floatunsitf(%[[ALLOCA_0]], %[[EXTUI_0]]) : (i32, i32) -> ()
// CHECK:           %[[LOAD_0:[^ ,:)]+]] = wami.load %[[ALLOCA_0]] : i64
// CHECK:           %[[CONSTANT_0:[^ ,:)]+]] = arith.constant 8 : i32
// CHECK:           %[[ADDI_0:[^ ,:)]+]] = arith.addi %[[ALLOCA_0]], %[[CONSTANT_0]] : i32
// CHECK:           %[[LOAD_1:[^ ,:)]+]] = wami.load %[[ADDI_0]] : i64
// CHECK:           %[[ALLOCA_1:[^ ,:)]+]] = wami.alloca size 16 align 16 : i32
// CHECK:           call @__floatunsitf(%[[ALLOCA_1]], %[[ARG1]]) : (i32, i32) -> ()
// CHECK:           %[[LOAD_2:[^ ,:)]+]] = wami.load %[[ALLOCA_1]] : i64
// CHECK:           %[[CONSTANT_1:[^ ,:)]+]] = arith.constant 8 : i32
// CHECK:           %[[ADDI_1:[^ ,:)]+]] = arith.addi %[[ALLOCA_1]], %[[CONSTANT_1]] : i32
// CHECK:           %[[LOAD_3:[^ ,:)]+]] = wami.load %[[ADDI_1]] : i64
// CHECK:           %[[ALLOCA_2:[^ ,:)]+]] = wami.alloca size 16 align 16 : i32
// CHECK:           call @__floatunditf(%[[ALLOCA_2]], %[[ARG2]]) : (i32, i64) -> ()
// CHECK:           %[[LOAD_4:[^ ,:)]+]] = wami.load %[[ALLOCA_2]] : i64
// CHECK:           %[[CONSTANT_2:[^ ,:)]+]] = arith.constant 8 : i32
// CHECK:           %[[ADDI_2:[^ ,:)]+]] = arith.addi %[[ALLOCA_2]], %[[CONSTANT_2]] : i32
// CHECK:           %[[LOAD_5:[^ ,:)]+]] = wami.load %[[ADDI_2]] : i64
// CHECK:           wami.store %[[ARG3]], %[[LOAD_0]] : i64
// CHECK:           %[[CONSTANT_3:[^ ,:)]+]] = arith.constant 8 : i32
// CHECK:           %[[ADDI_3:[^ ,:)]+]] = arith.addi %[[ARG3]], %[[CONSTANT_3]] : i32
// CHECK:           wami.store %[[ADDI_3]], %[[LOAD_1]] : i64
// CHECK:           wami.store %[[ARG3]], %[[LOAD_2]] : i64
// CHECK:           %[[CONSTANT_4:[^ ,:)]+]] = arith.constant 8 : i32
// CHECK:           %[[ADDI_4:[^ ,:)]+]] = arith.addi %[[ARG3]], %[[CONSTANT_4]] : i32
// CHECK:           wami.store %[[ADDI_4]], %[[LOAD_3]] : i64
// CHECK:           wami.store %[[ARG3]], %[[LOAD_4]] : i64
// CHECK:           %[[CONSTANT_5:[^ ,:)]+]] = arith.constant 8 : i32
// CHECK:           %[[ADDI_5:[^ ,:)]+]] = arith.addi %[[ARG3]], %[[CONSTANT_5]] : i32
// CHECK:           wami.store %[[ADDI_5]], %[[LOAD_5]] : i64
// CHECK:           return
// CHECK:         }
func.func @unsigned_int_to_float(%b: i1, %i: i32, %l: i64, %p: i32) {
  %0 = arith.uitofp %b : i1 to f128
  %1 = arith.uitofp %i : i32 to f128
  %2 = arith.uitofp %l : i64 to f128
  wami.scalar_store %p, %0 : f128
  wami.scalar_store %p, %1 : f128
  wami.scalar_store %p, %2 : f128
  return
}
// CHECK-LABEL:   func.func @float_to_signed_int(
// CHECK-SAME:      %[[ARG0:[^ ,:)]+]]: i64,
// CHECK-SAME:      %[[ARG1:[^ ,:)]+]]: i64) -> (i8, i32, i64) {
// CHECK:           %[[VAL_0:[^ ,:)]+]] = call @__fixtfsi(%[[ARG0]], %[[ARG1]]) : (i64, i64) -> i32
// CHECK:           %[[TRUNCI_0:[^ ,:)]+]] = arith.trunci %[[VAL_0]] : i32 to i8
// CHECK:           %[[VAL_1:[^ ,:)]+]] = call @__fixtfsi(%[[ARG0]], %[[ARG1]]) : (i64, i64) -> i32
// CHECK:           %[[VAL_2:[^ ,:)]+]] = call @__fixtfdi(%[[ARG0]], %[[ARG1]]) : (i64, i64) -> i64
// CHECK:           return %[[TRUNCI_0]], %[[VAL_1]], %[[VAL_2]] : i8, i32, i64
// CHECK:         }
func.func @float_to_signed_int(%a: f128) -> (i8, i32, i64) {
  %0 = arith.fptosi %a : f128 to i8
  %1 = arith.fptosi %a : f128 to i32
  %2 = arith.fptosi %a : f128 to i64
  return %0, %1, %2 : i8, i32, i64
}
// CHECK-LABEL:   func.func @float_to_unsigned_int(
// CHECK-SAME:      %[[ARG0:[^ ,:)]+]]: i64,
// CHECK-SAME:      %[[ARG1:[^ ,:)]+]]: i64) -> (i16, i32, i64) {
// CHECK:           %[[VAL_0:[^ ,:)]+]] = call @__fixunstfsi(%[[ARG0]], %[[ARG1]]) : (i64, i64) -> i32
// CHECK:           %[[TRUNCI_0:[^ ,:)]+]] = arith.trunci %[[VAL_0]] : i32 to i16
// CHECK:           %[[VAL_1:[^ ,:)]+]] = call @__fixunstfsi(%[[ARG0]], %[[ARG1]]) : (i64, i64) -> i32
// CHECK:           %[[VAL_2:[^ ,:)]+]] = call @__fixunstfdi(%[[ARG0]], %[[ARG1]]) : (i64, i64) -> i64
// CHECK:           return %[[TRUNCI_0]], %[[VAL_1]], %[[VAL_2]] : i16, i32, i64
// CHECK:         }
func.func @float_to_unsigned_int(%a: f128) -> (i16, i32, i64) {
  %0 = arith.fptoui %a : f128 to i16
  %1 = arith.fptoui %a : f128 to i32
  %2 = arith.fptoui %a : f128 to i64
  return %0, %1, %2 : i16, i32, i64
}
// CHECK-LABEL:   func.func @wide_int_to_float(
// CHECK-SAME:      %[[ARG0:[^ ,:)]+]]: i128,
// CHECK-SAME:      %[[ARG1:[^ ,:)]+]]: i96,
// CHECK-SAME:      %[[ARG2:[^ ,:)]+]]: i32) {
// CHECK:           %[[TRUNCI_0:[^ ,:)]+]] = arith.trunci %[[ARG0]] : i128 to i64
// CHECK:           %[[CONSTANT_0:[^ ,:)]+]] = arith.constant 64 : i128
// CHECK:           %[[SHRUI_0:[^ ,:)]+]] = arith.shrui %[[ARG0]], %[[CONSTANT_0]] : i128
// CHECK:           %[[TRUNCI_1:[^ ,:)]+]] = arith.trunci %[[SHRUI_0]] : i128 to i64
// CHECK:           %[[ALLOCA_0:[^ ,:)]+]] = wami.alloca size 16 align 16 : i32
// CHECK:           call @__floattitf(%[[ALLOCA_0]], %[[TRUNCI_0]], %[[TRUNCI_1]]) : (i32, i64, i64) -> ()
// CHECK:           %[[LOAD_0:[^ ,:)]+]] = wami.load %[[ALLOCA_0]] : i64
// CHECK:           %[[CONSTANT_1:[^ ,:)]+]] = arith.constant 8 : i32
// CHECK:           %[[ADDI_0:[^ ,:)]+]] = arith.addi %[[ALLOCA_0]], %[[CONSTANT_1]] : i32
// CHECK:           %[[LOAD_1:[^ ,:)]+]] = wami.load %[[ADDI_0]] : i64
// CHECK:           %[[EXTUI_0:[^ ,:)]+]] = arith.extui %[[ARG1]] : i96 to i128
// CHECK:           %[[TRUNCI_2:[^ ,:)]+]] = arith.trunci %[[EXTUI_0]] : i128 to i64
// CHECK:           %[[CONSTANT_2:[^ ,:)]+]] = arith.constant 64 : i128
// CHECK:           %[[SHRUI_1:[^ ,:)]+]] = arith.shrui %[[EXTUI_0]], %[[CONSTANT_2]] : i128
// CHECK:           %[[TRUNCI_3:[^ ,:)]+]] = arith.trunci %[[SHRUI_1]] : i128 to i64
// CHECK:           %[[ALLOCA_1:[^ ,:)]+]] = wami.alloca size 16 align 16 : i32
// CHECK:           call @__floatuntitf(%[[ALLOCA_1]], %[[TRUNCI_2]], %[[TRUNCI_3]]) : (i32, i64, i64) -> ()
// CHECK:           %[[LOAD_2:[^ ,:)]+]] = wami.load %[[ALLOCA_1]] : i64
// CHECK:           %[[CONSTANT_3:[^ ,:)]+]] = arith.constant 8 : i32
// CHECK:           %[[ADDI_1:[^ ,:)]+]] = arith.addi %[[ALLOCA_1]], %[[CONSTANT_3]] : i32
// CHECK:           %[[LOAD_3:[^ ,:)]+]] = wami.load %[[ADDI_1]] : i64
// CHECK:           wami.store %[[ARG2]], %[[LOAD_0]] : i64
// CHECK:           %[[CONSTANT_4:[^ ,:)]+]] = arith.constant 8 : i32
// CHECK:           %[[ADDI_2:[^ ,:)]+]] = arith.addi %[[ARG2]], %[[CONSTANT_4]] : i32
// CHECK:           wami.store %[[ADDI_2]], %[[LOAD_1]] : i64
// CHECK:           wami.store %[[ARG2]], %[[LOAD_2]] : i64
// CHECK:           %[[CONSTANT_5:[^ ,:)]+]] = arith.constant 8 : i32
// CHECK:           %[[ADDI_3:[^ ,:)]+]] = arith.addi %[[ARG2]], %[[CONSTANT_5]] : i32
// CHECK:           wami.store %[[ADDI_3]], %[[LOAD_3]] : i64
// CHECK:           return
// CHECK:         }
func.func @wide_int_to_float(%x: i128, %y: i96, %p: i32) {
  %0 = arith.sitofp %x : i128 to f128
  %1 = arith.uitofp %y : i96 to f128
  wami.scalar_store %p, %0 : f128
  wami.scalar_store %p, %1 : f128
  return
}
// CHECK-LABEL:   func.func @float_to_wide_int(
// CHECK-SAME:      %[[ARG0:[^ ,:)]+]]: i64,
// CHECK-SAME:      %[[ARG1:[^ ,:)]+]]: i64) -> (i128, i96) {
// CHECK:           %[[ALLOCA_0:[^ ,:)]+]] = wami.alloca size 16 align 16 : i32
// CHECK:           call @__fixtfti(%[[ALLOCA_0]], %[[ARG0]], %[[ARG1]]) : (i32, i64, i64) -> ()
// CHECK:           %[[LOAD_0:[^ ,:)]+]] = wami.scalar_load %[[ALLOCA_0]] : i128
// CHECK:           %[[ALLOCA_1:[^ ,:)]+]] = wami.alloca size 16 align 16 : i32
// CHECK:           call @__fixunstfti(%[[ALLOCA_1]], %[[ARG0]], %[[ARG1]]) : (i32, i64, i64) -> ()
// CHECK:           %[[LOAD_1:[^ ,:)]+]] = wami.scalar_load %[[ALLOCA_1]] : i128
// CHECK:           %[[TRUNCI_0:[^ ,:)]+]] = arith.trunci %[[LOAD_1]] : i128 to i96
// CHECK:           return %[[LOAD_0]], %[[TRUNCI_0]] : i128, i96
// CHECK:         }
func.func @float_to_wide_int(%a: f128) -> (i128, i96) {
  %0 = arith.fptosi %a : f128 to i128
  %1 = arith.fptoui %a : f128 to i96
  return %0, %1 : i128, i96
}
// CHECK-LABEL:   func.func @bitcasts(
// CHECK-SAME:      %[[ARG0:[^ ,:)]+]]: i64,
// CHECK-SAME:      %[[ARG1:[^ ,:)]+]]: i64,
// CHECK-SAME:      %[[ARG2:[^ ,:)]+]]: i128,
// CHECK-SAME:      %[[ARG3:[^ ,:)]+]]: i32) -> i128 {
// CHECK:           %[[EXTUI_0:[^ ,:)]+]] = arith.extui %[[ARG1]] : i64 to i128
// CHECK:           %[[CONSTANT_0:[^ ,:)]+]] = arith.constant 64 : i128
// CHECK:           %[[SHLI_0:[^ ,:)]+]] = arith.shli %[[EXTUI_0]], %[[CONSTANT_0]] : i128
// CHECK:           %[[EXTUI_1:[^ ,:)]+]] = arith.extui %[[ARG0]] : i64 to i128
// CHECK:           %[[ORI_0:[^ ,:)]+]] = arith.ori %[[SHLI_0]], %[[EXTUI_1]] : i128
// CHECK:           %[[TRUNCI_0:[^ ,:)]+]] = arith.trunci %[[ARG2]] : i128 to i64
// CHECK:           %[[CONSTANT_1:[^ ,:)]+]] = arith.constant 64 : i128
// CHECK:           %[[SHRUI_0:[^ ,:)]+]] = arith.shrui %[[ARG2]], %[[CONSTANT_1]] : i128
// CHECK:           %[[TRUNCI_1:[^ ,:)]+]] = arith.trunci %[[SHRUI_0]] : i128 to i64
// CHECK:           wami.store %[[ARG3]], %[[TRUNCI_0]] : i64
// CHECK:           %[[CONSTANT_2:[^ ,:)]+]] = arith.constant 8 : i32
// CHECK:           %[[ADDI_0:[^ ,:)]+]] = arith.addi %[[ARG3]], %[[CONSTANT_2]] : i32
// CHECK:           wami.store %[[ADDI_0]], %[[TRUNCI_1]] : i64
// CHECK:           return %[[ORI_0]] : i128
// CHECK:         }
func.func @bitcasts(%a: f128, %x: i128, %p: i32) -> i128 {
  %0 = arith.bitcast %a : f128 to i128
  %1 = arith.bitcast %x : i128 to f128
  wami.scalar_store %p, %1 : f128
  return %0 : i128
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
func.func @select(%c: i1, %a: f128, %b: f128, %p: i32) {
  %0 = arith.select %c, %a, %b : f128
  wami.scalar_store %p, %0 : f128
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
  %0 = ub.poison : f128
  wami.scalar_store %p, %0 : f128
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
// CHECK:           return
// CHECK:         }
// CHECK:         func.func private @callee(i32, i64, i64, f64)
func.func @memory(%p: i32, %q: i32) {
  %0 = wami.scalar_load %p : f128
  wami.scalar_store %q, %0 : f128
  %1 = wami.scalar_load %p volatile align 1 : f128
  wami.scalar_store %q, %1 volatile align 4 : f128
  return
}
func.func private @callee(i32, f128, f64)
// CHECK-LABEL:   func.func @calls(
// CHECK-SAME:                     %[[ARG0:[^ ,:)]+]]: i64,
// CHECK-SAME:                     %[[ARG1:[^ ,:)]+]]: i64,
// CHECK-SAME:                     %[[ARG2:[^ ,:)]+]]: f64,
// CHECK-SAME:                     %[[ARG3:[^ ,:)]+]]: i32) {
// CHECK:           call @callee(%[[ARG3]], %[[ARG0]], %[[ARG1]], %[[ARG2]]) : (i32, i64, i64, f64) -> ()
// CHECK:           %[[CALL_INDIRECT_0:[^ ,:)]+]] = wami.call_indirect %[[ARG3]](%[[ARG0]], %[[ARG1]], %[[ARG2]]) : (i64, i64, f64) -> i32
// CHECK:           return
// CHECK:         }
func.func @calls(%a: f128, %d: f64, %f: i32) {
  call @callee(%f, %a, %d) : (i32, f128, f64) -> ()
  %r = wami.call_indirect %f(%a, %d) : (f128, f64) -> i32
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
// CHECK:             %[[CALL_0:[^ ,:)]+]] = func.call @__netf2(%[[VAL_1]], %[[VAL_2]], %[[VAL_3]], %[[VAL_4]]) : (i64, i64, i64, i64) -> i32
// CHECK:             %[[CONSTANT_0:[^ ,:)]+]] = arith.constant 0 : i32
// CHECK:             %[[CMPI_0:[^ ,:)]+]] = arith.cmpi ne, %[[CALL_0]], %[[CONSTANT_0]] : i32
// CHECK:             scf.condition(%[[CMPI_0]]) %[[VAL_1]], %[[VAL_2]], %[[VAL_3]], %[[VAL_4]] : i64, i64, i64, i64
// CHECK:           } do {
// CHECK:           ^bb0(%[[VAL_5:[^ ,:)]+]]: i64, %[[VAL_6:[^ ,:)]+]]: i64, %[[VAL_7:[^ ,:)]+]]: i64, %[[VAL_8:[^ ,:)]+]]: i64):
// CHECK:             %[[CONSTANT_1:[^ ,:)]+]] = arith.constant -9223372036854775808 : i64
// CHECK:             %[[XORI_0:[^ ,:)]+]] = arith.xori %[[VAL_6]], %[[CONSTANT_1]] : i64
// CHECK:             scf.yield %[[VAL_5]], %[[XORI_0]], %[[VAL_7]], %[[VAL_8]] : i64, i64, i64, i64
// CHECK:           }
// CHECK:           wami.store %[[ARG6]], %[[VAL_9:[^ ,:)]+]]#0 : i64
// CHECK:           %[[CONSTANT_2:[^ ,:)]+]] = arith.constant 8 : i32
// CHECK:           %[[ADDI_0:[^ ,:)]+]] = arith.addi %[[ARG6]], %[[CONSTANT_2]] : i32
// CHECK:           wami.store %[[ADDI_0]], %[[VAL_9]]#1 : i64
// CHECK:           return
// CHECK:         }
func.func @structured(%c: i1, %a: f128, %b: f128, %i: index, %p: i32) {
  %0 = scf.if %c -> (f128) {
    scf.yield %a : f128
  } else {
    scf.yield %b : f128
  }
  %1 = scf.index_switch %i -> f128
  case 1 {
    scf.yield %0 : f128
  }
  default {
    scf.yield %b : f128
  }
  %2, %3 = scf.while (%x = %1, %n = %b) : (f128, f128) -> (f128, f128) {
    %more = arith.cmpf une, %x, %n : f128
    scf.condition(%more) %x, %n : f128, f128
  } do {
  ^bb0(%x: f128, %n: f128):
    %next = arith.negf %x : f128
    scf.yield %next, %n : f128, f128
  }
  wami.scalar_store %p, %2 : f128
  return
}
// CHECK-LABEL:   func.func @math_library(
// CHECK-SAME:      %[[ARG0:[^ ,:)]+]]: i64,
// CHECK-SAME:      %[[ARG1:[^ ,:)]+]]: i64,
// CHECK-SAME:      %[[ARG2:[^ ,:)]+]]: i64,
// CHECK-SAME:      %[[ARG3:[^ ,:)]+]]: i64,
// CHECK-SAME:      %[[ARG4:[^ ,:)]+]]: i32,
// CHECK-SAME:      %[[ARG5:[^ ,:)]+]]: i32) {
// CHECK:           %[[ALLOCA_0:[^ ,:)]+]] = wami.alloca size 16 align 16 : i32
// CHECK:           call @fmodl(%[[ALLOCA_0]], %[[ARG0]], %[[ARG1]], %[[ARG2]], %[[ARG3]]) : (i32, i64, i64, i64, i64) -> ()
// CHECK:           %[[LOAD_0:[^ ,:)]+]] = wami.load %[[ALLOCA_0]] : i64
// CHECK:           %[[CONSTANT_0:[^ ,:)]+]] = arith.constant 8 : i32
// CHECK:           %[[ADDI_0:[^ ,:)]+]] = arith.addi %[[ALLOCA_0]], %[[CONSTANT_0]] : i32
// CHECK:           %[[LOAD_1:[^ ,:)]+]] = wami.load %[[ADDI_0]] : i64
// CHECK:           %[[ALLOCA_1:[^ ,:)]+]] = wami.alloca size 16 align 16 : i32
// CHECK:           call @fmaxl(%[[ALLOCA_1]], %[[LOAD_0]], %[[LOAD_1]], %[[ARG2]], %[[ARG3]]) : (i32, i64, i64, i64, i64) -> ()
// CHECK:           %[[LOAD_2:[^ ,:)]+]] = wami.load %[[ALLOCA_1]] : i64
// CHECK:           %[[CONSTANT_1:[^ ,:)]+]] = arith.constant 8 : i32
// CHECK:           %[[ADDI_1:[^ ,:)]+]] = arith.addi %[[ALLOCA_1]], %[[CONSTANT_1]] : i32
// CHECK:           %[[LOAD_3:[^ ,:)]+]] = wami.load %[[ADDI_1]] : i64
// CHECK:           %[[ALLOCA_2:[^ ,:)]+]] = wami.alloca size 16 align 16 : i32
// CHECK:           call @fminl(%[[ALLOCA_2]], %[[LOAD_2]], %[[LOAD_3]], %[[ARG2]], %[[ARG3]]) : (i32, i64, i64, i64, i64) -> ()
// CHECK:           %[[LOAD_4:[^ ,:)]+]] = wami.load %[[ALLOCA_2]] : i64
// CHECK:           %[[CONSTANT_2:[^ ,:)]+]] = arith.constant 8 : i32
// CHECK:           %[[ADDI_2:[^ ,:)]+]] = arith.addi %[[ALLOCA_2]], %[[CONSTANT_2]] : i32
// CHECK:           %[[LOAD_5:[^ ,:)]+]] = wami.load %[[ADDI_2]] : i64
// CHECK:           %[[ALLOCA_3:[^ ,:)]+]] = wami.alloca size 16 align 16 : i32
// CHECK:           call @sqrtl(%[[ALLOCA_3]], %[[LOAD_4]], %[[LOAD_5]]) : (i32, i64, i64) -> ()
// CHECK:           %[[LOAD_6:[^ ,:)]+]] = wami.load %[[ALLOCA_3]] : i64
// CHECK:           %[[CONSTANT_3:[^ ,:)]+]] = arith.constant 8 : i32
// CHECK:           %[[ADDI_3:[^ ,:)]+]] = arith.addi %[[ALLOCA_3]], %[[CONSTANT_3]] : i32
// CHECK:           %[[LOAD_7:[^ ,:)]+]] = wami.load %[[ADDI_3]] : i64
// CHECK:           %[[ALLOCA_4:[^ ,:)]+]] = wami.alloca size 16 align 16 : i32
// CHECK:           call @cbrtl(%[[ALLOCA_4]], %[[LOAD_6]], %[[LOAD_7]]) : (i32, i64, i64) -> ()
// CHECK:           %[[LOAD_8:[^ ,:)]+]] = wami.load %[[ALLOCA_4]] : i64
// CHECK:           %[[CONSTANT_4:[^ ,:)]+]] = arith.constant 8 : i32
// CHECK:           %[[ADDI_4:[^ ,:)]+]] = arith.addi %[[ALLOCA_4]], %[[CONSTANT_4]] : i32
// CHECK:           %[[LOAD_9:[^ ,:)]+]] = wami.load %[[ADDI_4]] : i64
// CHECK:           %[[ALLOCA_5:[^ ,:)]+]] = wami.alloca size 16 align 16 : i32
// CHECK:           call @floorl(%[[ALLOCA_5]], %[[LOAD_8]], %[[LOAD_9]]) : (i32, i64, i64) -> ()
// CHECK:           %[[LOAD_10:[^ ,:)]+]] = wami.load %[[ALLOCA_5]] : i64
// CHECK:           %[[CONSTANT_5:[^ ,:)]+]] = arith.constant 8 : i32
// CHECK:           %[[ADDI_5:[^ ,:)]+]] = arith.addi %[[ALLOCA_5]], %[[CONSTANT_5]] : i32
// CHECK:           %[[LOAD_11:[^ ,:)]+]] = wami.load %[[ADDI_5]] : i64
// CHECK:           %[[ALLOCA_6:[^ ,:)]+]] = wami.alloca size 16 align 16 : i32
// CHECK:           call @ceill(%[[ALLOCA_6]], %[[LOAD_10]], %[[LOAD_11]]) : (i32, i64, i64) -> ()
// CHECK:           %[[LOAD_12:[^ ,:)]+]] = wami.load %[[ALLOCA_6]] : i64
// CHECK:           %[[CONSTANT_6:[^ ,:)]+]] = arith.constant 8 : i32
// CHECK:           %[[ADDI_6:[^ ,:)]+]] = arith.addi %[[ALLOCA_6]], %[[CONSTANT_6]] : i32
// CHECK:           %[[LOAD_13:[^ ,:)]+]] = wami.load %[[ADDI_6]] : i64
// CHECK:           %[[ALLOCA_7:[^ ,:)]+]] = wami.alloca size 16 align 16 : i32
// CHECK:           call @truncl(%[[ALLOCA_7]], %[[LOAD_12]], %[[LOAD_13]]) : (i32, i64, i64) -> ()
// CHECK:           %[[LOAD_14:[^ ,:)]+]] = wami.load %[[ALLOCA_7]] : i64
// CHECK:           %[[CONSTANT_7:[^ ,:)]+]] = arith.constant 8 : i32
// CHECK:           %[[ADDI_7:[^ ,:)]+]] = arith.addi %[[ALLOCA_7]], %[[CONSTANT_7]] : i32
// CHECK:           %[[LOAD_15:[^ ,:)]+]] = wami.load %[[ADDI_7]] : i64
// CHECK:           %[[ALLOCA_8:[^ ,:)]+]] = wami.alloca size 16 align 16 : i32
// CHECK:           call @roundl(%[[ALLOCA_8]], %[[LOAD_14]], %[[LOAD_15]]) : (i32, i64, i64) -> ()
// CHECK:           %[[LOAD_16:[^ ,:)]+]] = wami.load %[[ALLOCA_8]] : i64
// CHECK:           %[[CONSTANT_8:[^ ,:)]+]] = arith.constant 8 : i32
// CHECK:           %[[ADDI_8:[^ ,:)]+]] = arith.addi %[[ALLOCA_8]], %[[CONSTANT_8]] : i32
// CHECK:           %[[LOAD_17:[^ ,:)]+]] = wami.load %[[ADDI_8]] : i64
// CHECK:           %[[ALLOCA_9:[^ ,:)]+]] = wami.alloca size 16 align 16 : i32
// CHECK:           call @expl(%[[ALLOCA_9]], %[[LOAD_16]], %[[LOAD_17]]) : (i32, i64, i64) -> ()
// CHECK:           %[[LOAD_18:[^ ,:)]+]] = wami.load %[[ALLOCA_9]] : i64
// CHECK:           %[[CONSTANT_9:[^ ,:)]+]] = arith.constant 8 : i32
// CHECK:           %[[ADDI_9:[^ ,:)]+]] = arith.addi %[[ALLOCA_9]], %[[CONSTANT_9]] : i32
// CHECK:           %[[LOAD_19:[^ ,:)]+]] = wami.load %[[ADDI_9]] : i64
// CHECK:           %[[ALLOCA_10:[^ ,:)]+]] = wami.alloca size 16 align 16 : i32
// CHECK:           call @exp2l(%[[ALLOCA_10]], %[[LOAD_18]], %[[LOAD_19]]) : (i32, i64, i64) -> ()
// CHECK:           %[[LOAD_20:[^ ,:)]+]] = wami.load %[[ALLOCA_10]] : i64
// CHECK:           %[[CONSTANT_10:[^ ,:)]+]] = arith.constant 8 : i32
// CHECK:           %[[ADDI_10:[^ ,:)]+]] = arith.addi %[[ALLOCA_10]], %[[CONSTANT_10]] : i32
// CHECK:           %[[LOAD_21:[^ ,:)]+]] = wami.load %[[ADDI_10]] : i64
// CHECK:           %[[ALLOCA_11:[^ ,:)]+]] = wami.alloca size 16 align 16 : i32
// CHECK:           call @expm1l(%[[ALLOCA_11]], %[[LOAD_20]], %[[LOAD_21]]) : (i32, i64, i64) -> ()
// CHECK:           %[[LOAD_22:[^ ,:)]+]] = wami.load %[[ALLOCA_11]] : i64
// CHECK:           %[[CONSTANT_11:[^ ,:)]+]] = arith.constant 8 : i32
// CHECK:           %[[ADDI_11:[^ ,:)]+]] = arith.addi %[[ALLOCA_11]], %[[CONSTANT_11]] : i32
// CHECK:           %[[LOAD_23:[^ ,:)]+]] = wami.load %[[ADDI_11]] : i64
// CHECK:           %[[ALLOCA_12:[^ ,:)]+]] = wami.alloca size 16 align 16 : i32
// CHECK:           call @logl(%[[ALLOCA_12]], %[[LOAD_22]], %[[LOAD_23]]) : (i32, i64, i64) -> ()
// CHECK:           %[[LOAD_24:[^ ,:)]+]] = wami.load %[[ALLOCA_12]] : i64
// CHECK:           %[[CONSTANT_12:[^ ,:)]+]] = arith.constant 8 : i32
// CHECK:           %[[ADDI_12:[^ ,:)]+]] = arith.addi %[[ALLOCA_12]], %[[CONSTANT_12]] : i32
// CHECK:           %[[LOAD_25:[^ ,:)]+]] = wami.load %[[ADDI_12]] : i64
// CHECK:           %[[ALLOCA_13:[^ ,:)]+]] = wami.alloca size 16 align 16 : i32
// CHECK:           call @log2l(%[[ALLOCA_13]], %[[LOAD_24]], %[[LOAD_25]]) : (i32, i64, i64) -> ()
// CHECK:           %[[LOAD_26:[^ ,:)]+]] = wami.load %[[ALLOCA_13]] : i64
// CHECK:           %[[CONSTANT_13:[^ ,:)]+]] = arith.constant 8 : i32
// CHECK:           %[[ADDI_13:[^ ,:)]+]] = arith.addi %[[ALLOCA_13]], %[[CONSTANT_13]] : i32
// CHECK:           %[[LOAD_27:[^ ,:)]+]] = wami.load %[[ADDI_13]] : i64
// CHECK:           %[[ALLOCA_14:[^ ,:)]+]] = wami.alloca size 16 align 16 : i32
// CHECK:           call @log10l(%[[ALLOCA_14]], %[[LOAD_26]], %[[LOAD_27]]) : (i32, i64, i64) -> ()
// CHECK:           %[[LOAD_28:[^ ,:)]+]] = wami.load %[[ALLOCA_14]] : i64
// CHECK:           %[[CONSTANT_14:[^ ,:)]+]] = arith.constant 8 : i32
// CHECK:           %[[ADDI_14:[^ ,:)]+]] = arith.addi %[[ALLOCA_14]], %[[CONSTANT_14]] : i32
// CHECK:           %[[LOAD_29:[^ ,:)]+]] = wami.load %[[ADDI_14]] : i64
// CHECK:           %[[ALLOCA_15:[^ ,:)]+]] = wami.alloca size 16 align 16 : i32
// CHECK:           call @log1pl(%[[ALLOCA_15]], %[[LOAD_28]], %[[LOAD_29]]) : (i32, i64, i64) -> ()
// CHECK:           %[[LOAD_30:[^ ,:)]+]] = wami.load %[[ALLOCA_15]] : i64
// CHECK:           %[[CONSTANT_15:[^ ,:)]+]] = arith.constant 8 : i32
// CHECK:           %[[ADDI_15:[^ ,:)]+]] = arith.addi %[[ALLOCA_15]], %[[CONSTANT_15]] : i32
// CHECK:           %[[LOAD_31:[^ ,:)]+]] = wami.load %[[ADDI_15]] : i64
// CHECK:           %[[ALLOCA_16:[^ ,:)]+]] = wami.alloca size 16 align 16 : i32
// CHECK:           call @sinl(%[[ALLOCA_16]], %[[LOAD_30]], %[[LOAD_31]]) : (i32, i64, i64) -> ()
// CHECK:           %[[LOAD_32:[^ ,:)]+]] = wami.load %[[ALLOCA_16]] : i64
// CHECK:           %[[CONSTANT_16:[^ ,:)]+]] = arith.constant 8 : i32
// CHECK:           %[[ADDI_16:[^ ,:)]+]] = arith.addi %[[ALLOCA_16]], %[[CONSTANT_16]] : i32
// CHECK:           %[[LOAD_33:[^ ,:)]+]] = wami.load %[[ADDI_16]] : i64
// CHECK:           %[[ALLOCA_17:[^ ,:)]+]] = wami.alloca size 16 align 16 : i32
// CHECK:           call @cosl(%[[ALLOCA_17]], %[[LOAD_32]], %[[LOAD_33]]) : (i32, i64, i64) -> ()
// CHECK:           %[[LOAD_34:[^ ,:)]+]] = wami.load %[[ALLOCA_17]] : i64
// CHECK:           %[[CONSTANT_17:[^ ,:)]+]] = arith.constant 8 : i32
// CHECK:           %[[ADDI_17:[^ ,:)]+]] = arith.addi %[[ALLOCA_17]], %[[CONSTANT_17]] : i32
// CHECK:           %[[LOAD_35:[^ ,:)]+]] = wami.load %[[ADDI_17]] : i64
// CHECK:           %[[ALLOCA_18:[^ ,:)]+]] = wami.alloca size 16 align 16 : i32
// CHECK:           call @tanl(%[[ALLOCA_18]], %[[LOAD_34]], %[[LOAD_35]]) : (i32, i64, i64) -> ()
// CHECK:           %[[LOAD_36:[^ ,:)]+]] = wami.load %[[ALLOCA_18]] : i64
// CHECK:           %[[CONSTANT_18:[^ ,:)]+]] = arith.constant 8 : i32
// CHECK:           %[[ADDI_18:[^ ,:)]+]] = arith.addi %[[ALLOCA_18]], %[[CONSTANT_18]] : i32
// CHECK:           %[[LOAD_37:[^ ,:)]+]] = wami.load %[[ADDI_18]] : i64
// CHECK:           %[[ALLOCA_19:[^ ,:)]+]] = wami.alloca size 16 align 16 : i32
// CHECK:           call @asinl(%[[ALLOCA_19]], %[[LOAD_36]], %[[LOAD_37]]) : (i32, i64, i64) -> ()
// CHECK:           %[[LOAD_38:[^ ,:)]+]] = wami.load %[[ALLOCA_19]] : i64
// CHECK:           %[[CONSTANT_19:[^ ,:)]+]] = arith.constant 8 : i32
// CHECK:           %[[ADDI_19:[^ ,:)]+]] = arith.addi %[[ALLOCA_19]], %[[CONSTANT_19]] : i32
// CHECK:           %[[LOAD_39:[^ ,:)]+]] = wami.load %[[ADDI_19]] : i64
// CHECK:           %[[ALLOCA_20:[^ ,:)]+]] = wami.alloca size 16 align 16 : i32
// CHECK:           call @acosl(%[[ALLOCA_20]], %[[LOAD_38]], %[[LOAD_39]]) : (i32, i64, i64) -> ()
// CHECK:           %[[LOAD_40:[^ ,:)]+]] = wami.load %[[ALLOCA_20]] : i64
// CHECK:           %[[CONSTANT_20:[^ ,:)]+]] = arith.constant 8 : i32
// CHECK:           %[[ADDI_20:[^ ,:)]+]] = arith.addi %[[ALLOCA_20]], %[[CONSTANT_20]] : i32
// CHECK:           %[[LOAD_41:[^ ,:)]+]] = wami.load %[[ADDI_20]] : i64
// CHECK:           %[[ALLOCA_21:[^ ,:)]+]] = wami.alloca size 16 align 16 : i32
// CHECK:           call @atanl(%[[ALLOCA_21]], %[[LOAD_40]], %[[LOAD_41]]) : (i32, i64, i64) -> ()
// CHECK:           %[[LOAD_42:[^ ,:)]+]] = wami.load %[[ALLOCA_21]] : i64
// CHECK:           %[[CONSTANT_21:[^ ,:)]+]] = arith.constant 8 : i32
// CHECK:           %[[ADDI_21:[^ ,:)]+]] = arith.addi %[[ALLOCA_21]], %[[CONSTANT_21]] : i32
// CHECK:           %[[LOAD_43:[^ ,:)]+]] = wami.load %[[ADDI_21]] : i64
// CHECK:           %[[ALLOCA_22:[^ ,:)]+]] = wami.alloca size 16 align 16 : i32
// CHECK:           call @sinhl(%[[ALLOCA_22]], %[[LOAD_42]], %[[LOAD_43]]) : (i32, i64, i64) -> ()
// CHECK:           %[[LOAD_44:[^ ,:)]+]] = wami.load %[[ALLOCA_22]] : i64
// CHECK:           %[[CONSTANT_22:[^ ,:)]+]] = arith.constant 8 : i32
// CHECK:           %[[ADDI_22:[^ ,:)]+]] = arith.addi %[[ALLOCA_22]], %[[CONSTANT_22]] : i32
// CHECK:           %[[LOAD_45:[^ ,:)]+]] = wami.load %[[ADDI_22]] : i64
// CHECK:           %[[ALLOCA_23:[^ ,:)]+]] = wami.alloca size 16 align 16 : i32
// CHECK:           call @coshl(%[[ALLOCA_23]], %[[LOAD_44]], %[[LOAD_45]]) : (i32, i64, i64) -> ()
// CHECK:           %[[LOAD_46:[^ ,:)]+]] = wami.load %[[ALLOCA_23]] : i64
// CHECK:           %[[CONSTANT_23:[^ ,:)]+]] = arith.constant 8 : i32
// CHECK:           %[[ADDI_23:[^ ,:)]+]] = arith.addi %[[ALLOCA_23]], %[[CONSTANT_23]] : i32
// CHECK:           %[[LOAD_47:[^ ,:)]+]] = wami.load %[[ADDI_23]] : i64
// CHECK:           %[[ALLOCA_24:[^ ,:)]+]] = wami.alloca size 16 align 16 : i32
// CHECK:           call @tanhl(%[[ALLOCA_24]], %[[LOAD_46]], %[[LOAD_47]]) : (i32, i64, i64) -> ()
// CHECK:           %[[LOAD_48:[^ ,:)]+]] = wami.load %[[ALLOCA_24]] : i64
// CHECK:           %[[CONSTANT_24:[^ ,:)]+]] = arith.constant 8 : i32
// CHECK:           %[[ADDI_24:[^ ,:)]+]] = arith.addi %[[ALLOCA_24]], %[[CONSTANT_24]] : i32
// CHECK:           %[[LOAD_49:[^ ,:)]+]] = wami.load %[[ADDI_24]] : i64
// CHECK:           %[[ALLOCA_25:[^ ,:)]+]] = wami.alloca size 16 align 16 : i32
// CHECK:           call @asinhl(%[[ALLOCA_25]], %[[LOAD_48]], %[[LOAD_49]]) : (i32, i64, i64) -> ()
// CHECK:           %[[LOAD_50:[^ ,:)]+]] = wami.load %[[ALLOCA_25]] : i64
// CHECK:           %[[CONSTANT_25:[^ ,:)]+]] = arith.constant 8 : i32
// CHECK:           %[[ADDI_25:[^ ,:)]+]] = arith.addi %[[ALLOCA_25]], %[[CONSTANT_25]] : i32
// CHECK:           %[[LOAD_51:[^ ,:)]+]] = wami.load %[[ADDI_25]] : i64
// CHECK:           %[[ALLOCA_26:[^ ,:)]+]] = wami.alloca size 16 align 16 : i32
// CHECK:           call @acoshl(%[[ALLOCA_26]], %[[LOAD_50]], %[[LOAD_51]]) : (i32, i64, i64) -> ()
// CHECK:           %[[LOAD_52:[^ ,:)]+]] = wami.load %[[ALLOCA_26]] : i64
// CHECK:           %[[CONSTANT_26:[^ ,:)]+]] = arith.constant 8 : i32
// CHECK:           %[[ADDI_26:[^ ,:)]+]] = arith.addi %[[ALLOCA_26]], %[[CONSTANT_26]] : i32
// CHECK:           %[[LOAD_53:[^ ,:)]+]] = wami.load %[[ADDI_26]] : i64
// CHECK:           %[[ALLOCA_27:[^ ,:)]+]] = wami.alloca size 16 align 16 : i32
// CHECK:           call @atanhl(%[[ALLOCA_27]], %[[LOAD_52]], %[[LOAD_53]]) : (i32, i64, i64) -> ()
// CHECK:           %[[LOAD_54:[^ ,:)]+]] = wami.load %[[ALLOCA_27]] : i64
// CHECK:           %[[CONSTANT_27:[^ ,:)]+]] = arith.constant 8 : i32
// CHECK:           %[[ADDI_27:[^ ,:)]+]] = arith.addi %[[ALLOCA_27]], %[[CONSTANT_27]] : i32
// CHECK:           %[[LOAD_55:[^ ,:)]+]] = wami.load %[[ADDI_27]] : i64
// CHECK:           %[[ALLOCA_28:[^ ,:)]+]] = wami.alloca size 16 align 16 : i32
// CHECK:           call @erfl(%[[ALLOCA_28]], %[[LOAD_54]], %[[LOAD_55]]) : (i32, i64, i64) -> ()
// CHECK:           %[[LOAD_56:[^ ,:)]+]] = wami.load %[[ALLOCA_28]] : i64
// CHECK:           %[[CONSTANT_28:[^ ,:)]+]] = arith.constant 8 : i32
// CHECK:           %[[ADDI_28:[^ ,:)]+]] = arith.addi %[[ALLOCA_28]], %[[CONSTANT_28]] : i32
// CHECK:           %[[LOAD_57:[^ ,:)]+]] = wami.load %[[ADDI_28]] : i64
// CHECK:           %[[ALLOCA_29:[^ ,:)]+]] = wami.alloca size 16 align 16 : i32
// CHECK:           call @erfcl(%[[ALLOCA_29]], %[[LOAD_56]], %[[LOAD_57]]) : (i32, i64, i64) -> ()
// CHECK:           %[[LOAD_58:[^ ,:)]+]] = wami.load %[[ALLOCA_29]] : i64
// CHECK:           %[[CONSTANT_29:[^ ,:)]+]] = arith.constant 8 : i32
// CHECK:           %[[ADDI_29:[^ ,:)]+]] = arith.addi %[[ALLOCA_29]], %[[CONSTANT_29]] : i32
// CHECK:           %[[LOAD_59:[^ ,:)]+]] = wami.load %[[ADDI_29]] : i64
// CHECK:           %[[ALLOCA_30:[^ ,:)]+]] = wami.alloca size 16 align 16 : i32
// CHECK:           call @atan2l(%[[ALLOCA_30]], %[[LOAD_58]], %[[LOAD_59]], %[[ARG2]], %[[ARG3]]) : (i32, i64, i64, i64, i64) -> ()
// CHECK:           %[[LOAD_60:[^ ,:)]+]] = wami.load %[[ALLOCA_30]] : i64
// CHECK:           %[[CONSTANT_30:[^ ,:)]+]] = arith.constant 8 : i32
// CHECK:           %[[ADDI_30:[^ ,:)]+]] = arith.addi %[[ALLOCA_30]], %[[CONSTANT_30]] : i32
// CHECK:           %[[LOAD_61:[^ ,:)]+]] = wami.load %[[ADDI_30]] : i64
// CHECK:           %[[ALLOCA_31:[^ ,:)]+]] = wami.alloca size 16 align 16 : i32
// CHECK:           call @powl(%[[ALLOCA_31]], %[[LOAD_60]], %[[LOAD_61]], %[[ARG2]], %[[ARG3]]) : (i32, i64, i64, i64, i64) -> ()
// CHECK:           %[[LOAD_62:[^ ,:)]+]] = wami.load %[[ALLOCA_31]] : i64
// CHECK:           %[[CONSTANT_31:[^ ,:)]+]] = arith.constant 8 : i32
// CHECK:           %[[ADDI_31:[^ ,:)]+]] = arith.addi %[[ALLOCA_31]], %[[CONSTANT_31]] : i32
// CHECK:           %[[LOAD_63:[^ ,:)]+]] = wami.load %[[ADDI_31]] : i64
// CHECK:           %[[ALLOCA_32:[^ ,:)]+]] = wami.alloca size 16 align 16 : i32
// CHECK:           call @fmal(%[[ALLOCA_32]], %[[LOAD_62]], %[[LOAD_63]], %[[ARG2]], %[[ARG3]], %[[ARG0]], %[[ARG1]]) : (i32, i64, i64, i64, i64, i64, i64) -> ()
// CHECK:           %[[LOAD_64:[^ ,:)]+]] = wami.load %[[ALLOCA_32]] : i64
// CHECK:           %[[CONSTANT_32:[^ ,:)]+]] = arith.constant 8 : i32
// CHECK:           %[[ADDI_32:[^ ,:)]+]] = arith.addi %[[ALLOCA_32]], %[[CONSTANT_32]] : i32
// CHECK:           %[[LOAD_65:[^ ,:)]+]] = wami.load %[[ADDI_32]] : i64
// CHECK:           %[[ALLOCA_33:[^ ,:)]+]] = wami.alloca size 16 align 16 : i32
// CHECK:           call @__powitf2(%[[ALLOCA_33]], %[[LOAD_64]], %[[LOAD_65]], %[[ARG4]]) : (i32, i64, i64, i32) -> ()
// CHECK:           %[[LOAD_66:[^ ,:)]+]] = wami.load %[[ALLOCA_33]] : i64
// CHECK:           %[[CONSTANT_33:[^ ,:)]+]] = arith.constant 8 : i32
// CHECK:           %[[ADDI_33:[^ ,:)]+]] = arith.addi %[[ALLOCA_33]], %[[CONSTANT_33]] : i32
// CHECK:           %[[LOAD_67:[^ ,:)]+]] = wami.load %[[ADDI_33]] : i64
// CHECK:           wami.store %[[ARG5]], %[[LOAD_66]] : i64
// CHECK:           %[[CONSTANT_34:[^ ,:)]+]] = arith.constant 8 : i32
// CHECK:           %[[ADDI_34:[^ ,:)]+]] = arith.addi %[[ARG5]], %[[CONSTANT_34]] : i32
// CHECK:           wami.store %[[ADDI_34]], %[[LOAD_67]] : i64
// CHECK:           return
// CHECK:         }
// CHECK:         func.func private @sqrtl(i32, i64, i64)
func.func @math_library(%a: f128, %b: f128, %n: i32, %p: i32) {
  %0 = arith.remf %a, %b : f128
  %1 = arith.maxnumf %0, %b : f128
  %2 = arith.minnumf %1, %b : f128
  %3 = math.sqrt %2 : f128
  %4 = math.cbrt %3 : f128
  %5 = math.floor %4 : f128
  %6 = math.ceil %5 : f128
  %7 = math.trunc %6 : f128
  %8 = math.round %7 : f128
  %9 = math.exp %8 : f128
  %10 = math.exp2 %9 : f128
  %11 = math.expm1 %10 : f128
  %12 = math.log %11 : f128
  %13 = math.log2 %12 : f128
  %14 = math.log10 %13 : f128
  %15 = math.log1p %14 : f128
  %16 = math.sin %15 : f128
  %17 = math.cos %16 : f128
  %18 = math.tan %17 : f128
  %19 = math.asin %18 : f128
  %20 = math.acos %19 : f128
  %21 = math.atan %20 : f128
  %22 = math.sinh %21 : f128
  %23 = math.cosh %22 : f128
  %24 = math.tanh %23 : f128
  %25 = math.asinh %24 : f128
  %26 = math.acosh %25 : f128
  %27 = math.atanh %26 : f128
  %28 = math.erf %27 : f128
  %29 = math.erfc %28 : f128
  %30 = math.atan2 %29, %b : f128
  %31 = math.powf %30, %b : f128
  %32 = math.fma %31, %b, %a : f128
  %33 = math.fpowi %32, %n : f128, i32
  wami.scalar_store %p, %33 : f128
  return
}
func.func private @sqrtl(i32, f128)
// CHECK-LABEL:   func.func @reuses_existing_declaration(
// CHECK-SAME:      %[[ARG0:[^ ,:)]+]]: i64,
// CHECK-SAME:      %[[ARG1:[^ ,:)]+]]: i64,
// CHECK-SAME:      %[[ARG2:[^ ,:)]+]]: i32) {
// CHECK:           %[[ALLOCA_0:[^ ,:)]+]] = wami.alloca size 16 align 16 : i32
// CHECK:           call @sqrtl(%[[ALLOCA_0]], %[[ARG0]], %[[ARG1]]) : (i32, i64, i64) -> ()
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
// CHECK:         func.func private @__addtf3(i32, i64, i64, i64, i64)
// CHECK:         func.func private @__subtf3(i32, i64, i64, i64, i64)
// CHECK:         func.func private @__multf3(i32, i64, i64, i64, i64)
// CHECK:         func.func private @__divtf3(i32, i64, i64, i64, i64)
// CHECK:         func.func private @__eqtf2(i64, i64, i64, i64) -> i32
// CHECK:         func.func private @__gttf2(i64, i64, i64, i64) -> i32
// CHECK:         func.func private @__getf2(i64, i64, i64, i64) -> i32
// CHECK:         func.func private @__lttf2(i64, i64, i64, i64) -> i32
// CHECK:         func.func private @__letf2(i64, i64, i64, i64) -> i32
// CHECK:         func.func private @__unordtf2(i64, i64, i64, i64) -> i32
// CHECK:         func.func private @__netf2(i64, i64, i64, i64) -> i32
// CHECK:         func.func private @__extendsftf2(i32, f32)
// CHECK:         func.func private @__extenddftf2(i32, f64)
// CHECK:         func.func private @__trunctfsf2(i64, i64) -> f32
// CHECK:         func.func private @__trunctfdf2(i64, i64) -> f64
// CHECK:         func.func private @__floatsitf(i32, i32)
// CHECK:         func.func private @__floatditf(i32, i64)
// CHECK:         func.func private @__floatunsitf(i32, i32)
// CHECK:         func.func private @__floatunditf(i32, i64)
// CHECK:         func.func private @__fixtfsi(i64, i64) -> i32
// CHECK:         func.func private @__fixtfdi(i64, i64) -> i64
// CHECK:         func.func private @__fixunstfsi(i64, i64) -> i32
// CHECK:         func.func private @__fixunstfdi(i64, i64) -> i64
// CHECK:         func.func private @__floattitf(i32, i64, i64)
// CHECK:         func.func private @__floatuntitf(i32, i64, i64)
// CHECK:         func.func private @__fixtfti(i32, i64, i64)
// CHECK:         func.func private @__fixunstfti(i32, i64, i64)
// CHECK:         func.func private @fmodl(i32, i64, i64, i64, i64)
// CHECK:         func.func private @fmaxl(i32, i64, i64, i64, i64)
// CHECK:         func.func private @fminl(i32, i64, i64, i64, i64)
// CHECK:         func.func private @cbrtl(i32, i64, i64)
// CHECK:         func.func private @floorl(i32, i64, i64)
// CHECK:         func.func private @ceill(i32, i64, i64)
// CHECK:         func.func private @truncl(i32, i64, i64)
// CHECK:         func.func private @roundl(i32, i64, i64)
// CHECK:         func.func private @expl(i32, i64, i64)
// CHECK:         func.func private @exp2l(i32, i64, i64)
// CHECK:         func.func private @expm1l(i32, i64, i64)
// CHECK:         func.func private @logl(i32, i64, i64)
// CHECK:         func.func private @log2l(i32, i64, i64)
// CHECK:         func.func private @log10l(i32, i64, i64)
// CHECK:         func.func private @log1pl(i32, i64, i64)
// CHECK:         func.func private @sinl(i32, i64, i64)
// CHECK:         func.func private @cosl(i32, i64, i64)
// CHECK:         func.func private @tanl(i32, i64, i64)
// CHECK:         func.func private @asinl(i32, i64, i64)
// CHECK:         func.func private @acosl(i32, i64, i64)
// CHECK:         func.func private @atanl(i32, i64, i64)
// CHECK:         func.func private @sinhl(i32, i64, i64)
// CHECK:         func.func private @coshl(i32, i64, i64)
// CHECK:         func.func private @tanhl(i32, i64, i64)
// CHECK:         func.func private @asinhl(i32, i64, i64)
// CHECK:         func.func private @acoshl(i32, i64, i64)
// CHECK:         func.func private @atanhl(i32, i64, i64)
// CHECK:         func.func private @erfl(i32, i64, i64)
// CHECK:         func.func private @erfcl(i32, i64, i64)
// CHECK:         func.func private @atan2l(i32, i64, i64, i64, i64)
// CHECK:         func.func private @powl(i32, i64, i64, i64, i64)
// CHECK:         func.func private @fmal(i32, i64, i64, i64, i64, i64, i64)
// CHECK:         func.func private @__powitf2(i32, i64, i64, i32)
func.func @reuses_existing_declaration(%a: f128, %p: i32) {
  %0 = math.sqrt %a : f128
  wami.scalar_store %p, %0 : f128
  return
}
// CHECK-NOT:     func.func private @sqrtl
