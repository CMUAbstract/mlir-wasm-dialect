// RUN: wasm-opt %s --expand-f128 --expand-wide-ints | FileCheck %s --check-prefixes=CHECK,F128-FIRST
// RUN: wasm-opt %s --expand-wide-ints --expand-f128 | FileCheck %s --check-prefixes=CHECK,INTS-FIRST
//
// Conversions between i128 and f128 are fully expanded by the two passes in
// either order. expand-f128 moves the bits of an i128 with integer operations,
// expand-wide-ints moves the bits of an f128 through a temporary in memory.

// CHECK-NOT: i128
// CHECK-NOT: f128

// CHECK-LABEL: func.func @int_to_float(
// CHECK-SAME:    %[[LO:.*]]: i64, %[[HI:.*]]: i64, %[[P:.*]]: i32)
// CHECK:         %[[RESULT:.*]] = wami.alloca size 16 align 16 : i32
// CHECK:         call @__floattitf(%[[RESULT]], %[[LO]], %[[HI]]) : (i32, i64, i64) -> ()
// CHECK:         %[[RESULT_LO:.*]] = wami.load %[[RESULT]] : i64
// CHECK:         wami.store %[[P]], %[[RESULT_LO]] : i64
func.func @int_to_float(%x: i128, %p: i32) {
  %f = arith.sitofp %x : i128 to f128
  wami.scalar_store %p, %f : f128
  return
}

// CHECK-LABEL: func.func @float_to_int(
// CHECK-SAME:    %[[LO:.*]]: i64, %[[HI:.*]]: i64, %[[P:.*]]: i32)
// F128-FIRST:    %[[RESULT:.*]] = wami.alloca size 16 align 16 : i32
// F128-FIRST:    call @__fixunstfti(%[[RESULT]], %[[LO]], %[[HI]]) : (i32, i64, i64) -> ()
// INTS-FIRST:    %[[SPILL:.*]] = wami.alloca size 16 align 16 : i32
// INTS-FIRST:    wami.store %[[SPILL]], %[[LO]] : i64
// INTS-FIRST:    %[[SPILLED_LO:.*]] = wami.load %[[SPILL]] : i64
// INTS-FIRST:    %[[SPILLED_HI:.*]] = wami.load %{{.*}} : i64
// INTS-FIRST:    %[[RESULT:.*]] = wami.alloca size 16 align 16 : i32
// INTS-FIRST:    call @__fixunstfti(%[[RESULT]], %[[SPILLED_LO]], %[[SPILLED_HI]]) : (i32, i64, i64) -> ()
// CHECK:         %[[RESULT_LO:.*]] = wami.load %[[RESULT]] : i64
// CHECK:         wami.store %[[P]], %[[RESULT_LO]] : i64
func.func @float_to_int(%f: f128, %p: i32) {
  %x = arith.fptoui %f : f128 to i128
  wami.scalar_store %p, %x : i128
  return
}

// CHECK-LABEL: func.func @bitcast_to_float(
// CHECK-SAME:    %[[LO:.*]]: i64, %[[HI:.*]]: i64, %[[P:.*]]: i32)
// F128-FIRST:    wami.store %[[P]], %[[LO]] : i64
// F128-FIRST:    wami.store %{{.*}}, %[[HI]] : i64
// INTS-FIRST:    %[[SPILL:.*]] = wami.alloca size 16 align 16 : i32
// INTS-FIRST:    wami.store %[[SPILL]], %[[LO]] : i64
// INTS-FIRST:    wami.store %{{.*}}, %[[HI]] : i64
// INTS-FIRST:    %[[SPILLED_LO:.*]] = wami.load %[[SPILL]] : i64
// INTS-FIRST:    wami.store %[[P]], %[[SPILLED_LO]] : i64
func.func @bitcast_to_float(%x: i128, %p: i32) {
  %f = arith.bitcast %x : i128 to f128
  wami.scalar_store %p, %f : f128
  return
}

// CHECK-LABEL: func.func @bitcast_to_int(
// CHECK-SAME:    %[[LO:.*]]: i64, %[[HI:.*]]: i64, %[[P:.*]]: i32)
// F128-FIRST:    %[[RESULT_LO:.*]] = arith.ori %{{.*}}, %[[LO]] : i64
// F128-FIRST:    wami.store %[[P]], %[[RESULT_LO]] : i64
// INTS-FIRST:    %[[SPILL:.*]] = wami.alloca size 16 align 16 : i32
// INTS-FIRST:    wami.store %[[SPILL]], %[[LO]] : i64
// INTS-FIRST:    %[[SPILLED_LO:.*]] = wami.load %[[SPILL]] : i64
// INTS-FIRST:    wami.store %[[P]], %[[SPILLED_LO]] : i64
func.func @bitcast_to_int(%f: f128, %p: i32) {
  %x = arith.bitcast %f : f128 to i128
  wami.scalar_store %p, %x : i128
  return
}

// CHECK-DAG: func.func private @__floattitf(i32, i64, i64)
// CHECK-DAG: func.func private @__fixunstfti(i32, i64, i64)
