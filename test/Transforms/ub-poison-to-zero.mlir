// RUN: wasm-opt %s --ub-poison-to-zero | FileCheck %s

// CHECK-LABEL: func.func @scalars
// CHECK-NOT:     ub.poison
// CHECK-DAG:     %[[I1:.*]] = arith.constant false
// CHECK-DAG:     %[[I8:.*]] = arith.constant 0 : i8
// CHECK-DAG:     %[[I32:.*]] = arith.constant 0 : i32
// CHECK-DAG:     %[[I128:.*]] = arith.constant 0 : i128
// CHECK-DAG:     %[[INDEX:.*]] = arith.constant 0 : index
// CHECK-DAG:     %[[F32:.*]] = arith.constant 0.000000e+00 : f32
// CHECK-DAG:     %[[F128:.*]] = arith.constant 0.000000e+00 : f128
// CHECK:         return %[[I1]], %[[I8]], %[[I32]], %[[I128]], %[[INDEX]], %[[F32]], %[[F128]]
func.func @scalars() -> (i1, i8, i32, i128, index, f32, f128) {
  %a = ub.poison : i1
  %b = ub.poison : i8
  %c = ub.poison : i32
  %d = ub.poison : i128
  %e = ub.poison : index
  %f = ub.poison : f32
  %g = ub.poison : f128
  return %a, %b, %c, %d, %e, %f, %g : i1, i8, i32, i128, index, f32, f128
}

// The shape lift-cf-to-scf leaves behind: poison fills the results of the
// branch that does not define them.
// CHECK-LABEL: func.func @in_regions
// CHECK:         scf.if
// CHECK:           scf.yield %{{.*}}, %{{.*}} : i32, f64
// CHECK:         } else {
// CHECK-DAG:       %[[INT:.*]] = arith.constant 0 : i32
// CHECK-DAG:       %[[FLOAT:.*]] = arith.constant 0.000000e+00 : f64
// CHECK:           scf.yield %[[INT]], %[[FLOAT]] : i32, f64
// CHECK-NOT:     ub.poison
func.func @in_regions(%cond: i1, %x: i32, %y: f64) -> (i32, f64) {
  %r, %s = scf.if %cond -> (i32, f64) {
    scf.yield %x, %y : i32, f64
  } else {
    %p = ub.poison : i32
    %q = ub.poison : f64
    scf.yield %p, %q : i32, f64
  }
  return %r, %s : i32, f64
}

// CHECK-LABEL: func.func @every_use_is_replaced
// CHECK:         %[[ZERO:.*]] = arith.constant 0 : i64
// CHECK:         %[[SUM:.*]] = arith.addi %[[ZERO]], %[[ZERO]] : i64
// CHECK:         return %[[SUM]], %[[ZERO]]
func.func @every_use_is_replaced() -> (i64, i64) {
  %p = ub.poison : i64
  %sum = arith.addi %p, %p : i64
  return %sum, %p : i64, i64
}

// CHECK-LABEL: func.func @unreachable_is_kept
// CHECK:         ub.unreachable
func.func @unreachable_is_kept() -> i32 {
  ub.unreachable
}
