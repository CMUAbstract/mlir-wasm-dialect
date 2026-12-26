// RUN: wasm-opt %s --wami-convert-scf --wami-convert-arith --wami-convert-func --reconcile-unrealized-casts | FileCheck %s
// RUN: wasm-opt %s --wami-convert-all | FileCheck %s
// RUN: wasm-opt %s --wami-convert-all --convert-to-wasmstack --verify-wasmstack | wasm-emit --mlir-to-wasm -o %t.wasm

// The block after the wasmssa.loop is never executed, yet it has to produce
// values of the result types, which differ from the loop-carried values.
// CHECK-LABEL: wasmssa.func @while_more_results_than_inits
// CHECK:       wasmssa.block(%{{.*}}) : i32 : {
// CHECK:         wasmssa.loop(%{{.*}}) : i32 : {
// CHECK:           %[[NEXT:.*]] = wasmssa.add
// CHECK:           %[[CONTINUE:.*]] = wasmssa.lt_si %[[NEXT]]
// CHECK:           %[[VALUE:.*]] = wasmssa.mul
// CHECK:           %[[EXIT:.*]] = wasmssa.eqz %[[CONTINUE]]
// CHECK:           wasmssa.branch_if %[[EXIT]] to level 1 with args(%[[NEXT]], %[[CONTINUE]], %[[VALUE]] : i32, i32, f64) else ^[[BODY:.*]]
// CHECK:         ^[[BODY]]:
// CHECK-NEXT:      wasmssa.block_return %[[NEXT]] : i32
// CHECK-NEXT:    }> ^[[DEAD:.*]]
// CHECK-NEXT:  ^[[DEAD]]:
// CHECK-NEXT:    %[[Z0:.*]] = wasmssa.const 0 : i32
// CHECK-NEXT:    %[[Z1:.*]] = wasmssa.const 0 : i32
// CHECK-NEXT:    %[[Z2:.*]] = wasmssa.const 0.000000e+00 : f64
// CHECK-NEXT:    wasmssa.block_return %[[Z0]], %[[Z1]], %[[Z2]] : i32, i32, f64
// CHECK-NEXT:  }> ^[[AFTER:.*]]
// CHECK-NEXT:  ^[[AFTER]](%[[LAST:.*]]: i32, %{{.*}}: i32, %[[SCALED:.*]]: f64):
// CHECK-NEXT:    wasmssa.return %[[LAST]], %[[SCALED]] : i32, f64
func.func @while_more_results_than_inits(%n: i32) -> (i32, f64) {
  %zero = arith.constant 0 : i32
  %one = arith.constant 1 : i32
  %half = arith.constant 0.5 : f64
  %last, %flag, %scaled = scf.while (%i = %zero) : (i32) -> (i32, i1, f64) {
    %next = arith.addi %i, %one : i32
    %continue = arith.cmpi slt, %next, %n : i32
    %as_float = arith.sitofp %next : i32 to f64
    %value = arith.mulf %as_float, %half : f64
    scf.condition(%continue) %next, %continue, %value : i32, i1, f64
  } do {
  ^bb0(%carried: i32, %unused_flag: i1, %unused_value: f64):
    scf.yield %carried : i32
  }
  return %last, %scaled : i32, f64
}

// CHECK-LABEL: wasmssa.func @while_matching_results
// CHECK:       wasmssa.block(%{{.*}}) : i32 : {
// CHECK-NEXT:  ^{{.*}}(%[[INIT:.*]]: i32):
// CHECK:         }> ^[[DEAD:.*]]
// CHECK-NEXT:  ^[[DEAD]]:
// CHECK-NEXT:    wasmssa.block_return %[[INIT]] : i32
func.func @while_matching_results(%n: i32) -> i32 {
  %zero = arith.constant 0 : i32
  %one = arith.constant 1 : i32
  %last = scf.while (%i = %zero) : (i32) -> (i32) {
    %continue = arith.cmpi slt, %i, %n : i32
    scf.condition(%continue) %i : i32
  } do {
  ^bb0(%carried: i32):
    %next = arith.addi %carried, %one : i32
    scf.yield %next : i32
  }
  return %last : i32
}

// CHECK-LABEL: wasmssa.func @while_without_values
// CHECK:       wasmssa.block : {
// CHECK-NEXT:    wasmssa.loop : {
// CHECK-NEXT:      %[[V:.*]] = wami.load
// CHECK:           %[[CONTINUE:.*]] = wasmssa.ne %[[V]]
// CHECK-NEXT:      %[[EXIT:.*]] = wasmssa.eqz %[[CONTINUE]]
// CHECK-NEXT:      wasmssa.branch_if %[[EXIT]] to level 1 else ^[[BODY:.*]]
// CHECK-NEXT:    ^[[BODY]]:
// CHECK-NEXT:      wasmssa.block_return
func.func @while_without_values(%p: i32) {
  scf.while : () -> () {
    %v = wami.load %p : i32
    %zero = arith.constant 0 : i32
    %continue = arith.cmpi ne, %v, %zero : i32
    scf.condition(%continue)
  } do {
    scf.yield
  }
  return
}

// Region ops nested in the `before` region (the do-while shape produced by
// lift-cf-to-scf) are converted in place.
// CHECK-LABEL: wasmssa.func @while_nested_in_before_region
// CHECK-NOT:   scf.
// CHECK:       wasmssa.block(%{{.*}}, %{{.*}}) : i32, i32 : {
// CHECK:         wasmssa.loop(%{{.*}}, %{{.*}}) : i32, i32 : {
// CHECK-NEXT:    ^{{.*}}(%[[I:.*]]: i32, %[[ACC:.*]]: i32):
// CHECK-NEXT:      wasmssa.block(%{{.*}}) : i32 : {
// CHECK:             wasmssa.loop(%{{.*}}) : i32 : {
// CHECK:               wasmssa.lt_si %{{.*}} %[[I]]
// CHECK:               wasmssa.branch_if %{{.*}} to level 1 with args(%{{.*}} : i32) else
// CHECK:         ^{{.*}}(%[[INNER:.*]]: i32):
// CHECK-NEXT:      %[[ONE:.*]] = wasmssa.const 1 : i32
// CHECK-NEXT:      %[[IS_ODD:.*]] = wasmssa.and %[[INNER]] %[[ONE]] : i32
// CHECK-NEXT:      wasmssa.if %[[IS_ODD]] : {
// CHECK:           }> ^[[AFTER_IF:.*]]
// CHECK-NEXT:    ^[[AFTER_IF]](%[[BONUS:.*]]: i32):
// CHECK-NEXT:      %[[SUM:.*]] = wasmssa.add %[[ACC]] %[[INNER]] : i32
// CHECK-NEXT:      %[[ACC_NEXT:.*]] = wasmssa.add %[[SUM]] %[[BONUS]] : i32
// CHECK-NEXT:      %[[I_NEXT:.*]] = wasmssa.add %[[I]]
// CHECK:           wasmssa.branch_if %{{.*}} to level 1 with args(%[[I_NEXT]], %[[ACC_NEXT]] : i32, i32) else ^[[LATCH:.*]]
// CHECK-NEXT:    ^[[LATCH]]:
// CHECK-NEXT:      wasmssa.block_return %[[I_NEXT]], %[[ACC_NEXT]] : i32, i32
// CHECK-NOT:   scf.
func.func @while_nested_in_before_region(%n: i32) -> i32 {
  %zero = arith.constant 0 : i32
  %one = arith.constant 1 : i32
  %count, %total = scf.while (%i = %zero, %acc = %zero) : (i32, i32) -> (i32, i32) {
    %inner = scf.while (%j = %zero) : (i32) -> (i32) {
      %j_next = arith.addi %j, %one : i32
      %inner_continue = arith.cmpi slt, %j_next, %i : i32
      scf.condition(%inner_continue) %j_next : i32
    } do {
    ^bb0(%j_carried: i32):
      scf.yield %j_carried : i32
    }
    %is_odd = arith.trunci %inner : i32 to i1
    %bonus = scf.if %is_odd -> (i32) {
      scf.yield %one : i32
    } else {
      scf.yield %zero : i32
    }
    %acc_inner = arith.addi %acc, %inner : i32
    %acc_next = arith.addi %acc_inner, %bonus : i32
    %i_next = arith.addi %i, %one : i32
    %continue = arith.cmpi slt, %i_next, %n : i32
    scf.condition(%continue) %i_next, %acc_next : i32, i32
  } do {
  ^bb0(%i_carried: i32, %acc_carried: i32):
    scf.yield %i_carried, %acc_carried : i32, i32
  }
  return %total : i32
}

// An i1 carried around the loop lives in an i32.
// CHECK-LABEL: wasmssa.func @while_carrying_i1
// CHECK:       wasmssa.loop(%{{.*}}, %{{.*}}) : i32, i32 : {
// CHECK-NEXT:  ^{{.*}}(%[[I:.*]]: i32, %[[SEEN:.*]]: i32):
// CHECK:         %[[SEEN_NEXT:.*]] = wasmssa.or %[[SEEN]] %{{.*}} : i32
// CHECK:         wasmssa.branch_if %{{.*}} to level 1 with args(%{{.*}}, %[[SEEN_NEXT]] : i32, i32) else
func.func @while_carrying_i1(%n: i32) -> i1 {
  %zero = arith.constant 0 : i32
  %one = arith.constant 1 : i32
  %false = arith.constant false
  %count, %seen_any = scf.while (%i = %zero, %seen = %false) : (i32, i1) -> (i32, i1) {
    %bit = arith.andi %i, %one : i32
    %odd = arith.cmpi ne, %bit, %zero : i32
    %seen_next = arith.ori %seen, %odd : i1
    %i_next = arith.addi %i, %one : i32
    %continue = arith.cmpi slt, %i_next, %n : i32
    scf.condition(%continue) %i_next, %seen_next : i32, i1
  } do {
  ^bb0(%i_carried: i32, %seen_carried: i1):
    scf.yield %i_carried, %seen_carried : i32, i1
  }
  return %seen_any : i1
}
