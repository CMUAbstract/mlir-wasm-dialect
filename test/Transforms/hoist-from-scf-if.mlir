// RUN: wasm-opt %s --hoist-from-scf-if | FileCheck %s

func.func private @use(i32) -> ()
func.func private @produce() -> i32

//===----------------------------------------------------------------------===//
// Test 1: Basic constant hoisted out of scf.if
//===----------------------------------------------------------------------===//

// CHECK-LABEL: func.func @basic_constant
// CHECK:         %[[C:.*]] = arith.constant 2000 : i32
// CHECK:         scf.if
// CHECK-NOT:       arith.constant
// CHECK:           func.call @use(%[[C]])
// CHECK:         }
func.func @basic_constant(%cond: i1) {
  scf.if %cond {
    %c = arith.constant 2000 : i32
    func.call @use(%c) : (i32) -> ()
  }
  return
}

//===----------------------------------------------------------------------===//
// Test 2: Chain of pure ops (constant + muli + addi) all hoisted
//===----------------------------------------------------------------------===//

// CHECK-LABEL: func.func @chain_hoisted
// CHECK:         %[[C:.*]] = arith.constant 2000 : i32
// CHECK:         %[[MUL:.*]] = arith.muli %arg1, %[[C]] : i32
// CHECK:         %[[ADD:.*]] = arith.addi %[[MUL]], %arg2 : i32
// CHECK:         scf.if
// CHECK-NOT:       arith.constant
// CHECK-NOT:       arith.muli
// CHECK-NOT:       arith.addi
// CHECK:           func.call @use(%[[ADD]])
// CHECK:         }
func.func @chain_hoisted(%cond: i1, %x: i32, %y: i32) {
  scf.if %cond {
    %c = arith.constant 2000 : i32
    %mul = arith.muli %x, %c : i32
    %add = arith.addi %mul, %y : i32
    func.call @use(%add) : (i32) -> ()
  }
  return
}

//===----------------------------------------------------------------------===//
// Test 3: Both then and else regions hoisted
//===----------------------------------------------------------------------===//

// CHECK-LABEL: func.func @both_regions
// CHECK-DAG:     %[[C1:.*]] = arith.constant 2000 : i32
// CHECK-DAG:     %[[C2:.*]] = arith.constant 3000 : i32
// CHECK:         scf.if
// CHECK-NOT:       arith.constant
// CHECK:           func.call @use(%[[C1]])
// CHECK:         } else {
// CHECK-NOT:       arith.constant
// CHECK:           func.call @use(%[[C2]])
// CHECK:         }
func.func @both_regions(%cond: i1) {
  scf.if %cond {
    %c = arith.constant 2000 : i32
    func.call @use(%c) : (i32) -> ()
  } else {
    %c = arith.constant 3000 : i32
    func.call @use(%c) : (i32) -> ()
  }
  return
}

//===----------------------------------------------------------------------===//
// Test 4: Nested scf.if — inner ops reach outer scope
//===----------------------------------------------------------------------===//

// CHECK-LABEL: func.func @nested_if
// CHECK:         %[[C:.*]] = arith.constant 42 : i32
// CHECK:         scf.if
// CHECK:           scf.if
// CHECK-NOT:         arith.constant
// CHECK:             func.call @use(%[[C]])
// CHECK:           }
// CHECK:         }
func.func @nested_if(%cond1: i1, %cond2: i1) {
  scf.if %cond1 {
    scf.if %cond2 {
      %c = arith.constant 42 : i32
      func.call @use(%c) : (i32) -> ()
    }
  }
  return
}

//===----------------------------------------------------------------------===//
// Test 5: Negative — side-effecting op stays inside scf.if
//===----------------------------------------------------------------------===//

// CHECK-LABEL: func.func @side_effect_stays
// CHECK:         scf.if
// CHECK:           %[[V:.*]] = func.call @produce()
// CHECK:           func.call @use(%[[V]])
// CHECK:         }
func.func @side_effect_stays(%cond: i1) {
  scf.if %cond {
    %v = func.call @produce() : () -> i32
    func.call @use(%v) : (i32) -> ()
  }
  return
}

//===----------------------------------------------------------------------===//
// Test 6: Negative — op depending on value defined inside region stays
//===----------------------------------------------------------------------===//

// CHECK-LABEL: func.func @internal_operand_stays
// CHECK:         scf.if
// CHECK:           %[[V:.*]] = func.call @produce()
// CHECK:           %[[ADD:.*]] = arith.addi %[[V]], %arg1 : i32
// CHECK:           func.call @use(%[[ADD]])
// CHECK:         }
func.func @internal_operand_stays(%cond: i1, %x: i32) {
  scf.if %cond {
    %v = func.call @produce() : () -> i32
    %add = arith.addi %v, %x : i32
    func.call @use(%add) : (i32) -> ()
  }
  return
}

//===----------------------------------------------------------------------===//
// Test 7: scf.if with results — hoisted op still feeds scf.yield
//===----------------------------------------------------------------------===//

// CHECK-LABEL: func.func @if_with_results
// CHECK:         %[[C:.*]] = arith.constant 42 : i32
// CHECK:         %[[MUL:.*]] = arith.muli %arg1, %[[C]] : i32
// CHECK:         %[[RES:.*]] = scf.if
// CHECK-NOT:       arith.constant
// CHECK-NOT:       arith.muli
// CHECK:           scf.yield %[[MUL]] : i32
// CHECK:         } else {
// CHECK:           scf.yield %arg1 : i32
// CHECK:         }
// CHECK:         return %[[RES]] : i32
func.func @if_with_results(%cond: i1, %x: i32) -> i32 {
  %res = scf.if %cond -> (i32) {
    %c = arith.constant 42 : i32
    %mul = arith.muli %x, %c : i32
    scf.yield %mul : i32
  } else {
    scf.yield %x : i32
  }
  return %res : i32
}

//===----------------------------------------------------------------------===//
// Test 8: Negative — a division by an unknown value must stay guarded
//===----------------------------------------------------------------------===//

// CHECK-LABEL: func.func @guarded_division_stays
// CHECK-NOT:     arith.divsi
// CHECK:         scf.if
// CHECK-NEXT:      arith.divsi
func.func @guarded_division_stays(%nonzero: i1, %x: i32, %y: i32) -> i32 {
  %res = scf.if %nonzero -> (i32) {
    %q = arith.divsi %x, %y : i32
    scf.yield %q : i32
  } else {
    scf.yield %x : i32
  }
  return %res : i32
}

//===----------------------------------------------------------------------===//
// Test 9: Negative — nested region uses a value defined inside the region
//===----------------------------------------------------------------------===//

// CHECK-LABEL: func.func @nested_region_use_stays
// CHECK:         scf.if
// CHECK-NEXT:      %[[V:.*]] = func.call @produce()
// CHECK-NEXT:      scf.if
// CHECK-NEXT:        scf.yield %[[V]]
func.func @nested_region_use_stays(%cond1: i1, %cond2: i1, %x: i32) -> i32 {
  %res = scf.if %cond1 -> (i32) {
    %v = func.call @produce() : () -> i32
    %inner = scf.if %cond2 -> (i32) {
      scf.yield %v : i32
    } else {
      scf.yield %x : i32
    }
    scf.yield %inner : i32
  } else {
    scf.yield %x : i32
  }
  return %res : i32
}

//===----------------------------------------------------------------------===//
// Test 10: Negative — a conversion that traps on NaN and out-of-range inputs in
// WebAssembly must stay guarded, also when nested in a pure scf.if
//===----------------------------------------------------------------------===//

// CHECK-LABEL: func.func @guarded_truncation_stays
// CHECK-NOT:     arith.fpto
// CHECK:         scf.if %{{.*}} -> (i32, i32)
// CHECK-NEXT:      arith.fptosi
// CHECK-NEXT:      scf.if
// CHECK-NEXT:        arith.fptoui
func.func @guarded_truncation_stays(%in_range: i1, %cond: i1, %x: f64, %y: i32) -> (i32, i32) {
  %res:2 = scf.if %in_range -> (i32, i32) {
    %signed = arith.fptosi %x : f64 to i32
    %inner = scf.if %cond -> (i32) {
      %unsigned = arith.fptoui %x : f64 to i32
      scf.yield %unsigned : i32
    } else {
      scf.yield %y : i32
    }
    scf.yield %signed, %inner : i32, i32
  } else {
    scf.yield %y, %y : i32, i32
  }
  return %res#0, %res#1 : i32, i32
}
