// RUN: wasm-opt %s --legalize-int-widths | FileCheck %s

// How narrow integers are carried through functions, calls, block arguments,
// structured control flow and linear-memory accesses.

//===----------------------------------------------------------------------===//
// Functions and calls
//===----------------------------------------------------------------------===//

// CHECK-LABEL:   func.func private @callee(
// CHECK-SAME:      %[[ARG0:[a-z0-9_-]+]]: i32,
// CHECK-SAME:      %[[ARG1:[a-z0-9_-]+]]: i64,
// CHECK-SAME:      %[[ARG2:[a-z0-9_-]+]]: i32) -> (i32, i1) {
// CHECK:           %[[CONSTANT_0:[a-z0-9_-]+]] = arith.constant 1 : i32
// CHECK:           %[[ANDI_0:[a-z0-9_-]+]] = arith.andi %[[ARG2]], %[[CONSTANT_0]] : i32
// CHECK:           %[[CONSTANT_1:[a-z0-9_-]+]] = arith.constant 0 : i32
// CHECK:           %[[CMPI_0:[a-z0-9_-]+]] = arith.cmpi ne, %[[ANDI_0]], %[[CONSTANT_1]] : i32
// CHECK:           return %[[ARG0]], %[[CMPI_0]] : i32, i1
// CHECK:         }
func.func private @callee(%a: i8, %b: i48, %c: i32) -> (i16, i1) {
  %r = arith.extui %a : i8 to i16
  %s = arith.trunci %c : i32 to i1
  return %r, %s : i16, i1
}

// A public function may use narrow integers internally.
// CHECK-LABEL:   func.func @caller(
// CHECK-SAME:                      %[[ARG0:[a-z0-9_-]+]]: i32,
// CHECK-SAME:                      %[[ARG1:[a-z0-9_-]+]]: i64) -> i32 {
// CHECK:           %[[CONSTANT_0:[a-z0-9_-]+]] = arith.constant 255 : i32
// CHECK:           %[[ANDI_0:[a-z0-9_-]+]] = arith.andi %[[ARG0]], %[[CONSTANT_0]] : i32
// CHECK:           %[[CONSTANT_1:[a-z0-9_-]+]] = arith.constant 281474976710655 : i64
// CHECK:           %[[ANDI_1:[a-z0-9_-]+]] = arith.andi %[[ARG1]], %[[CONSTANT_1]] : i64
// CHECK:           %[[VAL_0:[a-z0-9_-]+]]:2 = call @callee(%[[ANDI_0]], %[[ANDI_1]], %[[ARG0]]) : (i32, i64, i32) -> (i32, i1)
// CHECK:           return %[[VAL_0]]#0 : i32
// CHECK:         }
func.func @caller(%x: i32, %y: i64) -> i32 {
  %a = arith.trunci %x : i32 to i8
  %b = arith.trunci %y : i64 to i48
  %r, %s = func.call @callee(%a, %b, %x) : (i8, i48, i32) -> (i16, i1)
  %e = arith.extui %r : i16 to i32
  return %e : i32
}

// CHECK-LABEL:   func.func private @function_values(
// CHECK-SAME:      %[[ARG0:[a-z0-9_-]+]]: i32) -> i32 {
// CHECK:           %[[VAL_0:[a-z0-9_-]+]] = constant @function_values : (i32) -> i32
// CHECK:           %[[VAL_1:[a-z0-9_-]+]] = call_indirect %[[VAL_0]](%[[ARG0]]) : (i32) -> i32
// CHECK:           return %[[VAL_1]] : i32
// CHECK:         }
func.func private @function_values(%a: i8) -> i8 {
  %f = func.constant @function_values : (i8) -> i8
  %r = func.call_indirect %f(%a) : (i8) -> i8
  return %r : i8
}

// wami.call_indirect only admits wasm value types, so its narrow operands
// have been extended explicitly by whoever built the call.
// CHECK-LABEL:   func.func @wami_call_indirect(
// CHECK-SAME:      %[[ARG0:[a-z0-9_-]+]]: i32,
// CHECK-SAME:      %[[ARG1:[a-z0-9_-]+]]: i32) -> i32 {
// CHECK:           %[[CONSTANT_0:[a-z0-9_-]+]] = arith.constant 255 : i32
// CHECK:           %[[ANDI_0:[a-z0-9_-]+]] = arith.andi %[[ARG1]], %[[CONSTANT_0]] : i32
// CHECK:           %[[CONSTANT_1:[a-z0-9_-]+]] = arith.constant 24 : i32
// CHECK:           %[[SHLI_0:[a-z0-9_-]+]] = arith.shli %[[ANDI_0]], %[[CONSTANT_1]] : i32
// CHECK:           %[[SHRSI_0:[a-z0-9_-]+]] = arith.shrsi %[[SHLI_0]], %[[CONSTANT_1]] : i32
// CHECK:           %[[CALL_INDIRECT_0:[a-z0-9_-]+]] = wami.call_indirect %[[ARG0]](%[[SHRSI_0]]) : (i32) -> i32
// CHECK:           return %[[CALL_INDIRECT_0]] : i32
// CHECK:         }
func.func @wami_call_indirect(%callee: i32, %x: i32) -> i32 {
  %a = arith.trunci %x : i32 to i8
  %wide = arith.extsi %a : i8 to i32
  %r = wami.call_indirect %callee(%wide) : (i32) -> i32
  return %r : i32
}

//===----------------------------------------------------------------------===//
// Linear memory: the access width moves from the value type to `from`/`to`
//===----------------------------------------------------------------------===//

// CHECK-LABEL:   func.func private @loads(
// CHECK-SAME:      %[[ARG0:[a-z0-9_-]+]]: i32) -> (i32, i32, i32, i32, i32) {
// CHECK:           %[[LOAD_0:[a-z0-9_-]+]] = wami.load %[[ARG0]] from i8 : i32
// CHECK:           %[[LOAD_1:[a-z0-9_-]+]] = wami.load %[[ARG0]] from i16 : i32
// CHECK:           %[[LOAD_2:[a-z0-9_-]+]] = wami.load %[[ARG0]] from i8 volatile align 1 : i32
// CHECK:           %[[LOAD_3:[a-z0-9_-]+]] = wami.load %[[ARG0]] : i32
// CHECK:           %[[LOAD_4:[a-z0-9_-]+]] = wami.load %[[ARG0]] from i16 signed : i32
// CHECK:           return %[[LOAD_0]], %[[LOAD_1]], %[[LOAD_2]], %[[LOAD_3]], %[[LOAD_4]] : i32, i32, i32, i32, i32
// CHECK:         }
func.func private @loads(%p: i32) -> (i8, i16, i8, i32, i32) {
  %0 = wami.scalar_load %p : i8
  %1 = wami.scalar_load %p : i16
  %2 = wami.scalar_load %p volatile align 1 : i8
  %3 = wami.load %p : i32
  %4 = wami.load %p from i16 signed : i32
  return %0, %1, %2, %3, %4 : i8, i16, i8, i32, i32
}

// CHECK-LABEL:   func.func private @stores(
// CHECK-SAME:      %[[ARG0:[a-z0-9_-]+]]: i32,
// CHECK-SAME:      %[[ARG1:[a-z0-9_-]+]]: i32,
// CHECK-SAME:      %[[ARG2:[a-z0-9_-]+]]: i32,
// CHECK-SAME:      %[[ARG3:[a-z0-9_-]+]]: i32) {
// CHECK:           wami.store %[[ARG0]], %[[ARG1]] to i8 : i32
// CHECK:           wami.store %[[ARG0]], %[[ARG2]] to i16 : i32
// CHECK:           wami.store %[[ARG0]], %[[ARG2]] to i16 volatile align 1 : i32
// CHECK:           wami.store %[[ARG0]], %[[ARG3]] : i32
// CHECK:           wami.store %[[ARG0]], %[[ARG3]] to i8 : i32
// CHECK:           return
// CHECK:         }
func.func private @stores(%p: i32, %a: i8, %b: i16, %c: i32) {
  wami.scalar_store %p, %a : i8
  wami.scalar_store %p, %b : i16
  wami.scalar_store %p, %b volatile align 1 : i16
  wami.store %p, %c : i32
  wami.store %p, %c to i8 : i32
  return
}

//===----------------------------------------------------------------------===//
// Unstructured control flow (before lift-cf-to-scf)
//===----------------------------------------------------------------------===//

// CHECK-LABEL:   func.func @branches(
// CHECK-SAME:      %[[ARG0:[a-z0-9_-]+]]: i32,
// CHECK-SAME:      %[[ARG1:[a-z0-9_-]+]]: i1) -> i32 {
// CHECK:           %[[CONSTANT_0:[a-z0-9_-]+]] = arith.constant 255 : i32
// CHECK:           %[[ANDI_0:[a-z0-9_-]+]] = arith.andi %[[ARG0]], %[[CONSTANT_0]] : i32
// CHECK:           cf.cond_br %[[ARG1]], ^bb2(%[[ANDI_0]], %[[ARG0]] : i32, i32), ^bb1
// CHECK:         ^bb1:
// CHECK:           %[[ADDI_0:[a-z0-9_-]+]] = arith.addi %[[ANDI_0]], %[[ANDI_0]] : i32
// CHECK:           %[[CONSTANT_1:[a-z0-9_-]+]] = arith.constant 255 : i32
// CHECK:           %[[ANDI_1:[a-z0-9_-]+]] = arith.andi %[[ADDI_0]], %[[CONSTANT_1]] : i32
// CHECK:           cf.br ^bb2(%[[ANDI_1]], %[[ARG0]] : i32, i32)
// CHECK:         ^bb2(%[[VAL_0:[a-z0-9_-]+]]: i32, %[[VAL_1:[a-z0-9_-]+]]: i32):
// CHECK:           %[[ADDI_1:[a-z0-9_-]+]] = arith.addi %[[VAL_0]], %[[VAL_1]] : i32
// CHECK:           return %[[ADDI_1]] : i32
// CHECK:         }
func.func @branches(%x: i32, %c: i1) -> i32 {
  %a = arith.trunci %x : i32 to i8
  cf.cond_br %c, ^join(%a, %x : i8, i32), ^other
^other:
  %b = arith.addi %a, %a : i8
  cf.br ^join(%b, %x : i8, i32)
^join(%v: i8, %w: i32):
  %e = arith.extui %v : i8 to i32
  %r = arith.addi %e, %w : i32
  return %r : i32
}

// Case values are zero-extended like the flag: -1 : i8 selects 255.
// CHECK-LABEL:   func.func @switch(
// CHECK-SAME:                      %[[ARG0:[a-z0-9_-]+]]: i32,
// CHECK-SAME:                      %[[ARG1:[a-z0-9_-]+]]: i64) -> i32 {
// CHECK:           %[[CONSTANT_0:[a-z0-9_-]+]] = arith.constant 255 : i32
// CHECK:           %[[ANDI_0:[a-z0-9_-]+]] = arith.andi %[[ARG0]], %[[CONSTANT_0]] : i32
// CHECK:           %[[CONSTANT_1:[a-z0-9_-]+]] = arith.constant 281474976710655 : i64
// CHECK:           %[[ANDI_1:[a-z0-9_-]+]] = arith.andi %[[ARG1]], %[[CONSTANT_1]] : i64
// CHECK:           cf.switch %[[ANDI_0]] : i32, [
// CHECK:             default: ^bb2(%[[ANDI_0]] : i32),
// CHECK:             255: ^bb1,
// CHECK:             3: ^bb2(%[[ANDI_0]] : i32),
// CHECK:             127: ^bb1
// CHECK:           ]
// CHECK:         ^bb1:
// CHECK:           cf.switch %[[ANDI_1]] : i64, [
// CHECK:             default: ^bb2(%[[ANDI_0]] : i32),
// CHECK:             281474976710654: ^bb2(%[[ANDI_0]] : i32)
// CHECK:           ]
// CHECK:         ^bb2(%[[VAL_0:[a-z0-9_-]+]]: i32):
// CHECK:           return %[[VAL_0]] : i32
// CHECK:         }
func.func @switch(%x: i32, %y: i64) -> i32 {
  %flag = arith.trunci %x : i32 to i8
  %wide = arith.trunci %y : i64 to i48
  cf.switch %flag : i8, [
    default: ^done(%flag : i8),
    -1: ^wide_switch,
    3: ^done(%flag : i8),
    127: ^wide_switch
  ]
^wide_switch:
  cf.switch %wide : i48, [
    default: ^done(%flag : i8),
    -2: ^done(%flag : i8)
  ]
^done(%v: i8):
  %e = arith.extui %v : i8 to i32
  return %e : i32
}

// CHECK-LABEL:   func.func @switch_without_cases(
// CHECK-SAME:      %[[ARG0:[a-z0-9_-]+]]: i32) -> i32 {
// CHECK:           %[[CONSTANT_0:[a-z0-9_-]+]] = arith.constant 65535 : i32
// CHECK:           %[[ANDI_0:[a-z0-9_-]+]] = arith.andi %[[ARG0]], %[[CONSTANT_0]] : i32
// CHECK:           cf.switch %[[ANDI_0]] : i32, [
// CHECK:             default: ^bb1]
// CHECK:         ^bb1:
// CHECK:           return %[[ARG0]] : i32
// CHECK:         }
func.func @switch_without_cases(%x: i32) -> i32 {
  %flag = arith.trunci %x : i32 to i16
  cf.switch %flag : i16, [
    default: ^done
  ]
^done:
  return %x : i32
}

//===----------------------------------------------------------------------===//
// Structured control flow (after lift-cf-to-scf)
//===----------------------------------------------------------------------===//

// CHECK-LABEL:   func.func private @scf_if(
// CHECK-SAME:      %[[ARG0:[a-z0-9_-]+]]: i1,
// CHECK-SAME:      %[[ARG1:[a-z0-9_-]+]]: i32,
// CHECK-SAME:      %[[ARG2:[a-z0-9_-]+]]: i64) -> (i32, i64) {
// CHECK:           %[[IF_0:[a-z0-9_-]+]]:2 = scf.if %[[ARG0]] -> (i32, i64) {
// CHECK:             %[[ADDI_0:[a-z0-9_-]+]] = arith.addi %[[ARG1]], %[[ARG1]] : i32
// CHECK:             %[[CONSTANT_0:[a-z0-9_-]+]] = arith.constant 255 : i32
// CHECK:             %[[ANDI_0:[a-z0-9_-]+]] = arith.andi %[[ADDI_0]], %[[CONSTANT_0]] : i32
// CHECK:             scf.yield %[[ANDI_0]], %[[ARG2]] : i32, i64
// CHECK:           } else {
// CHECK:             scf.yield %[[ARG1]], %[[ARG2]] : i32, i64
// CHECK:           }
// CHECK:           return %[[IF_0]]#0, %[[IF_0]]#1 : i32, i64
// CHECK:         }
func.func private @scf_if(%c: i1, %a: i8, %b: i48) -> (i8, i48) {
  %r, %s = scf.if %c -> (i8, i48) {
    %sum = arith.addi %a, %a : i8
    scf.yield %sum, %b : i8, i48
  } else {
    scf.yield %a, %b : i8, i48
  }
  return %r, %s : i8, i48
}

// The lift produces loops whose results are not the loop-carried values.
// CHECK-LABEL:   func.func private @scf_while(
// CHECK-SAME:      %[[ARG0:[a-z0-9_-]+]]: i32,
// CHECK-SAME:      %[[ARG1:[a-z0-9_-]+]]: i32) -> (i32, i32, i32) {
// CHECK:           %[[CONSTANT_0:[a-z0-9_-]+]] = arith.constant 0 : i32
// CHECK:           %[[CONSTANT_1:[a-z0-9_-]+]] = arith.constant 1 : i32
// CHECK:           %[[WHILE_0:[a-z0-9_-]+]]:3 = scf.while (%[[VAL_0:[a-z0-9_-]+]] = %[[CONSTANT_0]]) : (i32) -> (i32, i32, i32) {
// CHECK:             %[[LOAD_0:[a-z0-9_-]+]] = wami.load %[[ARG1]] from i8 : i32
// CHECK:             %[[CONSTANT_2:[a-z0-9_-]+]] = arith.constant 16 : i32
// CHECK:             %[[SHLI_0:[a-z0-9_-]+]] = arith.shli %[[VAL_0]], %[[CONSTANT_2]] : i32
// CHECK:             %[[SHRSI_0:[a-z0-9_-]+]] = arith.shrsi %[[SHLI_0]], %[[CONSTANT_2]] : i32
// CHECK:             %[[CONSTANT_3:[a-z0-9_-]+]] = arith.constant 16 : i32
// CHECK:             %[[SHLI_1:[a-z0-9_-]+]] = arith.shli %[[ARG0]], %[[CONSTANT_3]] : i32
// CHECK:             %[[SHRSI_1:[a-z0-9_-]+]] = arith.shrsi %[[SHLI_1]], %[[CONSTANT_3]] : i32
// CHECK:             %[[CMPI_0:[a-z0-9_-]+]] = arith.cmpi slt, %[[SHRSI_0]], %[[SHRSI_1]] : i32
// CHECK:             %[[EXTUI_0:[a-z0-9_-]+]] = arith.extui %[[CMPI_0]] : i1 to i32
// CHECK:             scf.condition(%[[CMPI_0]]) %[[VAL_0]], %[[LOAD_0]], %[[EXTUI_0]] : i32, i32, i32
// CHECK:           } do {
// CHECK:           ^bb0(%[[VAL_1:[a-z0-9_-]+]]: i32, %[[VAL_2:[a-z0-9_-]+]]: i32, %[[VAL_3:[a-z0-9_-]+]]: i32):
// CHECK:             %[[ADDI_0:[a-z0-9_-]+]] = arith.addi %[[VAL_1]], %[[CONSTANT_1]] : i32
// CHECK:             %[[CONSTANT_4:[a-z0-9_-]+]] = arith.constant 65535 : i32
// CHECK:             %[[ANDI_0:[a-z0-9_-]+]] = arith.andi %[[ADDI_0]], %[[CONSTANT_4]] : i32
// CHECK:             scf.yield %[[ANDI_0]] : i32
// CHECK:           }
// CHECK:           return %[[WHILE_0]]#0, %[[WHILE_0]]#1, %[[WHILE_0]]#2 : i32, i32, i32
// CHECK:         }
func.func private @scf_while(%n: i16, %p: i32) -> (i16, i8, i32) {
  %zero = arith.constant 0 : i16
  %one = arith.constant 1 : i16
  %i, %last, %flag = scf.while (%iv = %zero) : (i16) -> (i16, i8, i32) {
    %byte = wami.scalar_load %p : i8
    %continue = arith.cmpi slt, %iv, %n : i16
    %exit = arith.extui %continue : i1 to i32
    scf.condition(%continue) %iv, %byte, %exit : i16, i8, i32
  } do {
  ^bb0(%iv: i16, %byte: i8, %exit: i32):
    %next = arith.addi %iv, %one : i16
    scf.yield %next : i16
  }
  return %i, %last, %flag : i16, i8, i32
}

// CHECK-LABEL:   func.func private @scf_index_switch(
// CHECK-SAME:      %[[ARG0:[a-z0-9_-]+]]: i32,
// CHECK-SAME:      %[[ARG1:[a-z0-9_-]+]]: i32) -> i32 {
// CHECK:           %[[INDEX_CASTUI_0:[a-z0-9_-]+]] = arith.index_castui %[[ARG0]] : i32 to index
// CHECK:           %[[INDEX_SWITCH_0:[a-z0-9_-]+]] = scf.index_switch %[[INDEX_CASTUI_0]] -> i32
// CHECK:           case 255 {
// CHECK:             scf.yield %[[ARG1]] : i32
// CHECK:           }
// CHECK:           default {
// CHECK:             %[[POISON_0:[a-z0-9_-]+]] = ub.poison : i32
// CHECK:             scf.yield %[[POISON_0]] : i32
// CHECK:           }
// CHECK:           return %[[INDEX_SWITCH_0]] : i32
// CHECK:         }
func.func private @scf_index_switch(%x: i8, %a: i16) -> i16 {
  %flag = arith.index_castui %x : i8 to index
  %r = scf.index_switch %flag -> i16
  case 255 {
    scf.yield %a : i16
  }
  default {
    %p = ub.poison : i16
    scf.yield %p : i16
  }
  return %r : i16
}

// CHECK-LABEL:   func.func private @scf_execute_region(
// CHECK-SAME:      %[[ARG0:[a-z0-9_-]+]]: i32) -> i32 {
// CHECK:           %[[EXECUTE_REGION_0:[a-z0-9_-]+]] = scf.execute_region -> i32 {
// CHECK:             cf.br ^bb1(%[[ARG0]] : i32)
// CHECK:           ^bb1(%[[VAL_0:[a-z0-9_-]+]]: i32):
// CHECK:             %[[ADDI_0:[a-z0-9_-]+]] = arith.addi %[[VAL_0]], %[[VAL_0]] : i32
// CHECK:             %[[CONSTANT_0:[a-z0-9_-]+]] = arith.constant 255 : i32
// CHECK:             %[[ANDI_0:[a-z0-9_-]+]] = arith.andi %[[ADDI_0]], %[[CONSTANT_0]] : i32
// CHECK:             scf.yield %[[ANDI_0]] : i32
// CHECK:           }
// CHECK:           return %[[EXECUTE_REGION_0]] : i32
// CHECK:         }
func.func private @scf_execute_region(%a: i8) -> i8 {
  %r = scf.execute_region -> i8 {
    cf.br ^next(%a : i8)
  ^next(%v: i8):
    %sum = arith.addi %v, %v : i8
    scf.yield %sum : i8
  }
  return %r : i8
}

// A loop over index that only carries a narrow value is fine.
// CHECK-LABEL:   func.func private @scf_for_carried_value(
// CHECK-SAME:      %[[ARG0:[a-z0-9_-]+]]: index,
// CHECK-SAME:      %[[ARG1:[a-z0-9_-]+]]: i32) -> i32 {
// CHECK:           %[[CONSTANT_0:[a-z0-9_-]+]] = arith.constant 0 : index
// CHECK:           %[[CONSTANT_1:[a-z0-9_-]+]] = arith.constant 1 : index
// CHECK:           %[[FOR_0:[a-z0-9_-]+]] = scf.for %[[VAL_0:[a-z0-9_-]+]] = %[[CONSTANT_0]] to %[[ARG0]] step %[[CONSTANT_1]] iter_args(%[[VAL_1:[a-z0-9_-]+]] = %[[ARG1]]) -> (i32) {
// CHECK:             %[[MULI_0:[a-z0-9_-]+]] = arith.muli %[[VAL_1]], %[[VAL_1]] : i32
// CHECK:             %[[CONSTANT_2:[a-z0-9_-]+]] = arith.constant 255 : i32
// CHECK:             %[[ANDI_0:[a-z0-9_-]+]] = arith.andi %[[MULI_0]], %[[CONSTANT_2]] : i32
// CHECK:             scf.yield %[[ANDI_0]] : i32
// CHECK:           }
// CHECK:           return %[[FOR_0]] : i32
// CHECK:         }
func.func private @scf_for_carried_value(%n: index, %a: i8) -> i8 {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %r = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %a) -> (i8) {
    %next = arith.muli %acc, %acc : i8
    scf.yield %next : i8
  }
  return %r : i8
}
