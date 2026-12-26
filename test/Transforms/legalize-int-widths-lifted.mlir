// RUN: wasm-opt %s --lift-cf-to-scf --canonicalize --ub-poison-to-zero \
// RUN:     --legalize-int-widths --scf-index-switch-to-if \
// RUN:   | FileCheck %s --implicit-check-not='{{[^s]cf\.}}' \
// RUN:     --implicit-check-not=ub.poison --implicit-check-not=index \
// RUN:     --implicit-check-not='{{[^a-z0-9_]i(8|16|48)[^0-9]}}'

// The three legalization passes on what lift-cf-to-scf produces from
// unstructured control flow: no cf, poison, index-typed flag or narrow
// integer may be left.

// CHECK-LABEL:   func.func private @narrow_callee(
// CHECK-SAME:      %[[ARG0:[a-z0-9_-]+]]: i32) -> i32 {
// CHECK:           %[[CONSTANT_0:[a-z0-9_-]+]] = arith.constant 24 : i32
// CHECK:           %[[SHLI_0:[a-z0-9_-]+]] = arith.shli %[[ARG0]], %[[CONSTANT_0]] : i32
// CHECK:           %[[SHRSI_0:[a-z0-9_-]+]] = arith.shrsi %[[SHLI_0]], %[[CONSTANT_0]] : i32
// CHECK:           %[[CONSTANT_1:[a-z0-9_-]+]] = arith.constant 65535 : i32
// CHECK:           %[[ANDI_0:[a-z0-9_-]+]] = arith.andi %[[SHRSI_0]], %[[CONSTANT_1]] : i32
// CHECK:           return %[[ANDI_0]] : i32
// CHECK:         }
func.func private @narrow_callee(%a: i8) -> i16 {
  %r = arith.extsi %a : i8 to i16
  return %r : i16
}

// Switch flags of several widths. The lift turns `-1 : i8` into case 255 of
// a zero-extended flag and multiplexes the exits through i32 flags.
// CHECK-LABEL:   func.func @switches(
// CHECK-SAME:      %[[ARG0:[a-z0-9_-]+]]: i32,
// CHECK-SAME:      %[[ARG1:[a-z0-9_-]+]]: i32,
// CHECK-SAME:      %[[ARG2:[a-z0-9_-]+]]: i64) -> i32 {
// CHECK:           %[[CONSTANT_0:[a-z0-9_-]+]] = arith.constant 2 : i32
// CHECK:           %[[CONSTANT_1:[a-z0-9_-]+]] = arith.constant 1 : i32
// CHECK:           %[[CONSTANT_2:[a-z0-9_-]+]] = arith.constant 0 : i32
// CHECK:           %[[CONSTANT_3:[a-z0-9_-]+]] = arith.constant 0 : i32
// CHECK:           %[[CONSTANT_4:[a-z0-9_-]+]] = arith.constant 255 : i32
// CHECK:           %[[ANDI_0:[a-z0-9_-]+]] = arith.andi %[[ARG1]], %[[CONSTANT_4]] : i32
// CHECK:           %[[CONSTANT_5:[a-z0-9_-]+]] = arith.constant 281474976710655 : i64
// CHECK:           %[[ANDI_1:[a-z0-9_-]+]] = arith.andi %[[ARG2]], %[[CONSTANT_5]] : i64
// CHECK:           %[[CONSTANT_6:[a-z0-9_-]+]] = arith.constant 255 : i32
// CHECK:           %[[CMPI_0:[a-z0-9_-]+]] = arith.cmpi eq, %[[ANDI_0]], %[[CONSTANT_6]] : i32
// CHECK:           %[[IF_0:[a-z0-9_-]+]]:2 = scf.if %[[CMPI_0]] -> (i32, i32) {
// CHECK:             scf.yield %[[CONSTANT_2]], %[[CONSTANT_1]] : i32, i32
// CHECK:           } else {
// CHECK:             %[[CONSTANT_7:[a-z0-9_-]+]] = arith.constant 3 : i32
// CHECK:             %[[CMPI_1:[a-z0-9_-]+]] = arith.cmpi eq, %[[ANDI_0]], %[[CONSTANT_7]] : i32
// CHECK:             %[[IF_1:[a-z0-9_-]+]]:2 = scf.if %[[CMPI_1]] -> (i32, i32) {
// CHECK:               %[[TRUNCI_0:[a-z0-9_-]+]] = arith.trunci %[[ARG2]] : i64 to i32
// CHECK:               %[[CONSTANT_8:[a-z0-9_-]+]] = arith.constant 255 : i32
// CHECK:               %[[ANDI_2:[a-z0-9_-]+]] = arith.andi %[[TRUNCI_0]], %[[CONSTANT_8]] : i32
// CHECK:               %[[CONSTANT_9:[a-z0-9_-]+]] = arith.constant 24 : i32
// CHECK:               %[[SHLI_0:[a-z0-9_-]+]] = arith.shli %[[ANDI_2]], %[[CONSTANT_9]] : i32
// CHECK:               %[[SHRSI_0:[a-z0-9_-]+]] = arith.shrsi %[[SHLI_0]], %[[CONSTANT_9]] : i32
// CHECK:               %[[CONSTANT_10:[a-z0-9_-]+]] = arith.constant 24 : i32
// CHECK:               %[[SHLI_1:[a-z0-9_-]+]] = arith.shli %[[ANDI_0]], %[[CONSTANT_10]] : i32
// CHECK:               %[[SHRSI_1:[a-z0-9_-]+]] = arith.shrsi %[[SHLI_1]], %[[CONSTANT_10]] : i32
// CHECK:               %[[CMPI_2:[a-z0-9_-]+]] = arith.cmpi slt, %[[SHRSI_0]], %[[SHRSI_1]] : i32
// CHECK:               %[[SELECT_0:[a-z0-9_-]+]] = arith.select %[[CMPI_2]], %[[CONSTANT_3]], %[[CONSTANT_0]] : i32
// CHECK:               scf.yield %[[ANDI_2]], %[[SELECT_0]] : i32, i32
// CHECK:             } else {
// CHECK:               %[[CONSTANT_11:[a-z0-9_-]+]] = arith.constant 127 : i32
// CHECK:               %[[CMPI_3:[a-z0-9_-]+]] = arith.cmpi eq, %[[ANDI_0]], %[[CONSTANT_11]] : i32
// CHECK:               %[[IF_2:[a-z0-9_-]+]]:2 = scf.if %[[CMPI_3]] -> (i32, i32) {
// CHECK:                 scf.yield %[[CONSTANT_2]], %[[CONSTANT_0]] : i32, i32
// CHECK:               } else {
// CHECK:                 scf.yield %[[ANDI_0]], %[[CONSTANT_3]] : i32, i32
// CHECK:               }
// CHECK:               scf.yield %[[IF_2]]#0, %[[IF_2]]#1 : i32, i32
// CHECK:             }
// CHECK:             scf.yield %[[IF_1]]#0, %[[IF_1]]#1 : i32, i32
// CHECK:           }
// CHECK:           %[[CONSTANT_12:[a-z0-9_-]+]] = arith.constant 0 : i32
// CHECK:           %[[CMPI_4:[a-z0-9_-]+]] = arith.cmpi eq, %[[IF_0]]#1, %[[CONSTANT_12]] : i32
// CHECK:           %[[IF_3:[a-z0-9_-]+]]:2 = scf.if %[[CMPI_4]] -> (i32, i32) {
// CHECK:             scf.yield %[[IF_0]]#0, %[[CONSTANT_3]] : i32, i32
// CHECK:           } else {
// CHECK:             %[[CONSTANT_13:[a-z0-9_-]+]] = arith.constant 1 : i32
// CHECK:             %[[CMPI_5:[a-z0-9_-]+]] = arith.cmpi eq, %[[IF_0]]#1, %[[CONSTANT_13]] : i32
// CHECK:             %[[IF_4:[a-z0-9_-]+]]:2 = scf.if %[[CMPI_5]] -> (i32, i32) {
// CHECK:               scf.yield %[[CONSTANT_2]], %[[CONSTANT_1]] : i32, i32
// CHECK:             } else {
// CHECK:               %[[CONSTANT_14:[a-z0-9_-]+]] = arith.constant 281474976710654 : i64
// CHECK:               %[[CMPI_6:[a-z0-9_-]+]] = arith.cmpi eq, %[[ANDI_1]], %[[CONSTANT_14]] : i64
// CHECK:               %[[IF_5:[a-z0-9_-]+]]:2 = scf.if %[[CMPI_6]] -> (i32, i32) {
// CHECK:                 scf.yield %[[CONSTANT_2]], %[[CONSTANT_1]] : i32, i32
// CHECK:               } else {
// CHECK:                 scf.yield %[[ANDI_0]], %[[CONSTANT_3]] : i32, i32
// CHECK:               }
// CHECK:               scf.yield %[[IF_5]]#0, %[[IF_5]]#1 : i32, i32
// CHECK:             }
// CHECK:             scf.yield %[[IF_4]]#0, %[[IF_4]]#1 : i32, i32
// CHECK:           }
// CHECK:           %[[CONSTANT_15:[a-z0-9_-]+]] = arith.constant 0 : i32
// CHECK:           %[[CMPI_7:[a-z0-9_-]+]] = arith.cmpi eq, %[[IF_3]]#1, %[[CONSTANT_15]] : i32
// CHECK:           %[[IF_6:[a-z0-9_-]+]] = scf.if %[[CMPI_7]] -> (i32) {
// CHECK:             scf.yield %[[IF_3]]#0 : i32
// CHECK:           } else {
// CHECK:             %[[LOAD_0:[a-z0-9_-]+]] = wami.load %[[ARG0]] from i8 : i32
// CHECK:             %[[CALL_0:[a-z0-9_-]+]] = func.call @narrow_callee(%[[LOAD_0]]) : (i32) -> i32
// CHECK:             wami.store %[[ARG0]], %[[CALL_0]] to i16 : i32
// CHECK:             scf.yield %[[LOAD_0]] : i32
// CHECK:           }
// CHECK:           %[[CONSTANT_16:[a-z0-9_-]+]] = arith.constant 24 : i32
// CHECK:           %[[SHLI_2:[a-z0-9_-]+]] = arith.shli %[[IF_6]], %[[CONSTANT_16]] : i32
// CHECK:           %[[SHRSI_2:[a-z0-9_-]+]] = arith.shrsi %[[SHLI_2]], %[[CONSTANT_16]] : i32
// CHECK:           return %[[SHRSI_2]] : i32
// CHECK:         }
func.func @switches(%p: i32, %x: i32, %w: i64) -> i32 {
  %flag = arith.trunci %x : i32 to i8
  %wide = arith.trunci %w : i64 to i48
  cf.switch %flag : i8, [
    default: ^done(%flag : i8),
    -1: ^load,
    3: ^compare(%wide : i48),
    127: ^wide_switch
  ]
^load:
  %byte = wami.scalar_load %p : i8
  %half = func.call @narrow_callee(%byte) : (i8) -> i16
  wami.scalar_store %p, %half : i16
  cf.br ^done(%byte : i8)
^compare(%q: i48):
  %low = arith.trunci %q : i48 to i8
  %less = arith.cmpi slt, %low, %flag : i8
  cf.cond_br %less, ^done(%low : i8), ^wide_switch
^wide_switch:
  cf.switch %wide : i48, [
    default: ^done(%flag : i8),
    -2: ^load
  ]
^done(%result: i8):
  %r = arith.extsi %result : i8 to i32
  return %r : i32
}

// CHECK-LABEL:   func.func @i64_switch(
// CHECK-SAME:      %[[ARG0:[a-z0-9_-]+]]: i64) -> i32 {
// CHECK:           %[[CONSTANT_0:[a-z0-9_-]+]] = arith.constant 0 : i32
// CHECK:           %[[CONSTANT_1:[a-z0-9_-]+]] = arith.constant 1 : i32
// CHECK:           %[[CONSTANT_2:[a-z0-9_-]+]] = arith.constant 2 : i32
// CHECK:           %[[CONSTANT_3:[a-z0-9_-]+]] = arith.constant -1 : i64
// CHECK:           %[[CMPI_0:[a-z0-9_-]+]] = arith.cmpi eq, %[[ARG0]], %[[CONSTANT_3]] : i64
// CHECK:           %[[IF_0:[a-z0-9_-]+]] = scf.if %[[CMPI_0]] -> (i32) {
// CHECK:             scf.yield %[[CONSTANT_1]] : i32
// CHECK:           } else {
// CHECK:             %[[CONSTANT_4:[a-z0-9_-]+]] = arith.constant 4294967297 : i64
// CHECK:             %[[CMPI_1:[a-z0-9_-]+]] = arith.cmpi eq, %[[ARG0]], %[[CONSTANT_4]] : i64
// CHECK:             %[[IF_1:[a-z0-9_-]+]] = scf.if %[[CMPI_1]] -> (i32) {
// CHECK:               scf.yield %[[CONSTANT_2]] : i32
// CHECK:             } else {
// CHECK:               scf.yield %[[CONSTANT_0]] : i32
// CHECK:             }
// CHECK:             scf.yield %[[IF_1]] : i32
// CHECK:           }
// CHECK:           return %[[IF_0]] : i32
// CHECK:         }
func.func @i64_switch(%w: i64) -> i32 {
  %zero = arith.constant 0 : i32
  %one = arith.constant 1 : i32
  %two = arith.constant 2 : i32
  cf.switch %w : i64, [
    default: ^done(%zero : i32),
    -1: ^done(%one : i32),
    4294967297: ^done(%two : i32)
  ]
^done(%r: i32):
  return %r : i32
}

// A loop with two exits that leave with different values: the lifted
// scf.while has two loop-carried i16 values but four results.
// CHECK-LABEL:   func.func @two_exit_loop(
// CHECK-SAME:      %[[ARG0:[a-z0-9_-]+]]: i32,
// CHECK-SAME:      %[[ARG1:[a-z0-9_-]+]]: i32) -> i32 {
// CHECK:           %[[CONSTANT_0:[a-z0-9_-]+]] = arith.constant 2 : i32
// CHECK:           %[[CONSTANT_1:[a-z0-9_-]+]] = arith.constant 0 : i32
// CHECK:           %[[CONSTANT_2:[a-z0-9_-]+]] = arith.constant 0 : i32
// CHECK:           %[[CONSTANT_3:[a-z0-9_-]+]] = arith.constant 0 : i32
// CHECK:           %[[CONSTANT_4:[a-z0-9_-]+]] = arith.constant 1 : i32
// CHECK:           %[[WHILE_0:[a-z0-9_-]+]]:4 = scf.while (%[[VAL_0:[a-z0-9_-]+]] = %[[CONSTANT_3]], %[[VAL_1:[a-z0-9_-]+]] = %[[CONSTANT_3]]) : (i32, i32) -> (i32, i32, i32, i32) {
// CHECK:             %[[CMPI_0:[a-z0-9_-]+]] = arith.cmpi ult, %[[VAL_0]], %[[ARG0]] : i32
// CHECK:             %[[IF_0:[a-z0-9_-]+]]:4 = scf.if %[[CMPI_0]] -> (i32, i32, i32, i32) {
// CHECK:               %[[LOAD_0:[a-z0-9_-]+]] = wami.load %[[ARG1]] from i8 : i32
// CHECK:               %[[CONSTANT_5:[a-z0-9_-]+]] = arith.constant 24 : i32
// CHECK:               %[[SHLI_0:[a-z0-9_-]+]] = arith.shli %[[LOAD_0]], %[[CONSTANT_5]] : i32
// CHECK:               %[[SHRSI_0:[a-z0-9_-]+]] = arith.shrsi %[[SHLI_0]], %[[CONSTANT_5]] : i32
// CHECK:               %[[CONSTANT_6:[a-z0-9_-]+]] = arith.constant 65535 : i32
// CHECK:               %[[ANDI_0:[a-z0-9_-]+]] = arith.andi %[[SHRSI_0]], %[[CONSTANT_6]] : i32
// CHECK:               %[[ADDI_0:[a-z0-9_-]+]] = arith.addi %[[VAL_1]], %[[ANDI_0]] : i32
// CHECK:               %[[CONSTANT_7:[a-z0-9_-]+]] = arith.constant 65535 : i32
// CHECK:               %[[ANDI_1:[a-z0-9_-]+]] = arith.andi %[[ADDI_0]], %[[CONSTANT_7]] : i32
// CHECK:               %[[ADDI_1:[a-z0-9_-]+]] = arith.addi %[[VAL_0]], %[[CONSTANT_4]] : i32
// CHECK:               %[[CONSTANT_8:[a-z0-9_-]+]] = arith.constant 65535 : i32
// CHECK:               %[[ANDI_2:[a-z0-9_-]+]] = arith.andi %[[ADDI_1]], %[[CONSTANT_8]] : i32
// CHECK:               %[[CMPI_1:[a-z0-9_-]+]] = arith.cmpi eq, %[[ANDI_0]], %[[CONSTANT_3]] : i32
// CHECK:               %[[EXTUI_0:[a-z0-9_-]+]] = arith.extui %[[CMPI_1]] : i1 to i32
// CHECK:               %[[CMPI_2:[a-z0-9_-]+]] = arith.cmpi ne, %[[ANDI_0]], %[[CONSTANT_3]] : i32
// CHECK:               %[[EXTUI_1:[a-z0-9_-]+]] = arith.extui %[[CMPI_2]] : i1 to i32
// CHECK:               scf.yield %[[ANDI_2]], %[[ANDI_1]], %[[EXTUI_0]], %[[EXTUI_1]] : i32, i32, i32, i32
// CHECK:             } else {
// CHECK:               scf.yield %[[CONSTANT_1]], %[[CONSTANT_1]], %[[CONSTANT_0]], %[[CONSTANT_2]] : i32, i32, i32, i32
// CHECK:             }
// CHECK:             %[[CONSTANT_9:[a-z0-9_-]+]] = arith.constant 1 : i32
// CHECK:             %[[ANDI_3:[a-z0-9_-]+]] = arith.andi %[[IF_0]]#3, %[[CONSTANT_9]] : i32
// CHECK:             %[[CONSTANT_10:[a-z0-9_-]+]] = arith.constant 0 : i32
// CHECK:             %[[CMPI_3:[a-z0-9_-]+]] = arith.cmpi ne, %[[ANDI_3]], %[[CONSTANT_10]] : i32
// CHECK:             scf.condition(%[[CMPI_3]]) %[[IF_0]]#0, %[[IF_0]]#1, %[[VAL_1]], %[[IF_0]]#2 : i32, i32, i32, i32
// CHECK:           } do {
// CHECK:           ^bb0(%[[VAL_3:[a-z0-9_-]+]]: i32, %[[VAL_4:[a-z0-9_-]+]]: i32, %[[VAL_5:[a-z0-9_-]+]]: i32, %[[VAL_6:[a-z0-9_-]+]]: i32):
// CHECK:             scf.yield %[[VAL_3]], %[[VAL_4]] : i32, i32
// CHECK:           }
// CHECK:           %[[CONSTANT_11:[a-z0-9_-]+]] = arith.constant 1 : i32
// CHECK:           %[[CMPI_4:[a-z0-9_-]+]] = arith.cmpi eq, %[[WHILE_0]]#3, %[[CONSTANT_11]] : i32
// CHECK:           %[[IF_1:[a-z0-9_-]+]] = scf.if %[[CMPI_4]] -> (i32) {
// CHECK:             scf.yield %[[WHILE_0]]#1 : i32
// CHECK:           } else {
// CHECK:             %[[CONSTANT_12:[a-z0-9_-]+]] = arith.constant 16 : i32
// CHECK:             %[[SHLI_1:[a-z0-9_-]+]] = arith.shli %[[WHILE_0]]#2, %[[CONSTANT_12]] : i32
// CHECK:             %[[SHRSI_1:[a-z0-9_-]+]] = arith.shrsi %[[SHLI_1]], %[[CONSTANT_12]] : i32
// CHECK:             scf.yield %[[SHRSI_1]] : i32
// CHECK:           }
// CHECK:           return %[[IF_1]] : i32
// CHECK:         }
func.func @two_exit_loop(%n: i32, %p: i32) -> i32 {
  %zero = arith.constant 0 : i16
  %one = arith.constant 1 : i16
  cf.br ^head(%zero, %zero : i16, i16)
^head(%i: i16, %sum: i16):
  %i_wide = arith.extui %i : i16 to i32
  %in_range = arith.cmpi ult, %i_wide, %n : i32
  cf.cond_br %in_range, ^body, ^exhausted
^body:
  %byte = wami.scalar_load %p : i8
  %term = arith.extsi %byte : i8 to i16
  %next_sum = arith.addi %sum, %term : i16
  %next_i = arith.addi %i, %one : i16
  %is_terminator = arith.cmpi eq, %term, %zero : i16
  cf.cond_br %is_terminator, ^terminated(%next_sum : i16), ^head(%next_i, %next_sum : i16, i16)
^exhausted:
  %signed_sum = arith.extsi %sum : i16 to i32
  return %signed_sum : i32
^terminated(%final: i16):
  %unsigned_sum = arith.extui %final : i16 to i32
  return %unsigned_sum : i32
}
