// REQUIRES: wabt, wasm_interp
// RUN: wasm-opt %s --wami-convert-all --convert-to-wasmstack --verify-wasmstack | wasm-emit --mlir-to-wasm -o %t.wasm
// RUN: wasm-validate %t.wasm
// RUN: wasm-interp %t.wasm --run-all-exports | FileCheck %s

// Stackification moves definitions next to their users and keeps some values
// on the operand stack. Each function below computes a value that changes
// when operands are swapped, or when a load or call is evaluated on the wrong
// side of a store or another call.

// CHECK: main() => i32:5, i32:5, i32:3758096384, i32:2, i32:78, i32:89, i32:4294967294, i32:4294967289, i32:7

func.func @multi_use_lhs_constant_rhs(%a: i32) -> i32 {
  %z = arith.constant 0 : i32
  %n = arith.subi %z, %a : i32
  %lt = arith.cmpi slt, %a, %z : i32
  %r = arith.select %lt, %n, %a : i32
  return %r : i32
}

func.func @multi_use_load_as_rhs(%p: i32) -> i32 {
  %v = wami.load %p : i32
  %c = arith.constant 100 : i32
  %a = arith.subi %c, %v : i32
  wami.store %p, %a : i32
  %b = arith.shli %v, %a : i32
  return %b : i32
}

func.func @load_before_store_of_same_address(%p: i32) -> i32 {
  %old = wami.load %p : i32
  %c = arith.constant 5 : i32
  wami.store %p, %c : i32
  %new = wami.load %p : i32
  %r = arith.subi %old, %new : i32
  return %r : i32
}

func.func private @bump(%p: i32) -> i32 {
  %v = wami.load %p : i32
  %one = arith.constant 1 : i32
  %n = arith.addi %v, %one : i32
  wami.store %p, %n : i32
  return %n : i32
}

func.func @load_before_call_that_writes(%p: i32) -> i32 {
  %before = wami.load %p : i32
  %bumped = call @bump(%p) : (i32) -> i32
  %ten = arith.constant 10 : i32
  %scaled = arith.muli %before, %ten : i32
  %r = arith.addi %scaled, %bumped : i32
  return %r : i32
}

func.func @calls_in_operand_order(%p: i32) -> i32 {
  %first = call @bump(%p) : (i32) -> i32
  %second = call @bump(%p) : (i32) -> i32
  %ten = arith.constant 10 : i32
  %scaled = arith.muli %first, %ten : i32
  %r = arith.addi %scaled, %second : i32
  return %r : i32
}

func.func private @pair(%a: i32) -> (i32, i32) {
  %one = arith.constant 1 : i32
  %b = arith.addi %a, %one : i32
  return %a, %b : i32, i32
}

func.func @partially_used_results(%a: i32) -> i32 {
  %x, %y = call @pair(%a) : (i32) -> (i32, i32)
  %u, %w = call @pair(%y) : (i32) -> (i32, i32)
  %r = arith.subi %x, %w : i32
  return %r : i32
}

func.func @value_used_in_nested_region_and_after(%p: i32, %c: i1) -> i32 {
  %v = wami.load %p : i32
  %seven = arith.constant 7 : i32
  %r = scf.if %c -> (i32) {
    wami.store %p, %seven : i32
    %d = arith.subi %seven, %v : i32
    scf.yield %d : i32
  } else {
    scf.yield %v : i32
  }
  %s = arith.subi %r, %v : i32
  return %s : i32
}

func.func @main() -> (i32, i32, i32, i32, i32, i32, i32, i32, i32) attributes { exported } {
  %p = arith.constant 64 : i32
  %five = arith.constant 5 : i32
  %minus_five = arith.constant -5 : i32
  %seven = arith.constant 7 : i32
  %true = arith.constant true
  %r0 = call @multi_use_lhs_constant_rhs(%five) : (i32) -> i32
  %r1 = call @multi_use_lhs_constant_rhs(%minus_five) : (i32) -> i32
  wami.store %p, %seven : i32
  %r2 = call @multi_use_load_as_rhs(%p) : (i32) -> i32
  wami.store %p, %seven : i32
  %r3 = call @load_before_store_of_same_address(%p) : (i32) -> i32
  wami.store %p, %seven : i32
  %r4 = call @load_before_call_that_writes(%p) : (i32) -> i32
  wami.store %p, %seven : i32
  %r5 = call @calls_in_operand_order(%p) : (i32) -> i32
  %r6 = call @partially_used_results(%seven) : (i32) -> i32
  wami.store %p, %seven : i32
  %r7 = call @value_used_in_nested_region_and_after(%p, %true) : (i32, i1) -> i32
  %r8 = wami.load %p : i32
  return %r0, %r1, %r2, %r3, %r4, %r5, %r6, %r7, %r8 : i32, i32, i32, i32, i32, i32, i32, i32, i32
}
