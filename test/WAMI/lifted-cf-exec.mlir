// REQUIRES: wabt, wasm_interp
// RUN: mlir-opt %s --lift-cf-to-scf --canonicalize \
// RUN:   | wasm-opt --scf-index-switch-to-if --wami-convert-scf --wami-convert-arith --wami-convert-func --reconcile-unrealized-casts --convert-to-wasmstack --verify-wasmstack \
// RUN:   | wasm-emit --mlir-to-wasm -o %t.wasm
// RUN: wasm-validate %t.wasm
// RUN: wasm-interp %t.wasm --run-all-exports | FileCheck %s
// RUN: mlir-opt %s --lift-cf-to-scf --canonicalize \
// RUN:   | wasm-opt --scf-index-switch-to-if --wami-convert-all --convert-to-wasmstack --verify-wasmstack \
// RUN:   | wasm-emit --mlir-to-wasm -o %t.all.wasm
// RUN: wasm-interp %t.all.wasm --run-all-exports | FileCheck %s

// Unstructured control flow (early returns, break/continue, switch dispatch
// with shared tails, irreducible loops, jumps into loops) is lifted to scf by
// the generic passes and must survive the WAMI conversion unchanged in
// behaviour. Every expected value was cross-checked against the same module
// compiled through the LLVM WebAssembly backend.

func.func @count_until(%n: i32, %k: i32) -> i32 {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %cm1 = arith.constant -1 : i32
  cf.br ^header(%c0 : i32)
^header(%i: i32):
  %lt = arith.cmpi slt, %i, %n : i32
  cf.cond_br %lt, ^body, ^exit
^body:
  %sq = arith.muli %i, %i : i32
  %eq = arith.cmpi eq, %sq, %k : i32
  cf.cond_br %eq, ^found, ^latch
^found:
  return %i : i32
^latch:
  %i2 = arith.addi %i, %c1 : i32
  cf.br ^header(%i2 : i32)
^exit:
  return %cm1 : i32
}

func.func @break_continue(%n: i32) -> i32 {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %c3 = arith.constant 3 : i32
  %c50 = arith.constant 50 : i32
  cf.br ^header(%c0, %c0 : i32, i32)
^header(%i: i32, %sum: i32):
  %lt = arith.cmpi slt, %i, %n : i32
  cf.cond_br %lt, ^body, ^exit(%sum : i32)
^body:
  %r = arith.remsi %i, %c3 : i32
  %skip = arith.cmpi eq, %r, %c0 : i32
  %i2 = arith.addi %i, %c1 : i32
  cf.cond_br %skip, ^header(%i2, %sum : i32, i32), ^check
^check:
  %big = arith.cmpi sgt, %sum, %c50 : i32
  cf.cond_br %big, ^exit(%sum : i32), ^add
^add:
  %sum2 = arith.addi %sum, %i : i32
  cf.br ^header(%i2, %sum2 : i32, i32)
^exit(%res: i32):
  return %res : i32
}

func.func @dispatch(%x: i32) -> i32 {
  %c10 = arith.constant 10 : i32
  %c20 = arith.constant 20 : i32
  %c7 = arith.constant 7 : i32
  cf.switch %x : i32, [
    default: ^dflt,
    1: ^one,
    2: ^two,
    5: ^five
  ]
^one:
  cf.br ^two_body(%c10 : i32)
^two:
  cf.br ^two_body(%c20 : i32)
^two_body(%a: i32):
  %m = arith.muli %a, %c7 : i32
  cf.br ^end(%m : i32)
^five:
  cf.br ^end(%x : i32)
^dflt:
  %neg = arith.subi %c7, %x : i32
  cf.br ^end(%neg : i32)
^end(%r: i32):
  return %r : i32
}

func.func @irreducible(%x: i32, %n: i32) -> i32 {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %c2 = arith.constant 2 : i32
  %odd = arith.andi %x, %c1 : i32
  %is_odd = arith.cmpi ne, %odd, %c0 : i32
  cf.cond_br %is_odd, ^a(%c0, %c0 : i32, i32), ^b(%c0, %c0 : i32, i32)
^a(%ia: i32, %acca: i32):
  %acc1 = arith.addi %acca, %c1 : i32
  %ia2 = arith.addi %ia, %c1 : i32
  %da = arith.cmpi sge, %ia2, %n : i32
  cf.cond_br %da, ^exit(%acc1 : i32), ^b(%ia2, %acc1 : i32, i32)
^b(%ib: i32, %accb: i32):
  %accm = arith.muli %accb, %c2 : i32
  %acc2 = arith.addi %accm, %c1 : i32
  %ib2 = arith.addi %ib, %c1 : i32
  %db = arith.cmpi sge, %ib2, %n : i32
  cf.cond_br %db, ^exit(%acc2 : i32), ^a(%ib2, %acc2 : i32, i32)
^exit(%r: i32):
  return %r : i32
}

func.func @nested_search(%n: i32, %target: i64) -> i64 {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %m1 = arith.constant -1 : i64
  cf.br ^outer(%c0 : i32)
^outer(%i: i32):
  %oc = arith.cmpi slt, %i, %n : i32
  cf.cond_br %oc, ^inner(%c0 : i32), ^notfound
^inner(%j: i32):
  %ic = arith.cmpi slt, %j, %n : i32
  cf.cond_br %ic, ^test, ^outer_latch
^test:
  %p = arith.muli %i, %j : i32
  %p64 = arith.extsi %p : i32 to i64
  %hit = arith.cmpi eq, %p64, %target : i64
  cf.cond_br %hit, ^found, ^inner_latch
^inner_latch:
  %j2 = arith.addi %j, %c1 : i32
  cf.br ^inner(%j2 : i32)
^outer_latch:
  %i2 = arith.addi %i, %c1 : i32
  cf.br ^outer(%i2 : i32)
^found:
  %i64v = arith.extui %i : i32 to i64
  %c32 = arith.constant 32 : i64
  %hi = arith.shli %i64v, %c32 : i64
  %j64 = arith.extui %j : i32 to i64
  %enc = arith.ori %hi, %j64 : i64
  return %enc : i64
^notfound:
  return %m1 : i64
}

func.func @collatz_steps(%start: i64) -> i32 {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %one = arith.constant 1 : i64
  %two = arith.constant 2 : i64
  %three = arith.constant 3 : i64
  cf.br ^body(%start, %c0 : i64, i32)
^body(%v: i64, %steps: i32):
  %done = arith.cmpi ule, %v, %one : i64
  cf.cond_br %done, ^exit, ^step
^step:
  %bit = arith.andi %v, %one : i64
  %even = arith.cmpi eq, %bit, %bit : i64
  %is_even = arith.trunci %bit : i64 to i1
  %s2 = arith.addi %steps, %c1 : i32
  cf.cond_br %is_even, ^odd, ^evn
^odd:
  %t = arith.muli %v, %three : i64
  %t1 = arith.addi %t, %one : i64
  cf.br ^body(%t1, %s2 : i64, i32)
^evn:
  %h = arith.shrui %v, %one : i64
  cf.br ^body(%h, %s2 : i64, i32)
^exit:
  return %steps : i32
}

func.func @do_while_flag(%n: i32) -> i32 {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %false = arith.constant false
  cf.br ^body(%c0, %c0, %false : i32, i32, i1)
^body(%i: i32, %acc: i32, %seen: i1):
  %i2 = arith.addi %i, %c1 : i32
  %bit = arith.andi %i, %c1 : i32
  %odd = arith.cmpi ne, %bit, %c0 : i32
  %seen2 = arith.ori %seen, %odd : i1
  %acc2 = arith.addi %acc, %i : i32
  %more = arith.cmpi slt, %i2, %n : i32
  cf.cond_br %more, ^body(%i2, %acc2, %seen2 : i32, i32, i1), ^exit
^exit:
  %bonus = arith.select %seen2, %n, %c0 : i32
  %r = arith.addi %acc2, %bonus : i32
  return %r : i32
}

func.func @duff(%count: i32) -> i32 {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %c3 = arith.constant 3 : i32
  %c4 = arith.constant 4 : i32
  %rem = arith.remui %count, %c4 : i32
  %t = arith.addi %count, %c3 : i32
  %n = arith.divui %t, %c4 : i32
  cf.switch %rem : i32, [
    default: ^case0(%n, %c0 : i32, i32),
    3: ^case3(%n, %c0 : i32, i32),
    2: ^case2(%n, %c0 : i32, i32),
    1: ^case1(%n, %c0 : i32, i32)
  ]
^case0(%n0: i32, %a0: i32):
  %b0 = arith.addi %a0, %c1 : i32
  cf.br ^case3(%n0, %b0 : i32, i32)
^case3(%n3: i32, %a3: i32):
  %b3 = arith.addi %a3, %c1 : i32
  cf.br ^case2(%n3, %b3 : i32, i32)
^case2(%n2: i32, %a2: i32):
  %b2 = arith.addi %a2, %c1 : i32
  cf.br ^case1(%n2, %b2 : i32, i32)
^case1(%n1: i32, %a1: i32):
  %b1 = arith.addi %a1, %c1 : i32
  %nn = arith.subi %n1, %c1 : i32
  %again = arith.cmpi sgt, %nn, %c0 : i32
  cf.cond_br %again, ^case0(%nn, %b1 : i32, i32), ^done
^done:
  return %b1 : i32
}

func.func @float_newton(%x: f64, %iters: i32) -> f64 {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %half = arith.constant 0.5 : f64
  %zero = arith.constant 0.0 : f64
  %neg = arith.cmpf ogt, %zero, %x : f64
  cf.cond_br %neg, ^bad, ^loop(%x, %c0 : f64, i32)
^loop(%g: f64, %i: i32):
  %done = arith.cmpi sge, %i, %iters : i32
  cf.cond_br %done, ^exit(%g : f64), ^step
^step:
  %q = arith.divf %x, %g : f64
  %s = arith.addf %g, %q : f64
  %g2 = arith.mulf %s, %half : f64
  %same = arith.cmpf oeq, %g2, %g : f64
  %i2 = arith.addi %i, %c1 : i32
  cf.cond_br %same, ^exit(%g2 : f64), ^loop(%g2, %i2 : f64, i32)
^bad:
  %nan = arith.divf %zero, %zero : f64
  cf.br ^exit(%nan : f64)
^exit(%r: f64):
  return %r : f64
}

func.func @two_results(%a: i32, %b: i64) -> (i64, i32) {
  %c0 = arith.constant 0 : i32
  %z = arith.cmpi eq, %a, %c0 : i32
  cf.cond_br %z, ^zero, ^nonzero
^zero:
  return %b, %a : i64, i32
^nonzero:
  %a64 = arith.extsi %a : i32 to i64
  %s = arith.addi %a64, %b : i64
  %t = arith.trunci %s : i64 to i32
  return %s, %t : i64, i32
}

func.func @gcd(%a: i64, %b: i64) -> i64 {
  %zero = arith.constant 0 : i64
  cf.br ^head(%a, %b : i64, i64)
^head(%x: i64, %y: i64):
  %stop = arith.cmpi eq, %y, %zero : i64
  cf.cond_br %stop, ^exit, ^step
^step:
  %r = arith.remui %x, %y : i64
  cf.br ^head(%y, %r : i64, i64)
^exit:
  return %x : i64
}

func.func @goto_into_loop(%n: i32, %skip: i32) -> i32 {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %c10 = arith.constant 10 : i32
  %s = arith.cmpi ne, %skip, %c0 : i32
  cf.cond_br %s, ^middle(%c0, %c0 : i32, i32), ^top(%c0, %c0 : i32, i32)
^top(%i: i32, %acc: i32):
  %acc1 = arith.addi %acc, %c10 : i32
  cf.br ^middle(%i, %acc1 : i32, i32)
^middle(%j: i32, %acc2: i32):
  %acc3 = arith.addi %acc2, %c1 : i32
  %j2 = arith.addi %j, %c1 : i32
  %more = arith.cmpi slt, %j2, %n : i32
  cf.cond_br %more, ^top(%j2, %acc3 : i32, i32), ^out
^out:
  return %acc3 : i32
}

// CHECK: count_until_case0() => i32:7
func.func @count_until_case0() -> (i32) attributes { exported } {
  %a0 = arith.constant 10 : i32
  %a1 = arith.constant 49 : i32
  %r0 = call @count_until(%a0, %a1) : (i32, i32) -> (i32)
  return %r0 : i32
}

// CHECK: count_until_case1() => i32:4294967295
func.func @count_until_case1() -> (i32) attributes { exported } {
  %a0 = arith.constant 10 : i32
  %a1 = arith.constant 50 : i32
  %r0 = call @count_until(%a0, %a1) : (i32, i32) -> (i32)
  return %r0 : i32
}

// CHECK: count_until_case2() => i32:4294967295
func.func @count_until_case2() -> (i32) attributes { exported } {
  %a0 = arith.constant 0 : i32
  %a1 = arith.constant 0 : i32
  %r0 = call @count_until(%a0, %a1) : (i32, i32) -> (i32)
  return %r0 : i32
}

// CHECK: count_until_case3() => i32:9
func.func @count_until_case3() -> (i32) attributes { exported } {
  %a0 = arith.constant 100 : i32
  %a1 = arith.constant 81 : i32
  %r0 = call @count_until(%a0, %a1) : (i32, i32) -> (i32)
  return %r0 : i32
}

// CHECK: count_until_case4() => i32:0
func.func @count_until_case4() -> (i32) attributes { exported } {
  %a0 = arith.constant 3 : i32
  %a1 = arith.constant 0 : i32
  %r0 = call @count_until(%a0, %a1) : (i32, i32) -> (i32)
  return %r0 : i32
}

// CHECK: count_until_case5() => i32:4294967295
func.func @count_until_case5() -> (i32) attributes { exported } {
  %a0 = arith.constant 1 : i32
  %a1 = arith.constant 1 : i32
  %r0 = call @count_until(%a0, %a1) : (i32, i32) -> (i32)
  return %r0 : i32
}

// CHECK: break_continue_case0() => i32:61
func.func @break_continue_case0() -> (i32) attributes { exported } {
  %a0 = arith.constant 100 : i32
  %r0 = call @break_continue(%a0) : (i32) -> (i32)
  return %r0 : i32
}

// CHECK: break_continue_case1() => i32:7
func.func @break_continue_case1() -> (i32) attributes { exported } {
  %a0 = arith.constant 5 : i32
  %r0 = call @break_continue(%a0) : (i32) -> (i32)
  return %r0 : i32
}

// CHECK: break_continue_case2() => i32:0
func.func @break_continue_case2() -> (i32) attributes { exported } {
  %a0 = arith.constant 0 : i32
  %r0 = call @break_continue(%a0) : (i32) -> (i32)
  return %r0 : i32
}

// CHECK: break_continue_case3() => i32:0
func.func @break_continue_case3() -> (i32) attributes { exported } {
  %a0 = arith.constant 1 : i32
  %r0 = call @break_continue(%a0) : (i32) -> (i32)
  return %r0 : i32
}

// CHECK: break_continue_case4() => i32:61
func.func @break_continue_case4() -> (i32) attributes { exported } {
  %a0 = arith.constant 20 : i32
  %r0 = call @break_continue(%a0) : (i32) -> (i32)
  return %r0 : i32
}

// CHECK: break_continue_case5() => i32:48
func.func @break_continue_case5() -> (i32) attributes { exported } {
  %a0 = arith.constant 13 : i32
  %r0 = call @break_continue(%a0) : (i32) -> (i32)
  return %r0 : i32
}

// CHECK: dispatch_case0() => i32:70
func.func @dispatch_case0() -> (i32) attributes { exported } {
  %a0 = arith.constant 1 : i32
  %r0 = call @dispatch(%a0) : (i32) -> (i32)
  return %r0 : i32
}

// CHECK: dispatch_case1() => i32:140
func.func @dispatch_case1() -> (i32) attributes { exported } {
  %a0 = arith.constant 2 : i32
  %r0 = call @dispatch(%a0) : (i32) -> (i32)
  return %r0 : i32
}

// CHECK: dispatch_case2() => i32:5
func.func @dispatch_case2() -> (i32) attributes { exported } {
  %a0 = arith.constant 5 : i32
  %r0 = call @dispatch(%a0) : (i32) -> (i32)
  return %r0 : i32
}

// CHECK: dispatch_case3() => i32:4294967294
func.func @dispatch_case3() -> (i32) attributes { exported } {
  %a0 = arith.constant 9 : i32
  %r0 = call @dispatch(%a0) : (i32) -> (i32)
  return %r0 : i32
}

// CHECK: dispatch_case4() => i32:7
func.func @dispatch_case4() -> (i32) attributes { exported } {
  %a0 = arith.constant 0 : i32
  %r0 = call @dispatch(%a0) : (i32) -> (i32)
  return %r0 : i32
}

// CHECK: dispatch_case5() => i32:8
func.func @dispatch_case5() -> (i32) attributes { exported } {
  %a0 = arith.constant -1 : i32
  %r0 = call @dispatch(%a0) : (i32) -> (i32)
  return %r0 : i32
}

// CHECK: irreducible_case0() => i32:10
func.func @irreducible_case0() -> (i32) attributes { exported } {
  %a0 = arith.constant 1 : i32
  %a1 = arith.constant 5 : i32
  %r0 = call @irreducible(%a0, %a1) : (i32, i32) -> (i32)
  return %r0 : i32
}

// CHECK: irreducible_case1() => i32:13
func.func @irreducible_case1() -> (i32) attributes { exported } {
  %a0 = arith.constant 2 : i32
  %a1 = arith.constant 5 : i32
  %r0 = call @irreducible(%a0, %a1) : (i32, i32) -> (i32)
  return %r0 : i32
}

// CHECK: irreducible_case2() => i32:1
func.func @irreducible_case2() -> (i32) attributes { exported } {
  %a0 = arith.constant 1 : i32
  %a1 = arith.constant 1 : i32
  %r0 = call @irreducible(%a0, %a1) : (i32, i32) -> (i32)
  return %r0 : i32
}

// CHECK: irreducible_case3() => i32:1
func.func @irreducible_case3() -> (i32) attributes { exported } {
  %a0 = arith.constant 2 : i32
  %a1 = arith.constant 1 : i32
  %r0 = call @irreducible(%a0, %a1) : (i32, i32) -> (i32)
  return %r0 : i32
}

// CHECK: irreducible_case4() => i32:93
func.func @irreducible_case4() -> (i32) attributes { exported } {
  %a0 = arith.constant 3 : i32
  %a1 = arith.constant 10 : i32
  %r0 = call @irreducible(%a0, %a1) : (i32, i32) -> (i32)
  return %r0 : i32
}

// CHECK: irreducible_case5() => i32:62
func.func @irreducible_case5() -> (i32) attributes { exported } {
  %a0 = arith.constant 4 : i32
  %a1 = arith.constant 10 : i32
  %r0 = call @irreducible(%a0, %a1) : (i32, i32) -> (i32)
  return %r0 : i32
}

// CHECK: irreducible_case6() => i32:1
func.func @irreducible_case6() -> (i32) attributes { exported } {
  %a0 = arith.constant 0 : i32
  %a1 = arith.constant 0 : i32
  %r0 = call @irreducible(%a0, %a1) : (i32, i32) -> (i32)
  return %r0 : i32
}

// CHECK: nested_search_case0() => i64:25769803783
func.func @nested_search_case0() -> (i64) attributes { exported } {
  %a0 = arith.constant 10 : i32
  %a1 = arith.constant 42 : i64
  %r0 = call @nested_search(%a0, %a1) : (i32, i64) -> (i64)
  return %r0 : i64
}

// CHECK: nested_search_case1() => i64:18446744073709551615
func.func @nested_search_case1() -> (i64) attributes { exported } {
  %a0 = arith.constant 10 : i32
  %a1 = arith.constant 97 : i64
  %r0 = call @nested_search(%a0, %a1) : (i32, i64) -> (i64)
  return %r0 : i64
}

// CHECK: nested_search_case2() => i64:18446744073709551615
func.func @nested_search_case2() -> (i64) attributes { exported } {
  %a0 = arith.constant 0 : i32
  %a1 = arith.constant 0 : i64
  %r0 = call @nested_search(%a0, %a1) : (i32, i64) -> (i64)
  return %r0 : i64
}

// CHECK: nested_search_case3() => i64:0
func.func @nested_search_case3() -> (i64) attributes { exported } {
  %a0 = arith.constant 5 : i32
  %a1 = arith.constant 0 : i64
  %r0 = call @nested_search(%a0, %a1) : (i32, i64) -> (i64)
  return %r0 : i64
}

// CHECK: nested_search_case4() => i64:47244640267
func.func @nested_search_case4() -> (i64) attributes { exported } {
  %a0 = arith.constant 12 : i32
  %a1 = arith.constant 121 : i64
  %r0 = call @nested_search(%a0, %a1) : (i32, i64) -> (i64)
  return %r0 : i64
}

// CHECK: nested_search_case5() => i64:18446744073709551615
func.func @nested_search_case5() -> (i64) attributes { exported } {
  %a0 = arith.constant 3 : i32
  %a1 = arith.constant -1 : i64
  %r0 = call @nested_search(%a0, %a1) : (i32, i64) -> (i64)
  return %r0 : i64
}

// CHECK: collatz_steps_case0() => i32:111
func.func @collatz_steps_case0() -> (i32) attributes { exported } {
  %a0 = arith.constant 27 : i64
  %r0 = call @collatz_steps(%a0) : (i64) -> (i32)
  return %r0 : i32
}

// CHECK: collatz_steps_case1() => i32:0
func.func @collatz_steps_case1() -> (i32) attributes { exported } {
  %a0 = arith.constant 1 : i64
  %r0 = call @collatz_steps(%a0) : (i64) -> (i32)
  return %r0 : i32
}

// CHECK: collatz_steps_case2() => i32:0
func.func @collatz_steps_case2() -> (i32) attributes { exported } {
  %a0 = arith.constant 0 : i64
  %r0 = call @collatz_steps(%a0) : (i64) -> (i32)
  return %r0 : i32
}

// CHECK: collatz_steps_case3() => i32:118
func.func @collatz_steps_case3() -> (i32) attributes { exported } {
  %a0 = arith.constant 97 : i64
  %r0 = call @collatz_steps(%a0) : (i64) -> (i32)
  return %r0 : i32
}

// CHECK: collatz_steps_case4() => i32:162
func.func @collatz_steps_case4() -> (i32) attributes { exported } {
  %a0 = arith.constant 1000000007 : i64
  %r0 = call @collatz_steps(%a0) : (i64) -> (i32)
  return %r0 : i32
}

// CHECK: do_while_flag_case0() => i32:0
func.func @do_while_flag_case0() -> (i32) attributes { exported } {
  %a0 = arith.constant 0 : i32
  %r0 = call @do_while_flag(%a0) : (i32) -> (i32)
  return %r0 : i32
}

// CHECK: do_while_flag_case1() => i32:0
func.func @do_while_flag_case1() -> (i32) attributes { exported } {
  %a0 = arith.constant 1 : i32
  %r0 = call @do_while_flag(%a0) : (i32) -> (i32)
  return %r0 : i32
}

// CHECK: do_while_flag_case2() => i32:3
func.func @do_while_flag_case2() -> (i32) attributes { exported } {
  %a0 = arith.constant 2 : i32
  %r0 = call @do_while_flag(%a0) : (i32) -> (i32)
  return %r0 : i32
}

// CHECK: do_while_flag_case3() => i32:15
func.func @do_while_flag_case3() -> (i32) attributes { exported } {
  %a0 = arith.constant 5 : i32
  %r0 = call @do_while_flag(%a0) : (i32) -> (i32)
  return %r0 : i32
}

// CHECK: do_while_flag_case4() => i32:55
func.func @do_while_flag_case4() -> (i32) attributes { exported } {
  %a0 = arith.constant 10 : i32
  %r0 = call @do_while_flag(%a0) : (i32) -> (i32)
  return %r0 : i32
}

// CHECK: duff_case0() => i32:1
func.func @duff_case0() -> (i32) attributes { exported } {
  %a0 = arith.constant 1 : i32
  %r0 = call @duff(%a0) : (i32) -> (i32)
  return %r0 : i32
}

// CHECK: duff_case1() => i32:2
func.func @duff_case1() -> (i32) attributes { exported } {
  %a0 = arith.constant 2 : i32
  %r0 = call @duff(%a0) : (i32) -> (i32)
  return %r0 : i32
}

// CHECK: duff_case2() => i32:3
func.func @duff_case2() -> (i32) attributes { exported } {
  %a0 = arith.constant 3 : i32
  %r0 = call @duff(%a0) : (i32) -> (i32)
  return %r0 : i32
}

// CHECK: duff_case3() => i32:4
func.func @duff_case3() -> (i32) attributes { exported } {
  %a0 = arith.constant 4 : i32
  %r0 = call @duff(%a0) : (i32) -> (i32)
  return %r0 : i32
}

// CHECK: duff_case4() => i32:5
func.func @duff_case4() -> (i32) attributes { exported } {
  %a0 = arith.constant 5 : i32
  %r0 = call @duff(%a0) : (i32) -> (i32)
  return %r0 : i32
}

// CHECK: duff_case5() => i32:8
func.func @duff_case5() -> (i32) attributes { exported } {
  %a0 = arith.constant 8 : i32
  %r0 = call @duff(%a0) : (i32) -> (i32)
  return %r0 : i32
}

// CHECK: duff_case6() => i32:11
func.func @duff_case6() -> (i32) attributes { exported } {
  %a0 = arith.constant 11 : i32
  %r0 = call @duff(%a0) : (i32) -> (i32)
  return %r0 : i32
}

// CHECK: duff_case7() => i32:17
func.func @duff_case7() -> (i32) attributes { exported } {
  %a0 = arith.constant 17 : i32
  %r0 = call @duff(%a0) : (i32) -> (i32)
  return %r0 : i32
}

// CHECK: float_newton_case0() => f64:1.414214
func.func @float_newton_case0() -> (f64) attributes { exported } {
  %a0 = arith.constant 2.000000e+00 : f64
  %a1 = arith.constant 20 : i32
  %r0 = call @float_newton(%a0, %a1) : (f64, i32) -> (f64)
  return %r0 : f64
}

// CHECK: float_newton_case1() => f64:3.023529
func.func @float_newton_case1() -> (f64) attributes { exported } {
  %a0 = arith.constant 9.000000e+00 : f64
  %a1 = arith.constant 3 : i32
  %r0 = call @float_newton(%a0, %a1) : (f64, i32) -> (f64)
  return %r0 : f64
}

// CHECK: float_newton_case2() => f64:nan
func.func @float_newton_case2() -> (f64) attributes { exported } {
  %a0 = arith.constant 0.000000e+00 : f64
  %a1 = arith.constant 5 : i32
  %r0 = call @float_newton(%a0, %a1) : (f64, i32) -> (f64)
  return %r0 : f64
}

// CHECK: float_newton_case3() => f64:nan
func.func @float_newton_case3() -> (f64) attributes { exported } {
  %a0 = arith.constant -1.000000e+00 : f64
  %a1 = arith.constant 5 : i32
  %r0 = call @float_newton(%a0, %a1) : (f64, i32) -> (f64)
  return %r0 : f64
}

// CHECK: float_newton_case4() => f64:nan
func.func @float_newton_case4() -> (f64) attributes { exported } {
  %a0 = arith.constant 0x7FF0000000000000 : f64
  %a1 = arith.constant 3 : i32
  %r0 = call @float_newton(%a0, %a1) : (f64, i32) -> (f64)
  return %r0 : f64
}

// CHECK: float_newton_case5() => f64:nan
func.func @float_newton_case5() -> (f64) attributes { exported } {
  %a0 = arith.constant 0x7FF8000000000000 : f64
  %a1 = arith.constant 3 : i32
  %r0 = call @float_newton(%a0, %a1) : (f64, i32) -> (f64)
  return %r0 : f64
}

// CHECK: float_newton_case6() => f64:8881784197001252789{{[0-9]+}}.000000
func.func @float_newton_case6() -> (f64) attributes { exported } {
  %a0 = arith.constant 1.000000e+300 : f64
  %a1 = arith.constant 50 : i32
  %r0 = call @float_newton(%a0, %a1) : (f64, i32) -> (f64)
  return %r0 : f64
}

// CHECK: gcd_case0() => i64:6
func.func @gcd_case0() -> (i64) attributes { exported } {
  %a0 = arith.constant 48 : i64
  %a1 = arith.constant 18 : i64
  %r0 = call @gcd(%a0, %a1) : (i64, i64) -> (i64)
  return %r0 : i64
}

// CHECK: gcd_case1() => i64:5
func.func @gcd_case1() -> (i64) attributes { exported } {
  %a0 = arith.constant 0 : i64
  %a1 = arith.constant 5 : i64
  %r0 = call @gcd(%a0, %a1) : (i64, i64) -> (i64)
  return %r0 : i64
}

// CHECK: gcd_case2() => i64:5
func.func @gcd_case2() -> (i64) attributes { exported } {
  %a0 = arith.constant 5 : i64
  %a1 = arith.constant 0 : i64
  %r0 = call @gcd(%a0, %a1) : (i64, i64) -> (i64)
  return %r0 : i64
}

// CHECK: gcd_case3() => i64:1
func.func @gcd_case3() -> (i64) attributes { exported } {
  %a0 = arith.constant 18446744073709551557 : i64
  %a1 = arith.constant 97 : i64
  %r0 = call @gcd(%a0, %a1) : (i64, i64) -> (i64)
  return %r0 : i64
}

// CHECK: gcd_case4() => i64:1
func.func @gcd_case4() -> (i64) attributes { exported } {
  %a0 = arith.constant 1000000007 : i64
  %a1 = arith.constant 998244353 : i64
  %r0 = call @gcd(%a0, %a1) : (i64, i64) -> (i64)
  return %r0 : i64
}

// CHECK: goto_into_loop_case0() => i32:55
func.func @goto_into_loop_case0() -> (i32) attributes { exported } {
  %a0 = arith.constant 5 : i32
  %a1 = arith.constant 0 : i32
  %r0 = call @goto_into_loop(%a0, %a1) : (i32, i32) -> (i32)
  return %r0 : i32
}

// CHECK: goto_into_loop_case1() => i32:45
func.func @goto_into_loop_case1() -> (i32) attributes { exported } {
  %a0 = arith.constant 5 : i32
  %a1 = arith.constant 1 : i32
  %r0 = call @goto_into_loop(%a0, %a1) : (i32, i32) -> (i32)
  return %r0 : i32
}

// CHECK: goto_into_loop_case2() => i32:1
func.func @goto_into_loop_case2() -> (i32) attributes { exported } {
  %a0 = arith.constant 1 : i32
  %a1 = arith.constant 1 : i32
  %r0 = call @goto_into_loop(%a0, %a1) : (i32, i32) -> (i32)
  return %r0 : i32
}

// CHECK: goto_into_loop_case3() => i32:11
func.func @goto_into_loop_case3() -> (i32) attributes { exported } {
  %a0 = arith.constant 0 : i32
  %a1 = arith.constant 0 : i32
  %r0 = call @goto_into_loop(%a0, %a1) : (i32, i32) -> (i32)
  return %r0 : i32
}

// CHECK: goto_into_loop_case4() => i32:23
func.func @goto_into_loop_case4() -> (i32) attributes { exported } {
  %a0 = arith.constant 3 : i32
  %a1 = arith.constant 7 : i32
  %r0 = call @goto_into_loop(%a0, %a1) : (i32, i32) -> (i32)
  return %r0 : i32
}

// CHECK: two_results_case0() => i64:5, i32:0
func.func @two_results_case0() -> (i64, i32) attributes { exported } {
  %a0 = arith.constant 0 : i32
  %a1 = arith.constant 5 : i64
  %r0, %r1 = call @two_results(%a0, %a1) : (i32, i64) -> (i64, i32)
  return %r0, %r1 : i64, i32
}

// CHECK: two_results_case1() => i64:12, i32:12
func.func @two_results_case1() -> (i64, i32) attributes { exported } {
  %a0 = arith.constant 7 : i32
  %a1 = arith.constant 5 : i64
  %r0, %r1 = call @two_results(%a0, %a1) : (i32, i64) -> (i64, i32)
  return %r0, %r1 : i64, i32
}

// CHECK: two_results_case2() => i64:18446744073709551615, i32:4294967295
func.func @two_results_case2() -> (i64, i32) attributes { exported } {
  %a0 = arith.constant -3 : i32
  %a1 = arith.constant 2 : i64
  %r0, %r1 = call @two_results(%a0, %a1) : (i32, i64) -> (i64, i32)
  return %r0, %r1 : i64, i32
}
