// RUN: wasm-opt %s --convert-to-wasmstack --verify-wasmstack | FileCheck %s

// A multi-use value is the right operand of a subtraction whose left operand
// is pushed on demand. Leaving the multi-use value on the stack at its
// definition would put it below the left operand and compute `%v - 100`.

// CHECK-LABEL: wasmstack.func @multi_use_rhs
// CHECK:         wasmstack.i32.load
// CHECK-NEXT:    wasmstack.local.set [[V:[0-9]+]] : i32
// CHECK-NEXT:    wasmstack.i32.const 100
// CHECK-NEXT:    wasmstack.local.get [[V]] : i32
// CHECK-NEXT:    wasmstack.sub : i32
wasmssa.func @multi_use_rhs(%p_ref: !wasmssa<local ref to i32>) -> i32 {
  %p = wasmssa.local_get %p_ref : ref to i32
  %v = wami.load %p : i32
  %c = wasmssa.const 100 : i32
  %a = wasmssa.sub %c %v : i32
  wami.store %p, %a : i32
  %b = wasmssa.shl %v by %a bits : i32
  wasmssa.return %b : i32
}

// A read of a local that is written later must stay before the write, and
// must not be repeated at its uses.

// CHECK-LABEL: wasmstack.func @read_of_written_local
// CHECK:         wasmstack.local.get 0 : i32
// CHECK-NEXT:    wasmstack.local.set [[OLD:[0-9]+]] : i32
// CHECK:         wasmstack.i32.const 9
// CHECK:         wasmstack.local.set 0 : i32
// CHECK-NEXT:    wasmstack.local.get [[OLD]] : i32
// CHECK-NEXT:    wasmstack.return
wasmssa.func @read_of_written_local(%x_ref: !wasmssa<local ref to i32>) -> i32 {
  %old = wasmssa.local_get %x_ref : ref to i32
  %nine = wasmssa.const 9 : i32
  wasmssa.local_set %x_ref : ref to i32 to %nine : i32
  wasmssa.return %old : i32
}

// A constant that follows an operand read from a local is pushed after that
// read. Repeating it does not change that: a clone left on the stack ahead of
// the call would end up below the first argument.

// CHECK-LABEL: wasmstack.func @repeated_constant_after_local_operand
// CHECK:         wasmstack.i32.const 1
// CHECK-NEXT:    wasmstack.local.set [[ONE:[0-9]+]] : i32
// CHECK:         wasmstack.i32.store
// CHECK-NEXT:    wasmstack.local.get [[Q:[0-9]+]] : i32
// CHECK-NEXT:    wasmstack.local.get [[ONE]] : i32
// CHECK-NEXT:    wasmstack.local.get [[ONE]] : i32
// CHECK-NEXT:    wasmstack.local.get [[ONE]] : i32
// CHECK-NEXT:    wasmstack.call @take4
wasmssa.import_func "take4" from "env" as @take4 : (i32, i32, i32, i32) -> i32
wasmssa.func @repeated_constant_after_local_operand(%p_ref: !wasmssa<local ref to i32>) -> i32 {
  %p = wasmssa.local_get %p_ref : ref to i32
  %one = wasmssa.const 1 : i32
  %zero = wasmssa.const 0 : i32
  %q = wami.load %p : i32
  wami.store %q, %zero : i32
  %r = wasmssa.call @take4(%q, %one, %one, %one) : (i32, i32, i32, i32) -> i32
  wasmssa.return %r : i32
}

// An indirect call reads every operand from a local because the callee, its
// first operand, is pushed last. The uses of a repeated constant argument share
// one local that is written before the call.

// CHECK-LABEL: wasmstack.func @indirect_call_with_constant_arguments
// CHECK:         wasmstack.i32.const 7
// CHECK-NEXT:    wasmstack.local.set [[SEVEN:[0-9]+]] : i32
// CHECK:         wasmstack.local.get [[SEVEN]] : i32
// CHECK-NEXT:    wasmstack.local.get [[SEVEN]] : i32
// CHECK-NEXT:    wasmstack.local.get [[CALLEE:[0-9]+]] : i32
// CHECK-NEXT:    wasmstack.call_indirect
wasmssa.func @indirect_call_with_constant_arguments(%f_ref: !wasmssa<local ref to i32>) -> i32 {
  %f = wasmssa.local_get %f_ref : ref to i32
  %callee = wami.load %f : i32
  %seven = wasmssa.const 7 : i32
  %r = wami.call_indirect %callee(%callee, %seven, %seven) : (i32, i32, i32) -> i32
  wasmssa.return %r : i32
}
