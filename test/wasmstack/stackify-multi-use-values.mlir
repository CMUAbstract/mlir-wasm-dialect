// RUN: wasm-opt %s --convert-to-wasmstack --verify-wasmstack | FileCheck %s

// A multi-use constant that one user reads from a local is defined before that
// user, although a later user consumes a copy of it from the stack.
// CHECK-LABEL: wasmstack.func @constant_read_from_local
// CHECK: wasmstack.i32.const 3
// CHECK-NEXT: wasmstack.local.set [[K:[0-9]+]] : i32
// CHECK: wasmstack.local.get [[K]] : i32
// CHECK-NEXT: wasmstack.sub : i32
// CHECK-NEXT: wasmstack.i32.const 3
// CHECK-NEXT: wasmstack.div_s : i32
// CHECK-NOT: wasmstack.local.set [[K]]
// CHECK: wasmstack.return
wasmssa.func @constant_read_from_local(%p: !wasmssa<local ref to i32>) -> i32 {
  %c3 = wasmssa.const 3 : i32
  %a = wasmssa.local_get %p : ref to i32
  %x = wasmssa.mul %a %a : i32
  %y = wasmssa.sub %x %c3 : i32
  %q = wasmssa.div_si %y %c3 : i32
  %r = wasmssa.sub %x %q : i32
  wasmssa.return %r : i32
}

wasmssa.func @callee(%a: !wasmssa<local ref to i32>, %b: !wasmssa<local ref to i32>, %c: !wasmssa<local ref to i32>) -> i32 {
  %0 = wasmssa.local_get %a : ref to i32
  wasmssa.return %0 : i32
}

// A repeated constant is not pushed below an earlier operand that is read from
// a local.
// CHECK-LABEL: wasmstack.func @repeated_constant_after_local
// CHECK: wasmstack.i32.const 7
// CHECK-NEXT: wasmstack.local.set [[C7:[0-9]+]] : i32
// CHECK: wasmstack.local.tee [[X:[0-9]+]] : i32
// CHECK: wasmstack.local.get [[X]] : i32
// CHECK-NEXT: wasmstack.local.get [[C7]] : i32
// CHECK-NEXT: wasmstack.local.get [[C7]] : i32
// CHECK-NEXT: wasmstack.call @callee
wasmssa.func @repeated_constant_after_local(%p: !wasmssa<local ref to i32>) -> i32 {
  %c7 = wasmssa.const 7 : i32
  %a = wasmssa.local_get %p : ref to i32
  %x = wasmssa.mul %a %a : i32
  %y = wasmssa.add %x %a : i32
  %r = wasmssa.call @callee(%x, %c7, %c7) : (i32, i32, i32) -> i32
  %s = wasmssa.add %r %y : i32
  wasmssa.return %s : i32
}

// A multi-use value cannot be teed for a user that pushes another operand
// first.
// CHECK-LABEL: wasmstack.func @used_as_second_operand
// CHECK: wasmstack.local.get 0 : i32
// CHECK-NEXT: wasmstack.local.set [[X:[0-9]+]] : i32
// CHECK-NEXT: wasmstack.i32.const 5
// CHECK-NEXT: wasmstack.local.get [[X]] : i32
// CHECK-NEXT: wasmstack.sub : i32
// CHECK-NEXT: wasmstack.local.get [[X]] : i32
// CHECK-NEXT: wasmstack.xor : i32
wasmssa.func @used_as_second_operand(%p: !wasmssa<local ref to i32>) -> i32 {
  %x = wasmssa.local_get %p : ref to i32
  %c5 = wasmssa.const 5 : i32
  %y = wasmssa.sub %c5 %x : i32
  %z = wasmssa.xor %y %x : i32
  wasmssa.local_set %p : ref to i32 to %z : i32
  %r = wasmssa.local_get %p : ref to i32
  wasmssa.return %r : i32
}

// CHECK-LABEL: wasmstack.func @loaded_value_used_as_second_operand
// CHECK: wasmstack.i32.load
// CHECK-NEXT: wasmstack.local.set [[X:[0-9]+]] : i32
// CHECK-NEXT: wasmstack.i32.const 5
// CHECK-NEXT: wasmstack.local.get [[X]] : i32
// CHECK-NEXT: wasmstack.sub : i32
wasmssa.func @loaded_value_used_as_second_operand(%p: !wasmssa<local ref to i32>) -> i32 {
  %a = wasmssa.local_get %p : ref to i32
  %x = wami.load %a : i32
  %c5 = wasmssa.const 5 : i32
  %y = wasmssa.sub %c5 %x : i32
  %z = wasmssa.xor %y %x : i32
  wasmssa.return %z : i32
}

// Only one of two values can stay on the stack when the first one pushed is
// also consumed first.
// CHECK-LABEL: wasmstack.func @crossing_first_uses
// CHECK: wasmstack.local.get 0 : i32
// CHECK-NEXT: wasmstack.local.tee [[A:[0-9]+]] : i32
// CHECK-NEXT: wasmstack.local.get 1 : i32
// CHECK-NEXT: wasmstack.local.set [[B:[0-9]+]] : i32
// CHECK-NEXT: wasmstack.i32.load
// CHECK-NEXT: wasmstack.local.get [[B]] : i32
// CHECK-NEXT: wasmstack.i32.load
// CHECK-NEXT: wasmstack.sub : i32
wasmssa.func @crossing_first_uses(%p: !wasmssa<local ref to i32>, %q: !wasmssa<local ref to i32>) -> i32 {
  %a = wasmssa.local_get %p : ref to i32
  %b = wasmssa.local_get %q : ref to i32
  %x = wami.load %a : i32
  %y = wami.load %b : i32
  %d = wasmssa.sub %x %y : i32
  %x2 = wasmssa.eqz %a : i32 -> i32
  %y2 = wasmssa.eqz %b : i32 -> i32
  %e = wasmssa.sub %x2 %y2 : i32
  %r = wasmssa.sub %d %e : i32
  wasmssa.local_set %p : ref to i32 to %r : i32
  wasmssa.local_set %q : ref to i32 to %r : i32
  wasmssa.return %r : i32
}
