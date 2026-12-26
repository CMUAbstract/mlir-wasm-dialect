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
