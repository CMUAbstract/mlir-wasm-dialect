// RUN: wasm-opt %s --wami-convert-all | FileCheck %s
// RUN: wasm-opt %s --wami-convert-func | FileCheck %s --check-prefix=SPLIT

// Integers narrower than their WebAssembly type are held zero-extended.

// CHECK-LABEL: wasmssa.func @wrap
// CHECK: %[[SUM:.*]] = wasmssa.add
// CHECK: %[[MASK:.*]] = wasmssa.const 255 : i32
// CHECK: %[[RESULT:.*]] = wasmssa.and %[[SUM]] %[[MASK]] : i32
// CHECK: wasmssa.return %[[RESULT]]
func.func @wrap(%a: i8, %b: i8) -> i8 {
  %0 = arith.addi %a, %b : i8
  return %0 : i8
}

// CHECK-LABEL: wasmssa.func @wrap_i40
// CHECK: wasmssa.mul
// CHECK: wasmssa.const 1099511627775 : i64
// CHECK: wasmssa.and
func.func @wrap_i40(%a: i40, %b: i40) -> i40 {
  %0 = arith.muli %a, %b : i40
  return %0 : i40
}

// CHECK-LABEL: wasmssa.func @unsigned_operations
// CHECK-NOT: wasmssa.{{and|shl}}
// CHECK: wasmssa.div_ui
// CHECK-NEXT: wasmssa.shr_u
// CHECK-NEXT: wasmssa.lt_ui
// CHECK-NEXT: wami.select
// CHECK-NEXT: wasmssa.convert_u
// CHECK-NOT: wasmssa.{{and|shl}}
func.func @unsigned_operations(%a: i8, %b: i8) -> f32 {
  %0 = arith.divui %a, %b : i8
  %1 = arith.shrui %0, %b : i8
  %2 = arith.minui %1, %b : i8
  %3 = arith.uitofp %2 : i8 to f32
  return %3 : f32
}

// CHECK-LABEL: wasmssa.func @signed_compare
// CHECK-DAG: %[[A:.*]] = wasmssa.local_get %arg0
// CHECK-DAG: %[[B:.*]] = wasmssa.local_get %arg1
// CHECK: %[[C24:.*]] = wasmssa.const 24 : i32
// CHECK: %[[SHL_A:.*]] = wasmssa.shl %[[A]] by %[[C24]] bits
// CHECK: %[[SEXT_A:.*]] = wasmssa.shr_s %[[SHL_A]] by %[[C24]] bits
// CHECK: %[[SHL_B:.*]] = wasmssa.shl %[[B]]
// CHECK: %[[SEXT_B:.*]] = wasmssa.shr_s %[[SHL_B]]
// CHECK: wasmssa.lt_si %[[SEXT_A]] %[[SEXT_B]]
func.func @signed_compare(%a: i8, %b: i8) -> i1 {
  %0 = arith.cmpi slt, %a, %b : i8
  return %0 : i1
}

// The shift amount is unsigned.
// CHECK-LABEL: wasmssa.func @signed_shift
// CHECK: %[[AMOUNT:.*]] = wasmssa.local_get %arg1
// CHECK: wasmssa.shr_s
// CHECK: %[[SHIFTED:.*]] = wasmssa.shr_s %{{.*}} by %[[AMOUNT]] bits
// CHECK: wasmssa.and %[[SHIFTED]]
func.func @signed_shift(%a: i16, %b: i16) -> i16 {
  %0 = arith.shrsi %a, %b : i16
  return %0 : i16
}

// CHECK-LABEL: wasmssa.func @signed_max
// CHECK: wasmssa.shr_s
// CHECK: wasmssa.shr_s
// CHECK: wasmssa.gt_si
// CHECK-NEXT: wami.select
func.func @signed_max(%a: i8, %b: i8) -> i8 {
  %0 = arith.maxsi %a, %b : i8
  return %0 : i8
}

// CHECK-LABEL: wasmssa.func @signed_casts
// CHECK: wasmssa.const 31 : i32
// CHECK: wasmssa.shr_s
// CHECK: wasmssa.convert_s
// CHECK: wami.trunc_s
// CHECK: wasmssa.const 65535 : i32
// CHECK: wasmssa.and
func.func @signed_casts(%a: i1) -> i16 {
  %0 = arith.sitofp %a : i1 to f32
  %1 = arith.fptosi %0 : f32 to i16
  return %1 : i16
}

// CHECK-LABEL: wasmssa.func @sign_extend_to_i40
// CHECK: wasmssa.shr_s
// CHECK: wasmssa.extend_i32_s
// CHECK: wasmssa.const 1099511627775 : i64
// CHECK: wasmssa.and
func.func @sign_extend_to_i40(%a: i8) -> i40 {
  %0 = arith.extsi %a : i8 to i40
  return %0 : i40
}

// CHECK-LABEL: wasmssa.func @truncate
// CHECK: wasmssa.wrap
// CHECK: wasmssa.const 1 : i32
// CHECK: wasmssa.and
func.func @truncate(%a: i64) -> i1 {
  %0 = arith.trunci %a : i64 to i1
  return %0 : i1
}

// CHECK-LABEL: wasmssa.func @masked_value_fits
// CHECK: wasmssa.and
// CHECK-NEXT: wasmssa.return
func.func @masked_value_fits(%a: i32) -> i32 {
  %c3 = arith.constant 3 : i32
  %0 = arith.andi %a, %c3 : i32
  %1 = arith.trunci %0 : i32 to i8
  %2 = arith.extsi %1 : i8 to i32
  return %2 : i32
}

// A mask or constant that includes the sign bit does not avoid the extension.
// CHECK-LABEL: wasmssa.func @masked_value_with_sign_bit
// CHECK: %[[MASK:.*]] = wasmssa.const 255 : i32
// CHECK: %[[MASKED:.*]] = wasmssa.and %{{.*}} %[[MASK]] : i32
// CHECK: %[[C24:.*]] = wasmssa.const 24 : i32
// CHECK: %[[SHL:.*]] = wasmssa.shl %[[MASKED]] by %[[C24]] bits
// CHECK: %[[SEXT:.*]] = wasmssa.shr_s %[[SHL]] by %[[C24]] bits
// CHECK: wasmssa.return %[[SEXT]]
func.func @masked_value_with_sign_bit(%a: i32) -> i32 {
  %0 = arith.trunci %a : i32 to i8
  %1 = arith.extsi %0 : i8 to i32
  return %1 : i32
}

// CHECK-LABEL: wasmssa.func @compare_with_negative_constant
// CHECK: %[[C254:.*]] = wasmssa.const 254 : i32
// CHECK: %[[SHL:.*]] = wasmssa.shl %[[C254]]
// CHECK: %[[SEXT:.*]] = wasmssa.shr_s %[[SHL]]
// CHECK: wasmssa.lt_si %{{.*}} %[[SEXT]]
func.func @compare_with_negative_constant(%a: i8) -> i1 {
  %c = arith.constant -2 : i8
  %0 = arith.cmpi slt, %a, %c : i8
  return %0 : i1
}

// CHECK-LABEL: wasmssa.func @negative_constant
// CHECK: wasmssa.const 254 : i32
// SPLIT-LABEL: wasmssa.func @negative_constant
// SPLIT: arith.constant 254 : i32
func.func @negative_constant() -> i8 {
  %0 = arith.constant -2 : i8
  return %0 : i8
}

// The loop compares sign-extended values, the body reads a zero-extended one.
// CHECK-LABEL: wasmssa.func @signed_loop
// CHECK: wasmssa.shr_s
// CHECK: wasmssa.shr_s
// CHECK: wasmssa.lt_si
// CHECK: wasmssa.loop
// CHECK: ^bb0(%[[IV:.*]]: i32,
// CHECK: %[[MASK:.*]] = wasmssa.const 255 : i32
// CHECK: wasmssa.and %[[IV]] %[[MASK]] : i32
// CHECK: wasmssa.add %[[IV]]
func.func @signed_loop(%lb: i8, %ub: i8, %step: i8) -> i32 {
  %zero = arith.constant 0 : i32
  %sum = scf.for %i = %lb to %ub step %step iter_args(%acc = %zero) -> (i32) : i8 {
    %i32 = arith.extui %i : i8 to i32
    %next = arith.addi %acc, %i32 : i32
    scf.yield %next : i32
  }
  return %sum : i32
}

// CHECK-LABEL: wasmssa.func @full_width
// CHECK: wasmssa.add
// CHECK-NEXT: wasmssa.shr_s
// CHECK-NEXT: wasmssa.lt_si
// CHECK-NEXT: wami.select
// CHECK-NEXT: wasmssa.extend_i32_s
// CHECK-NEXT: wasmssa.return
func.func @full_width(%a: i32, %b: i32) -> i64 {
  %0 = arith.addi %a, %b : i32
  %1 = arith.shrsi %0, %b : i32
  %2 = arith.minsi %1, %b : i32
  %3 = arith.extsi %2 : i32 to i64
  return %3 : i64
}
