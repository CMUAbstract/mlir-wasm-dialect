// RUN: wasm-opt %s --split-input-file --lower-setjmp | FileCheck %s
// RUN: wasm-opt %s --split-input-file --pass-pipeline='builtin.module(lower-setjmp, lift-cf-to-scf, canonicalize)' | FileCheck %s --check-prefix=LIFT

// LIFT-NOT: cf.{{.*}}br

func.func private @setjmp(i32) -> i32
func.func private @work(i32)

// The wrapper owns the frame and repeats the body until it returns.

// CHECK-DAG:     wami.tag @__c_longjmp external : (i32) -> ()
// CHECK-DAG:     func.func private @__wasm_setjmp(i32, i32, i32)
// CHECK-DAG:     func.func private @__wasm_setjmp_test(i32, i32) -> i32
// CHECK-DAG:     func.func private @__wasm_longjmp(i32, i32)
// CHECK-NOT:     @setjmp(

// CHECK-LABEL: func.func @variable_across_setjmp(
// CHECK-SAME:      %[[BUF:.*]]: i32, %[[X:.*]]: i32) -> i32
// CHECK:         %[[FRAME:.*]] = wami.alloca size 16 align 8 : i32
// CHECK:         %[[SP:.*]] = wami.stack_save : i32
// CHECK:         %[[START:.*]] = arith.constant 0 : i32
// CHECK:         cf.br ^[[INVOKE:.*]](%[[START]], %[[START]] : i32, i32)
// CHECK:       ^[[INVOKE]](%[[LABEL:.*]]: i32, %[[VALUE:.*]]: i32):
// CHECK:         %[[TRY:.*]]:2 = wami.try -> i32, i32 {
// CHECK:           %[[RESULT:.*]] = func.call @variable_across_setjmp.setjmp(%[[BUF]], %[[X]], %[[FRAME]], %[[LABEL]], %[[VALUE]])
// CHECK:           wami.try.yield %[[RESULT]], %{{.*}} : i32, i32
// CHECK:         } catch @__c_longjmp {
// CHECK:         ^{{.*}}(%[[THROWN:.*]]: i32):
// CHECK:           wami.try.yield %{{.*}}, %[[THROWN]] : i32, i32
// CHECK:         arith.cmpi eq, %[[TRY]]#1
// CHECK:         cf.cond_br %{{.*}}, ^[[RETURNED:.*]], ^[[CAUGHT:.*]]
// CHECK:       ^[[RETURNED]]:
// CHECK:         return %[[TRY]]#0 : i32
// CHECK:       ^[[CAUGHT]]:
// CHECK:         %[[ENV:.*]] = wami.load %[[TRY]]#1 : i32
// CHECK:         %[[GIVEN:.*]] = wami.load %{{.*}} : i32
// CHECK:         %[[FOUND:.*]] = call @__wasm_setjmp_test(%[[ENV]], %[[FRAME]])
// CHECK:         cf.cond_br %{{.*}}, ^[[FOREIGN:.*]], ^[[RESUME:.*]]
// CHECK:       ^[[RESUME]]:
// CHECK:         wami.stack_restore %[[SP]]
// CHECK:         cf.br ^[[INVOKE]](%[[FOUND]], %[[GIVEN]] : i32, i32)
// CHECK:       ^[[FOREIGN]]:
// CHECK:         call @__wasm_longjmp(%[[ENV]], %[[GIVEN]])
// CHECK:         ub.unreachable

// Slots live in the frame and the setjmp calls are entry points.

// CHECK-LABEL: func.func private @variable_across_setjmp.setjmp(
// CHECK-SAME:      %[[BUF:.*]]: i32, %[[X:.*]]: i32, %[[FRAME:.*]]: i32, %[[LABEL:.*]]: i32, %[[VALUE:.*]]: i32) -> i32
// CHECK-NOT:     wami.alloca
// CHECK:         arith.addi %[[FRAME]]
// CHECK:         arith.addi %[[FRAME]]
// CHECK:         cf.switch %[[LABEL]] : i32, [
// CHECK-NEXT:      default: ^[[BEGIN:[^,]*]],
// CHECK-NEXT:      1: ^[[SECOND:.*]]
// CHECK:       ^[[BEGIN]]:
// CHECK:         %[[ONE:.*]] = arith.constant 1 : i32
// CHECK:         call @__wasm_setjmp(%[[BUF]], %[[ONE]], %[[FRAME]])
// CHECK:         cf.br ^[[CONT:.*]](%{{.*}} : i32)
// CHECK:       ^[[SECOND]]:
// CHECK:         cf.br ^[[CONT]](%[[VALUE]] : i32)
// CHECK:       ^[[CONT]](%[[RETURNED:.*]]: i32):
// CHECK:         arith.addi %[[RETURNED]]
func.func @variable_across_setjmp(%buf: i32, %x: i32) -> i32 {
  %a = wami.alloca size 1 align 1 : i32
  %b = wami.alloca size 8 align 8 : i32
  wami.store %b, %x : i32
  wami.store %a, %x to i8 : i32
  %returned = call @setjmp(%buf) : (i32) -> i32
  call @work(%b) : (i32) -> ()
  %y = wami.load %b : i32
  %sum = arith.addi %returned, %y : i32
  return %sum : i32
}

// -----

// Values defined before setjmp and used after it go through the frame, with
// constants recreated instead.

func.func private @setjmp(i32) -> i32
func.func private @work(i32) -> i32

// CHECK-LABEL: func.func @live_values(
// CHECK:         wami.alloca size 16 align 8 : i32
// CHECK-LABEL: func.func private @live_values.setjmp(
// CHECK-SAME:      %[[FRAME:[^,]*]]: i32, %{{[^,]*}}: i32, %{{[^,]*}}: i32) -> i32
// CHECK:         %[[Y:.*]] = call @work
// CHECK:         wami.store %{{.*}}, %[[Y]] : i32
// CHECK:         %[[FLAG:.*]] = arith.cmpi
// CHECK:         %[[BYTE:.*]] = arith.extui %[[FLAG]] : i1 to i8
// CHECK:         wami.scalar_store %{{.*}}, %[[BYTE]] : i8
// CHECK:         call @__wasm_setjmp(
// CHECK:       ^{{.*}}(%[[RETURNED:.*]]: i32):
// CHECK:         %[[TWO:.*]] = arith.constant 2.000000e+00 : f64
// CHECK:         arith.mulf %{{.*}}, %[[TWO]]
// CHECK:         %[[LOADED:.*]] = wami.scalar_load %{{.*}} : i8
// CHECK:         %[[AGAIN:.*]] = arith.trunci %[[LOADED]] : i8 to i1
// CHECK:         arith.select %[[AGAIN]]
func.func @live_values(%buf: i32, %x: i32) -> i32 {
  %unused_address = wami.func_address @setjmp : i32
  %two = arith.constant 2.0 : f64
  %y = call @work(%x) : (i32) -> i32
  %flag = arith.cmpi slt, %y, %x : i32
  %f = arith.sitofp %y : i32 to f64
  %returned = call @setjmp(%buf) : (i32) -> i32
  %g = arith.mulf %f, %two : f64
  %z = arith.fptosi %g : f64 to i32
  %sum = arith.addi %z, %y : i32
  %result = arith.select %flag, %sum, %returned : i32
  return %result : i32
}

// -----

// Two calls in a loop, and variable length arrays that outlive the jump.

func.func private @setjmp(i32) -> i32

// CHECK-LABEL: func.func @loop_and_dynamic(
// CHECK-NOT:     return %
// CHECK:         return
// CHECK-LABEL: func.func private @loop_and_dynamic.setjmp(
// CHECK:         cf.switch
// CHECK:           default: ^{{[^,]*}},
// CHECK-NEXT:      1: ^[[FIRST:[^,]*]],
// CHECK-NEXT:      2: ^[[SECOND:.*]]
// CHECK:         %[[SP:.*]] = wami.stack_save
// CHECK:         wami.store %{{.*}}, %[[SP]] : i32
// CHECK:         call @__wasm_setjmp(
// CHECK:       ^[[FIRST]]:
// CHECK:         %[[SAVED:.*]] = wami.load
// CHECK:         wami.stack_restore %[[SAVED]]
// CHECK:       ^[[SECOND]]:
// CHECK:         wami.stack_restore
func.func @loop_and_dynamic(%buf: i32, %n: i32) {
  %vla = wami.dynamic_alloca %n align 16 : i32
  cf.br ^loop
^loop:
  %first = call @setjmp(%buf) : (i32) -> i32
  wami.store %vla, %first : i32
  %second = call @setjmp(%vla) : (i32) -> i32
  %zero = arith.constant 0 : i32
  %again = arith.cmpi ne, %second, %zero : i32
  cf.cond_br %again, ^loop, ^exit
^exit:
  return
}

// -----

// longjmp needs no frame; every use of it follows the renaming.

// CHECK-NOT:   @longjmp
// CHECK:       func.func private @__wasm_longjmp(i32, i32)
// CHECK-NOT:   @longjmp
// CHECK-LABEL: func.func @jump(
// CHECK:         wami.func_address @__wasm_longjmp
// CHECK:         call @__wasm_longjmp(
func.func private @longjmp(i32, i32)
func.func @jump(%buf: i32, %value: i32) -> i32 {
  %address = wami.func_address @longjmp : i32
  call @longjmp(%buf, %value) : (i32, i32) -> ()
  return %address : i32
}

// -----

// Functions the program defines itself are ordinary functions.

// CHECK-LABEL: func.func @setjmp(
// CHECK-LABEL: func.func @longjmp(
// CHECK-LABEL: func.func @uses_own_functions(
// CHECK:         call @setjmp(
// CHECK:         call @longjmp(
func.func @setjmp(%buf: i32) -> i32 {
  return %buf : i32
}
func.func @longjmp(%buf: i32, %value: i32) {
  return
}
func.func @uses_own_functions(%buf: i32) {
  %0 = call @setjmp(%buf) : (i32) -> i32
  call @longjmp(%buf, %0) : (i32, i32) -> ()
  return
}
