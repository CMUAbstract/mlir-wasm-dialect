// RUN: wasm-opt %s --allow-unregistered-dialect --erase-unreachable-blocks | FileCheck %s
// RUN: wasm-opt %s --allow-unregistered-dialect --pass-pipeline='builtin.module(erase-unreachable-blocks, lift-cf-to-scf)' | FileCheck %s --check-prefix=LIFT

// LIFT-NOT: cf.{{.*}}br
// LIFT-NOT: ^

func.func private @abort()
func.func private @side(i32) -> i32

// CHECK-LABEL: func.func @code_after_return(
// CHECK:         return
// CHECK-NOT:     ^
// CHECK-NOT:     call @side
// CHECK:       }
func.func @code_after_return(%x: i32) -> i32 {
  %retval = wami.alloca size 4 align 4 : i32
  wami.store %retval, %x : i32
  %0 = wami.load %retval : i32
  return %0 : i32
^dead:
  %1 = call @side(%x) : (i32) -> i32
  wami.store %retval, %1 : i32
  %2 = wami.load %retval : i32
  return %2 : i32
}

// CHECK-LABEL: func.func @code_after_noreturn_call(
// CHECK:         call @abort()
// CHECK-NEXT:    ub.unreachable
// CHECK-NEXT:  }
func.func @code_after_noreturn_call(%x: i32) -> i32 {
  call @abort() : () -> ()
  ub.unreachable
^dead:
  %0 = call @side(%x) : (i32) -> i32
  cf.br ^dead_tail
^dead_tail:
  return %0 : i32
}

// CHECK-LABEL: func.func @unused_label_and_dead_cycle(
// CHECK:         cf.cond_br %{{.*}}, ^[[A:.*]], ^[[B:.*]]
// CHECK:       ^[[A]]:
// CHECK-NEXT:    return %{{.*}} : i32
// CHECK:       ^[[B]]:
// CHECK-NEXT:    return %{{.*}} : i32
// CHECK-NEXT:  }
func.func @unused_label_and_dead_cycle(%x: i32) -> i32 {
  %zero = arith.constant 0 : i32
  %c = arith.cmpi ne, %x, %zero : i32
  cf.cond_br %c, ^a, ^b
^a:
  return %x : i32
^b:
  return %zero : i32
^unused_label:
  %0 = call @side(%x) : (i32) -> i32
  cf.br ^dead_loop
^dead_loop:
  %1 = call @side(%0) : (i32) -> i32
  %again = arith.cmpi ne, %1, %zero : i32
  cf.cond_br %again, ^dead_loop, ^a
}

// CHECK-LABEL: func.func @nested_region(
// CHECK:         scf.execute_region
// CHECK-NEXT:      scf.yield
// CHECK-NEXT:    }
func.func @nested_region(%x: i32) -> i32 {
  %r = scf.execute_region -> i32 {
    scf.yield %x : i32
  ^dead:
    %0 = func.call @side(%x) : (i32) -> i32
    scf.yield %0 : i32
  }
  return %r : i32
}
