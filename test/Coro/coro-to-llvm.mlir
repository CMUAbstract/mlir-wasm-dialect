// RUN: wasm-opt %s --coro-verify-intrinsics --coro-normalize | mlir-opt --lower-affine --convert-scf-to-cf --convert-arith-to-llvm="index-bitwidth=32" --convert-func-to-llvm="index-bitwidth=32" --convert-cf-to-llvm="index-bitwidth=32" --convert-to-llvm --reconcile-unrealized-casts | wasm-opt --coro-to-llvm | FileCheck %s

module {
  func.func private @coro.spawn.generator() -> i64
  func.func private @coro.resume.generator(%h: i64, %x: i32)
      -> (i64, i1, i32)
  func.func private @coro.is_done.generator(%h: i64) -> i1
  func.func private @coro.cancel.generator(%h: i64)
  func.func private @coro.yield.generator(%x: i32) -> i32

  // CHECK-LABEL: llvm.func @coro.rt.llvm.spawn.generator
  // CHECK: llvm.mlir.constant(4984994536977733407 : i64)
  // CHECK-LABEL: llvm.func @coro.rt.llvm.resume.generator
  // CHECK: %[[IS_NULL:.*]] = llvm.icmp "eq"
  // CHECK: %[[ADDRESS_MAX:.*]] = llvm.mlir.constant(4294967295 : i64)
  // CHECK-NEXT: %[[BEYOND:.*]] = llvm.icmp "ugt" %{{.*}}, %[[ADDRESS_MAX]]
  // CHECK-NEXT: %[[POINTS_NOWHERE:.*]] = llvm.or %[[IS_NULL]], %[[BEYOND]]
  // CHECK-NEXT: llvm.cond_br %[[POINTS_NOWHERE]], ^[[TRAP:bb[0-9]+]], ^[[CHECK_MAGIC:bb[0-9]+]]
  // CHECK: ^[[TRAP]]:
  // CHECK-NEXT: llvm.call @llvm.trap
  // CHECK: ^[[CHECK_MAGIC]]:
  // CHECK: llvm.cond_br %{{.*}}, ^[[CHECK_RESUMABLE:bb[0-9]+]], ^[[TRAP]]
  // CHECK-NEXT: ^[[CHECK_RESUMABLE]]:
  // CHECK-NEXT: %[[DONE_PTR:.*]] = llvm.getelementptr %{{.*}}[0, 1]
  // CHECK-NEXT: %[[FINISHED:.*]] = llvm.load %[[DONE_PTR]]
  // CHECK-NEXT: %[[RUNNING_PTR:.*]] = llvm.getelementptr %{{.*}}[0, 2]
  // CHECK-NEXT: %[[RUNNING:.*]] = llvm.load %[[RUNNING_PTR]]
  // CHECK-NEXT: %[[NOT_RESUMABLE:.*]] = llvm.or %[[FINISHED]], %[[RUNNING]]
  // CHECK-NEXT: llvm.cond_br %[[NOT_RESUMABLE]], ^[[TRAP]],
  // CHECK-LABEL: llvm.func @coro.rt.llvm.is_done.generator
  // CHECK-LABEL: llvm.func @coro.rt.llvm.cancel.generator
  // CHECK: %[[CANCEL_RUNNING_PTR:.*]] = llvm.getelementptr %{{.*}}[0, 2]
  // CHECK-NEXT: %[[CANCEL_RUNNING:.*]] = llvm.load %[[CANCEL_RUNNING_PTR]]
  // CHECK-NEXT: llvm.cond_br %[[CANCEL_RUNNING]], ^{{bb[0-9]+}}, ^{{bb[0-9]+}}
  // CHECK: %[[FRAME:.*]] = llvm.load %{{.*}} : !llvm.ptr -> !llvm.ptr
  // CHECK-NEXT: %[[NEVER_STARTED:.*]] = llvm.icmp "eq" %[[FRAME]]
  // CHECK-NEXT: llvm.cond_br %[[NEVER_STARTED]], ^[[CANCELED:bb[0-9]+]], ^[[DESTROY:bb[0-9]+]]
  // CHECK: ^[[CANCELED]]:
  // CHECK: %[[TRUE:.*]] = llvm.mlir.constant(true) : i1
  // CHECK-NEXT: %[[DONE:.*]] = llvm.getelementptr %{{.*}}[0, 1]
  // CHECK-NEXT: llvm.store %[[TRUE]], %[[DONE]]
  // CHECK-NEXT: llvm.call @coro.rt.llvm.free
  // CHECK: ^[[DESTROY]]:
  // CHECK-NEXT: llvm.call @llvm.coro.destroy
  // CHECK-LABEL: llvm.func @coro.impl.generator
  // CHECK-SAME: (%[[X:arg[0-9]+]]: i32, %[[RT:arg[0-9]+]]: !llvm.ptr)
  // CHECK-DAG: llvm.intr.coro.suspend
  // CHECK-DAG: llvm.intr.coro.end
  // CHECK-DAG: llvm.intr.coro.free
  func.func @coro.impl.generator(%x: i32) -> i32 {
    %y = func.call @coro.yield.generator(%x) : (i32) -> i32
    return %y : i32
  }

// CHECK-LABEL: llvm.func @main
// CHECK: llvm.call @coro.rt.llvm.spawn.generator
// CHECK: llvm.call @coro.rt.llvm.is_done.generator
// CHECK: llvm.call @coro.rt.llvm.resume.generator
// CHECK: llvm.call @coro.rt.llvm.cancel.generator
// CHECK-NOT: @coro.spawn.generator
// CHECK-NOT: @coro.resume.generator
// CHECK-NOT: @coro.is_done.generator
// CHECK-NOT: @coro.cancel.generator
  func.func @main() -> i32 {
    %h = func.call @coro.spawn.generator() : () -> i64
    %d = func.call @coro.is_done.generator(%h) : (i64) -> i1
    %x = arith.constant 41 : i32
    %r = scf.if %d -> i32 {
      %z = arith.constant 0 : i32
      scf.yield %z : i32
    } else {
      %h2, %done2, %v = func.call @coro.resume.generator(%h, %x)
          : (i64, i32) -> (i64, i1, i32)
      func.call @coro.cancel.generator(%h) : (i64) -> ()
      scf.yield %v : i32
    }
    return %r : i32
  }
}
