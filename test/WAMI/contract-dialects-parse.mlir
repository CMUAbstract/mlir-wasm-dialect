// RUN: wasm-opt %s | FileCheck %s

// CHECK-LABEL: func.func @unstructured_control_flow
func.func @unstructured_control_flow(%selector: i32, %flag: i1) -> i32 {
  // CHECK: cf.cond_br
  cf.cond_br %flag, ^dispatch, ^exit(%selector : i32)
^dispatch:
  // CHECK: cf.switch
  cf.switch %selector : i32, [
    default: ^trap,
    0: ^exit(%selector : i32),
    1: ^undefined
  ]
^undefined:
  // CHECK: ub.poison : i32
  %poison = ub.poison : i32
  // CHECK: cf.br
  cf.br ^exit(%poison : i32)
^trap:
  // CHECK: wami.trap
  wami.trap
  // CHECK-NEXT: ub.unreachable
  ub.unreachable
^exit(%result: i32):
  return %result : i32
}
