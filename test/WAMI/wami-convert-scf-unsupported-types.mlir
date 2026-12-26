// RUN: wasm-opt %s --wami-convert-scf -split-input-file -verify-diagnostics

func.func @if_f16(%cond: i1, %a: f16) -> f16 {
  // expected-error @+1 {{failed to legalize operation 'scf.if'}}
  %x = scf.if %cond -> f16 {
    scf.yield %a : f16
  } else {
    scf.yield %a : f16
  }
  return %x : f16
}

// -----

func.func @while_f16(%cond: i1, %n: i32, %a: f16) {
  // expected-error @+1 {{failed to legalize operation 'scf.while'}}
  %x = scf.while (%i = %n) : (i32) -> f16 {
    scf.condition(%cond) %a : f16
  } do {
  ^bb0(%b: f16):
    scf.yield %n : i32
  }
  return
}
