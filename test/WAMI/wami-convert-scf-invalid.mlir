// RUN: wasm-opt %s --split-input-file --verify-diagnostics --wami-convert-scf

func.func @execute_region_with_cfg(%c: i1) -> i32 {
  // expected-error@+1 {{failed to legalize operation 'scf.execute_region'}}
  %r = scf.execute_region -> i32 {
    cf.cond_br %c, ^a, ^b
  ^a:
    %one = arith.constant 1 : i32
    scf.yield %one : i32
  ^b:
    %two = arith.constant 2 : i32
    scf.yield %two : i32
  }
  return %r : i32
}
