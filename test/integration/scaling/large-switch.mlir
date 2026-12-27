// RUN: %python %S/Inputs/switch_with_returns.py 1000 3 > %t.small.mlir
// RUN: %python %S/Inputs/switch_with_returns.py 8000 3 > %t.large.mlir
// RUN: %python %S/Inputs/expect_linear_time.py %t.small.mlir %t.large.mlir wasm-opt %core_contract_pipeline

// Each case reads the parameter that the switch selects on, so the time per
// read must not depend on how many reads there are.
