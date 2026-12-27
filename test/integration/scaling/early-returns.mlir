// RUN: %python %S/Inputs/early_returns.py 500 > %t.small.mlir
// RUN: %python %S/Inputs/early_returns.py 4000 > %t.large.mlir
// RUN: %python %S/Inputs/expect_linear_time.py %t.small.mlir %t.large.mlir wasm-opt %core_contract_pipeline

// The code behind an early return is neither nested in a conditional nor moved
// once for each return before it.
