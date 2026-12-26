// REQUIRES: llvm_wasm_backend, wasi_sdk, node
// RUN: bash %S/Inputs/run.sh %wasm_opt_path %llvm_tools_dir %wasi_sdk %wasi_runner_script %t | FileCheck %s
//
// Runs every expansion of expand-wide-ints and expand-f128 on a grid of edge
// case inputs and compares each result with the one computed by the same
// operation compiled from C by the wasi-sdk compiler. Both pass orders are
// executed. See Inputs/run.sh.

// CHECK:      == f128-first: --expand-f128 --expand-wide-ints
// CHECK-NEXT: {{[0-9]+}} comparisons over {{[0-9]+}} operations, 0 mismatches
// CHECK-NEXT: == wide-ints-first: --expand-wide-ints --expand-f128
// CHECK-NEXT: {{[0-9]+}} comparisons over {{[0-9]+}} operations, 0 mismatches
