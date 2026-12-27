// REQUIRES: wabt
// RUN: %python %S/Inputs/many_locals.py 49999 | wasm-emit --mlir-to-wasm -o %t.wasm
// RUN: wasm-validate %t.wasm
// RUN: %python %S/Inputs/many_locals.py 50000 | not wasm-emit --mlir-to-wasm -o /dev/null 2>&1 | FileCheck %s

// The parameter counts too.
// CHECK: error: function 'f' has 50001 locals, but WebAssembly engines accept at most 50000
