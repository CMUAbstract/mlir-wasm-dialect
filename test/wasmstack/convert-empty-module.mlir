// RUN: wasm-opt %s --convert-to-wasmstack | FileCheck %s
// RUN: wasm-opt %s --convert-to-wasmstack | wasm-emit --mlir-to-wasm --relocatable -o %t.o

// A translation unit without definitions still becomes an object file.

// CHECK: wasmstack.module

module {
}
