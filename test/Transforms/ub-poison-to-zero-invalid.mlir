// RUN: wasm-opt %s --ub-poison-to-zero -split-input-file -verify-diagnostics

func.func @vector_poison() -> vector<4xi32> {
  // expected-error @+1 {{cannot replace poison of type 'vector<4xi32>' by a zero constant: only integer, index and floating-point types are supported}}
  %p = ub.poison : vector<4xi32>
  return %p : vector<4xi32>
}

// -----

func.func @memref_poison() -> memref<4xi8> {
  // expected-error @+1 {{cannot replace poison of type 'memref<4xi8>' by a zero constant}}
  %p = ub.poison : memref<4xi8>
  return %p : memref<4xi8>
}
