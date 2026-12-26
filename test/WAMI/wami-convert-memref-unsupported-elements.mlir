// RUN: wasm-opt %s --wami-convert-memref -split-input-file -verify-diagnostics

// WebAssembly has no memory access of 5 bytes, so accessing an i40 element
// would touch neighboring elements.

func.func @load_i40(%m: memref<4xi40>, %i: index) -> i40 {
  // expected-error @+1 {{failed to legalize operation 'memref.load'}}
  %x = memref.load %m[%i] : memref<4xi40>
  return %x : i40
}

// -----

func.func @store_i40(%m: memref<4xi40>, %i: index, %v: i40) {
  // expected-error @+1 {{failed to legalize operation 'memref.store'}}
  memref.store %v, %m[%i] : memref<4xi40>
  return
}

// -----

// expected-error @+1 {{failed to legalize operation 'memref.global'}}
memref.global @vectors : memref<4xvector<4xi32>> = uninitialized
memref.global @next : memref<4xi32> = dense<[1, 2, 3, 4]>

// -----

// expected-error @+1 {{failed to legalize operation 'memref.global'}}
memref.global "private" @defined_elsewhere : memref<4xi32>

// -----

// expected-error @+1 {{failed to legalize operation 'memref.global'}}
memref.global @index_beyond_32_bits : memref<2xindex> = dense<[4294967296, 5]>
