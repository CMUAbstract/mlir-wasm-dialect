// RUN: wasm-opt %s --wami-convert-memref -split-input-file -verify-diagnostics

// wami.load and wami.store transfer whole i32/i64/f32/f64 values, so accessing
// any other element type would touch neighboring elements.

func.func @load_i1(%m: memref<4xi1>, %i: index) -> i1 {
  // expected-error @+1 {{failed to legalize operation 'memref.load'}}
  %x = memref.load %m[%i] : memref<4xi1>
  return %x : i1
}

// -----

func.func @store_i8(%m: memref<4xi8>, %i: index, %v: i8) {
  // expected-error @+1 {{failed to legalize operation 'memref.store'}}
  memref.store %v, %m[%i] : memref<4xi8>
  return
}

// -----

func.func @load_index(%m: memref<4xindex>, %i: index) -> index {
  // expected-error @+1 {{failed to legalize operation 'memref.load'}}
  %x = memref.load %m[%i] : memref<4xindex>
  return %x : index
}

// -----

// expected-error @+1 {{failed to legalize operation 'memref.global'}}
memref.global @vectors : memref<4xvector<4xi32>> = uninitialized
memref.global @next : memref<4xi32> = dense<[1, 2, 3, 4]>

// -----

// expected-error @+1 {{failed to legalize operation 'memref.global'}}
memref.global "private" @defined_elsewhere : memref<4xi32>
