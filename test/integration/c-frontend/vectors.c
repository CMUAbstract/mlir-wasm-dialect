// RUN: %cir_clang %s -o - | wasm-opt %cir_to_wasmstack_pipeline | wasm-emit --mlir-to-wasm --relocatable -o %t.o
// RUN: %wasi_link %t.o -o %t.wasm
// RUN: %run_wasi %t.wasm | FileCheck %s

// Bit counts of vectors of bool, and vectors of three elements, which take the
// memory of four.

#include <stdio.h>

typedef _Bool Bool8 __attribute__((ext_vector_type(8)));
typedef _Bool Bool13 __attribute__((ext_vector_type(13)));
typedef _Bool Bool64 __attribute__((ext_vector_type(64)));
typedef int Int3 __attribute__((ext_vector_type(3)));
typedef float Float3 __attribute__((ext_vector_type(3)));
typedef short Short3 __attribute__((ext_vector_type(3)));

static Int3 global = {4, 5, 6};

struct Pair {
  Int3 first;
  Float3 second;
};

static Int3 multiply(Int3 left, Int3 right) { return left * right; }

int main(void) {
  Bool8 mask = {0, 0, 1, 1, 0, 1, 0, 0};
  // CHECK: bool8 3 2 2
  printf("bool8 %d %d %d\n", __builtin_popcountg(mask), __builtin_ctzg(mask),
         __builtin_clzg(mask));
  Bool13 odd = {0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 1, 0, 0};
  // CHECK: bool13 2 3 2
  printf("bool13 %d %d %d\n", __builtin_popcountg(odd), __builtin_ctzg(odd),
         __builtin_clzg(odd));
  Bool64 wide = {0};
  // CHECK: bool64 0 -1
  printf("bool64 %d %d\n", __builtin_popcountg(wide), __builtin_ctzg(wide, -1));
  wide[63] = 1;
  // CHECK: bool64 1 63
  printf("bool64 %d %d\n", __builtin_popcountg(wide), __builtin_ctzg(wide, -1));
  _Bool flag = 1;
  // CHECK: bool 1
  printf("bool %d\n", __builtin_popcountg(flag));

  // CHECK: sizes 16 16 8 32
  printf("sizes %zu %zu %zu %zu\n", sizeof(Int3), sizeof(Float3),
         sizeof(Short3), sizeof(struct Pair));
  Int3 product = multiply(global, (Int3){1, 2, 3});
  // CHECK: product 4 10 18
  printf("product %d %d %d\n", product.x, product.y, product.z);
  struct Pair pairs[2] = {{global, {0.5f, 1.5f, 2.5f}}, {product, {1, 2, 3}}};
  pairs[0].second += pairs[1].second;
  pairs[1].first.y = -1;
  // CHECK: pairs 6 5.5 4 -1 18 3.0
  printf("pairs %d %.1f %d %d %d %.1f\n", pairs[0].first.z, pairs[0].second.z,
         pairs[1].first.x, pairs[1].first.y, pairs[1].first.z,
         pairs[1].second.z);
  Short3 shorts[2] = {{1, 2, 3}, {4, 5, 6}};
  Int3 widened = __builtin_convertvector(shorts[1], Int3);
  // CHECK: widened 4 5 6
  printf("widened %d %d %d\n", widened.x, widened.y, widened.z);
}
