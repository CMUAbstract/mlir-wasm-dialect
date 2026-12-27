// RUN: %cir_clang %s -o - | wasm-opt %cir_to_wasmstack_pipeline | wasm-emit --mlir-to-wasm --relocatable -o %t.o
// RUN: %wasi_link %t.o -o %t.wasm
// RUN: %run_wasi %t.wasm | FileCheck %s

// A computed goto to the address of one label is an ordinary jump, also out of
// the scope of a variable-length array.

#include <stdio.h>

static int count(int limit) {
  int total = 0;
again:
  if (++total < limit)
    goto *&&again;
  goto *&&done;
  total = -1;
done:
  return total;
}

static int leave_scope(int length) {
  int round = 0;
  long long total = 0;
again:
  {
    int numbers[length];
    numbers[length - 1] = ++round;
    total += numbers[length - 1];
    if (round < 100000)
      goto *&&again;
  }
  return total == 50000LL * 100001 ? round : -1;
}

int main(void) {
  // CHECK: count 5
  printf("count %d\n", count(5));
  // The arrays of all rounds together would exhaust the stack.
  // CHECK: rounds 100000
  printf("rounds %d\n", leave_scope(1000));
}
