// RUN: %cir_clang -finstrument-function-entry-bare %s -o - | wasm-opt %cir_to_wasmstack_pipeline | wasm-emit --mlir-to-wasm --relocatable -o %t.o
// RUN: %wasi_link %t.o -o %t.wasm
// RUN: %run_wasi %t.wasm | FileCheck %s

// The driver ignores -pg for this target, so the test asks the compiler proper.
// RUN: %cir_clang -Xclang -pg -DPROFILED %s -o - | wasm-opt %cir_to_wasmstack_pipeline | wasm-emit --mlir-to-wasm --relocatable -o %t.pg.o
// RUN: %wasi_link %t.pg.o -o %t.pg.wasm
// RUN: %run_wasi %t.pg.wasm | FileCheck %s

// Each function calls the hook once when it is entered.

#include <stdio.h>

#ifdef PROFILED
#define HOOK __mcount
#else
#define HOOK __cyg_profile_func_enter_bare
#endif

static int entries;

__attribute__((no_instrument_function)) void HOOK(void) { ++entries; }

static int factorial(int number) {
  // The parameter must survive the call of the hook.
  return number <= 1 ? 1 : number * factorial(number - 1);
}

__attribute__((no_instrument_function)) static int plain(int number) {
  return number + 1;
}

int main(void) {
  // CHECK: main entered 1
  printf("main entered %d\n", entries);
  // CHECK: 120 after 6
  int result = factorial(5);
  printf("%d after %d\n", result, entries);
  // CHECK: 3 after 6
  result = plain(2);
  printf("%d after %d\n", result, entries);
}
