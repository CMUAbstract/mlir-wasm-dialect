// RUN: %cir_clang %s -o - | wasm-opt %cir_to_wasmstack_pipeline | wasm-emit --mlir-to-wasm --relocatable -o %t.o
// RUN: %wasi_link %t.o -o %t.wasm
// RUN: %run_wasi %t.wasm | FileCheck %s
// RUN: %cir_clang -O2 %s -o %t.optimized.cir
// RUN: FileCheck %s --check-prefix=CIR < %t.optimized.cir
// RUN: wasm-opt %t.optimized.cir %cir_to_wasmstack_pipeline | wasm-emit --mlir-to-wasm --relocatable -o %t.optimized.o
// RUN: %wasi_link %t.optimized.o -o %t.optimized.wasm
// RUN: %run_wasi %t.optimized.wasm | FileCheck %s

// Clang starts a new block behind a builtin that does not return. It is only
// reachable if it contains a label.

// CIR:      cir.trap
// CIR-NEXT: ^bb{{[0-9]+}}: // no predecessors

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void fill(void *bytes) { memset(bytes, 1, sizeof(int)); }

static int in_conditional(int value) {
  return value ? (__builtin_trap(), 1) : 2;
}

static int in_scope(int value) {
  if (value > 5) {
    int local[value];
    fill(local);
    __builtin_trap();
    fill(local);
    return local[0];
  }
  return value;
}

static int in_switch(int value) {
  int local;
  fill(&local);
  switch (value) {
  case 1:
    return 4;
  case 2:
    __builtin_trap();
    fill(&local);
  case 3:
    return 5;
  default:
    __builtin_unreachable();
  }
}

static int behind_label(int value) {
  int local;
  fill(&local);
  if (value)
    goto end;
  __builtin_trap();
  {
    int inner;
  again:
    fill(&inner);
    value += inner & 7;
  }
end:
  if (value == 1)
    goto again;
  return value;
}

_Noreturn static void leave(int status) {
  int local;
  fill(&local);
  if (status == 0)
    exit(status);
  __builtin_trap();
}

int main(void) {
  // CHECK: conditional 2
  printf("conditional %d\n", in_conditional(0));
  // CHECK-NEXT: scope 3
  printf("scope %d\n", in_scope(3));
  // CHECK-NEXT: switch 4 5
  printf("switch %d %d\n", in_switch(1), in_switch(3));
  // CHECK-NEXT: label 2
  printf("label %d\n", behind_label(1));
  leave(0);
}
