// RUN: %cir_clang %s -o %t.cir
// RUN: FileCheck %s --check-prefix=CIR < %t.cir
// RUN: wasm-opt %t.cir %cir_to_wasmstack_pipeline | wasm-emit --mlir-to-wasm --relocatable -o %t.o
// RUN: %wasi_link %t.o -o %t.wasm
// RUN: %run_wasi %t.wasm | FileCheck %s

// Accesses through a pointer that is itself loaded atomically.

// CIR: cir.load deref {{.*}}atomic(seq_cst) %{{.*}} : !cir.ptr<!cir.ptr<!s32i>>, !cir.ptr<!s32i>

#include <stdatomic.h>
#include <stdio.h>

struct Node {
  int value;
  struct Node *_Atomic next;
};

static int numbers[4] = {10, 20, 30, 40};
static int *_Atomic cursor = numbers;
static int *_Atomic *_Atomic indirect = &cursor;

static struct Node tail = {2, 0};
static struct Node *_Atomic list = &(struct Node){1, &tail};

static int increment(int value) { return value + 1; }
static int (*_Atomic callback)(int) = increment;

int main(void) {
  // CHECK: load 10 20 30
  printf("load %d %d %d\n", *cursor, cursor[1], *(cursor + 2));

  *cursor = 11;
  cursor[3] += 5;
  cursor++;
  ++*cursor;
  // CHECK-NEXT: store 11 21 30 45
  printf("store %d %d %d %d\n", numbers[0], numbers[1], numbers[2], numbers[3]);

  // CHECK-NEXT: indirect 21 30
  printf("indirect %d", **indirect);
  printf(" %d\n", *++*indirect);

  // CHECK-NEXT: members 1 2 1
  printf("members %d %d %d\n", list->value, list->next->value,
         !list->next->next);
  list->next->value = 9;
  list->next = 0;
  // CHECK-NEXT: members 9 1
  printf("members %d %d\n", tail.value, !list->next);

  // CHECK-NEXT: calls 5 6
  printf("calls %d %d\n", callback(4), (*callback)(5));

  // CHECK-NEXT: exchange 30 11
  int *previous = atomic_exchange(&cursor, numbers);
  printf("exchange %d %d\n", *previous, *cursor);
}
