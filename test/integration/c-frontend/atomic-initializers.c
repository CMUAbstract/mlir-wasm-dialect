// RUN: %cir_clang %s -o - | wasm-opt %cir_to_wasmstack_pipeline | wasm-emit --mlir-to-wasm --relocatable -o %t.o
// RUN: %wasi_link %t.o -o %t.wasm
// RUN: %run_wasi %t.wasm | FileCheck %s
// RUN: %wasi_clang %s -o %t.ref.wasm
// RUN: %run_wasi %t.ref.wasm | FileCheck %s

// An _Atomic object whose type is not as large as an atomic access has padding
// behind its value, which its initializer has to cover.

#include <stdio.h>

typedef struct {
  char bytes[3];
} Triple;

typedef struct {
  short numbers[3];
} Shorts;

typedef union {
  char bytes[5];
  char first;
} Union;

struct Record {
  _Atomic(Triple) triple;
  int after;
  _Atomic(Shorts) shorts;
};

static _Atomic(Triple) scalar = (Triple){{1, 2, 3}};
static _Atomic(Union) variant = (Union){{1, 2, 3, 4, 5}};
static _Atomic(Triple) array[3] = {
    (Triple){{1, 2, 3}}, [2] = (Triple){{7, 8, 9}}};
static struct Record record = {(Triple){{4, 5, 6}}, 7, (Shorts){{8, 9, 10}}};

static void dump(const char *name, volatile void *object, int size) {
  volatile char *bytes = object;
  printf("%s", name);
  for (int i = 0; i < size; i++)
    printf(" %d", bytes[i]);
  printf("\n");
}

int main(void) {
  // CHECK: scalar 1 2 3 0
  dump("scalar", &scalar, sizeof(scalar));
  // CHECK-NEXT: variant 1 2 3 4 5 0 0 0
  dump("variant", &variant, sizeof(variant));
  // CHECK-NEXT: array 1 2 3 0 0 0 0 0 7 8 9 0
  dump("array", array, sizeof(array));
  // CHECK-NEXT: record 4 5 6 0 7 0 0 0 8 0 9 0 10 0 0 0
  dump("record", &record, sizeof(record));

  struct Record constant = {(Triple){{4, 5, 6}}, 7, (Shorts){{8, 9, 10}}};
  // CHECK-NEXT: constant 4 5 6 0 7 0 0 0 8 0 9 0 10 0 0 0
  dump("constant", &constant, sizeof(constant));

  struct Record computed = {(Triple){{sizeof(scalar), 2, 3}},
                            printf("computed"), (Shorts){{8, 9, 10}}};
  Triple triple = computed.triple;
  Shorts shorts = computed.shorts;
  // CHECK-NEXT: computed 4 2 3 8 10
  printf(" %d %d %d %d %d\n", triple.bytes[0], triple.bytes[1], triple.bytes[2],
         computed.after, shorts.numbers[2]);
}
