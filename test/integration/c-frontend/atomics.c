// RUN: %cir_clang %s -o - | wasm-opt %cir_to_wasmstack_pipeline | wasm-emit --mlir-to-wasm --relocatable -o %t.o
// RUN: %wasi_clang -c %S/Inputs/atomic-library.c -o %t.library.o
// RUN: %wasi_link %t.o %t.library.o -o %t.wasm
// RUN: %run_wasi %t.wasm | FileCheck %s

// _Atomic objects of more than 8 bytes, which go through the __atomic_* library
// functions, and _Atomic floating-point numbers.

#include <stdarg.h>
#include <stdatomic.h>
#include <stdio.h>

typedef struct {
  int numbers[5];
} Large;

typedef struct {
  char letters[9];
} Odd;

static _Atomic Large large;
static _Atomic long double wide = 1.5L;
static _Atomic float narrow = 1.5f;
static _Atomic double number = 2.5;

static double sum(int count, ...) {
  va_list arguments;
  va_start(arguments, count);
  double total = 0;
  while (count--)
    total += va_arg(arguments, double);
  va_end(arguments);
  return total;
}

int main(void) {
  Large value = {{1, 2, 3, 4, 50}};
  large = value;
  // CHECK: store 1 50
  printf("store %d %d\n", ((Large)large).numbers[0], ((Large)large).numbers[4]);

  Large replaced = atomic_exchange(&large, (Large){{9}});
  // CHECK: exchange 50 9 0
  printf("exchange %d %d %d\n", replaced.numbers[4], ((Large)large).numbers[0],
         ((Large)large).numbers[4]);

  Large expected = {{8}};
  int first = atomic_compare_exchange_strong(&large, &expected, ((Large){{7}}));
  int second =
      atomic_compare_exchange_strong(&large, &expected, ((Large){{7}}));
  // CHECK: compare-exchange 0 1 9 7
  printf("compare-exchange %d %d %d %d\n", first, second, expected.numbers[0],
         ((Large)large).numbers[0]);

  _Atomic Odd odd;
  atomic_init(&odd, ((Odd){"abcdefgh"}));
  // CHECK: odd abcdefgh
  printf("odd %s\n", ((Odd)odd).letters);

  wide += 2;
  wide++;
  // CHECK: long double 4.5
  printf("long double %.1f\n", (double)wide);

  // The default argument promotions turn an _Atomic float into a double.
  narrow *= 2;
  narrow--;
  // CHECK: float 2.0
  printf("float %.1f\n", narrow);
  // CHECK: sum 7.0
  printf("sum %.1f\n", sum(3, narrow, number, number));
}
