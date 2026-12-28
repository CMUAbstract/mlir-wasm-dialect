// RUN: %cir_clang -O2 %s -o - | tee %t.cir | wasm-opt %cir_to_wasmstack_pipeline | wasm-emit --mlir-to-wasm --relocatable -o %t.o
// RUN: FileCheck %s --check-prefix=CIR < %t.cir
// RUN: %wasi_link %t.o -o %t.wasm
// RUN: %run_wasi %t.wasm | FileCheck %s

// When optimizing, Clang marks the lifetime of every local, and ends it in a
// cleanup. Each jump that leaves the scope of a local then runs a cleanup.

// CIR: cir.lifetime.start

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void fill(void *bytes) { memset(bytes, 1, sizeof(int)); }

static int leave_loop(int count) {
  int sum = 0;
  for (int i = 0; i < count; i++) {
    int outer[8];
    fill(outer);
    if (i == 3)
      continue;
    if (i == 7)
      goto out;
    sum += outer[0] & 0xff;
    switch (i) {
    case 1: {
      int inner[2];
      fill(inner);
      sum += inner[0] & 1;
      break;
    }
    case 2: {
      char variable[count];
      fill(variable);
      sum += variable[1];
      if (count > 20)
        return sum;
      goto next;
    }
    default:
      sum += 2;
    }
  next:;
  }
out:
  return sum;
}

static int leave_by_computed_goto(int start) {
  void *targets[] = {&&first, &&second, &&third};
  int steps = 0, sum = 0;
  {
    int local[4];
    fill(local);
    goto *targets[start % 3];
  first:
    sum += 1;
  second: {
    int inner[3];
    fill(inner);
    sum += inner[0] & 3;
    if (++steps < 4)
      goto *targets[steps % 3];
  }
  third:
    sum += 10;
    if (++steps < 5)
      goto first;
  }
  return sum;
}

static int leave_statement_expression(int value) {
  return (value > 2 ? ({
           int local[3];
           fill(local);
           local[0] % 5;
         })
                    : 0) +
         ({
           struct {
             int member[5];
           } record = {{value}};
           fill(record.member + 1);
           record.member[0] + record.member[1] % 7;
         });
}

_Noreturn static void never_leave(void) {
  for (;;) {
    int local[2];
    fill(local);
    exit(local[0] == 0x01010101 ? 0 : 1);
  }
}

int main(void) {
  // CHECK: loop 0 16 2 7
  printf("loop %d %d %d %d\n", leave_loop(0), leave_loop(9), leave_loop(1) - 1,
         leave_loop(21));
  // CHECK-NEXT: goto 25 24 34
  printf("goto %d %d %d\n", leave_by_computed_goto(0),
         leave_by_computed_goto(1), leave_by_computed_goto(2));
  // CHECK-NEXT: expression 2 10
  printf("expression %d %d\n", leave_statement_expression(1),
         leave_statement_expression(5));
  // CHECK-NEXT: done
  puts("done");
  never_leave();
}
