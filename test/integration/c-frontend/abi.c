// RUN: %cir_clang -DSELF=cir -DPEER=wasi %s -o - | wasm-opt %cir_to_wasmstack_pipeline | wasm-emit --mlir-to-wasm --relocatable -o %t.cir.o
// RUN: %wasi_clang -DSELF=wasi -DPEER=cir -DDEFINES_MAIN -O0 -c %s -o %t.wasi.o
// RUN: %wasi_clang -c %S/Inputs/atomic-library.c -o %t.library.o
// RUN: %wasi_link %t.cir.o %t.wasi.o %t.library.o -o %t.wasm
// RUN: %run_wasi %t.wasm | FileCheck %s

// Optimized code relies on more, such as the extension of narrow arguments.
// RUN: %wasi_clang -DSELF=wasi -DPEER=cir -DDEFINES_MAIN -O2 -c %s -o %t.wasi-o2.o
// RUN: %wasi_link %t.cir.o %t.wasi-o2.o %t.library.o -o %t.wasm
// RUN: %run_wasi %t.wasm | FileCheck %s
// RUN: %cir_clang -DSELF=cir -DPEER=wasi -O2 %s -o - | wasm-opt %cir_to_wasmstack_pipeline | wasm-emit --mlir-to-wasm --relocatable -o %t.cir-o2.o
// RUN: %wasi_link %t.cir-o2.o %t.wasi-o2.o %t.library.o -o %t.wasm
// RUN: %run_wasi %t.wasm | FileCheck %s

// CHECK: {{^}}0 failures{{$}}

// Checks that the ClangIR frontend and the clang of wasi-sdk agree on the
// calling convention. The file is compiled by both, with SELF and PEER swapped,
// and every case calls the other half: so each compiler is checked as the
// caller and as the callee. A callee compares what it received, returns it, and
// overwrites its parameter, which must not change the caller's object.

#include <stdarg.h>
#include <stddef.h>
#include <stdio.h>
#include <string.h>

#include "Inputs/abi-types.h"

#define CONCAT(a, b) a##_##b
#define EXPAND_CONCAT(a, b) CONCAT(a, b)
#define MINE(name) EXPAND_CONCAT(SELF, name)
#define THEIRS(name) EXPAND_CONCAT(PEER, name)
#define STRING(name) #name
#define EXPAND_STRING(name) STRING(name)

static int failures;

static void expect(int holds, const char *what, const char *name) {
  if (holds)
    return;
  ++failures;
  printf("%s: %s %s\n", EXPAND_STRING(SELF), what, name);
}

// TYPE is passed between two integers, so that a wrong number of WebAssembly
// parameters shows even when the value itself is ignored. `x` names the value
// in HOLDS.
#define FIXED_CASE(NAME, TYPE, HOLDS, ...)                                     \
  static int holds_##NAME(const TYPE *pointer) {                               \
    TYPE x = *pointer;                                                         \
    (void)x;                                                                   \
    return (HOLDS);                                                            \
  }                                                                            \
  TYPE THEIRS(NAME)(int before, TYPE value, int after);                        \
  int THEIRS(NAME##_layout)(const TYPE *pointer, size_t size, size_t align);   \
  TYPE MINE(NAME)(int before, TYPE value, int after) {                         \
    expect(before == 11 && after == 22, "misplaced the arguments around",      \
           #NAME);                                                             \
    expect(holds_##NAME(&value), "received a wrong", #NAME);                   \
    TYPE result = value;                                                       \
    memset(&value, 0x55, sizeof value);                                        \
    return result;                                                             \
  }                                                                            \
  int MINE(NAME##_layout)(const TYPE *pointer, size_t size, size_t align) {    \
    return size == sizeof(TYPE) && align == _Alignof(TYPE) &&                  \
           holds_##NAME(pointer);                                              \
  }                                                                            \
  static void call_fixed_##NAME(void) {                                        \
    TYPE value = __VA_ARGS__;                                                  \
    expect(THEIRS(NAME##_layout)(&value, sizeof value, _Alignof(TYPE)),        \
           "disagrees on the layout of", #NAME);                               \
    TYPE result = THEIRS(NAME)(11, value, 22);                                 \
    expect(holds_##NAME(&result), "got back a wrong", #NAME);                  \
    expect(holds_##NAME(&value), "lost its own", #NAME);                       \
    TYPE (*volatile indirect)(int, TYPE, int) = THEIRS(NAME);                  \
    result = indirect(11, value, 22);                                          \
    expect(holds_##NAME(&result), "got back a wrong indirect", #NAME);         \
  }

#define VARIADIC_CASE(NAME, TYPE)                                              \
  TYPE THEIRS(NAME##_variadic)(int count, ...);                                \
  TYPE MINE(NAME##_variadic)(int count, ...) {                                 \
    va_list arguments;                                                         \
    va_start(arguments, count);                                                \
    TYPE value = va_arg(arguments, TYPE);                                      \
    expect(holds_##NAME(&value), "received a wrong variadic", #NAME);          \
    expect(va_arg(arguments, int) == 33, "misplaced what follows", #NAME);     \
    value = va_arg(arguments, TYPE);                                           \
    expect(holds_##NAME(&value), "received a wrong second variadic", #NAME);   \
    expect(va_arg(arguments, double) == 44.5,                                  \
           "misplaced the double that follows", #NAME);                        \
    va_end(arguments);                                                         \
    return value;                                                              \
  }                                                                            \
  static void call_variadic_##NAME(const TYPE *pointer) {                      \
    TYPE value = *pointer;                                                     \
    TYPE result = THEIRS(NAME##_variadic)(4, value, 33, value, 44.5);          \
    expect(holds_##NAME(&result), "got back a wrong variadic", #NAME);         \
    expect(holds_##NAME(&value), "lost its own variadic", #NAME);              \
  }

// The halves that make the variadic calls of a case.
enum { cir_calls = 1, wasi_calls = 2 };

#define CASE_VARIADIC_IF(CALLERS, NAME, TYPE, HOLDS, ...)                      \
  FIXED_CASE(NAME, TYPE, HOLDS, __VA_ARGS__)                                   \
  VARIADIC_CASE(NAME, TYPE)                                                    \
  static void call_##NAME(void) {                                              \
    call_fixed_##NAME();                                                       \
    TYPE value = __VA_ARGS__;                                                  \
    if ((CALLERS) & MINE(calls))                                               \
      call_variadic_##NAME(&value);                                            \
  }

#define CASE(NAME, ...)                                                        \
  CASE_VARIADIC_IF(cir_calls | wasi_calls, NAME, __VA_ARGS__)

// For a type that variadic arguments cannot have or that the default argument
// promotions change.
#define CASE_WITHOUT_VARIADIC(NAME, TYPE, HOLDS, ...)                          \
  FIXED_CASE(NAME, TYPE, HOLDS, __VA_ARGS__)                                   \
  static void call_##NAME(void) { call_fixed_##NAME(); }

static int square(int number) { return number * number; }

#include "Inputs/abi-cases.def"

#undef CASE
#undef CASE_VARIADIC_IF
#undef CASE_WITHOUT_VARIADIC

// Many arguments at once, to check their order and the alignment of the
// variadic area. The variadic __int128 lies at a multiple of 16 bytes anyway,
// which wasi-sdk's clang needs (see abi-cases.def).
typedef struct {
  char bytes[3];
} MixedSmall;
typedef struct {
  double number;
} MixedSingle;
typedef struct {
  _Alignas(32) int value;
} MixedAligned;

long double THEIRS(mixed)(signed char, Int128, MixedSmall, float, Empty,
                          MixedSingle, long double, MixedAligned,
                          _Complex double, int, ...);
long double MINE(mixed)(signed char a, Int128 b, MixedSmall c, float d, Empty e,
                        MixedSingle f, long double g, MixedAligned h,
                        _Complex double i, int j, ...) {
  (void)e;
  expect(a == -1 && b == -((Int128)1 << 100) && c.bytes[0] == 1 &&
             c.bytes[2] == 3 && d == 2.5f && f.number == 3.5 && g == 4.5L &&
             h.value == 5 && __real__ i == 6 && __imag__ i == 7 && j == -8,
         "received wrong", "mixed arguments");
  expect(((size_t)&h & 31) == 0, "received an unaligned", "mixed argument");
  va_list arguments;
  va_start(arguments, j);
  int holds = va_arg(arguments, int) == 1;
  holds &= va_arg(arguments, long long) == -6;
  holds &= va_arg(arguments, Int128) == 2;
  holds &= va_arg(arguments, int) == 3;
  holds &= va_arg(arguments, MixedSmall).bytes[1] == 2;
  va_list copy;
  va_copy(copy, arguments);
  holds &= va_arg(arguments, long double) == 5.5L;
  holds &= va_arg(arguments, long double) == 5.5L;
  holds &= va_arg(arguments, MixedAligned).value == 5;
  (void)va_arg(arguments, Empty);
  _Complex double number = va_arg(arguments, _Complex double);
  holds &= __real__ number == 6 && __imag__ number == 7;
  holds &= va_arg(arguments, void *) == (void *)0x1234;
  va_end(arguments);
  holds &= va_arg(copy, long double) == 5.5L;
  va_end(copy);
  expect(holds, "received wrong", "mixed variadic arguments");
  return g;
}

static void call_mixed(void) {
  MixedSmall small = {{1, 2, 3}};
  MixedSingle single = {3.5};
  MixedAligned aligned = {5};
  _Complex double number = 6 + 7.0i;
  Empty empty;
  memset(&empty, 0, sizeof empty);
  long double result =
      THEIRS(mixed)(-1, -((Int128)1 << 100), small, 2.5f, empty, single, 4.5L,
                    aligned, number, -8, 1, -6LL, (Int128)2, 3, small, 5.5L,
                    5.5L, aligned, empty, number, (void *)0x1234);
  expect(result == 4.5L, "got back a wrong", "mixed result");
}

int MINE(run)(void) {
#define CASE(NAME, ...) call_##NAME();
#define CASE_VARIADIC_IF(CALLERS, NAME, ...) call_##NAME();
#define CASE_WITHOUT_VARIADIC(NAME, ...) call_##NAME();
#include "Inputs/abi-cases.def"
  call_mixed();
  return failures;
}

#ifdef DEFINES_MAIN
int THEIRS(run)(void);

int main(void) {
  int total = MINE(run)();
  total += THEIRS(run)();
  printf("%d failures\n", total);
  return total != 0;
}
#endif
