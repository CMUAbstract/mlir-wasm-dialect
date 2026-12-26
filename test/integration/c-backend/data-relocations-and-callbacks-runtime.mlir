// REQUIRES: wasi_exec
// RUN: wasm-opt %s --wami-convert-all --reconcile-unrealized-casts --convert-to-wasmstack --verify-wasmstack | wasm-emit --mlir-to-wasm --relocatable -o %t.o
// RUN: wasm-validate %t.o
// RUN: %wasi_link %t.o -o %t.wasm
// RUN: wasm-validate %t.wasm
// RUN: %expect_exit 123 %run_wasi %t.wasm | FileCheck %s

// Mirrors this C program:
//
//   int values[5] = {50, 10, 40, 20, 30};
//   int *third = &values[2];
//   static int compare_ints(const void *a, const void *b);
//   static const char sorted[] = "sorted";
//   static const struct { int (*compare)(); const char *tail; } comparators =
//       {compare_ints, sorted + 3};
//   int constructed;
//   __attribute__((constructor)) static void mark_constructed(void) {
//     constructed = 7;
//   }
//   __attribute__((weak)) int twice(int x) { return x + x; }
//   int main(void) {
//     qsort(values, 5, 4, comparators.compare);
//     int (*f)(int) = twice;
//     printf("%d %s %d\n", *third, sorted, f(*third));
//     fputs("via stdout\n", stdout);
//     return constructed + *comparators.tail;   // 7 + 't'
//   }

// CHECK: 30 sorted 60
// CHECK-NEXT: via stdout

wami.global @values size 20 align 4
    initializer "\32\00\00\00\0A\00\00\00\28\00\00\00\14\00\00\00\1E\00\00\00"
wami.global @third size 4 align 4 initializer "\00\00\00\00"
    relocations [#wami.relocation<offset = 0, kind = data, symbol = @values, addend = 8>]
wami.global private constant @format size 10 align 1 initializer "%d %s %d\0A\00"
wami.global private constant @sorted size 7 align 1 initializer "sorted\00"
wami.global private constant @via_stdout size 12 align 1 initializer "via stdout\0A\00"
wami.global private constant @comparators size 8 align 4
    initializer "\00\00\00\00\00\00\00\00"
    relocations [#wami.relocation<offset = 0, kind = function, symbol = @compare_ints>,
                 #wami.relocation<offset = 4, kind = data, symbol = @sorted, addend = 3>]
wami.global @constructed size 4 align 4
wami.global private @stdout external

func.func private @qsort(i32, i32, i32, i32)
func.func private @printf(i32, i32) -> i32
func.func private @fputs(i32, i32) -> i32

func.func private @compare_ints(%lhs_address: i32, %rhs_address: i32) -> i32 {
  %lhs = wami.load %lhs_address : i32
  %rhs = wami.load %rhs_address : i32
  %difference = arith.subi %lhs, %rhs : i32
  return %difference : i32
}

func.func private @mark_constructed() attributes {wasm.init_priority = 65535 : i32} {
  %flag = wami.symbol_address @constructed : i32
  %seven = arith.constant 7 : i32
  wami.store %flag, %seven : i32
  return
}

func.func @twice(%x: i32) -> i32 attributes {wasm.binding = "weak"} {
  %r = arith.addi %x, %x : i32
  return %r : i32
}

func.func @__main_void() -> i32 {
  %values = wami.symbol_address @values : i32
  %count = arith.constant 5 : i32
  %width = arith.constant 4 : i32
  %table = wami.symbol_address @comparators : i32
  %comparator = wami.load %table : i32
  func.call @qsort(%values, %count, %width, %comparator) : (i32, i32, i32, i32) -> ()

  %third_slot = wami.symbol_address @third : i32
  %third_address = wami.load %third_slot : i32
  %third = wami.load %third_address : i32

  %twice = wami.func_address @twice : i32
  %doubled = wami.call_indirect %twice(%third) : (i32) -> i32

  %frame = wami.stack_save : i32
  %sixteen = arith.constant 16 : i32
  %arguments = arith.subi %frame, %sixteen : i32
  wami.stack_restore %arguments
  wami.store %arguments, %third : i32
  %text = wami.symbol_address @sorted : i32
  %text_slot = wami.symbol_address @comparators + 4 : i32
  %tail = wami.load %text_slot : i32
  %four = arith.constant 4 : i32
  %slot1 = arith.addi %arguments, %four : i32
  wami.store %slot1, %text : i32
  %eight = arith.constant 8 : i32
  %slot2 = arith.addi %arguments, %eight : i32
  wami.store %slot2, %doubled : i32
  %format = wami.symbol_address @format : i32
  %printed = func.call @printf(%format, %arguments) : (i32, i32) -> i32
  wami.stack_restore %frame

  %stdout_slot = wami.symbol_address @stdout : i32
  %stdout = wami.load %stdout_slot : i32
  %message = wami.symbol_address @via_stdout : i32
  %ignored = func.call @fputs(%message, %stdout) : (i32, i32) -> i32

  %flag_slot = wami.symbol_address @constructed : i32
  %flag = wami.load %flag_slot : i32
  %tail_char = wami.load %tail from i8 : i32
  %status = arith.addi %flag, %tail_char : i32
  return %status : i32
}
