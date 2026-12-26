// REQUIRES: wasi_exec
// RUN: wasm-opt %s %core_contract_pipeline | wasm-emit --mlir-to-wasm --relocatable -o %t.o
// RUN: wasm-validate %t.o
// RUN: %wasi_link %t.o -o %t.wasm
// RUN: wasm-validate %t.wasm
// RUN: %expect_exit 134 %run_wasi %t.wasm | FileCheck %s

// Unstructured control flow in the shape a C compiler produces at -O0, lifted
// to structured WebAssembly: 110 consecutive `if (...) abort();` checks, a
// goto into the middle of a loop, a sparse 64-bit switch with fallthrough,
// loops left by break, continue, return and goto, and arms that end in
// exit(), a trap or abort(). The program finally fails one of the 110 checks,
// so it ends in abort(), which the runner reports as exit status 134.
//
// The module is the contract-level translation of this C program:
//
//   #include <stdio.h>
//   #include <stdlib.h>
//   #include <string.h>
//
//   #define CHECK(i) if (v[i] != (i) * 3) abort();
//   #define CHECK10(b) CHECK(b) CHECK(b + 1) CHECK(b + 2) CHECK(b + 3) CHECK(b + 4) CHECK(b + 5) CHECK(b + 6) CHECK(b + 7) CHECK(b + 8) CHECK(b + 9)
//   static int many_checks(const int *v) {
//     CHECK10(0) CHECK10(10) CHECK10(20) CHECK10(30) CHECK10(40) CHECK10(50)
//     CHECK10(60) CHECK10(70) CHECK10(80) CHECK10(90) CHECK10(100)
//     return 110;
//   }
//
//   static int jump_into_loop(int n) {
//     int i = 0, acc = 0;
//     if (n & 1) goto middle;
//     while (i < n) {
//       acc += 10;
//     middle:
//       acc += i;
//       i++;
//     }
//     return acc;
//   }
//
//   static int sparse_switch(long long x) {
//     switch (x) {
//     case -5000000000LL: return 1;
//     case -1: return 2;
//     case 0: case 1: case 2: return 3;
//     case 7: x += 1;
//     case 8: return (int)x;
//     case 1000: break;
//     case 5000000000LL: return 5;
//     default: return -1;
//     }
//     return 4;
//   }
//
//   static unsigned collatz(unsigned n) {
//     unsigned steps = 0;
//     for (;;) {
//       if (n == 1) return steps;
//       if (steps > 1000) break;
//       if (n % 2) { n = 3 * n + 1; steps++; continue; }
//       n /= 2;
//       steps++;
//     }
//     return 0;
//   }
//
//   static int checked_div(int a, int b) {
//     if (b == 0) { fputs("division by zero\n", stdout); exit(9); }
//     if (a < 0) __builtin_trap();
//     return a / b;
//   }
//
//   static int find(const char *s, char c) {
//     for (int i = 0; s[i]; i++)
//       for (int j = 0; j < 2; j++) {
//         if (s[i] == c && j == 1) return i;
//         if (s[i] == '!') goto out;
//       }
//   out:
//     return -1;
//   }
//
//   int main(void) {
//     int v[110];
//     for (int i = 0; i < 110; i++) v[i] = i * 3;
//     char copy[16];
//     memcpy(copy, "hello, world", 13);
//     printf("many_checks %d\n", many_checks(v));
//     printf("jump_into_loop %d %d\n", jump_into_loop(4), jump_into_loop(5));
//     printf("sparse_switch %d %d %d %d %d %d %d %d\n", sparse_switch(-5000000000LL), sparse_switch(-1), sparse_switch(2),
//            sparse_switch(7), sparse_switch(8), sparse_switch(1000), sparse_switch(5000000000LL), sparse_switch(4294967296LL));
//     printf("collatz %u %u\n", collatz(27), collatz(1));
//     printf("checked_div %d\n", checked_div(42, 5));
//     printf("find %d %d %d\n", find(copy, 'w'), find(copy, 'z'), find("a!w", 'w'));
//     fflush(stdout);
//     v[77] = 0;
//     return many_checks(v);
//   }

// CHECK:      many_checks 110
// CHECK-NEXT: jump_into_loop 46 50
// CHECK-NEXT: sparse_switch 1 2 3 8 8 4 5 -1
// CHECK-NEXT: collatz 111 0
// CHECK-NEXT: checked_div 8
// CHECK-NEXT: find 7 -1 -1

wami.global private constant @L_str size 13 align 1 initializer "\68\65\6C\6C\6F\2C\20\77\6F\72\6C\64\00"
wami.global private constant @L_str_1 size 16 align 1 initializer "\6D\61\6E\79\5F\63\68\65\63\6B\73\20\25\64\0A\00"
wami.global private constant @L_str_2 size 22 align 1 initializer "\6A\75\6D\70\5F\69\6E\74\6F\5F\6C\6F\6F\70\20\25\64\20\25\64\0A\00"
wami.global private constant @L_str_3 size 39 align 1 initializer "\73\70\61\72\73\65\5F\73\77\69\74\63\68\20\25\64\20\25\64\20\25\64\20\25\64\20\25\64\20\25\64\20\25\64\20\25\64\0A\00"
wami.global private constant @L_str_4 size 15 align 1 initializer "\63\6F\6C\6C\61\74\7A\20\25\75\20\25\75\0A\00"
wami.global private constant @L_str_5 size 16 align 1 initializer "\63\68\65\63\6B\65\64\5F\64\69\76\20\25\64\0A\00"
wami.global private constant @L_str_6 size 15 align 1 initializer "\66\69\6E\64\20\25\64\20\25\64\20\25\64\0A\00"
wami.global private constant @L_str_7 size 4 align 1 initializer "\61\21\77\00"
wami.global private @stdout external
wami.global private constant @L_str_8 size 18 align 1 initializer "\64\69\76\69\73\69\6F\6E\20\62\79\20\7A\65\72\6F\0A\00"

func.func private @printf(i32, i32) -> i32
func.func private @fflush(i32) -> i32
func.func private @abort()
func.func private @fputs(i32, i32) -> i32
func.func private @exit(i32)

func.func @__main_void() -> i32 {
  %t0 = wami.alloca size 4 align 4 : i32
  %t1 = wami.alloca size 440 align 16 : i32
  %t2 = wami.alloca size 4 align 4 : i32
  %t3 = wami.alloca size 16 align 16 : i32
  %t4 = arith.constant 0 : i32
  wami.store %t0, %t4 : i32
  %t5 = arith.constant 0 : i32
  wami.store %t2, %t5 : i32
  cf.br ^bb1
^bb1:
  %t6 = wami.load %t2 : i32
  %t7 = arith.constant 110 : i32
  %t8 = arith.cmpi slt, %t6, %t7 : i32
  cf.cond_br %t8, ^bb2, ^bb4
^bb4:
  %t9 = wami.symbol_address @L_str : i32
  %t10 = arith.constant 13 : i32
  wami.memory_copy %t3, %t9, %t10
  %t11 = call @many_checks(%t1) : (i32) -> i32
  %t12 = wami.symbol_address @L_str_1 : i32
  %t13 = wami.alloca size 4 align 4 : i32
  wami.store %t13, %t11 : i32
  %t14 = call @printf(%t12, %t13) : (i32, i32) -> i32
  %t15 = arith.constant 4 : i32
  %t16 = call @jump_into_loop(%t15) : (i32) -> i32
  %t17 = arith.constant 5 : i32
  %t18 = call @jump_into_loop(%t17) : (i32) -> i32
  %t19 = wami.symbol_address @L_str_2 : i32
  %t20 = wami.alloca size 8 align 4 : i32
  wami.store %t20, %t16 : i32
  %t21 = arith.constant 4 : i32
  %t22 = arith.addi %t20, %t21 : i32
  wami.store %t22, %t18 : i32
  %t23 = call @printf(%t19, %t20) : (i32, i32) -> i32
  %t24 = arith.constant -5000000000 : i64
  %t25 = call @sparse_switch(%t24) : (i64) -> i32
  %t26 = arith.constant -1 : i64
  %t27 = call @sparse_switch(%t26) : (i64) -> i32
  %t28 = arith.constant 2 : i64
  %t29 = call @sparse_switch(%t28) : (i64) -> i32
  %t30 = arith.constant 7 : i64
  %t31 = call @sparse_switch(%t30) : (i64) -> i32
  %t32 = arith.constant 8 : i64
  %t33 = call @sparse_switch(%t32) : (i64) -> i32
  %t34 = arith.constant 1000 : i64
  %t35 = call @sparse_switch(%t34) : (i64) -> i32
  %t36 = arith.constant 5000000000 : i64
  %t37 = call @sparse_switch(%t36) : (i64) -> i32
  %t38 = arith.constant 4294967296 : i64
  %t39 = call @sparse_switch(%t38) : (i64) -> i32
  %t40 = wami.symbol_address @L_str_3 : i32
  %t41 = wami.alloca size 32 align 4 : i32
  wami.store %t41, %t25 : i32
  %t42 = arith.constant 4 : i32
  %t43 = arith.addi %t41, %t42 : i32
  wami.store %t43, %t27 : i32
  %t44 = arith.constant 8 : i32
  %t45 = arith.addi %t41, %t44 : i32
  wami.store %t45, %t29 : i32
  %t46 = arith.constant 12 : i32
  %t47 = arith.addi %t41, %t46 : i32
  wami.store %t47, %t31 : i32
  %t48 = arith.constant 16 : i32
  %t49 = arith.addi %t41, %t48 : i32
  wami.store %t49, %t33 : i32
  %t50 = arith.constant 20 : i32
  %t51 = arith.addi %t41, %t50 : i32
  wami.store %t51, %t35 : i32
  %t52 = arith.constant 24 : i32
  %t53 = arith.addi %t41, %t52 : i32
  wami.store %t53, %t37 : i32
  %t54 = arith.constant 28 : i32
  %t55 = arith.addi %t41, %t54 : i32
  wami.store %t55, %t39 : i32
  %t56 = call @printf(%t40, %t41) : (i32, i32) -> i32
  %t57 = arith.constant 27 : i32
  %t58 = call @collatz(%t57) : (i32) -> i32
  %t59 = arith.constant 1 : i32
  %t60 = call @collatz(%t59) : (i32) -> i32
  %t61 = wami.symbol_address @L_str_4 : i32
  %t62 = wami.alloca size 8 align 4 : i32
  wami.store %t62, %t58 : i32
  %t63 = arith.constant 4 : i32
  %t64 = arith.addi %t62, %t63 : i32
  wami.store %t64, %t60 : i32
  %t65 = call @printf(%t61, %t62) : (i32, i32) -> i32
  %t66 = arith.constant 42 : i32
  %t67 = arith.constant 5 : i32
  %t68 = call @checked_div(%t66, %t67) : (i32, i32) -> i32
  %t69 = wami.symbol_address @L_str_5 : i32
  %t70 = wami.alloca size 4 align 4 : i32
  wami.store %t70, %t68 : i32
  %t71 = call @printf(%t69, %t70) : (i32, i32) -> i32
  %t72 = arith.constant 119 : i8
  %t73 = arith.extsi %t72 : i8 to i32
  %t74 = call @find(%t3, %t73) : (i32, i32) -> i32
  %t75 = arith.constant 122 : i8
  %t76 = arith.extsi %t75 : i8 to i32
  %t77 = call @find(%t3, %t76) : (i32, i32) -> i32
  %t78 = wami.symbol_address @L_str_7 : i32
  %t79 = arith.constant 119 : i8
  %t80 = arith.extsi %t79 : i8 to i32
  %t81 = call @find(%t78, %t80) : (i32, i32) -> i32
  %t82 = wami.symbol_address @L_str_6 : i32
  %t83 = wami.alloca size 12 align 4 : i32
  wami.store %t83, %t74 : i32
  %t84 = arith.constant 4 : i32
  %t85 = arith.addi %t83, %t84 : i32
  wami.store %t85, %t77 : i32
  %t86 = arith.constant 8 : i32
  %t87 = arith.addi %t83, %t86 : i32
  wami.store %t87, %t81 : i32
  %t88 = call @printf(%t82, %t83) : (i32, i32) -> i32
  %t89 = wami.symbol_address @stdout : i32
  %t90 = wami.load %t89 : i32
  %t91 = call @fflush(%t90) : (i32) -> i32
  %t92 = arith.constant 308 : i32
  %t93 = arith.addi %t1, %t92 : i32
  %t94 = arith.constant 0 : i32
  wami.store %t93, %t94 : i32
  %t95 = call @many_checks(%t1) : (i32) -> i32
  return %t95 : i32
^bb2:
  %t96 = wami.load %t2 : i32
  %t97 = arith.constant 3 : i32
  %t98 = arith.muli %t96, %t97 : i32
  %t99 = wami.load %t2 : i32
  %t101 = arith.constant 4 : i32
  %t100 = arith.muli %t99, %t101 : i32
  %t102 = arith.addi %t1, %t100 : i32
  wami.store %t102, %t98 : i32
  cf.br ^bb3
^bb3:
  %t103 = wami.load %t2 : i32
  %t104 = arith.constant 1 : i32
  %t105 = arith.addi %t103, %t104 : i32
  wami.store %t2, %t105 : i32
  cf.br ^bb1
}

func.func private @many_checks(%arg0: i32) -> i32 {
  %t0 = wami.alloca size 4 align 4 : i32
  wami.store %t0, %arg0 : i32
  %t1 = wami.load %t0 : i32
  %t2 = wami.load %t1 : i32
  %t3 = arith.constant 0 : i32
  %t4 = arith.cmpi ne, %t2, %t3 : i32
  cf.cond_br %t4, ^bb1, ^bb2
^bb2:
  %t5 = wami.load %t0 : i32
  %t6 = arith.constant 4 : i32
  %t7 = arith.addi %t5, %t6 : i32
  %t8 = wami.load %t7 : i32
  %t9 = arith.constant 3 : i32
  %t10 = arith.cmpi ne, %t8, %t9 : i32
  cf.cond_br %t10, ^bb3, ^bb4
^bb4:
  %t11 = wami.load %t0 : i32
  %t12 = arith.constant 8 : i32
  %t13 = arith.addi %t11, %t12 : i32
  %t14 = wami.load %t13 : i32
  %t15 = arith.constant 6 : i32
  %t16 = arith.cmpi ne, %t14, %t15 : i32
  cf.cond_br %t16, ^bb5, ^bb6
^bb6:
  %t17 = wami.load %t0 : i32
  %t18 = arith.constant 12 : i32
  %t19 = arith.addi %t17, %t18 : i32
  %t20 = wami.load %t19 : i32
  %t21 = arith.constant 9 : i32
  %t22 = arith.cmpi ne, %t20, %t21 : i32
  cf.cond_br %t22, ^bb7, ^bb8
^bb8:
  %t23 = wami.load %t0 : i32
  %t24 = arith.constant 16 : i32
  %t25 = arith.addi %t23, %t24 : i32
  %t26 = wami.load %t25 : i32
  %t27 = arith.constant 12 : i32
  %t28 = arith.cmpi ne, %t26, %t27 : i32
  cf.cond_br %t28, ^bb9, ^bb10
^bb10:
  %t29 = wami.load %t0 : i32
  %t30 = arith.constant 20 : i32
  %t31 = arith.addi %t29, %t30 : i32
  %t32 = wami.load %t31 : i32
  %t33 = arith.constant 15 : i32
  %t34 = arith.cmpi ne, %t32, %t33 : i32
  cf.cond_br %t34, ^bb11, ^bb12
^bb12:
  %t35 = wami.load %t0 : i32
  %t36 = arith.constant 24 : i32
  %t37 = arith.addi %t35, %t36 : i32
  %t38 = wami.load %t37 : i32
  %t39 = arith.constant 18 : i32
  %t40 = arith.cmpi ne, %t38, %t39 : i32
  cf.cond_br %t40, ^bb13, ^bb14
^bb14:
  %t41 = wami.load %t0 : i32
  %t42 = arith.constant 28 : i32
  %t43 = arith.addi %t41, %t42 : i32
  %t44 = wami.load %t43 : i32
  %t45 = arith.constant 21 : i32
  %t46 = arith.cmpi ne, %t44, %t45 : i32
  cf.cond_br %t46, ^bb15, ^bb16
^bb16:
  %t47 = wami.load %t0 : i32
  %t48 = arith.constant 32 : i32
  %t49 = arith.addi %t47, %t48 : i32
  %t50 = wami.load %t49 : i32
  %t51 = arith.constant 24 : i32
  %t52 = arith.cmpi ne, %t50, %t51 : i32
  cf.cond_br %t52, ^bb17, ^bb18
^bb18:
  %t53 = wami.load %t0 : i32
  %t54 = arith.constant 36 : i32
  %t55 = arith.addi %t53, %t54 : i32
  %t56 = wami.load %t55 : i32
  %t57 = arith.constant 27 : i32
  %t58 = arith.cmpi ne, %t56, %t57 : i32
  cf.cond_br %t58, ^bb19, ^bb20
^bb20:
  %t59 = wami.load %t0 : i32
  %t60 = arith.constant 40 : i32
  %t61 = arith.addi %t59, %t60 : i32
  %t62 = wami.load %t61 : i32
  %t63 = arith.constant 30 : i32
  %t64 = arith.cmpi ne, %t62, %t63 : i32
  cf.cond_br %t64, ^bb21, ^bb22
^bb22:
  %t65 = wami.load %t0 : i32
  %t66 = arith.constant 44 : i32
  %t67 = arith.addi %t65, %t66 : i32
  %t68 = wami.load %t67 : i32
  %t69 = arith.constant 33 : i32
  %t70 = arith.cmpi ne, %t68, %t69 : i32
  cf.cond_br %t70, ^bb23, ^bb24
^bb24:
  %t71 = wami.load %t0 : i32
  %t72 = arith.constant 48 : i32
  %t73 = arith.addi %t71, %t72 : i32
  %t74 = wami.load %t73 : i32
  %t75 = arith.constant 36 : i32
  %t76 = arith.cmpi ne, %t74, %t75 : i32
  cf.cond_br %t76, ^bb25, ^bb26
^bb26:
  %t77 = wami.load %t0 : i32
  %t78 = arith.constant 52 : i32
  %t79 = arith.addi %t77, %t78 : i32
  %t80 = wami.load %t79 : i32
  %t81 = arith.constant 39 : i32
  %t82 = arith.cmpi ne, %t80, %t81 : i32
  cf.cond_br %t82, ^bb27, ^bb28
^bb28:
  %t83 = wami.load %t0 : i32
  %t84 = arith.constant 56 : i32
  %t85 = arith.addi %t83, %t84 : i32
  %t86 = wami.load %t85 : i32
  %t87 = arith.constant 42 : i32
  %t88 = arith.cmpi ne, %t86, %t87 : i32
  cf.cond_br %t88, ^bb29, ^bb30
^bb30:
  %t89 = wami.load %t0 : i32
  %t90 = arith.constant 60 : i32
  %t91 = arith.addi %t89, %t90 : i32
  %t92 = wami.load %t91 : i32
  %t93 = arith.constant 45 : i32
  %t94 = arith.cmpi ne, %t92, %t93 : i32
  cf.cond_br %t94, ^bb31, ^bb32
^bb32:
  %t95 = wami.load %t0 : i32
  %t96 = arith.constant 64 : i32
  %t97 = arith.addi %t95, %t96 : i32
  %t98 = wami.load %t97 : i32
  %t99 = arith.constant 48 : i32
  %t100 = arith.cmpi ne, %t98, %t99 : i32
  cf.cond_br %t100, ^bb33, ^bb34
^bb34:
  %t101 = wami.load %t0 : i32
  %t102 = arith.constant 68 : i32
  %t103 = arith.addi %t101, %t102 : i32
  %t104 = wami.load %t103 : i32
  %t105 = arith.constant 51 : i32
  %t106 = arith.cmpi ne, %t104, %t105 : i32
  cf.cond_br %t106, ^bb35, ^bb36
^bb36:
  %t107 = wami.load %t0 : i32
  %t108 = arith.constant 72 : i32
  %t109 = arith.addi %t107, %t108 : i32
  %t110 = wami.load %t109 : i32
  %t111 = arith.constant 54 : i32
  %t112 = arith.cmpi ne, %t110, %t111 : i32
  cf.cond_br %t112, ^bb37, ^bb38
^bb38:
  %t113 = wami.load %t0 : i32
  %t114 = arith.constant 76 : i32
  %t115 = arith.addi %t113, %t114 : i32
  %t116 = wami.load %t115 : i32
  %t117 = arith.constant 57 : i32
  %t118 = arith.cmpi ne, %t116, %t117 : i32
  cf.cond_br %t118, ^bb39, ^bb40
^bb40:
  %t119 = wami.load %t0 : i32
  %t120 = arith.constant 80 : i32
  %t121 = arith.addi %t119, %t120 : i32
  %t122 = wami.load %t121 : i32
  %t123 = arith.constant 60 : i32
  %t124 = arith.cmpi ne, %t122, %t123 : i32
  cf.cond_br %t124, ^bb41, ^bb42
^bb42:
  %t125 = wami.load %t0 : i32
  %t126 = arith.constant 84 : i32
  %t127 = arith.addi %t125, %t126 : i32
  %t128 = wami.load %t127 : i32
  %t129 = arith.constant 63 : i32
  %t130 = arith.cmpi ne, %t128, %t129 : i32
  cf.cond_br %t130, ^bb43, ^bb44
^bb44:
  %t131 = wami.load %t0 : i32
  %t132 = arith.constant 88 : i32
  %t133 = arith.addi %t131, %t132 : i32
  %t134 = wami.load %t133 : i32
  %t135 = arith.constant 66 : i32
  %t136 = arith.cmpi ne, %t134, %t135 : i32
  cf.cond_br %t136, ^bb45, ^bb46
^bb46:
  %t137 = wami.load %t0 : i32
  %t138 = arith.constant 92 : i32
  %t139 = arith.addi %t137, %t138 : i32
  %t140 = wami.load %t139 : i32
  %t141 = arith.constant 69 : i32
  %t142 = arith.cmpi ne, %t140, %t141 : i32
  cf.cond_br %t142, ^bb47, ^bb48
^bb48:
  %t143 = wami.load %t0 : i32
  %t144 = arith.constant 96 : i32
  %t145 = arith.addi %t143, %t144 : i32
  %t146 = wami.load %t145 : i32
  %t147 = arith.constant 72 : i32
  %t148 = arith.cmpi ne, %t146, %t147 : i32
  cf.cond_br %t148, ^bb49, ^bb50
^bb50:
  %t149 = wami.load %t0 : i32
  %t150 = arith.constant 100 : i32
  %t151 = arith.addi %t149, %t150 : i32
  %t152 = wami.load %t151 : i32
  %t153 = arith.constant 75 : i32
  %t154 = arith.cmpi ne, %t152, %t153 : i32
  cf.cond_br %t154, ^bb51, ^bb52
^bb52:
  %t155 = wami.load %t0 : i32
  %t156 = arith.constant 104 : i32
  %t157 = arith.addi %t155, %t156 : i32
  %t158 = wami.load %t157 : i32
  %t159 = arith.constant 78 : i32
  %t160 = arith.cmpi ne, %t158, %t159 : i32
  cf.cond_br %t160, ^bb53, ^bb54
^bb54:
  %t161 = wami.load %t0 : i32
  %t162 = arith.constant 108 : i32
  %t163 = arith.addi %t161, %t162 : i32
  %t164 = wami.load %t163 : i32
  %t165 = arith.constant 81 : i32
  %t166 = arith.cmpi ne, %t164, %t165 : i32
  cf.cond_br %t166, ^bb55, ^bb56
^bb56:
  %t167 = wami.load %t0 : i32
  %t168 = arith.constant 112 : i32
  %t169 = arith.addi %t167, %t168 : i32
  %t170 = wami.load %t169 : i32
  %t171 = arith.constant 84 : i32
  %t172 = arith.cmpi ne, %t170, %t171 : i32
  cf.cond_br %t172, ^bb57, ^bb58
^bb58:
  %t173 = wami.load %t0 : i32
  %t174 = arith.constant 116 : i32
  %t175 = arith.addi %t173, %t174 : i32
  %t176 = wami.load %t175 : i32
  %t177 = arith.constant 87 : i32
  %t178 = arith.cmpi ne, %t176, %t177 : i32
  cf.cond_br %t178, ^bb59, ^bb60
^bb60:
  %t179 = wami.load %t0 : i32
  %t180 = arith.constant 120 : i32
  %t181 = arith.addi %t179, %t180 : i32
  %t182 = wami.load %t181 : i32
  %t183 = arith.constant 90 : i32
  %t184 = arith.cmpi ne, %t182, %t183 : i32
  cf.cond_br %t184, ^bb61, ^bb62
^bb62:
  %t185 = wami.load %t0 : i32
  %t186 = arith.constant 124 : i32
  %t187 = arith.addi %t185, %t186 : i32
  %t188 = wami.load %t187 : i32
  %t189 = arith.constant 93 : i32
  %t190 = arith.cmpi ne, %t188, %t189 : i32
  cf.cond_br %t190, ^bb63, ^bb64
^bb64:
  %t191 = wami.load %t0 : i32
  %t192 = arith.constant 128 : i32
  %t193 = arith.addi %t191, %t192 : i32
  %t194 = wami.load %t193 : i32
  %t195 = arith.constant 96 : i32
  %t196 = arith.cmpi ne, %t194, %t195 : i32
  cf.cond_br %t196, ^bb65, ^bb66
^bb66:
  %t197 = wami.load %t0 : i32
  %t198 = arith.constant 132 : i32
  %t199 = arith.addi %t197, %t198 : i32
  %t200 = wami.load %t199 : i32
  %t201 = arith.constant 99 : i32
  %t202 = arith.cmpi ne, %t200, %t201 : i32
  cf.cond_br %t202, ^bb67, ^bb68
^bb68:
  %t203 = wami.load %t0 : i32
  %t204 = arith.constant 136 : i32
  %t205 = arith.addi %t203, %t204 : i32
  %t206 = wami.load %t205 : i32
  %t207 = arith.constant 102 : i32
  %t208 = arith.cmpi ne, %t206, %t207 : i32
  cf.cond_br %t208, ^bb69, ^bb70
^bb70:
  %t209 = wami.load %t0 : i32
  %t210 = arith.constant 140 : i32
  %t211 = arith.addi %t209, %t210 : i32
  %t212 = wami.load %t211 : i32
  %t213 = arith.constant 105 : i32
  %t214 = arith.cmpi ne, %t212, %t213 : i32
  cf.cond_br %t214, ^bb71, ^bb72
^bb72:
  %t215 = wami.load %t0 : i32
  %t216 = arith.constant 144 : i32
  %t217 = arith.addi %t215, %t216 : i32
  %t218 = wami.load %t217 : i32
  %t219 = arith.constant 108 : i32
  %t220 = arith.cmpi ne, %t218, %t219 : i32
  cf.cond_br %t220, ^bb73, ^bb74
^bb74:
  %t221 = wami.load %t0 : i32
  %t222 = arith.constant 148 : i32
  %t223 = arith.addi %t221, %t222 : i32
  %t224 = wami.load %t223 : i32
  %t225 = arith.constant 111 : i32
  %t226 = arith.cmpi ne, %t224, %t225 : i32
  cf.cond_br %t226, ^bb75, ^bb76
^bb76:
  %t227 = wami.load %t0 : i32
  %t228 = arith.constant 152 : i32
  %t229 = arith.addi %t227, %t228 : i32
  %t230 = wami.load %t229 : i32
  %t231 = arith.constant 114 : i32
  %t232 = arith.cmpi ne, %t230, %t231 : i32
  cf.cond_br %t232, ^bb77, ^bb78
^bb78:
  %t233 = wami.load %t0 : i32
  %t234 = arith.constant 156 : i32
  %t235 = arith.addi %t233, %t234 : i32
  %t236 = wami.load %t235 : i32
  %t237 = arith.constant 117 : i32
  %t238 = arith.cmpi ne, %t236, %t237 : i32
  cf.cond_br %t238, ^bb79, ^bb80
^bb80:
  %t239 = wami.load %t0 : i32
  %t240 = arith.constant 160 : i32
  %t241 = arith.addi %t239, %t240 : i32
  %t242 = wami.load %t241 : i32
  %t243 = arith.constant 120 : i32
  %t244 = arith.cmpi ne, %t242, %t243 : i32
  cf.cond_br %t244, ^bb81, ^bb82
^bb82:
  %t245 = wami.load %t0 : i32
  %t246 = arith.constant 164 : i32
  %t247 = arith.addi %t245, %t246 : i32
  %t248 = wami.load %t247 : i32
  %t249 = arith.constant 123 : i32
  %t250 = arith.cmpi ne, %t248, %t249 : i32
  cf.cond_br %t250, ^bb83, ^bb84
^bb84:
  %t251 = wami.load %t0 : i32
  %t252 = arith.constant 168 : i32
  %t253 = arith.addi %t251, %t252 : i32
  %t254 = wami.load %t253 : i32
  %t255 = arith.constant 126 : i32
  %t256 = arith.cmpi ne, %t254, %t255 : i32
  cf.cond_br %t256, ^bb85, ^bb86
^bb86:
  %t257 = wami.load %t0 : i32
  %t258 = arith.constant 172 : i32
  %t259 = arith.addi %t257, %t258 : i32
  %t260 = wami.load %t259 : i32
  %t261 = arith.constant 129 : i32
  %t262 = arith.cmpi ne, %t260, %t261 : i32
  cf.cond_br %t262, ^bb87, ^bb88
^bb88:
  %t263 = wami.load %t0 : i32
  %t264 = arith.constant 176 : i32
  %t265 = arith.addi %t263, %t264 : i32
  %t266 = wami.load %t265 : i32
  %t267 = arith.constant 132 : i32
  %t268 = arith.cmpi ne, %t266, %t267 : i32
  cf.cond_br %t268, ^bb89, ^bb90
^bb90:
  %t269 = wami.load %t0 : i32
  %t270 = arith.constant 180 : i32
  %t271 = arith.addi %t269, %t270 : i32
  %t272 = wami.load %t271 : i32
  %t273 = arith.constant 135 : i32
  %t274 = arith.cmpi ne, %t272, %t273 : i32
  cf.cond_br %t274, ^bb91, ^bb92
^bb92:
  %t275 = wami.load %t0 : i32
  %t276 = arith.constant 184 : i32
  %t277 = arith.addi %t275, %t276 : i32
  %t278 = wami.load %t277 : i32
  %t279 = arith.constant 138 : i32
  %t280 = arith.cmpi ne, %t278, %t279 : i32
  cf.cond_br %t280, ^bb93, ^bb94
^bb94:
  %t281 = wami.load %t0 : i32
  %t282 = arith.constant 188 : i32
  %t283 = arith.addi %t281, %t282 : i32
  %t284 = wami.load %t283 : i32
  %t285 = arith.constant 141 : i32
  %t286 = arith.cmpi ne, %t284, %t285 : i32
  cf.cond_br %t286, ^bb95, ^bb96
^bb96:
  %t287 = wami.load %t0 : i32
  %t288 = arith.constant 192 : i32
  %t289 = arith.addi %t287, %t288 : i32
  %t290 = wami.load %t289 : i32
  %t291 = arith.constant 144 : i32
  %t292 = arith.cmpi ne, %t290, %t291 : i32
  cf.cond_br %t292, ^bb97, ^bb98
^bb98:
  %t293 = wami.load %t0 : i32
  %t294 = arith.constant 196 : i32
  %t295 = arith.addi %t293, %t294 : i32
  %t296 = wami.load %t295 : i32
  %t297 = arith.constant 147 : i32
  %t298 = arith.cmpi ne, %t296, %t297 : i32
  cf.cond_br %t298, ^bb99, ^bb100
^bb100:
  %t299 = wami.load %t0 : i32
  %t300 = arith.constant 200 : i32
  %t301 = arith.addi %t299, %t300 : i32
  %t302 = wami.load %t301 : i32
  %t303 = arith.constant 150 : i32
  %t304 = arith.cmpi ne, %t302, %t303 : i32
  cf.cond_br %t304, ^bb101, ^bb102
^bb102:
  %t305 = wami.load %t0 : i32
  %t306 = arith.constant 204 : i32
  %t307 = arith.addi %t305, %t306 : i32
  %t308 = wami.load %t307 : i32
  %t309 = arith.constant 153 : i32
  %t310 = arith.cmpi ne, %t308, %t309 : i32
  cf.cond_br %t310, ^bb103, ^bb104
^bb104:
  %t311 = wami.load %t0 : i32
  %t312 = arith.constant 208 : i32
  %t313 = arith.addi %t311, %t312 : i32
  %t314 = wami.load %t313 : i32
  %t315 = arith.constant 156 : i32
  %t316 = arith.cmpi ne, %t314, %t315 : i32
  cf.cond_br %t316, ^bb105, ^bb106
^bb106:
  %t317 = wami.load %t0 : i32
  %t318 = arith.constant 212 : i32
  %t319 = arith.addi %t317, %t318 : i32
  %t320 = wami.load %t319 : i32
  %t321 = arith.constant 159 : i32
  %t322 = arith.cmpi ne, %t320, %t321 : i32
  cf.cond_br %t322, ^bb107, ^bb108
^bb108:
  %t323 = wami.load %t0 : i32
  %t324 = arith.constant 216 : i32
  %t325 = arith.addi %t323, %t324 : i32
  %t326 = wami.load %t325 : i32
  %t327 = arith.constant 162 : i32
  %t328 = arith.cmpi ne, %t326, %t327 : i32
  cf.cond_br %t328, ^bb109, ^bb110
^bb110:
  %t329 = wami.load %t0 : i32
  %t330 = arith.constant 220 : i32
  %t331 = arith.addi %t329, %t330 : i32
  %t332 = wami.load %t331 : i32
  %t333 = arith.constant 165 : i32
  %t334 = arith.cmpi ne, %t332, %t333 : i32
  cf.cond_br %t334, ^bb111, ^bb112
^bb112:
  %t335 = wami.load %t0 : i32
  %t336 = arith.constant 224 : i32
  %t337 = arith.addi %t335, %t336 : i32
  %t338 = wami.load %t337 : i32
  %t339 = arith.constant 168 : i32
  %t340 = arith.cmpi ne, %t338, %t339 : i32
  cf.cond_br %t340, ^bb113, ^bb114
^bb114:
  %t341 = wami.load %t0 : i32
  %t342 = arith.constant 228 : i32
  %t343 = arith.addi %t341, %t342 : i32
  %t344 = wami.load %t343 : i32
  %t345 = arith.constant 171 : i32
  %t346 = arith.cmpi ne, %t344, %t345 : i32
  cf.cond_br %t346, ^bb115, ^bb116
^bb116:
  %t347 = wami.load %t0 : i32
  %t348 = arith.constant 232 : i32
  %t349 = arith.addi %t347, %t348 : i32
  %t350 = wami.load %t349 : i32
  %t351 = arith.constant 174 : i32
  %t352 = arith.cmpi ne, %t350, %t351 : i32
  cf.cond_br %t352, ^bb117, ^bb118
^bb118:
  %t353 = wami.load %t0 : i32
  %t354 = arith.constant 236 : i32
  %t355 = arith.addi %t353, %t354 : i32
  %t356 = wami.load %t355 : i32
  %t357 = arith.constant 177 : i32
  %t358 = arith.cmpi ne, %t356, %t357 : i32
  cf.cond_br %t358, ^bb119, ^bb120
^bb120:
  %t359 = wami.load %t0 : i32
  %t360 = arith.constant 240 : i32
  %t361 = arith.addi %t359, %t360 : i32
  %t362 = wami.load %t361 : i32
  %t363 = arith.constant 180 : i32
  %t364 = arith.cmpi ne, %t362, %t363 : i32
  cf.cond_br %t364, ^bb121, ^bb122
^bb122:
  %t365 = wami.load %t0 : i32
  %t366 = arith.constant 244 : i32
  %t367 = arith.addi %t365, %t366 : i32
  %t368 = wami.load %t367 : i32
  %t369 = arith.constant 183 : i32
  %t370 = arith.cmpi ne, %t368, %t369 : i32
  cf.cond_br %t370, ^bb123, ^bb124
^bb124:
  %t371 = wami.load %t0 : i32
  %t372 = arith.constant 248 : i32
  %t373 = arith.addi %t371, %t372 : i32
  %t374 = wami.load %t373 : i32
  %t375 = arith.constant 186 : i32
  %t376 = arith.cmpi ne, %t374, %t375 : i32
  cf.cond_br %t376, ^bb125, ^bb126
^bb126:
  %t377 = wami.load %t0 : i32
  %t378 = arith.constant 252 : i32
  %t379 = arith.addi %t377, %t378 : i32
  %t380 = wami.load %t379 : i32
  %t381 = arith.constant 189 : i32
  %t382 = arith.cmpi ne, %t380, %t381 : i32
  cf.cond_br %t382, ^bb127, ^bb128
^bb128:
  %t383 = wami.load %t0 : i32
  %t384 = arith.constant 256 : i32
  %t385 = arith.addi %t383, %t384 : i32
  %t386 = wami.load %t385 : i32
  %t387 = arith.constant 192 : i32
  %t388 = arith.cmpi ne, %t386, %t387 : i32
  cf.cond_br %t388, ^bb129, ^bb130
^bb130:
  %t389 = wami.load %t0 : i32
  %t390 = arith.constant 260 : i32
  %t391 = arith.addi %t389, %t390 : i32
  %t392 = wami.load %t391 : i32
  %t393 = arith.constant 195 : i32
  %t394 = arith.cmpi ne, %t392, %t393 : i32
  cf.cond_br %t394, ^bb131, ^bb132
^bb132:
  %t395 = wami.load %t0 : i32
  %t396 = arith.constant 264 : i32
  %t397 = arith.addi %t395, %t396 : i32
  %t398 = wami.load %t397 : i32
  %t399 = arith.constant 198 : i32
  %t400 = arith.cmpi ne, %t398, %t399 : i32
  cf.cond_br %t400, ^bb133, ^bb134
^bb134:
  %t401 = wami.load %t0 : i32
  %t402 = arith.constant 268 : i32
  %t403 = arith.addi %t401, %t402 : i32
  %t404 = wami.load %t403 : i32
  %t405 = arith.constant 201 : i32
  %t406 = arith.cmpi ne, %t404, %t405 : i32
  cf.cond_br %t406, ^bb135, ^bb136
^bb136:
  %t407 = wami.load %t0 : i32
  %t408 = arith.constant 272 : i32
  %t409 = arith.addi %t407, %t408 : i32
  %t410 = wami.load %t409 : i32
  %t411 = arith.constant 204 : i32
  %t412 = arith.cmpi ne, %t410, %t411 : i32
  cf.cond_br %t412, ^bb137, ^bb138
^bb138:
  %t413 = wami.load %t0 : i32
  %t414 = arith.constant 276 : i32
  %t415 = arith.addi %t413, %t414 : i32
  %t416 = wami.load %t415 : i32
  %t417 = arith.constant 207 : i32
  %t418 = arith.cmpi ne, %t416, %t417 : i32
  cf.cond_br %t418, ^bb139, ^bb140
^bb140:
  %t419 = wami.load %t0 : i32
  %t420 = arith.constant 280 : i32
  %t421 = arith.addi %t419, %t420 : i32
  %t422 = wami.load %t421 : i32
  %t423 = arith.constant 210 : i32
  %t424 = arith.cmpi ne, %t422, %t423 : i32
  cf.cond_br %t424, ^bb141, ^bb142
^bb142:
  %t425 = wami.load %t0 : i32
  %t426 = arith.constant 284 : i32
  %t427 = arith.addi %t425, %t426 : i32
  %t428 = wami.load %t427 : i32
  %t429 = arith.constant 213 : i32
  %t430 = arith.cmpi ne, %t428, %t429 : i32
  cf.cond_br %t430, ^bb143, ^bb144
^bb144:
  %t431 = wami.load %t0 : i32
  %t432 = arith.constant 288 : i32
  %t433 = arith.addi %t431, %t432 : i32
  %t434 = wami.load %t433 : i32
  %t435 = arith.constant 216 : i32
  %t436 = arith.cmpi ne, %t434, %t435 : i32
  cf.cond_br %t436, ^bb145, ^bb146
^bb146:
  %t437 = wami.load %t0 : i32
  %t438 = arith.constant 292 : i32
  %t439 = arith.addi %t437, %t438 : i32
  %t440 = wami.load %t439 : i32
  %t441 = arith.constant 219 : i32
  %t442 = arith.cmpi ne, %t440, %t441 : i32
  cf.cond_br %t442, ^bb147, ^bb148
^bb148:
  %t443 = wami.load %t0 : i32
  %t444 = arith.constant 296 : i32
  %t445 = arith.addi %t443, %t444 : i32
  %t446 = wami.load %t445 : i32
  %t447 = arith.constant 222 : i32
  %t448 = arith.cmpi ne, %t446, %t447 : i32
  cf.cond_br %t448, ^bb149, ^bb150
^bb150:
  %t449 = wami.load %t0 : i32
  %t450 = arith.constant 300 : i32
  %t451 = arith.addi %t449, %t450 : i32
  %t452 = wami.load %t451 : i32
  %t453 = arith.constant 225 : i32
  %t454 = arith.cmpi ne, %t452, %t453 : i32
  cf.cond_br %t454, ^bb151, ^bb152
^bb152:
  %t455 = wami.load %t0 : i32
  %t456 = arith.constant 304 : i32
  %t457 = arith.addi %t455, %t456 : i32
  %t458 = wami.load %t457 : i32
  %t459 = arith.constant 228 : i32
  %t460 = arith.cmpi ne, %t458, %t459 : i32
  cf.cond_br %t460, ^bb153, ^bb154
^bb154:
  %t461 = wami.load %t0 : i32
  %t462 = arith.constant 308 : i32
  %t463 = arith.addi %t461, %t462 : i32
  %t464 = wami.load %t463 : i32
  %t465 = arith.constant 231 : i32
  %t466 = arith.cmpi ne, %t464, %t465 : i32
  cf.cond_br %t466, ^bb155, ^bb156
^bb156:
  %t467 = wami.load %t0 : i32
  %t468 = arith.constant 312 : i32
  %t469 = arith.addi %t467, %t468 : i32
  %t470 = wami.load %t469 : i32
  %t471 = arith.constant 234 : i32
  %t472 = arith.cmpi ne, %t470, %t471 : i32
  cf.cond_br %t472, ^bb157, ^bb158
^bb158:
  %t473 = wami.load %t0 : i32
  %t474 = arith.constant 316 : i32
  %t475 = arith.addi %t473, %t474 : i32
  %t476 = wami.load %t475 : i32
  %t477 = arith.constant 237 : i32
  %t478 = arith.cmpi ne, %t476, %t477 : i32
  cf.cond_br %t478, ^bb159, ^bb160
^bb160:
  %t479 = wami.load %t0 : i32
  %t480 = arith.constant 320 : i32
  %t481 = arith.addi %t479, %t480 : i32
  %t482 = wami.load %t481 : i32
  %t483 = arith.constant 240 : i32
  %t484 = arith.cmpi ne, %t482, %t483 : i32
  cf.cond_br %t484, ^bb161, ^bb162
^bb162:
  %t485 = wami.load %t0 : i32
  %t486 = arith.constant 324 : i32
  %t487 = arith.addi %t485, %t486 : i32
  %t488 = wami.load %t487 : i32
  %t489 = arith.constant 243 : i32
  %t490 = arith.cmpi ne, %t488, %t489 : i32
  cf.cond_br %t490, ^bb163, ^bb164
^bb164:
  %t491 = wami.load %t0 : i32
  %t492 = arith.constant 328 : i32
  %t493 = arith.addi %t491, %t492 : i32
  %t494 = wami.load %t493 : i32
  %t495 = arith.constant 246 : i32
  %t496 = arith.cmpi ne, %t494, %t495 : i32
  cf.cond_br %t496, ^bb165, ^bb166
^bb166:
  %t497 = wami.load %t0 : i32
  %t498 = arith.constant 332 : i32
  %t499 = arith.addi %t497, %t498 : i32
  %t500 = wami.load %t499 : i32
  %t501 = arith.constant 249 : i32
  %t502 = arith.cmpi ne, %t500, %t501 : i32
  cf.cond_br %t502, ^bb167, ^bb168
^bb168:
  %t503 = wami.load %t0 : i32
  %t504 = arith.constant 336 : i32
  %t505 = arith.addi %t503, %t504 : i32
  %t506 = wami.load %t505 : i32
  %t507 = arith.constant 252 : i32
  %t508 = arith.cmpi ne, %t506, %t507 : i32
  cf.cond_br %t508, ^bb169, ^bb170
^bb170:
  %t509 = wami.load %t0 : i32
  %t510 = arith.constant 340 : i32
  %t511 = arith.addi %t509, %t510 : i32
  %t512 = wami.load %t511 : i32
  %t513 = arith.constant 255 : i32
  %t514 = arith.cmpi ne, %t512, %t513 : i32
  cf.cond_br %t514, ^bb171, ^bb172
^bb172:
  %t515 = wami.load %t0 : i32
  %t516 = arith.constant 344 : i32
  %t517 = arith.addi %t515, %t516 : i32
  %t518 = wami.load %t517 : i32
  %t519 = arith.constant 258 : i32
  %t520 = arith.cmpi ne, %t518, %t519 : i32
  cf.cond_br %t520, ^bb173, ^bb174
^bb174:
  %t521 = wami.load %t0 : i32
  %t522 = arith.constant 348 : i32
  %t523 = arith.addi %t521, %t522 : i32
  %t524 = wami.load %t523 : i32
  %t525 = arith.constant 261 : i32
  %t526 = arith.cmpi ne, %t524, %t525 : i32
  cf.cond_br %t526, ^bb175, ^bb176
^bb176:
  %t527 = wami.load %t0 : i32
  %t528 = arith.constant 352 : i32
  %t529 = arith.addi %t527, %t528 : i32
  %t530 = wami.load %t529 : i32
  %t531 = arith.constant 264 : i32
  %t532 = arith.cmpi ne, %t530, %t531 : i32
  cf.cond_br %t532, ^bb177, ^bb178
^bb178:
  %t533 = wami.load %t0 : i32
  %t534 = arith.constant 356 : i32
  %t535 = arith.addi %t533, %t534 : i32
  %t536 = wami.load %t535 : i32
  %t537 = arith.constant 267 : i32
  %t538 = arith.cmpi ne, %t536, %t537 : i32
  cf.cond_br %t538, ^bb179, ^bb180
^bb180:
  %t539 = wami.load %t0 : i32
  %t540 = arith.constant 360 : i32
  %t541 = arith.addi %t539, %t540 : i32
  %t542 = wami.load %t541 : i32
  %t543 = arith.constant 270 : i32
  %t544 = arith.cmpi ne, %t542, %t543 : i32
  cf.cond_br %t544, ^bb181, ^bb182
^bb182:
  %t545 = wami.load %t0 : i32
  %t546 = arith.constant 364 : i32
  %t547 = arith.addi %t545, %t546 : i32
  %t548 = wami.load %t547 : i32
  %t549 = arith.constant 273 : i32
  %t550 = arith.cmpi ne, %t548, %t549 : i32
  cf.cond_br %t550, ^bb183, ^bb184
^bb184:
  %t551 = wami.load %t0 : i32
  %t552 = arith.constant 368 : i32
  %t553 = arith.addi %t551, %t552 : i32
  %t554 = wami.load %t553 : i32
  %t555 = arith.constant 276 : i32
  %t556 = arith.cmpi ne, %t554, %t555 : i32
  cf.cond_br %t556, ^bb185, ^bb186
^bb186:
  %t557 = wami.load %t0 : i32
  %t558 = arith.constant 372 : i32
  %t559 = arith.addi %t557, %t558 : i32
  %t560 = wami.load %t559 : i32
  %t561 = arith.constant 279 : i32
  %t562 = arith.cmpi ne, %t560, %t561 : i32
  cf.cond_br %t562, ^bb187, ^bb188
^bb188:
  %t563 = wami.load %t0 : i32
  %t564 = arith.constant 376 : i32
  %t565 = arith.addi %t563, %t564 : i32
  %t566 = wami.load %t565 : i32
  %t567 = arith.constant 282 : i32
  %t568 = arith.cmpi ne, %t566, %t567 : i32
  cf.cond_br %t568, ^bb189, ^bb190
^bb190:
  %t569 = wami.load %t0 : i32
  %t570 = arith.constant 380 : i32
  %t571 = arith.addi %t569, %t570 : i32
  %t572 = wami.load %t571 : i32
  %t573 = arith.constant 285 : i32
  %t574 = arith.cmpi ne, %t572, %t573 : i32
  cf.cond_br %t574, ^bb191, ^bb192
^bb192:
  %t575 = wami.load %t0 : i32
  %t576 = arith.constant 384 : i32
  %t577 = arith.addi %t575, %t576 : i32
  %t578 = wami.load %t577 : i32
  %t579 = arith.constant 288 : i32
  %t580 = arith.cmpi ne, %t578, %t579 : i32
  cf.cond_br %t580, ^bb193, ^bb194
^bb194:
  %t581 = wami.load %t0 : i32
  %t582 = arith.constant 388 : i32
  %t583 = arith.addi %t581, %t582 : i32
  %t584 = wami.load %t583 : i32
  %t585 = arith.constant 291 : i32
  %t586 = arith.cmpi ne, %t584, %t585 : i32
  cf.cond_br %t586, ^bb195, ^bb196
^bb196:
  %t587 = wami.load %t0 : i32
  %t588 = arith.constant 392 : i32
  %t589 = arith.addi %t587, %t588 : i32
  %t590 = wami.load %t589 : i32
  %t591 = arith.constant 294 : i32
  %t592 = arith.cmpi ne, %t590, %t591 : i32
  cf.cond_br %t592, ^bb197, ^bb198
^bb198:
  %t593 = wami.load %t0 : i32
  %t594 = arith.constant 396 : i32
  %t595 = arith.addi %t593, %t594 : i32
  %t596 = wami.load %t595 : i32
  %t597 = arith.constant 297 : i32
  %t598 = arith.cmpi ne, %t596, %t597 : i32
  cf.cond_br %t598, ^bb199, ^bb200
^bb200:
  %t599 = wami.load %t0 : i32
  %t600 = arith.constant 400 : i32
  %t601 = arith.addi %t599, %t600 : i32
  %t602 = wami.load %t601 : i32
  %t603 = arith.constant 300 : i32
  %t604 = arith.cmpi ne, %t602, %t603 : i32
  cf.cond_br %t604, ^bb201, ^bb202
^bb202:
  %t605 = wami.load %t0 : i32
  %t606 = arith.constant 404 : i32
  %t607 = arith.addi %t605, %t606 : i32
  %t608 = wami.load %t607 : i32
  %t609 = arith.constant 303 : i32
  %t610 = arith.cmpi ne, %t608, %t609 : i32
  cf.cond_br %t610, ^bb203, ^bb204
^bb204:
  %t611 = wami.load %t0 : i32
  %t612 = arith.constant 408 : i32
  %t613 = arith.addi %t611, %t612 : i32
  %t614 = wami.load %t613 : i32
  %t615 = arith.constant 306 : i32
  %t616 = arith.cmpi ne, %t614, %t615 : i32
  cf.cond_br %t616, ^bb205, ^bb206
^bb206:
  %t617 = wami.load %t0 : i32
  %t618 = arith.constant 412 : i32
  %t619 = arith.addi %t617, %t618 : i32
  %t620 = wami.load %t619 : i32
  %t621 = arith.constant 309 : i32
  %t622 = arith.cmpi ne, %t620, %t621 : i32
  cf.cond_br %t622, ^bb207, ^bb208
^bb208:
  %t623 = wami.load %t0 : i32
  %t624 = arith.constant 416 : i32
  %t625 = arith.addi %t623, %t624 : i32
  %t626 = wami.load %t625 : i32
  %t627 = arith.constant 312 : i32
  %t628 = arith.cmpi ne, %t626, %t627 : i32
  cf.cond_br %t628, ^bb209, ^bb210
^bb210:
  %t629 = wami.load %t0 : i32
  %t630 = arith.constant 420 : i32
  %t631 = arith.addi %t629, %t630 : i32
  %t632 = wami.load %t631 : i32
  %t633 = arith.constant 315 : i32
  %t634 = arith.cmpi ne, %t632, %t633 : i32
  cf.cond_br %t634, ^bb211, ^bb212
^bb212:
  %t635 = wami.load %t0 : i32
  %t636 = arith.constant 424 : i32
  %t637 = arith.addi %t635, %t636 : i32
  %t638 = wami.load %t637 : i32
  %t639 = arith.constant 318 : i32
  %t640 = arith.cmpi ne, %t638, %t639 : i32
  cf.cond_br %t640, ^bb213, ^bb214
^bb214:
  %t641 = wami.load %t0 : i32
  %t642 = arith.constant 428 : i32
  %t643 = arith.addi %t641, %t642 : i32
  %t644 = wami.load %t643 : i32
  %t645 = arith.constant 321 : i32
  %t646 = arith.cmpi ne, %t644, %t645 : i32
  cf.cond_br %t646, ^bb215, ^bb216
^bb216:
  %t647 = wami.load %t0 : i32
  %t648 = arith.constant 432 : i32
  %t649 = arith.addi %t647, %t648 : i32
  %t650 = wami.load %t649 : i32
  %t651 = arith.constant 324 : i32
  %t652 = arith.cmpi ne, %t650, %t651 : i32
  cf.cond_br %t652, ^bb217, ^bb218
^bb218:
  %t653 = wami.load %t0 : i32
  %t654 = arith.constant 436 : i32
  %t655 = arith.addi %t653, %t654 : i32
  %t656 = wami.load %t655 : i32
  %t657 = arith.constant 327 : i32
  %t658 = arith.cmpi ne, %t656, %t657 : i32
  cf.cond_br %t658, ^bb219, ^bb220
^bb220:
  %t659 = arith.constant 110 : i32
  return %t659 : i32
^bb219:
  call @abort() : () -> ()
  ub.unreachable
^bb217:
  call @abort() : () -> ()
  ub.unreachable
^bb215:
  call @abort() : () -> ()
  ub.unreachable
^bb213:
  call @abort() : () -> ()
  ub.unreachable
^bb211:
  call @abort() : () -> ()
  ub.unreachable
^bb209:
  call @abort() : () -> ()
  ub.unreachable
^bb207:
  call @abort() : () -> ()
  ub.unreachable
^bb205:
  call @abort() : () -> ()
  ub.unreachable
^bb203:
  call @abort() : () -> ()
  ub.unreachable
^bb201:
  call @abort() : () -> ()
  ub.unreachable
^bb199:
  call @abort() : () -> ()
  ub.unreachable
^bb197:
  call @abort() : () -> ()
  ub.unreachable
^bb195:
  call @abort() : () -> ()
  ub.unreachable
^bb193:
  call @abort() : () -> ()
  ub.unreachable
^bb191:
  call @abort() : () -> ()
  ub.unreachable
^bb189:
  call @abort() : () -> ()
  ub.unreachable
^bb187:
  call @abort() : () -> ()
  ub.unreachable
^bb185:
  call @abort() : () -> ()
  ub.unreachable
^bb183:
  call @abort() : () -> ()
  ub.unreachable
^bb181:
  call @abort() : () -> ()
  ub.unreachable
^bb179:
  call @abort() : () -> ()
  ub.unreachable
^bb177:
  call @abort() : () -> ()
  ub.unreachable
^bb175:
  call @abort() : () -> ()
  ub.unreachable
^bb173:
  call @abort() : () -> ()
  ub.unreachable
^bb171:
  call @abort() : () -> ()
  ub.unreachable
^bb169:
  call @abort() : () -> ()
  ub.unreachable
^bb167:
  call @abort() : () -> ()
  ub.unreachable
^bb165:
  call @abort() : () -> ()
  ub.unreachable
^bb163:
  call @abort() : () -> ()
  ub.unreachable
^bb161:
  call @abort() : () -> ()
  ub.unreachable
^bb159:
  call @abort() : () -> ()
  ub.unreachable
^bb157:
  call @abort() : () -> ()
  ub.unreachable
^bb155:
  call @abort() : () -> ()
  ub.unreachable
^bb153:
  call @abort() : () -> ()
  ub.unreachable
^bb151:
  call @abort() : () -> ()
  ub.unreachable
^bb149:
  call @abort() : () -> ()
  ub.unreachable
^bb147:
  call @abort() : () -> ()
  ub.unreachable
^bb145:
  call @abort() : () -> ()
  ub.unreachable
^bb143:
  call @abort() : () -> ()
  ub.unreachable
^bb141:
  call @abort() : () -> ()
  ub.unreachable
^bb139:
  call @abort() : () -> ()
  ub.unreachable
^bb137:
  call @abort() : () -> ()
  ub.unreachable
^bb135:
  call @abort() : () -> ()
  ub.unreachable
^bb133:
  call @abort() : () -> ()
  ub.unreachable
^bb131:
  call @abort() : () -> ()
  ub.unreachable
^bb129:
  call @abort() : () -> ()
  ub.unreachable
^bb127:
  call @abort() : () -> ()
  ub.unreachable
^bb125:
  call @abort() : () -> ()
  ub.unreachable
^bb123:
  call @abort() : () -> ()
  ub.unreachable
^bb121:
  call @abort() : () -> ()
  ub.unreachable
^bb119:
  call @abort() : () -> ()
  ub.unreachable
^bb117:
  call @abort() : () -> ()
  ub.unreachable
^bb115:
  call @abort() : () -> ()
  ub.unreachable
^bb113:
  call @abort() : () -> ()
  ub.unreachable
^bb111:
  call @abort() : () -> ()
  ub.unreachable
^bb109:
  call @abort() : () -> ()
  ub.unreachable
^bb107:
  call @abort() : () -> ()
  ub.unreachable
^bb105:
  call @abort() : () -> ()
  ub.unreachable
^bb103:
  call @abort() : () -> ()
  ub.unreachable
^bb101:
  call @abort() : () -> ()
  ub.unreachable
^bb99:
  call @abort() : () -> ()
  ub.unreachable
^bb97:
  call @abort() : () -> ()
  ub.unreachable
^bb95:
  call @abort() : () -> ()
  ub.unreachable
^bb93:
  call @abort() : () -> ()
  ub.unreachable
^bb91:
  call @abort() : () -> ()
  ub.unreachable
^bb89:
  call @abort() : () -> ()
  ub.unreachable
^bb87:
  call @abort() : () -> ()
  ub.unreachable
^bb85:
  call @abort() : () -> ()
  ub.unreachable
^bb83:
  call @abort() : () -> ()
  ub.unreachable
^bb81:
  call @abort() : () -> ()
  ub.unreachable
^bb79:
  call @abort() : () -> ()
  ub.unreachable
^bb77:
  call @abort() : () -> ()
  ub.unreachable
^bb75:
  call @abort() : () -> ()
  ub.unreachable
^bb73:
  call @abort() : () -> ()
  ub.unreachable
^bb71:
  call @abort() : () -> ()
  ub.unreachable
^bb69:
  call @abort() : () -> ()
  ub.unreachable
^bb67:
  call @abort() : () -> ()
  ub.unreachable
^bb65:
  call @abort() : () -> ()
  ub.unreachable
^bb63:
  call @abort() : () -> ()
  ub.unreachable
^bb61:
  call @abort() : () -> ()
  ub.unreachable
^bb59:
  call @abort() : () -> ()
  ub.unreachable
^bb57:
  call @abort() : () -> ()
  ub.unreachable
^bb55:
  call @abort() : () -> ()
  ub.unreachable
^bb53:
  call @abort() : () -> ()
  ub.unreachable
^bb51:
  call @abort() : () -> ()
  ub.unreachable
^bb49:
  call @abort() : () -> ()
  ub.unreachable
^bb47:
  call @abort() : () -> ()
  ub.unreachable
^bb45:
  call @abort() : () -> ()
  ub.unreachable
^bb43:
  call @abort() : () -> ()
  ub.unreachable
^bb41:
  call @abort() : () -> ()
  ub.unreachable
^bb39:
  call @abort() : () -> ()
  ub.unreachable
^bb37:
  call @abort() : () -> ()
  ub.unreachable
^bb35:
  call @abort() : () -> ()
  ub.unreachable
^bb33:
  call @abort() : () -> ()
  ub.unreachable
^bb31:
  call @abort() : () -> ()
  ub.unreachable
^bb29:
  call @abort() : () -> ()
  ub.unreachable
^bb27:
  call @abort() : () -> ()
  ub.unreachable
^bb25:
  call @abort() : () -> ()
  ub.unreachable
^bb23:
  call @abort() : () -> ()
  ub.unreachable
^bb21:
  call @abort() : () -> ()
  ub.unreachable
^bb19:
  call @abort() : () -> ()
  ub.unreachable
^bb17:
  call @abort() : () -> ()
  ub.unreachable
^bb15:
  call @abort() : () -> ()
  ub.unreachable
^bb13:
  call @abort() : () -> ()
  ub.unreachable
^bb11:
  call @abort() : () -> ()
  ub.unreachable
^bb9:
  call @abort() : () -> ()
  ub.unreachable
^bb7:
  call @abort() : () -> ()
  ub.unreachable
^bb5:
  call @abort() : () -> ()
  ub.unreachable
^bb3:
  call @abort() : () -> ()
  ub.unreachable
^bb1:
  call @abort() : () -> ()
  ub.unreachable
}

func.func private @jump_into_loop(%arg0: i32) -> i32 {
  %t0 = wami.alloca size 4 align 4 : i32
  %t1 = wami.alloca size 4 align 4 : i32
  %t2 = wami.alloca size 4 align 4 : i32
  wami.store %t0, %arg0 : i32
  %t3 = arith.constant 0 : i32
  wami.store %t1, %t3 : i32
  %t4 = arith.constant 0 : i32
  wami.store %t2, %t4 : i32
  %t5 = wami.load %t0 : i32
  %t6 = arith.constant 1 : i32
  %t7 = arith.andi %t5, %t6 : i32
  %t8 = arith.constant 0 : i32
  %t9 = arith.cmpi ne, %t7, %t8 : i32
  cf.cond_br %t9, ^bb1, ^bb2
^bb2:
  cf.br ^bb3
^bb1:
  cf.br ^bb5
^bb5:
  %t10 = wami.load %t1 : i32
  %t11 = wami.load %t2 : i32
  %t12 = arith.addi %t11, %t10 : i32
  wami.store %t2, %t12 : i32
  %t13 = wami.load %t1 : i32
  %t14 = arith.constant 1 : i32
  %t15 = arith.addi %t13, %t14 : i32
  wami.store %t1, %t15 : i32
  cf.br ^bb3
^bb3:
  %t16 = wami.load %t1 : i32
  %t17 = wami.load %t0 : i32
  %t18 = arith.cmpi slt, %t16, %t17 : i32
  cf.cond_br %t18, ^bb4, ^bb6
^bb6:
  %t19 = wami.load %t2 : i32
  return %t19 : i32
^bb4:
  %t20 = wami.load %t2 : i32
  %t21 = arith.constant 10 : i32
  %t22 = arith.addi %t20, %t21 : i32
  wami.store %t2, %t22 : i32
  cf.br ^bb5
}

func.func private @sparse_switch(%arg0: i64) -> i32 {
  %t0 = wami.alloca size 4 align 4 : i32
  %t1 = wami.alloca size 8 align 8 : i32
  wami.store %t1, %arg0 : i64
  %t2 = wami.load %t1 : i64
  cf.switch %t2 : i64, [
    default: ^bb8,
    -5000000000: ^bb1,
    -1: ^bb2,
    0: ^bb3,
    1: ^bb3,
    2: ^bb3,
    7: ^bb4,
    8: ^bb5,
    1000: ^bb6,
    5000000000: ^bb7
  ]
^bb7:
  %t3 = arith.constant 5 : i32
  wami.store %t0, %t3 : i32
  cf.br ^bb10
^bb6:
  cf.br ^bb9
^bb9:
  %t4 = arith.constant 4 : i32
  wami.store %t0, %t4 : i32
  cf.br ^bb10
^bb4:
  %t5 = wami.load %t1 : i64
  %t6 = arith.constant 1 : i64
  %t7 = arith.addi %t5, %t6 : i64
  wami.store %t1, %t7 : i64
  cf.br ^bb5
^bb5:
  %t8 = wami.load %t1 : i64
  %t9 = arith.trunci %t8 : i64 to i32
  wami.store %t0, %t9 : i32
  cf.br ^bb10
^bb3:
  %t10 = arith.constant 3 : i32
  wami.store %t0, %t10 : i32
  cf.br ^bb10
^bb2:
  %t11 = arith.constant 2 : i32
  wami.store %t0, %t11 : i32
  cf.br ^bb10
^bb1:
  %t12 = arith.constant 1 : i32
  wami.store %t0, %t12 : i32
  cf.br ^bb10
^bb8:
  %t13 = arith.constant -1 : i32
  wami.store %t0, %t13 : i32
  cf.br ^bb10
^bb10:
  %t14 = wami.load %t0 : i32
  return %t14 : i32
}

func.func private @collatz(%arg0: i32) -> i32 {
  %t0 = wami.alloca size 4 align 4 : i32
  %t1 = wami.alloca size 4 align 4 : i32
  %t2 = wami.alloca size 4 align 4 : i32
  wami.store %t1, %arg0 : i32
  %t3 = arith.constant 0 : i32
  wami.store %t2, %t3 : i32
  cf.br ^bb1
^bb1:
  %t4 = wami.load %t1 : i32
  %t5 = arith.constant 1 : i32
  %t6 = arith.cmpi eq, %t4, %t5 : i32
  cf.cond_br %t6, ^bb2, ^bb3
^bb3:
  %t7 = wami.load %t2 : i32
  %t8 = arith.constant 1000 : i32
  %t9 = arith.cmpi ugt, %t7, %t8 : i32
  cf.cond_br %t9, ^bb4, ^bb5
^bb5:
  %t10 = wami.load %t1 : i32
  %t11 = arith.constant 2 : i32
  %t12 = arith.remui %t10, %t11 : i32
  %t13 = arith.constant 0 : i32
  %t14 = arith.cmpi ne, %t12, %t13 : i32
  cf.cond_br %t14, ^bb6, ^bb7
^bb7:
  %t15 = wami.load %t1 : i32
  %t16 = arith.constant 2 : i32
  %t17 = arith.divui %t15, %t16 : i32
  wami.store %t1, %t17 : i32
  %t18 = wami.load %t2 : i32
  %t19 = arith.constant 1 : i32
  %t20 = arith.addi %t18, %t19 : i32
  wami.store %t2, %t20 : i32
  cf.br ^bb1
^bb6:
  %t21 = wami.load %t1 : i32
  %t22 = arith.constant 3 : i32
  %t23 = arith.muli %t22, %t21 : i32
  %t24 = arith.constant 1 : i32
  %t25 = arith.addi %t23, %t24 : i32
  wami.store %t1, %t25 : i32
  %t26 = wami.load %t2 : i32
  %t27 = arith.constant 1 : i32
  %t28 = arith.addi %t26, %t27 : i32
  wami.store %t2, %t28 : i32
  cf.br ^bb1
^bb4:
  cf.br ^bb8
^bb8:
  %t29 = arith.constant 0 : i32
  wami.store %t0, %t29 : i32
  cf.br ^bb9
^bb2:
  %t30 = wami.load %t2 : i32
  wami.store %t0, %t30 : i32
  cf.br ^bb9
^bb9:
  %t31 = wami.load %t0 : i32
  return %t31 : i32
}

func.func private @checked_div(%arg0: i32, %arg1: i32) -> i32 {
  %t0 = wami.alloca size 4 align 4 : i32
  %t1 = wami.alloca size 4 align 4 : i32
  wami.store %t0, %arg0 : i32
  wami.store %t1, %arg1 : i32
  %t2 = wami.load %t1 : i32
  %t3 = arith.constant 0 : i32
  %t4 = arith.cmpi eq, %t2, %t3 : i32
  cf.cond_br %t4, ^bb1, ^bb2
^bb2:
  %t5 = wami.load %t0 : i32
  %t6 = arith.constant 0 : i32
  %t7 = arith.cmpi slt, %t5, %t6 : i32
  cf.cond_br %t7, ^bb3, ^bb4
^bb3:
  wami.trap
  cf.br ^bb4
^bb4:
  %t8 = wami.load %t0 : i32
  %t9 = wami.load %t1 : i32
  %t10 = arith.divsi %t8, %t9 : i32
  return %t10 : i32
^bb1:
  %t11 = wami.symbol_address @stdout : i32
  %t12 = wami.load %t11 : i32
  %t13 = wami.symbol_address @L_str_8 : i32
  %t14 = call @fputs(%t13, %t12) : (i32, i32) -> i32
  %t15 = arith.constant 9 : i32
  call @exit(%t15) : (i32) -> ()
  ub.unreachable
}

func.func private @find(%arg0: i32, %arg1w: i32) -> i32 {
  %arg1 = arith.trunci %arg1w : i32 to i8
  %t0 = wami.alloca size 4 align 4 : i32
  %t1 = wami.alloca size 4 align 4 : i32
  %t2 = wami.alloca size 1 align 1 : i32
  %t3 = wami.alloca size 4 align 4 : i32
  %t4 = wami.alloca size 4 align 4 : i32
  wami.store %t1, %arg0 : i32
  wami.scalar_store %t2, %arg1 : i8
  %t5 = arith.constant 0 : i32
  wami.store %t3, %t5 : i32
  cf.br ^bb1
^bb1:
  %t6 = wami.load %t1 : i32
  %t7 = wami.load %t3 : i32
  %t9 = arith.constant 1 : i32
  %t8 = arith.muli %t7, %t9 : i32
  %t10 = arith.addi %t6, %t8 : i32
  %t11 = wami.scalar_load %t10 : i8
  %t12 = arith.constant 0 : i8
  %t13 = arith.cmpi ne, %t11, %t12 : i8
  cf.cond_br %t13, ^bb2, ^bb13
^bb13:
  cf.br ^bb14
^bb2:
  %t14 = arith.constant 0 : i32
  wami.store %t4, %t14 : i32
  cf.br ^bb3
^bb3:
  %t15 = wami.load %t4 : i32
  %t16 = arith.constant 2 : i32
  %t17 = arith.cmpi slt, %t15, %t16 : i32
  cf.cond_br %t17, ^bb4, ^bb11
^bb11:
  cf.br ^bb12
^bb12:
  %t18 = wami.load %t3 : i32
  %t19 = arith.constant 1 : i32
  %t20 = arith.addi %t18, %t19 : i32
  wami.store %t3, %t20 : i32
  cf.br ^bb1
^bb4:
  %t21 = wami.load %t1 : i32
  %t22 = wami.load %t3 : i32
  %t24 = arith.constant 1 : i32
  %t23 = arith.muli %t22, %t24 : i32
  %t25 = arith.addi %t21, %t23 : i32
  %t26 = wami.scalar_load %t25 : i8
  %t27 = arith.extsi %t26 : i8 to i32
  %t28 = wami.scalar_load %t2 : i8
  %t29 = arith.extsi %t28 : i8 to i32
  %t30 = arith.cmpi eq, %t27, %t29 : i32
  cf.cond_br %t30, ^bb5, ^bb7
^bb5:
  %t31 = wami.load %t4 : i32
  %t32 = arith.constant 1 : i32
  %t33 = arith.cmpi eq, %t31, %t32 : i32
  cf.cond_br %t33, ^bb6, ^bb7
^bb7:
  %t34 = wami.load %t1 : i32
  %t35 = wami.load %t3 : i32
  %t37 = arith.constant 1 : i32
  %t36 = arith.muli %t35, %t37 : i32
  %t38 = arith.addi %t34, %t36 : i32
  %t39 = wami.scalar_load %t38 : i8
  %t40 = arith.extsi %t39 : i8 to i32
  %t41 = arith.constant 33 : i32
  %t42 = arith.cmpi eq, %t40, %t41 : i32
  cf.cond_br %t42, ^bb8, ^bb9
^bb9:
  cf.br ^bb10
^bb10:
  %t43 = wami.load %t4 : i32
  %t44 = arith.constant 1 : i32
  %t45 = arith.addi %t43, %t44 : i32
  wami.store %t4, %t45 : i32
  cf.br ^bb3
^bb8:
  cf.br ^bb14
^bb14:
  %t46 = arith.constant -1 : i32
  wami.store %t0, %t46 : i32
  cf.br ^bb15
^bb6:
  %t47 = wami.load %t3 : i32
  wami.store %t0, %t47 : i32
  cf.br ^bb15
^bb15:
  %t48 = wami.load %t0 : i32
  return %t48 : i32
}

