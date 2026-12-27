// RUN: %cir_clang %s -o - | wasm-opt %cir_to_wasmstack_pipeline | wasm-emit --mlir-to-wasm --relocatable -o %t.o
// RUN: wasm-objdump -dr %t.o | FileCheck %s --check-prefix=CODE --implicit-check-not="mem{{cpy|set}}"
// RUN: %wasi_link %t.o -o %t.wasm
// RUN: %run_wasi %t.wasm | FileCheck %s

// The builtins for the size and growth of linear memory, and the inline copy
// and fill, which must not call the C library.

#include <stdio.h>

#define PAGE_SIZE 65536

struct Block {
  int numbers[20];
};

// CODE-LABEL: <copy_block>:
// CODE:         memory.copy 0 0
// CODE:         memory.copy 0 0
void copy_block(struct Block *to, const struct Block *from) {
  __builtin_memcpy_inline(to, from, sizeof *to);
  __builtin_memcpy_inline(to, from, 1);
}

// CODE-LABEL: <fill_block>:
// CODE:         memory.fill 0
void fill_block(struct Block *block, int byte) {
  __builtin_memset_inline(block, byte, sizeof *block);
}

// CODE-LABEL: <grow>:
// CODE:         memory.size 0
// CODE:         memory.grow 0
int grow(void) {
  unsigned long before = __builtin_wasm_memory_size(0);
  unsigned long previous = __builtin_wasm_memory_grow(0, 3);
  unsigned long after = __builtin_wasm_memory_size(0);
  unsigned char *fresh = (unsigned char *)(previous * PAGE_SIZE);
  if (previous != before || after != before + 3 || fresh[3 * PAGE_SIZE - 1])
    return 0;
  __builtin_wasm_memory_fill(0, fresh, 7, 10);
  __builtin_wasm_memory_copy(0, 0, fresh + 10, fresh, 5);
  return fresh[9] == 7 && fresh[14] == 7 && fresh[15] == 0;
}

int main(void) {
  struct Block source, target;
  for (int i = 0; i < 20; ++i)
    source.numbers[i] = i * i;
  fill_block(&target, 0x1ff);
  // CHECK: filled -1 -1
  printf("filled %d %d\n", target.numbers[0], target.numbers[19]);
  copy_block(&target, &source);
  // CHECK: copied 0 1 361
  printf("copied %d %d %d\n", target.numbers[0], target.numbers[1],
         target.numbers[19]);
  // CHECK: grew 1
  printf("grew %d\n", grow());
  // CHECK: failed -1
  printf("failed %ld\n", (long)__builtin_wasm_memory_grow(0, 65536));
}
