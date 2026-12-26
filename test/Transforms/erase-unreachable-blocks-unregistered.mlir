// RUN: wasm-opt %s --allow-unregistered-dialect --erase-unreachable-blocks | FileCheck %s

// The pass is not tied to func.func: it cleans the regions of any operation,
// such as the functions of a frontend dialect.

// CHECK:      "frontend.func"()
// CHECK-NEXT:   "frontend.return"()
// CHECK-NEXT: }) {sym_name = "returns_early"}
"frontend.func"() ({
  "frontend.return"() : () -> ()
^dead:
  "frontend.call"() {callee = @returns_early} : () -> ()
  "frontend.br"()[^dead_tail] : () -> ()
^dead_tail:
  "frontend.return"() : () -> ()
}) {sym_name = "returns_early"} : () -> ()
