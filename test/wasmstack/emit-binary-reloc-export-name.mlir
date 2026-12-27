// REQUIRES: wabt, wasm_ld
// RUN: wasm-emit %s --mlir-to-wasm --relocatable -o %t.o
// RUN: wasm-validate %t.o
// RUN: wasm-objdump -x %t.o | FileCheck %s --check-prefix=OBJ
// RUN: wasm-ld --no-entry %t.o -o %t.wasm
// RUN: wasm-validate %t.wasm
// RUN: wasm-objdump -x -j Export %t.wasm | FileCheck %s

// The export section of an object lists only the names that the symbol table
// cannot express.

// OBJ-LABEL: Export[1]:
// OBJ-NEXT: func[1] <symbol> -> "host name"
// OBJ-NOT: ->
// OBJ: F <same> func=0 [ exported binding=global vis=default ]
// OBJ-NEXT: F <symbol> func=1 [ exported binding=global vis=default ]
// OBJ-NEXT: F <internal> func=2 [ binding=global vis=default ]

// CHECK-LABEL: Export[3]:
// CHECK-NEXT: memory[0] -> "memory"
// CHECK-NEXT: func[0] <same> -> "same"
// CHECK-NEXT: func[1] <symbol> -> "host name"

wasmstack.module {
  wasmstack.func @same : () -> () export("same") {
    wasmstack.return
  }
  wasmstack.func @symbol : () -> () export("host name") {
    wasmstack.return
  }
  wasmstack.func @internal : () -> () {
    wasmstack.return
  }
}
