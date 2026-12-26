// RUN: split-file %s %t
// RUN: not wasm-emit %t/address.mlir --mlir-to-wasm -o %t/address.wasm 2>&1 | FileCheck %s --check-prefix=ADDRESS
// RUN: not wasm-emit %t/table-index.mlir --mlir-to-wasm -o %t/table-index.wasm 2>&1 | FileCheck %s --check-prefix=TABLE
// RUN: not wasm-emit %t/object.mlir --mlir-to-wasm -o %t/object.wasm 2>&1 | FileCheck %s --check-prefix=OBJECT
// RUN: not wasm-emit %t/unresolved.mlir --mlir-to-wasm --relocatable -o %t/unresolved.o 2>&1 | FileCheck %s --check-prefix=UNRESOLVED
// RUN: not wasm-emit %t/wrong-kind.mlir --mlir-to-wasm --relocatable -o %t/wrong-kind.o 2>&1 | FileCheck %s --check-prefix=KIND
// RUN: not wasm-emit %t/bad-reloc.mlir --mlir-to-wasm --relocatable -o %t/bad-reloc.o 2>&1 | FileCheck %s --check-prefix=RELOC

// Addresses that only the linker can assign are rejected, not guessed, when
// emitting a final module, and every referenced symbol must resolve to the
// right kind.

// ADDRESS: error: 'wasmstack.data_address' op address of 'value' is only known to the linker and requires relocatable emission
// ADDRESS-NOT: unsupported operation
// TABLE: error: 'wasmstack.table_index' op address of 'main' is only known to the linker and requires relocatable emission
// OBJECT: error: 'wasmstack.data_object' op is placed by the linker and requires relocatable emission
// UNRESOLVED: error: 'wasmstack.data_address' op unresolved data symbol 'missing'
// KIND: error: 'wasmstack.table_index' op unresolved function symbol 'value'
// RELOC: error: 'wasmstack.data_object' op relocation refers to unknown function symbol 'value'

//--- address.mlir
wasmstack.module {
  wasmstack.data_import @value
  wasmstack.func @main : () -> i32 {
    wasmstack.data_address @value
    wasmstack.return
  }
}

//--- table-index.mlir
wasmstack.module {
  wasmstack.func @main : () -> i32 {
    wasmstack.table_index @main
    wasmstack.return
  }
}

//--- object.mlir
wasmstack.module {
  wasmstack.data_object @value size = 4 align = 4
}

//--- unresolved.mlir
wasmstack.module {
  wasmstack.func @main : () -> i32 {
    wasmstack.data_address @missing
    wasmstack.return
  }
}

//--- wrong-kind.mlir
wasmstack.module {
  wasmstack.data_object @value size = 4 align = 4
  wasmstack.func @main : () -> i32 {
    wasmstack.table_index @value
    wasmstack.return
  }
}

//--- bad-reloc.mlir
wasmstack.module {
  wasmstack.data_object @value size = 4 align = 4
  wasmstack.data_object @pointer size = 4 align = 4 "\00\00\00\00" relocations [#wasmstack.function_reloc<offset = 0, symbol = @value>]
}
