// REQUIRES: wabt, wasm_ld
// RUN: split-file %s %t
// RUN: wasm-emit %t/missing.mlir --mlir-to-wasm --relocatable -o %t/missing.o
// RUN: not wasm-ld --no-entry --export=caller %t/missing.o -o %t/missing.wasm 2>&1 | FileCheck %s --check-prefix=MISSING
// RUN: wasm-emit %t/host.mlir --mlir-to-wasm --relocatable -o %t/host.o
// RUN: wasm-ld --no-entry --export=caller %t/host.o -o %t/host.wasm
// RUN: wasm-objdump -x %t/host.wasm | FileCheck %s --check-prefix=HOST

// A function imported from "env" under its own name is one that another object
// defines, so the link fails when none does. Any other import, and one marked
// `host`, names a function of the host.

// MISSING: undefined symbol: absent
// HOST-DAG: <- host.absent
// HOST-DAG: <- env.present

//--- missing.mlir
wasmstack.module {
  wasmstack.import_func "absent" from "env" as @absent : () -> ()
  wasmstack.func @caller : () -> () {
    wasmstack.call @absent : () -> ()
    wasmstack.return
  }
}

//--- host.mlir
wasmstack.module {
  wasmstack.import_func "absent" from "host" as @absent : () -> ()
  wasmstack.import_func "present" from "env" as @present : () -> () host
  wasmstack.func @caller : () -> () {
    wasmstack.call @absent : () -> ()
    wasmstack.call @present : () -> ()
    wasmstack.return
  }
}
