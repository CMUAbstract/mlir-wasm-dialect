// REQUIRES: wabt, wasm_ld
// RUN: split-file %s %t
// RUN: wasm-emit %t/missing.mlir --mlir-to-wasm --relocatable -o %t/missing.o
// RUN: not wasm-ld --no-entry --export=caller %t/missing.o -o %t/missing.wasm 2>&1 | FileCheck %s --check-prefix=MISSING
// RUN: wasm-emit %t/host.mlir --mlir-to-wasm --relocatable -o %t/host.o
// RUN: wasm-ld --no-entry --export=caller %t/host.o -o %t/host.wasm
// RUN: wasm-objdump -x %t/host.wasm | FileCheck %s --check-prefix=HOST

// A function imported under its own name is one that another object defines, so
// the link fails when none does, whatever its module is. An import under another
// name, and one marked `host`, names a function of the host.

// MISSING-DAG: undefined symbol: absent
// MISSING-DAG: undefined symbol: other_module
// HOST-DAG: <- host.renamed
// HOST-DAG: <- host.log
// HOST-DAG: <- env.present

//--- missing.mlir
wasmstack.module {
  wasmstack.import_func "absent" from "env" as @absent : () -> ()
  wasmstack.import_func "other_module" from "host" as @other_module : () -> ()
  wasmstack.func @caller : () -> () {
    wasmstack.call @absent : () -> ()
    wasmstack.call @other_module : () -> ()
    wasmstack.return
  }
}

//--- host.mlir
wasmstack.module {
  wasmstack.import_func "renamed" from "host" as @function : () -> ()
  wasmstack.import_func "log" from "host" as @log : () -> () host
  wasmstack.import_func "present" from "env" as @present : () -> () host
  wasmstack.func @caller : () -> () {
    wasmstack.call @function : () -> ()
    wasmstack.call @log : () -> ()
    wasmstack.call @present : () -> ()
    wasmstack.return
  }
}
