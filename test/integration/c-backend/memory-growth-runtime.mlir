// REQUIRES: wasi_exec
// RUN: wasm-opt %s --wami-convert-all --reconcile-unrealized-casts --convert-to-wasmstack --verify-wasmstack | wasm-emit --mlir-to-wasm --relocatable -o %t.o
// RUN: wasm-validate %t.o
// RUN: %wasi_link %t.o -o %t.wasm
// RUN: wasm-validate %t.wasm
// RUN: %expect_exit 42 %run_wasi %t.wasm

// The new page is usable and the reported sizes are consistent. The exit status
// goes to the host through an import that is not named like its symbol.

func.func private @host_exit(i32) attributes {
  wasm.import_module = "wasi_snapshot_preview1", wasm.import_name = "proc_exit"
}

func.func @__main_void() -> i32 {
  %one = arith.constant 1 : i32
  %page = arith.constant 65536 : i32
  %previous = wami.memory_grow %one : i32
  %size = wami.memory_size : i32
  %growth = arith.subi %size, %previous : i32
  %address = arith.muli %previous, %page : i32
  %expected = arith.constant 41 : i32
  wami.store %address, %expected : i32
  %stored = wami.load %address : i32
  %status = arith.addi %stored, %growth : i32
  func.call @host_exit(%status) : (i32) -> ()
  %unreached = arith.constant 0 : i32
  return %unreached : i32
}
