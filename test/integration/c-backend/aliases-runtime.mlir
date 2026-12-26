// REQUIRES: wasi_exec
// RUN: split-file %s %t
// RUN: wasm-opt %t/main.mlir %core_contract_pipeline | wasm-emit --mlir-to-wasm --relocatable -o %t/main.o
// RUN: wasm-opt %t/library.mlir %core_contract_pipeline | wasm-emit --mlir-to-wasm --relocatable -o %t/library.o
// RUN: %wasi_link %t/main.o -o %t/alone.wasm
// RUN: wasm-validate %t/alone.wasm
// RUN: %expect_exit 24 %run_wasi %t/alone.wasm
// RUN: %wasi_link %t/main.o %t/library.o -o %t/overridden.wasm
// RUN: wasm-validate %t/overridden.wasm
// RUN: %expect_exit 51 %run_wasi %t/overridden.wasm

// Aliases denote the object or function of their target: a store through one
// name is visible through the other, and direct and indirect calls of an alias
// reach the target. Linking the library overrides the weak alias `scale` but
// neither its target nor the global alias `scale_alias`.

//--- main.mlir
wami.global private @counter size 8 align 4 initializer "\01\00\00\00\02\00\00\00"
wami.global @counter_alias alias @counter
wami.global constant @pointer size 4 align 4 initializer "\00\00\00\00"
    relocations [#wami.relocation<offset = 0, kind = data, symbol = @counter_alias, addend = 4>]

func.func private @scale(i32) -> i32 attributes {wasm.alias_of = @double, wasm.binding = "weak"}
func.func private @scale_alias(i32) -> i32 attributes {wasm.alias_of = @double}

func.func private @double(%x: i32) -> i32 {
  %two = arith.constant 2 : i32
  %result = arith.muli %x, %two : i32
  return %result : i32
}

func.func @__main_void() -> i32 {
  %alias = wami.symbol_address @counter_alias + 4 : i32
  %three = arith.constant 3 : i32
  wami.store %alias, %three : i32
  %counter = wami.symbol_address @counter + 4 : i32
  %seen = wami.load %counter : i32

  %pointer = wami.symbol_address @pointer : i32
  %pointee = wami.load %pointer : i32
  %seen_through_pointer = wami.load %pointee : i32

  %scaled = func.call @scale(%seen) : (i32) -> i32
  %callee = wami.func_address @scale_alias : i32
  %scaled_indirectly = wami.call_indirect %callee(%scaled) : (i32) -> i32
  %scaled_once = func.call @double(%seen_through_pointer) : (i32) -> i32

  %partial = arith.addi %scaled, %scaled_indirectly : i32
  %result = arith.addi %partial, %scaled_once : i32
  return %result : i32
}

//--- library.mlir
func.func @scale(%x: i32) -> i32 {
  %five = arith.constant 5 : i32
  %result = arith.muli %x, %five : i32
  return %result : i32
}
