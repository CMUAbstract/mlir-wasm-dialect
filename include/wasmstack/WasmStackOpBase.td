//===- WasmStackOpBase.td - Op base classes ----------------*- tablegen -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef WASMSTACK_OP_BASE
#define WASMSTACK_OP_BASE

include "wasmstack/WasmStackTypes.td"
include "wasmstack/WasmStackInterfaces.td"
include "mlir/IR/OpBase.td"
include "mlir/IR/SymbolInterfaces.td"

//===----------------------------------------------------------------------===//
// Base Operation Classes
//===----------------------------------------------------------------------===//

// Base class for all WasmStack ops - all are side-effectful (no Pure trait)
// to prevent unwanted transformations by standard MLIR passes.
class WasmStack_Op<string mnemonic, list<Trait> traits = []>
    : Op<WasmStack_Dialect, mnemonic,
         !listconcat([StackEffectOpInterface], traits)>;

// Module-level symbol ops in this dialect carry no `sym_visibility` attribute:
// they are always public. Upstream's Symbol interface no longer provides
// default name/visibility accessors, so ops supply these alongside the
// SymbolName trait.
defvar PublicSymbolDecls = [{
    ::mlir::SymbolTable::Visibility getVisibility() {
      return ::mlir::SymbolTable::Visibility::Public;
    }
    void setVisibility(::mlir::SymbolTable::Visibility visibility) {
      if (visibility != ::mlir::SymbolTable::Visibility::Public)
        emitOpError("only supports public symbol visibility");
    }
}];

// C++ expressions for the types an op pops or pushes; StackT is the type the
// op is annotated with.
defvar StackT = "getType()";
defvar StackI32 = "::mlir::IntegerType::get(getContext(), 32)";
defvar StackI64 = "::mlir::IntegerType::get(getContext(), 64)";
defvar StackF32 = "::mlir::Float32Type::get(getContext())";
defvar StackF64 = "::mlir::Float64Type::get(getContext())";

// An op that pops and pushes a fixed list of types. Both lists are ordered
// bottom to top: the last entry is the top of the stack.
class WasmStack_FixedEffectOp<string mnemonic, list<string> pops,
                              list<string> pushes, list<Trait> traits = []>
    : WasmStack_Op<mnemonic, traits> {
  let extraClassDeclaration =
      "::llvm::SmallVector<::mlir::Type> getStackInputTypes() { return {"
      # !interleave(pops, ", ") # "}; }\n"
      # "::llvm::SmallVector<::mlir::Type> getStackOutputTypes() { return {"
      # !interleave(pushes, ", ") # "}; }";
}

// A fixed-effect op annotated with the single type it operates on.
class WasmStack_TypedOp<string mnemonic, list<string> pops,
                        list<string> pushes, list<Trait> traits = []>
    : WasmStack_FixedEffectOp<mnemonic, pops, pushes, traits> {
  let arguments = (ins TypeAttr:$type);
  let assemblyFormat = "`:` $type attr-dict";
}

class WasmStack_BinaryOp<string mnemonic, list<Trait> traits = []>
    : WasmStack_TypedOp<mnemonic, [StackT, StackT], [StackT], traits>;

class WasmStack_UnaryOp<string mnemonic, list<Trait> traits = []>
    : WasmStack_TypedOp<mnemonic, [StackT], [StackT], traits>;

class WasmStack_CompareOp<string mnemonic, list<Trait> traits = []>
    : WasmStack_TypedOp<mnemonic, [StackT, StackT], [StackI32], traits>;

class WasmStack_TestOp<string mnemonic, list<Trait> traits = []>
    : WasmStack_TypedOp<mnemonic, [StackT], [StackI32], traits>;

#endif // WASMSTACK_OP_BASE
