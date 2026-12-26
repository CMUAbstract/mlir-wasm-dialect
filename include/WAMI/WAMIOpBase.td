//===- WAMIOpBase.td - Op base classes ---------------------*- tablegen -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef WAMI_OP_BASE
#define WAMI_OP_BASE

include "WAMI/WAMITypes.td"
include "WAMI/WAMIAttrs.td"
include "mlir/IR/CommonAttrConstraints.td"
include "mlir/IR/OpBase.td"
include "mlir/IR/SymbolInterfaces.td"
include "mlir/Interfaces/SideEffectInterfaces.td"

class WAMI_Op<string mnemonic, list<Trait> traits = []>
    : Op<WAMI_Dialect, mnemonic, traits>;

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

def WAMI_NumericType : AnyTypeOf<[I32, I64, F32, F64]>;

def WAMI_AlignmentAttr : IntValidAlignment<I64Attr>;

def WAMI_ByteSizeAttr
    : ConfinedAttr<I64Attr, [IntNonNegative, IntMaxValue<4294967295>]>;

#endif // WAMI_OP_BASE
