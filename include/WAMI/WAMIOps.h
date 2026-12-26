//===- WAMIOps.h - WAMI dialect operations ----------------------*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file defines the operations for the WAMI dialect. These operations
// extend WebAssembly with support for continuations and other features from
// WebAssembly proposals such as stack switching, and describe the linear
// memory, symbols and stack frames of programs that front ends translate.
//
//===----------------------------------------------------------------------===//

#ifndef WAMI_WAMIOPS_H
#define WAMI_WAMIOPS_H

#include "WAMI/WAMIAttrs.h"
#include "WAMI/WAMIDialect.h"
#include "WAMI/WAMITypes.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/OpDefinition.h"
#include "mlir/IR/OpImplementation.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"

#define GET_OP_CLASSES
#include "WAMI/WAMIOps.h.inc"

namespace mlir::wami {

/// Loads a value of `type`: with wami.load if it is a WebAssembly number type,
/// with wami.scalar_load otherwise.
Value createLoad(OpBuilder &builder, Location loc, Type type, Value address,
                 std::optional<uint64_t> alignment = std::nullopt,
                 bool isVolatile = false);

/// Stores `value`: with wami.store if it has a WebAssembly number type, with
/// wami.scalar_store otherwise.
void createStore(OpBuilder &builder, Location loc, Value address, Value value,
                 std::optional<uint64_t> alignment = std::nullopt,
                 bool isVolatile = false);

} // namespace mlir::wami

#endif // WAMI_WAMIOPS_H
