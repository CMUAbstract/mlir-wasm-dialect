//===- ConversionUtils.h - Shared conversion helpers ------------*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef LIB_CIRTOCORE_CONVERSIONSUPPORT_CONVERSIONUTILS_H
#define LIB_CIRTOCORE_CONVERSIONSUPPORT_CONVERSIONUTILS_H

#include "WAMI/WAMIOps.h"

#include "mlir/IR/Builders.h"

#include "clang/CIR/Dialect/IR/CIRDialect.h"

namespace mlir::cirtocore {

Value createIntegerConstant(OpBuilder &builder, Location loc, Type type,
                            uint64_t value);
Value createAddressConstant(OpBuilder &builder, Location loc, uint64_t value);

Value resizeInteger(OpBuilder &builder, Location loc, Value value,
                    unsigned width, bool signExtend);

Value offsetAddress(OpBuilder &builder, Location loc, Value base,
                    uint64_t offset);

bool isSignedInteger(Type type);

/// Whether the assembler finds nothing but comments in `text`. A comment starts
/// at `#` or `//` and ends with the line, or lies between `/*` and `*/`.
bool containsNoCode(StringRef text);

/// Returns the value of a `cir.const` of integer type.
std::optional<APInt> getConstantInteger(Value value);

/// How the linker sees a symbol of the converted module.
enum class SymbolBinding { Global, Local, Weak };

FailureOr<SymbolBinding> convertLinkage(cir::GlobalLinkageKind linkage,
                                        Location loc);

/// Declares a data object that another module defines.
wami::GlobalOp declareExternalData(OpBuilder &builder, Location loc,
                                   StringRef name, bool isWeak,
                                   bool isConstant);

} // namespace mlir::cirtocore

#endif // LIB_CIRTOCORE_CONVERSIONSUPPORT_CONVERSIONUTILS_H
