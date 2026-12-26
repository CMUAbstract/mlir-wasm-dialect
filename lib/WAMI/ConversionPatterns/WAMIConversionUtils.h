//===- WAMIConversionUtils.h - Shared conversion helpers -------*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef LIB_WAMI_CONVERSIONPATTERNS_WAMICONVERSIONUTILS_H
#define LIB_WAMI_CONVERSIONPATTERNS_WAMICONVERSIONUTILS_H

#include "mlir/IR/BuiltinTypes.h"
#include "mlir/Transforms/DialectConversion.h"

namespace mlir::wami {

/// The module that functions are imported from unless specified otherwise.
inline constexpr StringLiteral defaultImportModule = "env";

/// Returns the value of `v` if it is an integer arith.constant, and a null
/// attribute otherwise.
IntegerAttr getArithConstantIntegerAttr(Value v);

Value ensureI32Condition(Value cond, Location loc,
                         ConversionPatternRewriter &rewriter);

Value normalizeToType(Value input, Type targetType, Location loc,
                      ConversionPatternRewriter &rewriter);

SmallVector<Value>
normalizeOperandsToTypes(ValueRange inputs, TypeRange targetTypes, Location loc,
                         ConversionPatternRewriter &rewriter);

Value createZeroConstant(Type type, Location loc, OpBuilder &builder);

/// Calls the external function `name`, declaring it in the module enclosing
/// `anchor` when it is not there yet. Fails when the module already holds a
/// symbol of that name with another signature.
FailureOr<SmallVector<Value>>
createRuntimeCall(ConversionPatternRewriter &rewriter, Operation *anchor,
                  StringRef name, FunctionType signature, ValueRange arguments);

} // namespace mlir::wami

#endif // LIB_WAMI_CONVERSIONPATTERNS_WAMICONVERSIONUTILS_H
