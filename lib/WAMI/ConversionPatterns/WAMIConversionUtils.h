//===- WAMIConversionUtils.h - Shared conversion helpers -------*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file declares shared helper utilities for WAMI conversion patterns.
//
//===----------------------------------------------------------------------===//

#ifndef LIB_WAMI_CONVERSIONPATTERNS_WAMICONVERSIONUTILS_H
#define LIB_WAMI_CONVERSIONPATTERNS_WAMICONVERSIONUTILS_H

#include "mlir/Transforms/DialectConversion.h"

namespace mlir::wami {

/// The module that functions are imported from unless specified otherwise.
inline constexpr StringLiteral kDefaultImportModule = "env";

/// Returns the value of `v` if it is an integer arith.constant, and a null
/// attribute otherwise.
IntegerAttr getArithConstantIntegerAttr(Value v);
Value ensureI32Condition(Value cond, Location loc,
                         ConversionPatternRewriter &rewriter);

/// Converts a single value to \p targetType at conversion boundaries.
Value normalizeToType(Value input, Type targetType, Location loc,
                      ConversionPatternRewriter &rewriter);

SmallVector<Value>
normalizeOperandsToTypes(ValueRange inputs, TypeRange targetTypes, Location loc,
                         ConversionPatternRewriter &rewriter);

/// Converts each type on its own. Unlike TypeConverter::convertTypes, an
/// unsupported type yields a null entry instead of failing the whole range.
SmallVector<Type> convertEachType(const TypeConverter &typeConverter,
                                  TypeRange types);

} // namespace mlir::wami

#endif // LIB_WAMI_CONVERSIONPATTERNS_WAMICONVERSIONUTILS_H
