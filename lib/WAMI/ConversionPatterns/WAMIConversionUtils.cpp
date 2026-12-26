//===- WAMIConversionUtils.cpp - Shared conversion helpers -----*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file implements shared helper utilities for WAMI conversion patterns.
//
//===----------------------------------------------------------------------===//

#include "WAMIConversionUtils.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "llvm/ADT/SmallVectorExtras.h"

namespace mlir::wami {

IntegerAttr getArithConstantIntegerAttr(Value v) {
  if (auto constOp = v.getDefiningOp<arith::ConstantOp>())
    return dyn_cast<IntegerAttr>(constOp.getValue());
  return {};
}

Value ensureI32Condition(Value cond, Location loc,
                         ConversionPatternRewriter &rewriter) {
  return normalizeToType(cond, rewriter.getI32Type(), loc, rewriter);
}

Value normalizeToType(Value input, Type targetType, Location loc,
                      ConversionPatternRewriter &rewriter) {
  Type inputType = input.getType();
  if (inputType == targetType)
    return input;

  auto srcInt = dyn_cast<IntegerType>(inputType);
  auto dstInt = dyn_cast<IntegerType>(targetType);
  if (srcInt && dstInt) {
    if (srcInt.getWidth() < dstInt.getWidth())
      return arith::ExtUIOp::create(rewriter, loc, targetType, input);
    return arith::TruncIOp::create(rewriter, loc, targetType, input);
  }

  if ((isa<IndexType>(inputType) && dstInt) ||
      (srcInt && isa<IndexType>(targetType)))
    return arith::IndexCastOp::create(rewriter, loc, targetType, input);

  if (inputType.isF32() && targetType.isF64())
    return arith::ExtFOp::create(rewriter, loc, targetType, input,
                                 arith::FastMathFlagsAttr());
  if (inputType.isF64() && targetType.isF32())
    return arith::TruncFOp::create(rewriter, loc, targetType, input);

  return UnrealizedConversionCastOp::create(rewriter, loc, targetType, input)
      .getResult(0);
}

SmallVector<Value>
normalizeOperandsToTypes(ValueRange inputs, TypeRange targetTypes, Location loc,
                         ConversionPatternRewriter &rewriter) {
  assert(inputs.size() == targetTypes.size() && "operand/type arity mismatch");
  SmallVector<Value> normalized;
  for (auto [input, targetType] : llvm::zip_equal(inputs, targetTypes))
    normalized.push_back(normalizeToType(input, targetType, loc, rewriter));
  return normalized;
}

SmallVector<Type> convertEachType(const TypeConverter &typeConverter,
                                  TypeRange types) {
  return llvm::map_to_vector(
      types, [&](Type type) { return typeConverter.convertType(type); });
}

} // namespace mlir::wami
