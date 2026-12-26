//===- CIRConvertCasts.cpp - ClangIR cast patterns --------------*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file implements the conversion of the scalar kinds of cir.cast.
// Complex-number kinds are rejected: clang expands them before it emits
// ClangIR.
//
//===----------------------------------------------------------------------===//

#include "../ConversionSupport/ConversionUtils.h"
#include "../Diagnostics.h"
#include "CIRConversionPatterns.h"

#include "mlir/Dialect/Arith/IR/Arith.h"

#include "clang/CIR/Dialect/IR/CIRDialect.h"

namespace mlir::cirtocore {

namespace {

struct CastOpLowering : CIRToCorePattern<cir::CastOp> {
  using CIRToCorePattern::CIRToCorePattern;

  LogicalResult
  matchAndRewrite(cir::CastOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    FailureOr<Value> result = convert(op, adaptor.getSrc(), rewriter);
    if (failed(result))
      return failure();
    rewriter.replaceOp(op, *result);
    return success();
  }

private:
  FailureOr<Value> convert(cir::CastOp op, Value source,
                           OpBuilder &builder) const;
  FailureOr<Value> convertBitcast(cir::CastOp op, Value source,
                                  OpBuilder &builder) const;
};

} // namespace

static Value createIsNonZero(OpBuilder &builder, Location loc, Value integer) {
  Value zero = createIntegerConstant(builder, loc, integer.getType(), 0);
  return arith::CmpIOp::create(builder, loc, arith::CmpIPredicate::ne, integer,
                               zero);
}

static Value createIsNonZeroFloat(OpBuilder &builder, Location loc,
                                  Value floating) {
  auto type = cast<FloatType>(floating.getType());
  Value zero = arith::ConstantOp::create(
      builder, loc, type,
      builder.getFloatAttr(type, APFloat::getZero(type.getFloatSemantics())));
  return arith::CmpFOp::create(builder, loc, arith::CmpFPredicate::UNE,
                               floating, zero);
}

static Value createFloatResize(OpBuilder &builder, Location loc, Value source,
                               Type resultType) {
  unsigned sourceWidth = cast<FloatType>(source.getType()).getWidth();
  unsigned resultWidth = cast<FloatType>(resultType).getWidth();
  if (sourceWidth == resultWidth)
    return source;
  if (sourceWidth > resultWidth)
    return arith::TruncFOp::create(builder, loc, resultType, source);
  return arith::ExtFOp::create(builder, loc, resultType, source,
                               arith::FastMathFlagsAttr());
}

FailureOr<Value> CastOpLowering::convertBitcast(cir::CastOp op, Value source,
                                                OpBuilder &builder) const {
  Type sourceType = op.getSrc().getType();
  Type resultType = op.getType();
  if (isa<cir::PointerType>(sourceType) && isa<cir::PointerType>(resultType))
    return source;
  if (isAggregateType(sourceType) || isAggregateType(resultType))
    return unsupported(op.getLoc(), "bitcast from " + describe(sourceType) +
                                        " to " + describe(resultType));
  FailureOr<Type> coreType = context.convertType(resultType, op.getLoc());
  if (failed(coreType))
    return failure();
  if (source.getType() == *coreType)
    return source;
  return Value(
      arith::BitcastOp::create(builder, op.getLoc(), *coreType, source));
}

FailureOr<Value> CastOpLowering::convert(cir::CastOp op, Value source,
                                         OpBuilder &builder) const {
  Location loc = op.getLoc();
  Type sourceType = op.getSrc().getType();
  Type resultType = op.getType();
  if (isa<cir::VectorType>(sourceType) || isa<cir::VectorType>(resultType))
    return unsupported(loc, "vector cast from " + describe(sourceType));

  switch (op.getKind()) {
  case cir::CastKind::bitcast:
    return convertBitcast(op, source, builder);
  case cir::CastKind::array_to_ptrdecay:
    return source;
  case cir::CastKind::ptr_to_bool:
  case cir::CastKind::int_to_bool:
    return createIsNonZero(builder, loc, source);
  case cir::CastKind::float_to_bool:
    return createIsNonZeroFloat(builder, loc, source);
  default:
    break;
  }

  FailureOr<Type> coreType = context.convertType(resultType, loc);
  if (failed(coreType))
    return failure();
  switch (op.getKind()) {
  case cir::CastKind::integral:
    return resizeInteger(builder, loc, source,
                         cast<IntegerType>(*coreType).getWidth(),
                         isSignedInteger(sourceType));
  case cir::CastKind::bool_to_int:
  case cir::CastKind::ptr_to_int:
    return resizeInteger(builder, loc, source,
                         cast<IntegerType>(*coreType).getWidth(),
                         /*signExtend=*/false);
  case cir::CastKind::int_to_ptr:
    return resizeInteger(builder, loc, source, addressWidth,
                         /*signExtend=*/false);
  case cir::CastKind::int_to_float:
    if (isSignedInteger(sourceType))
      return Value(arith::SIToFPOp::create(builder, loc, *coreType, source));
    return Value(arith::UIToFPOp::create(builder, loc, *coreType, source));
  case cir::CastKind::bool_to_float:
    return Value(arith::UIToFPOp::create(builder, loc, *coreType, source));
  case cir::CastKind::float_to_int:
    if (isSignedInteger(resultType))
      return Value(arith::FPToSIOp::create(builder, loc, *coreType, source));
    return Value(arith::FPToUIOp::create(builder, loc, *coreType, source));
  case cir::CastKind::floating:
    return createFloatResize(builder, loc, source, *coreType);
  default:
    return unsupported(loc, "cast kind '" +
                                cir::stringifyCastKind(op.getKind()) + "'");
  }
}

void populateCIRConvertCastsPatterns(ConversionContext &context,
                                     RewritePatternSet &patterns) {
  patterns.add<CastOpLowering>(context, patterns.getContext());
}

} // namespace mlir::cirtocore
