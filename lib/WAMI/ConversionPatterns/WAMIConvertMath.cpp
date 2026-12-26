//===- WAMIConvertMath.cpp - Math to WasmSSA conversion --------*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "../WasmNumericTypes.h"
#include "WAMIConversionPatterns.h"
#include "WAMIConversionUtils.h"

#include "WAMI/WAMIOps.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/WasmSSA/IR/WasmSSA.h"

namespace mlir::wami {

namespace {

template <typename MathOp, typename WasmOp>
struct FloatUnaryOpLowering : public OpConversionPattern<MathOp> {
  using OpConversionPattern<MathOp>::OpConversionPattern;
  using OpAdaptor = typename OpConversionPattern<MathOp>::OpAdaptor;

  LogicalResult
  matchAndRewrite(MathOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (!isWasmFloat(op.getType()))
      return rewriter.notifyMatchFailure(op, "unsupported float type");
    rewriter.replaceOpWithNewOp<WasmOp>(op, op.getType(), adaptor.getOperand());
    return success();
  }
};
using SqrtOpLowering = FloatUnaryOpLowering<math::SqrtOp, wasmssa::SqrtOp>;
using AbsFOpLowering = FloatUnaryOpLowering<math::AbsFOp, wasmssa::AbsOp>;
using CeilOpLowering = FloatUnaryOpLowering<math::CeilOp, wasmssa::CeilOp>;
using FloorOpLowering = FloatUnaryOpLowering<math::FloorOp, wasmssa::FloorOp>;
using TruncOpLowering = FloatUnaryOpLowering<math::TruncOp, wasmssa::TruncOp>;
using RoundEvenOpLowering =
    FloatUnaryOpLowering<math::RoundEvenOp, wasmssa::NearestOp>;

/// Counting leading or trailing zeros of a narrow integer would count bits that
/// are not part of its type, so only i32 and i64 are accepted.
template <typename MathOp, typename WasmOp>
struct BitCountOpLowering : public OpConversionPattern<MathOp> {
  using OpConversionPattern<MathOp>::OpConversionPattern;
  using OpAdaptor = typename OpConversionPattern<MathOp>::OpAdaptor;

  LogicalResult
  matchAndRewrite(MathOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (!isWasmInteger(op.getType()))
      return rewriter.notifyMatchFailure(
          op, "bit counting is supported on i32 and i64");
    rewriter.replaceOpWithNewOp<WasmOp>(op, op.getType(), adaptor.getOperand());
    return success();
  }
};
using CountLeadingZerosOpLowering =
    BitCountOpLowering<math::CountLeadingZerosOp, wasmssa::ClzOp>;
using CountTrailingZerosOpLowering =
    BitCountOpLowering<math::CountTrailingZerosOp, wasmssa::CtzOp>;
using CtPopOpLowering = BitCountOpLowering<math::CtPopOp, wasmssa::PopCntOp>;

struct CopySignOpLowering : public OpConversionPattern<math::CopySignOp> {
  using OpConversionPattern<math::CopySignOp>::OpConversionPattern;

  LogicalResult
  matchAndRewrite(math::CopySignOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (!isWasmFloat(op.getType()))
      return rewriter.notifyMatchFailure(op, "unsupported float type");
    rewriter.replaceOpWithNewOp<wasmssa::CopySignOp>(
        op, op.getType(), adaptor.getLhs(), adaptor.getRhs());
    return success();
  }
};

struct AbsIOpLowering : public OpConversionPattern<math::AbsIOp> {
  using OpConversionPattern<math::AbsIOp>::OpConversionPattern;

  LogicalResult
  matchAndRewrite(math::AbsIOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    Type type = op.getType();
    if (!isWasmInteger(type))
      return rewriter.notifyMatchFailure(
          op, "integer absolute value is supported on i32 and i64");
    Value operand = adaptor.getOperand();
    Value zero = createZeroConstant(type, loc, rewriter);
    Value negated = wasmssa::SubOp::create(rewriter, loc, zero, operand);
    Value isNegative = wasmssa::GtSIOp::create(
        rewriter, loc, rewriter.getI32Type(), zero, operand);
    rewriter.replaceOpWithNewOp<SelectOp>(op, type, negated, operand,
                                          isNegative);
    return success();
  }
};

enum class FloatClass { NaN, Infinite, Finite };

template <typename MathOp, FloatClass floatClass>
struct FloatClassOpLowering : public OpConversionPattern<MathOp> {
  using OpConversionPattern<MathOp>::OpConversionPattern;
  using OpAdaptor = typename OpConversionPattern<MathOp>::OpAdaptor;

  LogicalResult
  matchAndRewrite(MathOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    Value operand = adaptor.getOperand();
    Type type = operand.getType();
    Type i32Type = rewriter.getI32Type();
    if (!isWasmFloat(type))
      return rewriter.notifyMatchFailure(op, "unsupported float type");

    if (floatClass == FloatClass::NaN) {
      rewriter.replaceOpWithNewOp<wasmssa::NeOp>(op, i32Type, operand, operand);
      return success();
    }
    APFloat infinityValue =
        APFloat::getInf(cast<FloatType>(type).getFloatSemantics());
    Value infinity = wasmssa::ConstOp::create(
        rewriter, loc, rewriter.getFloatAttr(type, infinityValue));
    Value magnitude = wasmssa::AbsOp::create(rewriter, loc, type, operand);
    if (floatClass == FloatClass::Infinite)
      rewriter.replaceOpWithNewOp<wasmssa::EqOp>(op, i32Type, magnitude,
                                                 infinity);
    else
      rewriter.replaceOpWithNewOp<wasmssa::LtOp>(op, i32Type, magnitude,
                                                 infinity);
    return success();
  }
};
using IsNaNOpLowering = FloatClassOpLowering<math::IsNaNOp, FloatClass::NaN>;
using IsInfOpLowering =
    FloatClassOpLowering<math::IsInfOp, FloatClass::Infinite>;
using IsFiniteOpLowering =
    FloatClassOpLowering<math::IsFiniteOp, FloatClass::Finite>;

} // namespace

void populateWAMIConvertMathPatterns(TypeConverter &typeConverter,
                                     RewritePatternSet &patterns) {
  MLIRContext *context = patterns.getContext();
  patterns.add<SqrtOpLowering, AbsFOpLowering, CeilOpLowering, FloorOpLowering,
               TruncOpLowering, RoundEvenOpLowering,
               CountLeadingZerosOpLowering, CountTrailingZerosOpLowering,
               CtPopOpLowering, CopySignOpLowering, AbsIOpLowering,
               IsNaNOpLowering, IsInfOpLowering, IsFiniteOpLowering>(
      typeConverter, context);
}

} // namespace mlir::wami
