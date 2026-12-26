//===- CIRConvertFloatBuiltins.cpp - Float builtins -------------*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "../../ConversionSupport/LibraryCalls.h"
#include "../../ConversionSupport/MemoryAccess.h"
#include "../../ConversionSupport/ScalarBuilder.h"
#include "../../Diagnostics.h"
#include "../CIRConversionPatterns.h"

#include "mlir/Dialect/Math/IR/Math.h"

#include "clang/CIR/Dialect/IR/CIRDialect.h"

namespace mlir::cirtocore {

static bool isScalarOperation(Operation *op) {
  return llvm::none_of(op->getResultTypes(), isAggregateType);
}

static LogicalResult leaveToOtherPatterns(Operation *op,
                                          RewriterBase &rewriter) {
  return rewriter.notifyMatchFailure(op, "not a scalar operation");
}

static Value getRepresentation(OpBuilder &builder, Location loc, Value value) {
  unsigned width = cast<FloatType>(value.getType()).getWidth();
  return arith::BitcastOp::create(builder, loc, builder.getIntegerType(width),
                                  value);
}

namespace {

template <typename SourceOp, typename TargetOp>
struct FloatBuiltinOpLowering : CIRToCorePattern<SourceOp> {
  using CIRToCorePattern<SourceOp>::CIRToCorePattern;

  LogicalResult
  matchAndRewrite(SourceOp op, typename SourceOp::Adaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (!isScalarOperation(op))
      return leaveToOtherPatterns(op, rewriter);
    rewriter.replaceOp(
        op, createTarget(rewriter, op.getLoc(), adaptor.getOperands()));
    return success();
  }

private:
  static Value createTarget(OpBuilder &builder, Location loc,
                            ValueRange operands) {
    if constexpr (TargetOp::template hasTrait<OpTrait::OneOperand>())
      return TargetOp::create(builder, loc, operands[0]);
    else if constexpr (TargetOp::template hasTrait<
                           OpTrait::NOperands<2>::Impl>())
      return TargetOp::create(builder, loc, operands[0], operands[1]);
    else
      return TargetOp::create(builder, loc, operands[0], operands[1],
                              operands[2]);
  }
};

/// `fmaximum` and `fminimum` propagate NaN and order the zeros, as the wasm
/// instructions do. There is no libm function to fall back to for f128.
template <typename SourceOp, typename TargetOp>
struct FloatExtremumOpLowering : CIRToCorePattern<SourceOp> {
  using CIRToCorePattern<SourceOp>::CIRToCorePattern;

  LogicalResult
  matchAndRewrite(SourceOp op, typename SourceOp::Adaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (!isScalarOperation(op))
      return leaveToOtherPatterns(op, rewriter);
    if (adaptor.getLhs().getType().isF128())
      return unsupportedOnType(op, op.getType());
    rewriter.replaceOpWithNewOp<TargetOp>(op, adaptor.getLhs(),
                                          adaptor.getRhs());
    return success();
  }
};

/// wasm has a single rounding mode, to nearest with ties to even, so the
/// functions that round in the current mode are all `roundeven`. For f128 the
/// C library provides that only under the name `rintl`.
template <typename SourceOp>
struct RoundToEvenOpLowering : CIRToCorePattern<SourceOp> {
  using CIRToCorePattern<SourceOp>::CIRToCorePattern;

  LogicalResult
  matchAndRewrite(SourceOp op, typename SourceOp::Adaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (!isScalarOperation(op))
      return leaveToOtherPatterns(op, rewriter);
    Type type = op.getType();
    Value source = adaptor.getSrc();
    if (!source.getType().isF128()) {
      rewriter.replaceOpWithNewOp<math::RoundEvenOp>(op, source);
      return success();
    }
    FailureOr<Value> rounded = callLibraryFunction(
        this->context, rewriter, op.getLoc(), {"rintl", {type}, type}, source);
    if (failed(rounded))
      return failure();
    rewriter.replaceOp(op, *rounded);
    return success();
  }
};

/// The type of the first operand selects the variant of the function.
template <typename SourceOp>
struct MathLibraryOpLowering : CIRToCorePattern<SourceOp> {
  MathLibraryOpLowering(ConversionContext &context, MLIRContext *mlirContext,
                        StringRef doubleName)
      : CIRToCorePattern<SourceOp>(context, mlirContext),
        doubleName(doubleName) {}

  LogicalResult
  matchAndRewrite(SourceOp op, typename SourceOp::Adaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (!isScalarOperation(op))
      return leaveToOtherPatterns(op, rewriter);
    LibraryFunction function;
    function.parameterTypes = llvm::to_vector(op->getOperandTypes());
    function.resultType = op.getResult().getType();
    function.name =
        getMathFunctionName(doubleName, function.parameterTypes.front());
    FailureOr<Value> result =
        callLibraryFunction(this->context, rewriter, op.getLoc(), function,
                            llvm::to_vector(adaptor.getOperands()));
    if (failed(result))
      return failure();
    rewriter.replaceOp(op, *result);
    return success();
  }

private:
  StringRef doubleName;
};

/// `frexp` and `modf` return a second result through a pointer.
template <typename SourceOp>
struct TwoResultMathLibraryOpLowering : CIRToCorePattern<SourceOp> {
  TwoResultMathLibraryOpLowering(ConversionContext &context,
                                 MLIRContext *mlirContext, StringRef doubleName)
      : CIRToCorePattern<SourceOp>(context, mlirContext),
        doubleName(doubleName) {}

  LogicalResult
  matchAndRewrite(SourceOp op, typename SourceOp::Adaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    Type type = op.getSrc().getType();
    Type secondType = op->getResult(1).getType();
    Value slot = createTemporary(this->context, rewriter, loc, secondType);
    FailureOr<Value> first =
        callLibraryFunction(this->context, rewriter, loc,
                            {getMathFunctionName(doubleName, type),
                             {type, cir::PointerType::get(secondType)},
                             type},
                            {adaptor.getSrc(), slot});
    if (failed(first))
      return failure();
    FailureOr<Value> second =
        loadValue(this->context, rewriter, loc, secondType, slot);
    if (failed(second))
      return failure();
    rewriter.replaceOp(op, {*first, *second});
    return success();
  }

private:
  StringRef doubleName;
};

struct SignBitOpLowering : CIRToCorePattern<cir::SignBitOp> {
  using CIRToCorePattern::CIRToCorePattern;

  LogicalResult
  matchAndRewrite(cir::SignBitOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    Value bits = getRepresentation(rewriter, loc, adaptor.getInput());
    rewriter.replaceOp(op, ScalarBuilder(rewriter, loc).isNegative(bits));
    return success();
  }
};

/// Inclusive range of representations, compared as unsigned integers.
struct RepresentationRange {
  APInt first;
  APInt last;
};

} // namespace

/// The representations whose class is in `classes`, as disjoint ranges that
/// do not touch. Every class is a contiguous range because the exponent is
/// stored above the significand and the sign above both.
static SmallVector<RepresentationRange>
getRepresentationRanges(cir::FPClassTest classes,
                        const llvm::fltSemantics &semantics) {
  using cir::FPClassTest;
  APInt minNormal = APFloat::getSmallestNormalized(semantics).bitcastToAPInt();
  APInt infinity = APFloat::getInf(semantics).bitcastToAPInt();
  APInt quietNaN = APFloat::getQNaN(semantics).bitcastToAPInt();
  unsigned width = infinity.getBitWidth();
  APInt zero = APInt::getZero(width);
  APInt signBit = APInt::getSignMask(width);

  struct ClassStart {
    FPClassTest positive;
    FPClassTest negative;
    APInt first;
  };
  const ClassStart classStarts[] = {
      {FPClassTest::PositiveZero, FPClassTest::NegativeZero, zero},
      {FPClassTest::PositiveSubnormal, FPClassTest::NegativeSubnormal,
       zero + 1},
      {FPClassTest::PositiveNormal, FPClassTest::NegativeNormal, minNormal},
      {FPClassTest::PositiveInfinity, FPClassTest::NegativeInfinity, infinity},
      {FPClassTest::SignalingNaN, FPClassTest::SignalingNaN, infinity + 1},
      {FPClassTest::QuietNaN, FPClassTest::QuietNaN, quietNaN},
  };

  SmallVector<RepresentationRange> ranges;
  for (bool isNegative : {false, true}) {
    APInt sign = isNegative ? signBit : zero;
    for (size_t index = 0; index < std::size(classStarts); ++index) {
      const ClassStart &start = classStarts[index];
      if (!bitEnumContainsAny(classes,
                              isNegative ? start.negative : start.positive))
        continue;
      APInt end = index + 1 < std::size(classStarts)
                      ? classStarts[index + 1].first
                      : signBit;
      APInt first = sign | start.first;
      APInt last = sign + end - 1;
      if (!ranges.empty() && ranges.back().last + 1 == first)
        ranges.back().last = last;
      else
        ranges.push_back({first, last});
    }
  }
  return ranges;
}

namespace {

/// Tests the representation instead of comparing floating-point values:
/// comparisons cannot tell signaling from quiet NaNs.
struct IsFPClassOpLowering : CIRToCorePattern<cir::IsFPClassOp> {
  using CIRToCorePattern::CIRToCorePattern;

  LogicalResult
  matchAndRewrite(cir::IsFPClassOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    ScalarBuilder scalars(rewriter, loc);
    auto type = cast<FloatType>(adaptor.getSrc().getType());
    Value bits = getRepresentation(rewriter, loc, adaptor.getSrc());
    Value result;
    for (const RepresentationRange &range :
         getRepresentationRanges(op.getFlags(), type.getFloatSemantics())) {
      Value distance = scalars.sub(bits, scalars.constant(range.first));
      Value inRange =
          scalars.compare(arith::CmpIPredicate::ule, distance,
                          scalars.constant(range.last - range.first));
      result = result ? scalars.bitOr(result, inRange) : inRange;
    }
    if (!result)
      result = scalars.constant(APInt::getZero(1));
    rewriter.replaceOp(op, result);
    return success();
  }
};

} // namespace

void populateCIRConvertFloatBuiltinsPatterns(ConversionContext &context,
                                             RewritePatternSet &patterns) {
  MLIRContext *mlirContext = patterns.getContext();
  patterns.add<FloatBuiltinOpLowering<cir::FAbsOp, math::AbsFOp>,
               FloatBuiltinOpLowering<cir::SqrtOp, math::SqrtOp>,
               FloatBuiltinOpLowering<cir::CeilOp, math::CeilOp>,
               FloatBuiltinOpLowering<cir::FloorOp, math::FloorOp>,
               FloatBuiltinOpLowering<cir::TruncOp, math::TruncOp>,
               FloatBuiltinOpLowering<cir::RoundOp, math::RoundOp>,
               FloatBuiltinOpLowering<cir::SinOp, math::SinOp>,
               FloatBuiltinOpLowering<cir::CosOp, math::CosOp>,
               FloatBuiltinOpLowering<cir::TanOp, math::TanOp>,
               FloatBuiltinOpLowering<cir::ASinOp, math::AsinOp>,
               FloatBuiltinOpLowering<cir::ACosOp, math::AcosOp>,
               FloatBuiltinOpLowering<cir::ATanOp, math::AtanOp>,
               FloatBuiltinOpLowering<cir::SinhOp, math::SinhOp>,
               FloatBuiltinOpLowering<cir::CoshOp, math::CoshOp>,
               FloatBuiltinOpLowering<cir::TanhOp, math::TanhOp>,
               FloatBuiltinOpLowering<cir::ExpOp, math::ExpOp>,
               FloatBuiltinOpLowering<cir::Exp2Op, math::Exp2Op>,
               FloatBuiltinOpLowering<cir::LogOp, math::LogOp>,
               FloatBuiltinOpLowering<cir::Log2Op, math::Log2Op>,
               FloatBuiltinOpLowering<cir::Log10Op, math::Log10Op>>(
      context, mlirContext);
  patterns.add<FloatBuiltinOpLowering<cir::CopysignOp, math::CopySignOp>,
               FloatBuiltinOpLowering<cir::PowOp, math::PowFOp>,
               FloatBuiltinOpLowering<cir::ATan2Op, math::Atan2Op>,
               FloatBuiltinOpLowering<cir::FModOp, arith::RemFOp>,
               FloatBuiltinOpLowering<cir::FMaxNumOp, arith::MaxNumFOp>,
               FloatBuiltinOpLowering<cir::FMinNumOp, arith::MinNumFOp>,
               FloatBuiltinOpLowering<cir::FMAOp, math::FmaOp>,
               FloatExtremumOpLowering<cir::FMaximumOp, arith::MaximumFOp>,
               FloatExtremumOpLowering<cir::FMinimumOp, arith::MinimumFOp>>(
      context, mlirContext);
  patterns.add<RoundToEvenOpLowering<cir::RintOp>,
               RoundToEvenOpLowering<cir::NearbyintOp>,
               RoundToEvenOpLowering<cir::RoundEvenOp>>(context, mlirContext);
  patterns.add<MathLibraryOpLowering<cir::Exp10Op>>(context, mlirContext,
                                                    "exp10");
  patterns.add<MathLibraryOpLowering<cir::LdexpOp>>(context, mlirContext,
                                                    "ldexp");
  patterns.add<MathLibraryOpLowering<cir::LroundOp>>(context, mlirContext,
                                                     "lround");
  patterns.add<MathLibraryOpLowering<cir::LlroundOp>>(context, mlirContext,
                                                      "llround");
  patterns.add<MathLibraryOpLowering<cir::LrintOp>>(context, mlirContext,
                                                    "lrint");
  patterns.add<MathLibraryOpLowering<cir::LlrintOp>>(context, mlirContext,
                                                     "llrint");
  patterns.add<TwoResultMathLibraryOpLowering<cir::FrexpOp>>(
      context, mlirContext, "frexp");
  patterns.add<TwoResultMathLibraryOpLowering<cir::ModfOp>>(
      context, mlirContext, "modf");
  patterns.add<SignBitOpLowering, IsFPClassOpLowering>(context, mlirContext);
}

} // namespace mlir::cirtocore
