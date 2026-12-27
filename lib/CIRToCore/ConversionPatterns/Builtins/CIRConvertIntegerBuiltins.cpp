//===- CIRConvertIntegerBuiltins.cpp - Integer builtins ---------*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "../../ConversionSupport/ConversionUtils.h"
#include "../../ConversionSupport/ScalarBuilder.h"
#include "../../Diagnostics.h"
#include "../CIRConversionPatterns.h"

#include "mlir/Dialect/Math/IR/Math.h"

#include "clang/CIR/Dialect/IR/CIRDialect.h"

#include "llvm/Support/MathExtras.h"

namespace mlir::cirtocore {

/// Reverses the order of the `unitWidth`-bit units of `value` by swapping
/// neighbouring groups of 1, 2, 4, ... units.
static Value reverseUnits(ScalarBuilder scalars, Value value,
                          unsigned unitWidth) {
  unsigned width = ScalarBuilder::widthOf(value);
  assert(llvm::isPowerOf2_32(width) && "groups must pair up");
  for (unsigned group = unitWidth; group < width; group *= 2) {
    APInt lowGroups =
        APInt::getSplat(width, APInt::getLowBitsSet(2 * group, group));
    Value low = scalars.mask(value, lowGroups);
    Value high = scalars.mask(
        scalars.shiftRight(value, group, /*isSigned=*/false), lowGroups);
    value = scalars.bitOr(scalars.shiftLeft(low, group), high);
  }
  return value;
}

namespace {

enum class ShiftDirection { Left, Right };

} // namespace

/// Shifts the concatenation `high:low` by `amount` modulo the operand width and
/// returns its high half (left) or low half (right). The bits that cross over
/// are shifted in two steps because their distance can be the whole width.
static Value createFunnelShift(ScalarBuilder scalars, ShiftDirection direction,
                               Value high, Value low, Value amount) {
  unsigned width = ScalarBuilder::widthOf(high);
  Value one = scalars.constantLike(high, 1);
  Value lastBit = scalars.constantLike(high, width - 1);
  Value distance = scalars.remainder(amount, width);
  Value complement = scalars.sub(lastBit, distance);
  if (direction == ShiftDirection::Left) {
    Value crossing =
        scalars.shiftRight(scalars.shiftRight(low, one, /*isSigned=*/false),
                           complement, /*isSigned=*/false);
    return scalars.bitOr(scalars.shiftLeft(high, distance), crossing);
  }
  Value crossing = scalars.shiftLeft(scalars.shiftLeft(high, one), complement);
  return scalars.bitOr(scalars.shiftRight(low, distance, /*isSigned=*/false),
                       crossing);
}

namespace {

template <typename SourceOp>
struct IntegerPattern : CIRToCorePattern<SourceOp> {
  using CIRToCorePattern<SourceOp>::CIRToCorePattern;

  LogicalResult
  matchAndRewrite(SourceOp op, typename SourceOp::Adaptor adaptor,
                  ConversionPatternRewriter &rewriter) const final {
    if (!isa<cir::IntType>(op.getResult().getType()))
      return rewriter.notifyMatchFailure(op, "not a scalar integer operation");
    rewriter.replaceOp(op, convert(op, adaptor, rewriter));
    return success();
  }

  virtual Value convert(SourceOp op, typename SourceOp::Adaptor adaptor,
                        OpBuilder &builder) const = 0;
};

/// The core operations define the result for zero, so `poison_zero` and
/// `min_is_poison` need no attention.
template <typename SourceOp, typename TargetOp>
struct UnaryIntegerOpLowering : IntegerPattern<SourceOp> {
  using IntegerPattern<SourceOp>::IntegerPattern;

  Value convert(SourceOp op, typename SourceOp::Adaptor adaptor,
                OpBuilder &builder) const override {
    return TargetOp::create(builder, op.getLoc(), adaptor.getOperands()[0]);
  }
};

/// Number of bits after the sign bit that are copies of it.
struct ClrsbOpLowering : IntegerPattern<cir::BitClrsbOp> {
  using IntegerPattern::IntegerPattern;

  Value convert(cir::BitClrsbOp op, OpAdaptor adaptor,
                OpBuilder &builder) const override {
    ScalarBuilder scalars(builder, op.getLoc());
    Value input = adaptor.getInput();
    Value isNegative = scalars.isNegative(input);
    Value complement = scalars.bitNot(input);
    Value magnitude = scalars.select(isNegative, complement, input);
    Value leadingZeros =
        math::CountLeadingZerosOp::create(builder, op.getLoc(), magnitude);
    return scalars.sub(leadingZeros, scalars.constantLike(input, 1));
  }
};

/// One plus the index of the lowest set bit, or zero when there is none.
struct FfsOpLowering : IntegerPattern<cir::BitFfsOp> {
  using IntegerPattern::IntegerPattern;

  Value convert(cir::BitFfsOp op, OpAdaptor adaptor,
                OpBuilder &builder) const override {
    ScalarBuilder scalars(builder, op.getLoc());
    Value input = adaptor.getInput();
    Value trailingZeros =
        math::CountTrailingZerosOp::create(builder, op.getLoc(), input);
    Value position = scalars.add(trailingZeros, scalars.constantLike(input, 1));
    return scalars.select(scalars.isZero(input), input, position);
  }
};

struct ParityOpLowering : IntegerPattern<cir::BitParityOp> {
  using IntegerPattern::IntegerPattern;

  Value convert(cir::BitParityOp op, OpAdaptor adaptor,
                OpBuilder &builder) const override {
    ScalarBuilder scalars(builder, op.getLoc());
    Value setBits =
        math::CtPopOp::create(builder, op.getLoc(), adaptor.getInput());
    return scalars.bitAnd(setBits, scalars.constantLike(setBits, 1));
  }
};

/// Reverses the units of an integer of any width. The units of the next power
/// of two pair up; the reversal moves the ones added on top to the bottom, from
/// where they are shifted out.
template <typename SourceOp, unsigned unitWidth>
struct ReverseOpLowering : IntegerPattern<SourceOp> {
  using IntegerPattern<SourceOp>::IntegerPattern;

  Value convert(SourceOp op, typename SourceOp::Adaptor adaptor,
                OpBuilder &builder) const override {
    Location loc = op.getLoc();
    ScalarBuilder scalars(builder, loc);
    Value input = adaptor.getInput();
    unsigned width = ScalarBuilder::widthOf(input);
    unsigned pairedWidth = llvm::PowerOf2Ceil(width);
    if (width == pairedWidth)
      return reverseUnits(scalars, input, unitWidth);
    Value widened =
        resizeInteger(builder, loc, input, pairedWidth, /*signExtend=*/false);
    Value reversed = scalars.shiftRight(
        reverseUnits(scalars, widened, unitWidth), pairedWidth - width,
        /*isSigned=*/false);
    return resizeInteger(builder, loc, reversed, width, /*signExtend=*/false);
  }
};

template <typename SourceOp, ShiftDirection direction>
struct FunnelShiftOpLowering : IntegerPattern<SourceOp> {
  using IntegerPattern<SourceOp>::IntegerPattern;

  Value convert(SourceOp op, typename SourceOp::Adaptor adaptor,
                OpBuilder &builder) const override {
    return createFunnelShift(ScalarBuilder(builder, op.getLoc()), direction,
                             adaptor.getA(), adaptor.getB(), adaptor.getC());
  }
};

struct RotateOpLowering : IntegerPattern<cir::RotateOp> {
  using IntegerPattern::IntegerPattern;

  Value convert(cir::RotateOp op, OpAdaptor adaptor,
                OpBuilder &builder) const override {
    return createFunnelShift(
        ScalarBuilder(builder, op.getLoc()),
        op.isRotateLeft() ? ShiftDirection::Left : ShiftDirection::Right,
        adaptor.getInput(), adaptor.getInput(), adaptor.getAmount());
  }
};

struct CheckedResult {
  Value wrapped;
  Value overflow;
};

struct CheckedAdd {
  static unsigned exactWidth(unsigned operandWidth) { return operandWidth + 1; }

  static Value createWrapped(OpBuilder &builder, Location loc, Value lhs,
                             Value rhs) {
    return ScalarBuilder(builder, loc).add(lhs, rhs);
  }

  static CheckedResult create(OpBuilder &builder, Location loc, Value lhs,
                              Value rhs, bool isSigned) {
    ScalarBuilder scalars(builder, loc);
    Value sum = scalars.add(lhs, rhs);
    if (!isSigned)
      return {sum, scalars.unsignedLess(sum, lhs)};
    Value lhsSignChanged = scalars.bitXor(lhs, sum);
    Value rhsSignChanged = scalars.bitXor(rhs, sum);
    Value signChanged = scalars.bitAnd(lhsSignChanged, rhsSignChanged);
    return {sum, scalars.isNegative(signChanged)};
  }
};

struct CheckedSub {
  static unsigned exactWidth(unsigned operandWidth) { return operandWidth + 1; }

  static Value createWrapped(OpBuilder &builder, Location loc, Value lhs,
                             Value rhs) {
    return ScalarBuilder(builder, loc).sub(lhs, rhs);
  }

  static CheckedResult create(OpBuilder &builder, Location loc, Value lhs,
                              Value rhs, bool isSigned) {
    ScalarBuilder scalars(builder, loc);
    Value difference = scalars.sub(lhs, rhs);
    if (!isSigned)
      return {difference, scalars.unsignedLess(lhs, rhs)};
    Value signsDiffer = scalars.bitXor(lhs, rhs);
    Value lhsSignChanged = scalars.bitXor(lhs, difference);
    Value signChanged = scalars.bitAnd(signsDiffer, lhsSignChanged);
    return {difference, scalars.isNegative(signChanged)};
  }
};

struct CheckedMul {
  static unsigned exactWidth(unsigned operandWidth) { return 2 * operandWidth; }

  static Value createWrapped(OpBuilder &builder, Location loc, Value lhs,
                             Value rhs) {
    return ScalarBuilder(builder, loc).mul(lhs, rhs);
  }

  static CheckedResult create(OpBuilder &builder, Location loc, Value lhs,
                              Value rhs, bool isSigned) {
    unsigned width = ScalarBuilder::widthOf(lhs);
    if (2 * width <= maxIntegerWidth)
      return multiplyExactly(builder, loc, lhs, rhs, isSigned);
    return checkByDividing(builder, loc, lhs, rhs, isSigned);
  }

private:
  static CheckedResult multiplyExactly(OpBuilder &builder, Location loc,
                                       Value lhs, Value rhs, bool isSigned) {
    ScalarBuilder scalars(builder, loc);
    unsigned width = ScalarBuilder::widthOf(lhs);
    Value wideLhs = resizeInteger(builder, loc, lhs, 2 * width, isSigned);
    Value wideRhs = resizeInteger(builder, loc, rhs, 2 * width, isSigned);
    Value exact = scalars.mul(wideLhs, wideRhs);
    Value wrapped = resizeInteger(builder, loc, exact, width, isSigned);
    Value extended = resizeInteger(builder, loc, wrapped, 2 * width, isSigned);
    return {wrapped, scalars.notEqual(extended, exact)};
  }

  /// The product is exact iff dividing it by one factor gives the other. The
  /// factors 0 and -1 are replaced because division by them can trap; they
  /// overflow never and only for the minimum value.
  static CheckedResult checkByDividing(OpBuilder &builder, Location loc,
                                       Value lhs, Value rhs, bool isSigned) {
    ScalarBuilder scalars(builder, loc);
    unsigned width = ScalarBuilder::widthOf(lhs);
    Value product = scalars.mul(lhs, rhs);
    Value one = scalars.constantLike(lhs, 1);
    Value isZero = scalars.isZero(lhs);
    Value divisor = scalars.select(isZero, one, lhs);
    Value never = scalars.constant(APInt::getZero(1));
    if (!isSigned) {
      Value quotient = arith::DivUIOp::create(builder, loc, product, divisor);
      return {product,
              scalars.select(isZero, never, scalars.notEqual(quotient, rhs))};
    }
    Value isMinusOne = scalars.equal(lhs, scalars.allOnesLike(lhs));
    divisor = scalars.select(isMinusOne, one, divisor);
    Value quotient = arith::DivSIOp::create(builder, loc, product, divisor);
    Value minimum = scalars.constant(APInt::getSignedMinValue(width));
    Value negationOverflows = scalars.equal(rhs, minimum);
    Value isInexact = scalars.notEqual(quotient, rhs);
    Value overflow = scalars.select(isMinusOne, negationOverflows, isInexact);
    return {product, scalars.select(isZero, never, overflow)};
  }
};

/// Computes in the narrowest type that represents all values of the operand
/// and the result type, then checks that the result survives the conversion
/// to its own type.
template <typename SourceOp, typename CheckedOp>
struct OverflowOpLowering : CIRToCorePattern<SourceOp> {
  using CIRToCorePattern<SourceOp>::CIRToCorePattern;

  LogicalResult
  matchAndRewrite(SourceOp op, typename SourceOp::Adaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    unsigned operandWidth = op.getLhs().getType().getWidth();
    bool operandSigned = op.getLhs().getType().isSigned();
    Type resultType = op.getResult().getType();
    auto resultInteger = dyn_cast<cir::IntType>(resultType);
    if (!resultInteger && !isa<cir::BoolType>(resultType))
      return rewriter.notifyMatchFailure(op, "not a scalar integer operation");
    unsigned resultWidth = resultInteger ? resultInteger.getWidth() : 1;
    bool resultSigned = isSignedInteger(resultType);

    bool isSigned = operandSigned || resultSigned;
    unsigned width = std::max(operandWidth + (isSigned && !operandSigned),
                              resultWidth + (isSigned && !resultSigned));
    if (resultWidth == maxIntegerWidth && operandSigned && !resultSigned &&
        CheckedOp::exactWidth(operandWidth) <= maxIntegerWidth) {
      auto [result, overflow] =
          computeExactly(rewriter, loc, adaptor.getLhs(), adaptor.getRhs());
      rewriter.replaceOp(op, {result, overflow});
      return success();
    }
    if (width > maxIntegerWidth)
      return unsupported(loc, "overflow check that needs " + Twine(width) +
                                  "-bit arithmetic");

    Value lhs =
        resizeInteger(rewriter, loc, adaptor.getLhs(), width, operandSigned);
    Value rhs =
        resizeInteger(rewriter, loc, adaptor.getRhs(), width, operandSigned);
    CheckedResult checked =
        CheckedOp::create(rewriter, loc, lhs, rhs, isSigned);
    Value result = resizeInteger(rewriter, loc, checked.wrapped, resultWidth,
                                 /*signExtend=*/false);
    Value overflow = checked.overflow;
    if (resultWidth < width) {
      ScalarBuilder scalars(rewriter, loc);
      Value extended =
          resizeInteger(rewriter, loc, result, width, resultSigned);
      overflow =
          scalars.bitOr(overflow, scalars.notEqual(extended, checked.wrapped));
    }
    rewriter.replaceOp(op, {result, overflow});
    return success();
  }

private:
  /// The exact result of signed operands fits in the widest signed type, so an
  /// unsigned result of the same width lacks the negative values only.
  static CheckedResult computeExactly(OpBuilder &builder, Location loc,
                                      Value lhs, Value rhs) {
    Value wideLhs = resizeInteger(builder, loc, lhs, maxIntegerWidth,
                                  /*signExtend=*/true);
    Value wideRhs = resizeInteger(builder, loc, rhs, maxIntegerWidth,
                                  /*signExtend=*/true);
    Value exact = CheckedOp::createWrapped(builder, loc, wideLhs, wideRhs);
    return {exact, ScalarBuilder(builder, loc).isNegative(exact)};
  }
};

enum class UnsignedLimit { Zero, Maximum };

template <typename SourceOp, typename CheckedOp, UnsignedLimit unsignedLimit>
struct SaturatingOpLowering : IntegerPattern<SourceOp> {
  using IntegerPattern<SourceOp>::IntegerPattern;

  Value convert(SourceOp op, typename SourceOp::Adaptor adaptor,
                OpBuilder &builder) const override {
    Location loc = op.getLoc();
    ScalarBuilder scalars(builder, loc);
    Value lhs = adaptor.getLhs();
    unsigned width = ScalarBuilder::widthOf(lhs);
    bool isSigned = isSignedInteger(op.getType());
    CheckedResult checked =
        CheckedOp::create(builder, loc, lhs, adaptor.getRhs(), isSigned);
    Value limit;
    if (isSigned) {
      Value isNegative = scalars.isNegative(lhs);
      Value minimum = scalars.constant(APInt::getSignedMinValue(width));
      Value maximum = scalars.constant(APInt::getSignedMaxValue(width));
      limit = scalars.select(isNegative, minimum, maximum);
    } else {
      limit = unsignedLimit == UnsignedLimit::Maximum
                  ? scalars.allOnesLike(lhs)
                  : scalars.constantLike(lhs, 0);
    }
    return scalars.select(checked.overflow, limit, checked.wrapped);
  }
};

} // namespace

void populateCIRConvertIntegerBuiltinsPatterns(ConversionContext &context,
                                               RewritePatternSet &patterns) {
  MLIRContext *mlirContext = patterns.getContext();
  patterns
      .add<UnaryIntegerOpLowering<cir::AbsOp, math::AbsIOp>,
           UnaryIntegerOpLowering<cir::BitClzOp, math::CountLeadingZerosOp>,
           UnaryIntegerOpLowering<cir::BitCtzOp, math::CountTrailingZerosOp>,
           UnaryIntegerOpLowering<cir::BitPopcountOp, math::CtPopOp>,
           ClrsbOpLowering, FfsOpLowering, ParityOpLowering>(context,
                                                             mlirContext);
  patterns.add<ReverseOpLowering<cir::BitReverseOp, 1>,
               ReverseOpLowering<cir::ByteSwapOp, 8>, RotateOpLowering,
               FunnelShiftOpLowering<cir::FshlOp, ShiftDirection::Left>,
               FunnelShiftOpLowering<cir::FshrOp, ShiftDirection::Right>>(
      context, mlirContext);
  patterns.add<
      OverflowOpLowering<cir::AddOverflowOp, CheckedAdd>,
      OverflowOpLowering<cir::SubOverflowOp, CheckedSub>,
      OverflowOpLowering<cir::MulOverflowOp, CheckedMul>,
      SaturatingOpLowering<cir::AddSatOp, CheckedAdd, UnsignedLimit::Maximum>,
      SaturatingOpLowering<cir::SubSatOp, CheckedSub, UnsignedLimit::Zero>>(
      context, mlirContext);
}

} // namespace mlir::cirtocore
