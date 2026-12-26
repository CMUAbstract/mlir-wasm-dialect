//===- WAMIConvertArith.cpp - Arith to WasmSSA conversion -------*- C++ -*-===//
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
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/UB/IR/UBOps.h"
#include "mlir/Dialect/WasmSSA/IR/WasmSSA.h"

namespace mlir::wami {

/// Returns the number of bits above an integer of type `type` in the
/// WebAssembly type that holds it. WebAssembly values hold narrow integers
/// zero-extended.
static unsigned getNumUpperBits(Type type, Type wasmType) {
  auto intType = dyn_cast<IntegerType>(type);
  return intType ? wasmType.getIntOrFloatBitWidth() - intType.getWidth() : 0;
}

/// Returns true if `value` is a constant or masked by a constant that has no
/// bit set at position `numLowBits` or above.
static bool fitsInLowBits(Value value, unsigned numLowBits) {
  auto isFittingConstant = [&](Value operand) {
    auto constOp = operand.getDefiningOp<wasmssa::ConstOp>();
    return constOp &&
           cast<IntegerAttr>(constOp.getValue()).getValue().isIntN(numLowBits);
  };
  if (auto andOp = value.getDefiningOp<wasmssa::AndOp>())
    return isFittingConstant(andOp.getLhs()) ||
           isFittingConstant(andOp.getRhs());
  return isFittingConstant(value);
}

/// Clears the bits of `value` that are not part of its source type `type`.
static Value clearUpperBits(Value value, Type type, Location loc,
                            ConversionPatternRewriter &rewriter) {
  Type wasmType = value.getType();
  unsigned numUpperBits = getNumUpperBits(type, wasmType);
  if (numUpperBits == 0 || fitsInLowBits(value, type.getIntOrFloatBitWidth()))
    return value;
  unsigned width = wasmType.getIntOrFloatBitWidth();
  Value mask = wasmssa::ConstOp::create(
      rewriter, loc,
      rewriter.getIntegerAttr(
          wasmType, APInt::getLowBitsSet(width, width - numUpperBits)));
  return wasmssa::AndOp::create(rewriter, loc, wasmType, value, mask);
}

/// Copies the sign bit of `value`, which has the source type `type`, to the
/// bits above it.
static Value signExtend(Value value, Type type, Location loc,
                        ConversionPatternRewriter &rewriter) {
  Type wasmType = value.getType();
  unsigned numUpperBits = getNumUpperBits(type, wasmType);
  if (numUpperBits == 0 ||
      fitsInLowBits(value, type.getIntOrFloatBitWidth() - 1))
    return value;
  Value shift = wasmssa::ConstOp::create(
      rewriter, loc, rewriter.getIntegerAttr(wasmType, numUpperBits));
  Value shifted = wasmssa::ShLOp::create(rewriter, loc, wasmType, value, shift);
  return wasmssa::ShRSOp::create(rewriter, loc, wasmType, shifted, shift);
}

template <typename WasmCmpOp, typename ArithCmpOp>
static LogicalResult replaceWithCmp(ArithCmpOp op,
                                    typename ArithCmpOp::Adaptor adaptor,
                                    ConversionPatternRewriter &rewriter) {
  rewriter.replaceOpWithNewOp<WasmCmpOp>(op, rewriter.getI32Type(),
                                         adaptor.getLhs(), adaptor.getRhs());
  return success();
}

/// Replaces `op` with a comparison of its operands as signed integers.
template <typename WasmCmpOp>
static LogicalResult replaceWithSignedCmp(arith::CmpIOp op,
                                          arith::CmpIOp::Adaptor adaptor,
                                          ConversionPatternRewriter &rewriter) {
  Type type = op.getLhs().getType();
  Value lhs = signExtend(adaptor.getLhs(), type, op.getLoc(), rewriter);
  Value rhs = signExtend(adaptor.getRhs(), type, op.getLoc(), rewriter);
  rewriter.replaceOpWithNewOp<WasmCmpOp>(op, rewriter.getI32Type(), lhs, rhs);
  return success();
}

/// Replaces `op` with the negation of a comparison that is false if an operand
/// is NaN, so that the result is true for NaN.
template <typename WasmCmpOp>
static LogicalResult
replaceWithNegatedCmp(arith::CmpFOp op, arith::CmpFOp::Adaptor adaptor,
                      ConversionPatternRewriter &rewriter) {
  Value cmp = WasmCmpOp::create(rewriter, op.getLoc(), rewriter.getI32Type(),
                                adaptor.getLhs(), adaptor.getRhs());
  rewriter.replaceOpWithNewOp<wasmssa::EqzOp>(op, cmp);
  return success();
}

/// WebAssembly ne is true if an operand is NaN, lt and gt are false.
static Value createIsLessOrGreater(Value lhs, Value rhs, Location loc,
                                   ConversionPatternRewriter &rewriter) {
  Type i32Type = rewriter.getI32Type();
  Value isLess = wasmssa::LtOp::create(rewriter, loc, i32Type, lhs, rhs);
  Value isGreater = wasmssa::GtOp::create(rewriter, loc, i32Type, lhs, rhs);
  return wasmssa::OrOp::create(rewriter, loc, i32Type, isLess, isGreater);
}

static Value extendToI64(Value value, bool isSigned, Location loc,
                         ConversionPatternRewriter &rewriter) {
  Type i64Type = rewriter.getI64Type();
  if (isSigned)
    return wasmssa::ExtendSI32Op::create(rewriter, loc, i64Type, value);
  return wasmssa::ExtendUI32Op::create(rewriter, loc, i64Type, value);
}

static constexpr char unsupportedResultType[] = "unsupported result type";
static constexpr char unsupportedExtension[] = "unsupported extension";
static constexpr char unsupportedTruncation[] = "unsupported truncation";
static constexpr char unsupportedIndexCast[] = "unsupported index cast";

namespace {

template <typename SrcOp, typename TgtOp>
struct BinaryOpLowering : public OpConversionPattern<SrcOp> {
  using OpConversionPattern<SrcOp>::OpConversionPattern;

  LogicalResult
  matchAndRewrite(SrcOp op, typename SrcOp::Adaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto resultType =
        this->getTypeConverter()->convertType(op.getResult().getType());
    rewriter.replaceOpWithNewOp<TgtOp>(op, resultType, adaptor.getLhs(),
                                       adaptor.getRhs());
    return success();
  }
};

/// If `isSigned`, the integer operand or result is signed.
template <typename SrcOp, typename TgtOp, bool isSigned = false>
struct UnaryOpLowering : public OpConversionPattern<SrcOp> {
  using OpConversionPattern<SrcOp>::OpConversionPattern;

  LogicalResult
  matchAndRewrite(SrcOp op, typename SrcOp::Adaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto resultType =
        this->getTypeConverter()->convertType(op.getResult().getType());
    if (!resultType)
      return rewriter.notifyMatchFailure(op, unsupportedResultType);

    Location loc = op.getLoc();
    Value input = adaptor.getOperands().front();
    if (isSigned)
      input = signExtend(input, op->getOperand(0).getType(), loc, rewriter);
    Value result = TgtOp::create(rewriter, loc, resultType, input);
    if (isSigned)
      result = clearUpperBits(result, op.getType(), loc, rewriter);
    rewriter.replaceOp(op, result);
    return success();
  }
};

/// Lowers an integer operation whose result may not fit the source type. If
/// `isSigned`, the operands are signed.
template <typename SrcOp, typename TgtOp, bool isSigned = false>
struct WrappingOpLowering : public OpConversionPattern<SrcOp> {
  using OpConversionPattern<SrcOp>::OpConversionPattern;

  LogicalResult
  matchAndRewrite(SrcOp op, typename SrcOp::Adaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    Type type = op.getType();
    Value lhs = adaptor.getLhs();
    Value rhs = adaptor.getRhs();
    if (isSigned) {
      lhs = signExtend(lhs, type, loc, rewriter);
      // Shift amounts are unsigned.
      if (!isa<arith::ShRSIOp>(op))
        rhs = signExtend(rhs, type, loc, rewriter);
    }
    Value result = TgtOp::create(rewriter, loc, lhs.getType(), lhs, rhs);
    rewriter.replaceOp(op, clearUpperBits(result, type, loc, rewriter));
    return success();
  }
};

using AddIOpLowering = WrappingOpLowering<arith::AddIOp, wasmssa::AddOp>;
using AddFOpLowering = BinaryOpLowering<arith::AddFOp, wasmssa::AddOp>;
using SubIOpLowering = WrappingOpLowering<arith::SubIOp, wasmssa::SubOp>;
using SubFOpLowering = BinaryOpLowering<arith::SubFOp, wasmssa::SubOp>;
using MulIOpLowering = WrappingOpLowering<arith::MulIOp, wasmssa::MulOp>;
using MulFOpLowering = BinaryOpLowering<arith::MulFOp, wasmssa::MulOp>;

using DivSIOpLowering =
    WrappingOpLowering<arith::DivSIOp, wasmssa::DivSIOp, /*isSigned=*/true>;
using DivUIOpLowering = BinaryOpLowering<arith::DivUIOp, wasmssa::DivUIOp>;
using DivFOpLowering = BinaryOpLowering<arith::DivFOp, wasmssa::DivOp>;

using RemSIOpLowering =
    WrappingOpLowering<arith::RemSIOp, wasmssa::RemSIOp, /*isSigned=*/true>;
using RemUIOpLowering = BinaryOpLowering<arith::RemUIOp, wasmssa::RemUIOp>;

using AndIOpLowering = BinaryOpLowering<arith::AndIOp, wasmssa::AndOp>;
using OrIOpLowering = BinaryOpLowering<arith::OrIOp, wasmssa::OrOp>;
using XOrIOpLowering = BinaryOpLowering<arith::XOrIOp, wasmssa::XOrOp>;

using ShLIOpLowering = WrappingOpLowering<arith::ShLIOp, wasmssa::ShLOp>;
using ShRSIOpLowering =
    WrappingOpLowering<arith::ShRSIOp, wasmssa::ShRSOp, /*isSigned=*/true>;
using ShRUIOpLowering = BinaryOpLowering<arith::ShRUIOp, wasmssa::ShRUOp>;

// minimumf/maximumf - IEEE 754-2019 minimum/maximum (propagate NaN)
// WebAssembly min/max also propagate NaN, so direct mapping is correct.
// Reference: https://github.com/WebAssembly/design/issues/1548
using MinimumFOpLowering = BinaryOpLowering<arith::MinimumFOp, wasmssa::MinOp>;
using MaximumFOpLowering = BinaryOpLowering<arith::MaximumFOp, wasmssa::MaxOp>;

using NegFOpLowering = UnaryOpLowering<arith::NegFOp, wasmssa::NegOp>;
using SIToFPOpLowering =
    UnaryOpLowering<arith::SIToFPOp, wasmssa::ConvertSOp, /*isSigned=*/true>;
using UIToFPOpLowering = UnaryOpLowering<arith::UIToFPOp, wasmssa::ConvertUOp>;
using FPToSIOpLowering =
    UnaryOpLowering<arith::FPToSIOp, TruncSOp, /*isSigned=*/true>;
using FPToUIOpLowering = UnaryOpLowering<arith::FPToUIOp, TruncUOp>;

// Integer min/max. WebAssembly has no integer min/max instruction, so lower
// to a comparison plus select. Upstream canonicalization folds
// select(cmpi(a, b), a, b) into these ops, so they reach this pass even when
// the frontend never emits them.
template <typename ArithOp, typename WasmCmpOp>
struct IntMinMaxOpLowering : public OpConversionPattern<ArithOp> {
  using OpConversionPattern<ArithOp>::OpConversionPattern;

  LogicalResult
  matchAndRewrite(ArithOp op, typename ArithOp::Adaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Value lhs = adaptor.getLhs();
    Value rhs = adaptor.getRhs();
    Type resultType = this->getTypeConverter()->convertType(op.getType());
    if (!resultType)
      return rewriter.notifyMatchFailure(op, unsupportedResultType);

    Location loc = op.getLoc();
    Value comparedLhs = lhs;
    Value comparedRhs = rhs;
    if (isa<arith::MaxSIOp, arith::MinSIOp>(op)) {
      comparedLhs = signExtend(lhs, op.getType(), loc, rewriter);
      comparedRhs = signExtend(rhs, op.getType(), loc, rewriter);
    }
    Value lhsIsResult = WasmCmpOp::create(rewriter, loc, rewriter.getI32Type(),
                                          comparedLhs, comparedRhs);
    rewriter.replaceOpWithNewOp<SelectOp>(op, resultType, lhs, rhs,
                                          lhsIsResult);
    return success();
  }
};
using MaxSIOpLowering = IntMinMaxOpLowering<arith::MaxSIOp, wasmssa::GtSIOp>;
using MaxUIOpLowering = IntMinMaxOpLowering<arith::MaxUIOp, wasmssa::GtUIOp>;
using MinSIOpLowering = IntMinMaxOpLowering<arith::MinSIOp, wasmssa::LtSIOp>;
using MinUIOpLowering = IntMinMaxOpLowering<arith::MinUIOp, wasmssa::LtUIOp>;

// minnumf/maxnumf have IEEE 754-2008 minNum/maxNum semantics (return the
// non-NaN operand), whereas WebAssembly min/max propagate NaN.
template <typename ArithOp, typename WasmMinMaxOp>
struct NumMinMaxFOpLowering : public OpConversionPattern<ArithOp> {
  using OpConversionPattern<ArithOp>::OpConversionPattern;

  LogicalResult
  matchAndRewrite(ArithOp op, typename ArithOp::Adaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    Value lhs = adaptor.getLhs();
    Value rhs = adaptor.getRhs();
    Type resultType = this->getTypeConverter()->convertType(op.getType());

    // a != a is true iff a is NaN.
    Value lhsIsNaN = wasmssa::NeOp::create(rewriter, loc, lhs, lhs);
    Value rhsIsNaN = wasmssa::NeOp::create(rewriter, loc, rhs, rhs);
    Value wasmMinMax =
        WasmMinMaxOp::create(rewriter, loc, resultType, lhs, rhs);
    Value resultForNonNaNLhs =
        SelectOp::create(rewriter, loc, resultType, lhs, wasmMinMax, rhsIsNaN);
    rewriter.replaceOpWithNewOp<SelectOp>(op, resultType, rhs,
                                          resultForNonNaNLhs, lhsIsNaN);
    return success();
  }
};
using MinNumFOpLowering =
    NumMinMaxFOpLowering<arith::MinNumFOp, wasmssa::MinOp>;
using MaxNumFOpLowering =
    NumMinMaxFOpLowering<arith::MaxNumFOp, wasmssa::MaxOp>;

struct SelectOpLowering : public OpConversionPattern<arith::SelectOp> {
  using OpConversionPattern<arith::SelectOp>::OpConversionPattern;

  LogicalResult
  matchAndRewrite(arith::SelectOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Type resultType = getTypeConverter()->convertType(op.getType());
    Value cond =
        ensureI32Condition(adaptor.getCondition(), op.getLoc(), rewriter);
    rewriter.replaceOpWithNewOp<SelectOp>(
        op, resultType, adaptor.getTrueValue(), adaptor.getFalseValue(), cond);
    return success();
  }
};

struct ConstantOpLowering : public OpConversionPattern<arith::ConstantOp> {
  using OpConversionPattern<arith::ConstantOp>::OpConversionPattern;

  LogicalResult
  matchAndRewrite(arith::ConstantOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Type resultType = getTypeConverter()->convertType(op.getType());
    if (!resultType)
      return rewriter.notifyMatchFailure(op, unsupportedResultType);

    TypedAttr value = adaptor.getValue();
    if (auto intAttr = dyn_cast<IntegerAttr>(value)) {
      const APInt &intValue = intAttr.getValue();
      unsigned width = resultType.getIntOrFloatBitWidth();
      if (op.getType().isIndex() && !intValue.isSignedIntN(width))
        return rewriter.notifyMatchFailure(
            op, "index constant exceeds 32-bit range");
      value = IntegerAttr::get(resultType, intValue.zextOrTrunc(width));
    }

    rewriter.replaceOpWithNewOp<wasmssa::ConstOp>(op, value);
    return success();
  }
};

struct PoisonOpLowering : public OpConversionPattern<ub::PoisonOp> {
  using OpConversionPattern<ub::PoisonOp>::OpConversionPattern;

  LogicalResult
  matchAndRewrite(ub::PoisonOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Type resultType = getTypeConverter()->convertType(op.getType());
    if (!resultType || !isWasmNumericType(resultType))
      return rewriter.notifyMatchFailure(op, unsupportedResultType);
    rewriter.replaceOp(op,
                       createZeroConstant(resultType, op.getLoc(), rewriter));
    return success();
  }
};

struct CmpIOpLowering : public OpConversionPattern<arith::CmpIOp> {
  using OpConversionPattern<arith::CmpIOp>::OpConversionPattern;

  LogicalResult
  matchAndRewrite(arith::CmpIOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    switch (op.getPredicate()) {
    case arith::CmpIPredicate::eq:
      return replaceWithCmp<wasmssa::EqOp>(op, adaptor, rewriter);
    case arith::CmpIPredicate::ne:
      return replaceWithCmp<wasmssa::NeOp>(op, adaptor, rewriter);
    case arith::CmpIPredicate::slt:
      return replaceWithSignedCmp<wasmssa::LtSIOp>(op, adaptor, rewriter);
    case arith::CmpIPredicate::ult:
      return replaceWithCmp<wasmssa::LtUIOp>(op, adaptor, rewriter);
    case arith::CmpIPredicate::sle:
      return replaceWithSignedCmp<wasmssa::LeSIOp>(op, adaptor, rewriter);
    case arith::CmpIPredicate::ule:
      return replaceWithCmp<wasmssa::LeUIOp>(op, adaptor, rewriter);
    case arith::CmpIPredicate::sgt:
      return replaceWithSignedCmp<wasmssa::GtSIOp>(op, adaptor, rewriter);
    case arith::CmpIPredicate::ugt:
      return replaceWithCmp<wasmssa::GtUIOp>(op, adaptor, rewriter);
    case arith::CmpIPredicate::sge:
      return replaceWithSignedCmp<wasmssa::GeSIOp>(op, adaptor, rewriter);
    case arith::CmpIPredicate::uge:
      return replaceWithCmp<wasmssa::GeUIOp>(op, adaptor, rewriter);
    default:
      return rewriter.notifyMatchFailure(op,
                                         "unsupported comparison predicate");
    }
  }
};

struct CmpFOpLowering : public OpConversionPattern<arith::CmpFOp> {
  using OpConversionPattern<arith::CmpFOp>::OpConversionPattern;

  LogicalResult
  matchAndRewrite(arith::CmpFOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    Type i32Type = rewriter.getI32Type();
    Value lhs = adaptor.getLhs();
    Value rhs = adaptor.getRhs();
    switch (op.getPredicate()) {
    case arith::CmpFPredicate::AlwaysFalse:
      rewriter.replaceOpWithNewOp<wasmssa::ConstOp>(
          op, rewriter.getI32IntegerAttr(0));
      return success();
    case arith::CmpFPredicate::AlwaysTrue:
      rewriter.replaceOpWithNewOp<wasmssa::ConstOp>(
          op, rewriter.getI32IntegerAttr(1));
      return success();
    case arith::CmpFPredicate::OEQ:
      return replaceWithCmp<wasmssa::EqOp>(op, adaptor, rewriter);
    case arith::CmpFPredicate::UNE:
      return replaceWithCmp<wasmssa::NeOp>(op, adaptor, rewriter);
    case arith::CmpFPredicate::OLT:
      return replaceWithCmp<wasmssa::LtOp>(op, adaptor, rewriter);
    case arith::CmpFPredicate::OLE:
      return replaceWithCmp<wasmssa::LeOp>(op, adaptor, rewriter);
    case arith::CmpFPredicate::OGT:
      return replaceWithCmp<wasmssa::GtOp>(op, adaptor, rewriter);
    case arith::CmpFPredicate::OGE:
      return replaceWithCmp<wasmssa::GeOp>(op, adaptor, rewriter);
    case arith::CmpFPredicate::ULT:
      return replaceWithNegatedCmp<wasmssa::GeOp>(op, adaptor, rewriter);
    case arith::CmpFPredicate::ULE:
      return replaceWithNegatedCmp<wasmssa::GtOp>(op, adaptor, rewriter);
    case arith::CmpFPredicate::UGT:
      return replaceWithNegatedCmp<wasmssa::LeOp>(op, adaptor, rewriter);
    case arith::CmpFPredicate::UGE:
      return replaceWithNegatedCmp<wasmssa::LtOp>(op, adaptor, rewriter);
    case arith::CmpFPredicate::ONE:
      rewriter.replaceOp(op, createIsLessOrGreater(lhs, rhs, loc, rewriter));
      return success();
    case arith::CmpFPredicate::UEQ:
      rewriter.replaceOpWithNewOp<wasmssa::EqzOp>(
          op, createIsLessOrGreater(lhs, rhs, loc, rewriter));
      return success();
    case arith::CmpFPredicate::ORD: {
      Value lhsIsNumber =
          wasmssa::EqOp::create(rewriter, loc, i32Type, lhs, lhs);
      Value rhsIsNumber =
          wasmssa::EqOp::create(rewriter, loc, i32Type, rhs, rhs);
      rewriter.replaceOpWithNewOp<wasmssa::AndOp>(op, i32Type, lhsIsNumber,
                                                  rhsIsNumber);
      return success();
    }
    case arith::CmpFPredicate::UNO: {
      Value lhsIsNaN = wasmssa::NeOp::create(rewriter, loc, i32Type, lhs, lhs);
      Value rhsIsNaN = wasmssa::NeOp::create(rewriter, loc, i32Type, rhs, rhs);
      rewriter.replaceOpWithNewOp<wasmssa::OrOp>(op, i32Type, lhsIsNaN,
                                                 rhsIsNaN);
      return success();
    }
    }
    llvm_unreachable("unknown comparison predicate");
  }
};

enum class Widening { None, Signed, Unsigned };

/// Lowers an integer cast whose operand and result are each i32 or i64 after
/// type conversion: i32 to i64 extends according to `widening`, and i64 to i32
/// wraps if `allowWrap`.
template <typename SrcOp, Widening widening, bool allowWrap,
          const char *unsupportedMessage>
struct IntWidthCastOpLowering : public OpConversionPattern<SrcOp> {
  using OpConversionPattern<SrcOp>::OpConversionPattern;

  LogicalResult
  matchAndRewrite(SrcOp op, typename SrcOp::Adaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    Value value = adaptor.getIn();
    Type srcType = value.getType();
    Type dstType = this->getTypeConverter()->convertType(op.getType());

    if (!dstType)
      return rewriter.notifyMatchFailure(op, unsupportedResultType);

    if (widening == Widening::Signed)
      value = signExtend(value, op.getIn().getType(), loc, rewriter);

    bool widens = srcType.isInteger(32) && dstType.isInteger(64);
    bool narrows = srcType.isInteger(64) && dstType.isInteger(32);
    if (widens && widening == Widening::Signed)
      value = wasmssa::ExtendSI32Op::create(rewriter, loc, dstType, value);
    else if (widens && widening == Widening::Unsigned)
      value = wasmssa::ExtendUI32Op::create(rewriter, loc, dstType, value);
    else if (narrows && allowWrap)
      value = wasmssa::WrapOp::create(rewriter, loc, dstType, value);
    else if (srcType != dstType)
      return rewriter.notifyMatchFailure(op, unsupportedMessage);

    if (!isa<arith::ExtUIOp>(op))
      value = clearUpperBits(value, op.getType(), loc, rewriter);
    rewriter.replaceOp(op, value);
    return success();
  }
};
using ExtUIOpLowering =
    IntWidthCastOpLowering<arith::ExtUIOp, Widening::Unsigned,
                           /*allowWrap=*/false, unsupportedExtension>;
using ExtSIOpLowering =
    IntWidthCastOpLowering<arith::ExtSIOp, Widening::Signed,
                           /*allowWrap=*/false, unsupportedExtension>;
using TruncIOpLowering =
    IntWidthCastOpLowering<arith::TruncIOp, Widening::None, /*allowWrap=*/true,
                           unsupportedTruncation>;
using IndexCastOpLowering =
    IntWidthCastOpLowering<arith::IndexCastOp, Widening::Signed,
                           /*allowWrap=*/true, unsupportedIndexCast>;
using IndexCastUIOpLowering =
    IntWidthCastOpLowering<arith::IndexCastUIOp, Widening::Unsigned,
                           /*allowWrap=*/true, unsupportedIndexCast>;

struct ExtFOpLowering : public OpConversionPattern<arith::ExtFOp> {
  using OpConversionPattern<arith::ExtFOp>::OpConversionPattern;

  LogicalResult
  matchAndRewrite(arith::ExtFOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Type srcType = adaptor.getIn().getType();
    Type dstType = getTypeConverter()->convertType(op.getResult().getType());
    if (!srcType.isF32() || !dstType || !dstType.isF64())
      return rewriter.notifyMatchFailure(op, "unsupported float extension");

    rewriter.replaceOpWithNewOp<wasmssa::PromoteOp>(op, dstType,
                                                    adaptor.getIn());
    return success();
  }
};

struct TruncFOpLowering : public OpConversionPattern<arith::TruncFOp> {
  using OpConversionPattern<arith::TruncFOp>::OpConversionPattern;

  LogicalResult
  matchAndRewrite(arith::TruncFOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Type srcType = adaptor.getIn().getType();
    Type dstType = getTypeConverter()->convertType(op.getResult().getType());
    if (!srcType.isF64() || !dstType || !dstType.isF32())
      return rewriter.notifyMatchFailure(op, "unsupported float truncation");

    rewriter.replaceOpWithNewOp<wasmssa::DemoteOp>(op, dstType,
                                                   adaptor.getIn());
    return success();
  }
};

struct BitcastOpLowering : public OpConversionPattern<arith::BitcastOp> {
  using OpConversionPattern<arith::BitcastOp>::OpConversionPattern;

  LogicalResult
  matchAndRewrite(arith::BitcastOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Type sourceType = op.getIn().getType();
    Type resultType = op.getType();
    if (!isWasmNumericType(sourceType) || !isWasmNumericType(resultType))
      return rewriter.notifyMatchFailure(
          op, "bitcast is supported between i32/f32 and between i64/f64");
    if (sourceType == resultType)
      rewriter.replaceOp(op, adaptor.getIn());
    else
      rewriter.replaceOpWithNewOp<wasmssa::ReinterpretOp>(op, resultType,
                                                          adaptor.getIn());
    return success();
  }
};

struct RemFOpLowering : public OpConversionPattern<arith::RemFOp> {
  using OpConversionPattern<arith::RemFOp>::OpConversionPattern;

  LogicalResult
  matchAndRewrite(arith::RemFOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Type type = op.getType();
    if (!isWasmNumericType(type))
      return rewriter.notifyMatchFailure(op, unsupportedResultType);
    FunctionType signature = rewriter.getFunctionType({type, type}, {type});
    FailureOr<SmallVector<Value>> results =
        createRuntimeCall(rewriter, op, type.isF32() ? "fmodf" : "fmod",
                          signature, {adaptor.getLhs(), adaptor.getRhs()});
    if (failed(results))
      return failure();
    rewriter.replaceOp(op, *results);
    return success();
  }
};

struct AddUIExtendedOpLowering
    : public OpConversionPattern<arith::AddUIExtendedOp> {
  using OpConversionPattern<arith::AddUIExtendedOp>::OpConversionPattern;

  LogicalResult
  matchAndRewrite(arith::AddUIExtendedOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    Type type = op.getSum().getType();
    if (!isWasmNumericType(type))
      return rewriter.notifyMatchFailure(
          op, "extended addition is supported on i32 and i64");
    Value sum = wasmssa::AddOp::create(rewriter, loc, type, adaptor.getLhs(),
                                       adaptor.getRhs());
    Value overflow = wasmssa::LtUIOp::create(
        rewriter, loc, rewriter.getI32Type(), sum, adaptor.getLhs());
    rewriter.replaceOp(op, {sum, overflow});
    return success();
  }
};

template <typename ArithOp, bool isSigned>
struct MulExtendedOpLowering : public OpConversionPattern<ArithOp> {
  using OpConversionPattern<ArithOp>::OpConversionPattern;

  LogicalResult
  matchAndRewrite(ArithOp op, typename ArithOp::Adaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (!op.getLow().getType().isInteger(32))
      return rewriter.notifyMatchFailure(
          op, "extended multiplication is supported on i32 only; wider "
              "operands need a wide-integer expansion first");
    Location loc = op.getLoc();
    Type i32Type = rewriter.getI32Type();
    Type i64Type = rewriter.getI64Type();
    Value lhs = extendToI64(adaptor.getLhs(), isSigned, loc, rewriter);
    Value rhs = extendToI64(adaptor.getRhs(), isSigned, loc, rewriter);
    Value product = wasmssa::MulOp::create(rewriter, loc, i64Type, lhs, rhs);
    Value low = wasmssa::WrapOp::create(rewriter, loc, i32Type, product);
    Value shift =
        wasmssa::ConstOp::create(rewriter, loc, rewriter.getI64IntegerAttr(32));
    Value highBits =
        wasmssa::ShRUOp::create(rewriter, loc, i64Type, product, shift);
    Value high = wasmssa::WrapOp::create(rewriter, loc, i32Type, highBits);
    rewriter.replaceOp(op, {low, high});
    return success();
  }
};
using MulSIExtendedOpLowering =
    MulExtendedOpLowering<arith::MulSIExtendedOp, /*isSigned=*/true>;
using MulUIExtendedOpLowering =
    MulExtendedOpLowering<arith::MulUIExtendedOp, /*isSigned=*/false>;

} // namespace

void populateWAMIConvertArithPatterns(TypeConverter &typeConverter,
                                      RewritePatternSet &patterns) {
  patterns.add<
      AddIOpLowering, AddFOpLowering, SubIOpLowering, SubFOpLowering,
      MulIOpLowering, MulFOpLowering, DivSIOpLowering, DivUIOpLowering,
      DivFOpLowering, RemSIOpLowering, RemUIOpLowering, AndIOpLowering,
      OrIOpLowering, XOrIOpLowering, MinimumFOpLowering, MaximumFOpLowering,
      MinNumFOpLowering, MaxNumFOpLowering, MaxSIOpLowering, MaxUIOpLowering,
      MinSIOpLowering, MinUIOpLowering, ConstantOpLowering, CmpIOpLowering,
      CmpFOpLowering, ShLIOpLowering, ShRSIOpLowering, ShRUIOpLowering,
      ExtUIOpLowering, ExtSIOpLowering, TruncIOpLowering, IndexCastOpLowering,
      IndexCastUIOpLowering, SelectOpLowering, SIToFPOpLowering,
      UIToFPOpLowering, ExtFOpLowering, TruncFOpLowering, FPToSIOpLowering,
      FPToUIOpLowering, NegFOpLowering, PoisonOpLowering, BitcastOpLowering,
      RemFOpLowering, AddUIExtendedOpLowering, MulSIExtendedOpLowering,
      MulUIExtendedOpLowering>(typeConverter, patterns.getContext());
}

} // namespace mlir::wami
