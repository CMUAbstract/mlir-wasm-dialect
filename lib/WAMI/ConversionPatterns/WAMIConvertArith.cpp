//===- WAMIConvertArith.cpp - Arith to WasmSSA conversion -------*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "WAMIConversionPatterns.h"
#include "WAMIConversionUtils.h"

#include "WAMI/WAMIOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/WasmSSA/IR/WasmSSA.h"

namespace mlir::wami {

template <typename WasmCmpOp, typename ArithCmpOp>
static LogicalResult replaceWithCmp(ArithCmpOp op,
                                    typename ArithCmpOp::Adaptor adaptor,
                                    ConversionPatternRewriter &rewriter) {
  rewriter.replaceOpWithNewOp<WasmCmpOp>(op, rewriter.getI32Type(),
                                         adaptor.getLhs(), adaptor.getRhs());
  return success();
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

template <typename SrcOp, typename TgtOp>
struct UnaryOpLowering : public OpConversionPattern<SrcOp> {
  using OpConversionPattern<SrcOp>::OpConversionPattern;

  LogicalResult
  matchAndRewrite(SrcOp op, typename SrcOp::Adaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto resultType =
        this->getTypeConverter()->convertType(op.getResult().getType());
    if (!resultType)
      return rewriter.notifyMatchFailure(op, unsupportedResultType);

    rewriter.replaceOpWithNewOp<TgtOp>(op, resultType,
                                       adaptor.getOperands().front());
    return success();
  }
};

using AddIOpLowering = BinaryOpLowering<arith::AddIOp, wasmssa::AddOp>;
using AddFOpLowering = BinaryOpLowering<arith::AddFOp, wasmssa::AddOp>;
using SubIOpLowering = BinaryOpLowering<arith::SubIOp, wasmssa::SubOp>;
using SubFOpLowering = BinaryOpLowering<arith::SubFOp, wasmssa::SubOp>;
using MulIOpLowering = BinaryOpLowering<arith::MulIOp, wasmssa::MulOp>;
using MulFOpLowering = BinaryOpLowering<arith::MulFOp, wasmssa::MulOp>;

using DivSIOpLowering = BinaryOpLowering<arith::DivSIOp, wasmssa::DivSIOp>;
using DivUIOpLowering = BinaryOpLowering<arith::DivUIOp, wasmssa::DivUIOp>;
using DivFOpLowering = BinaryOpLowering<arith::DivFOp, wasmssa::DivOp>;

using RemSIOpLowering = BinaryOpLowering<arith::RemSIOp, wasmssa::RemSIOp>;
using RemUIOpLowering = BinaryOpLowering<arith::RemUIOp, wasmssa::RemUIOp>;

using AndIOpLowering = BinaryOpLowering<arith::AndIOp, wasmssa::AndOp>;
using OrIOpLowering = BinaryOpLowering<arith::OrIOp, wasmssa::OrOp>;
using XOrIOpLowering = BinaryOpLowering<arith::XOrIOp, wasmssa::XOrOp>;

using ShLIOpLowering = BinaryOpLowering<arith::ShLIOp, wasmssa::ShLOp>;
using ShRSIOpLowering = BinaryOpLowering<arith::ShRSIOp, wasmssa::ShRSOp>;
using ShRUIOpLowering = BinaryOpLowering<arith::ShRUIOp, wasmssa::ShRUOp>;

// minimumf/maximumf - IEEE 754-2019 minimum/maximum (propagate NaN)
// WebAssembly min/max also propagate NaN, so direct mapping is correct.
// Reference: https://github.com/WebAssembly/design/issues/1548
using MinimumFOpLowering = BinaryOpLowering<arith::MinimumFOp, wasmssa::MinOp>;
using MaximumFOpLowering = BinaryOpLowering<arith::MaximumFOp, wasmssa::MaxOp>;

using NegFOpLowering = UnaryOpLowering<arith::NegFOp, wasmssa::NegOp>;
using SIToFPOpLowering = UnaryOpLowering<arith::SIToFPOp, wasmssa::ConvertSOp>;
using UIToFPOpLowering = UnaryOpLowering<arith::UIToFPOp, wasmssa::ConvertUOp>;
using FPToSIOpLowering = UnaryOpLowering<arith::FPToSIOp, TruncSOp>;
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

    Value lhsIsResult = WasmCmpOp::create(rewriter, op.getLoc(),
                                          rewriter.getI32Type(), lhs, rhs);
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
      // Signed ops would need the upper bits of the wider WebAssembly type to
      // be sign-extended and unsigned ops zero-extended.
      if (intValue.getBitWidth() < width && !op.getType().isInteger(1) &&
          intValue.isNegative())
        return rewriter.notifyMatchFailure(
            op, "negative constant narrower than its WebAssembly type");
      // WebAssembly represents true as 1, not as -1.
      value = IntegerAttr::get(resultType, intValue.zextOrTrunc(width));
    }

    rewriter.replaceOpWithNewOp<wasmssa::ConstOp>(op, value);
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
      return replaceWithCmp<wasmssa::LtSIOp>(op, adaptor, rewriter);
    case arith::CmpIPredicate::ult:
      return replaceWithCmp<wasmssa::LtUIOp>(op, adaptor, rewriter);
    case arith::CmpIPredicate::sle:
      return replaceWithCmp<wasmssa::LeSIOp>(op, adaptor, rewriter);
    case arith::CmpIPredicate::ule:
      return replaceWithCmp<wasmssa::LeUIOp>(op, adaptor, rewriter);
    case arith::CmpIPredicate::sgt:
      return replaceWithCmp<wasmssa::GtSIOp>(op, adaptor, rewriter);
    case arith::CmpIPredicate::ugt:
      return replaceWithCmp<wasmssa::GtUIOp>(op, adaptor, rewriter);
    case arith::CmpIPredicate::sge:
      return replaceWithCmp<wasmssa::GeSIOp>(op, adaptor, rewriter);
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
    switch (op.getPredicate()) {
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
    case arith::CmpFPredicate::ONE: {
      // WebAssembly ne is true if an operand is NaN, lt and gt are false.
      Location loc = op.getLoc();
      Type i32Type = rewriter.getI32Type();
      Value isLess = wasmssa::LtOp::create(
          rewriter, loc, i32Type, adaptor.getLhs(), adaptor.getRhs());
      Value isGreater = wasmssa::GtOp::create(
          rewriter, loc, i32Type, adaptor.getLhs(), adaptor.getRhs());
      rewriter.replaceOpWithNewOp<wasmssa::OrOp>(op, i32Type, isLess,
                                                 isGreater);
      return success();
    }
    default:
      return rewriter.notifyMatchFailure(op,
                                         "unsupported comparison predicate");
    }
  }
};

enum class Widening { None, Signed, Unsigned };

/// Lowers an integer cast whose operand and result are each i32 or i64 after
/// type conversion: a cast between equal types forwards its operand, i32 to
/// i64 extends according to `widening`, and i64 to i32 wraps if `allowWrap`.
template <typename SrcOp, Widening widening, bool allowWrap,
          const char *unsupportedMessage>
struct IntWidthCastOpLowering : public OpConversionPattern<SrcOp> {
  using OpConversionPattern<SrcOp>::OpConversionPattern;

  LogicalResult
  matchAndRewrite(SrcOp op, typename SrcOp::Adaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Value in = adaptor.getIn();
    Type srcType = in.getType();
    Type dstType =
        this->getTypeConverter()->convertType(op.getResult().getType());

    if (!dstType)
      return rewriter.notifyMatchFailure(op, unsupportedResultType);

    bool widens = srcType.isInteger(32) && dstType.isInteger(64);
    bool narrows = srcType.isInteger(64) && dstType.isInteger(32);
    if (srcType == dstType)
      rewriter.replaceOp(op, in);
    else if (widens && widening == Widening::Signed)
      rewriter.replaceOpWithNewOp<wasmssa::ExtendSI32Op>(op, dstType, in);
    else if (widens && widening == Widening::Unsigned)
      rewriter.replaceOpWithNewOp<wasmssa::ExtendUI32Op>(op, dstType, in);
    else if (narrows && allowWrap)
      rewriter.replaceOpWithNewOp<wasmssa::WrapOp>(op, dstType, in);
    else
      return rewriter.notifyMatchFailure(op, unsupportedMessage);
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
      FPToUIOpLowering, NegFOpLowering>(typeConverter, patterns.getContext());
}

} // namespace mlir::wami
