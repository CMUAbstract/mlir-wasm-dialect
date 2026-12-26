//===- CIRConvertArithmetic.cpp - ClangIR arithmetic patterns ---*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "../ConversionSupport/ConversionUtils.h"
#include "../Diagnostics.h"
#include "CIRConversionPatterns.h"

#include "mlir/Dialect/Arith/IR/Arith.h"

#include "clang/CIR/Dialect/IR/CIRDialect.h"

namespace mlir::cirtocore {

static bool isIntegerLike(Type type) {
  return isa<cir::IntType, cir::BoolType>(type);
}

static bool isFloatingPoint(Type type) {
  return isa<cir::SingleType, cir::DoubleType, cir::FP128Type,
             cir::LongDoubleType>(type);
}

static std::optional<arith::CmpIPredicate>
getIntegerPredicate(cir::CmpOpKind kind, bool isSigned) {
  using arith::CmpIPredicate;
  switch (kind) {
  case cir::CmpOpKind::lt:
    return isSigned ? CmpIPredicate::slt : CmpIPredicate::ult;
  case cir::CmpOpKind::le:
    return isSigned ? CmpIPredicate::sle : CmpIPredicate::ule;
  case cir::CmpOpKind::gt:
    return isSigned ? CmpIPredicate::sgt : CmpIPredicate::ugt;
  case cir::CmpOpKind::ge:
    return isSigned ? CmpIPredicate::sge : CmpIPredicate::uge;
  case cir::CmpOpKind::eq:
    return CmpIPredicate::eq;
  case cir::CmpOpKind::ne:
    return CmpIPredicate::ne;
  default:
    return std::nullopt;
  }
}

/// C comparisons are false on NaN operands except `!=`, which is true.
static arith::CmpFPredicate getFloatPredicate(cir::CmpOpKind kind) {
  using arith::CmpFPredicate;
  switch (kind) {
  case cir::CmpOpKind::lt:
    return CmpFPredicate::OLT;
  case cir::CmpOpKind::le:
    return CmpFPredicate::OLE;
  case cir::CmpOpKind::gt:
    return CmpFPredicate::OGT;
  case cir::CmpOpKind::ge:
    return CmpFPredicate::OGE;
  case cir::CmpOpKind::eq:
    return CmpFPredicate::OEQ;
  case cir::CmpOpKind::ne:
    return CmpFPredicate::UNE;
  case cir::CmpOpKind::one:
    return CmpFPredicate::ONE;
  case cir::CmpOpKind::uno:
    return CmpFPredicate::UNO;
  }
  llvm_unreachable("unknown cir.cmp kind");
}

static arith::CmpFPredicate getFloatPredicate(cir::FCmpOpKind kind) {
  using arith::CmpFPredicate;
  switch (kind) {
  case cir::FCmpOpKind::_false:
    return CmpFPredicate::AlwaysFalse;
  case cir::FCmpOpKind::oeq:
    return CmpFPredicate::OEQ;
  case cir::FCmpOpKind::ogt:
    return CmpFPredicate::OGT;
  case cir::FCmpOpKind::oge:
    return CmpFPredicate::OGE;
  case cir::FCmpOpKind::olt:
    return CmpFPredicate::OLT;
  case cir::FCmpOpKind::ole:
    return CmpFPredicate::OLE;
  case cir::FCmpOpKind::one:
    return CmpFPredicate::ONE;
  case cir::FCmpOpKind::ord:
    return CmpFPredicate::ORD;
  case cir::FCmpOpKind::ueq:
    return CmpFPredicate::UEQ;
  case cir::FCmpOpKind::ugt:
    return CmpFPredicate::UGT;
  case cir::FCmpOpKind::uge:
    return CmpFPredicate::UGE;
  case cir::FCmpOpKind::ult:
    return CmpFPredicate::ULT;
  case cir::FCmpOpKind::ule:
    return CmpFPredicate::ULE;
  case cir::FCmpOpKind::une:
    return CmpFPredicate::UNE;
  case cir::FCmpOpKind::uno:
    return CmpFPredicate::UNO;
  case cir::FCmpOpKind::_true:
    return CmpFPredicate::AlwaysTrue;
  }
  llvm_unreachable("unknown cir.fcmp kind");
}

namespace {

template <typename SourceOp, typename TargetOp, bool (*isSupportedType)(Type)>
struct BinaryOpLowering : CIRToCorePattern<SourceOp> {
  using CIRToCorePattern<SourceOp>::CIRToCorePattern;

  LogicalResult
  matchAndRewrite(SourceOp op, typename SourceOp::Adaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (!isSupportedType(op.getType()))
      return unsupportedOnType(op, op.getType());
    rewriter.replaceOpWithNewOp<TargetOp>(op, adaptor.getLhs(),
                                          adaptor.getRhs());
    return success();
  }
};

/// Drops the overflow flags, which only license optimizations.
template <typename SourceOp, typename TargetOp>
using SignlessBinaryOpLowering =
    BinaryOpLowering<SourceOp, TargetOp, isIntegerLike>;

template <typename SourceOp, typename TargetOp>
using FloatBinaryOpLowering =
    BinaryOpLowering<SourceOp, TargetOp, isFloatingPoint>;

template <typename SourceOp, typename SignedOp, typename UnsignedOp>
struct SignednessBinaryOpLowering : CIRToCorePattern<SourceOp> {
  using CIRToCorePattern<SourceOp>::CIRToCorePattern;

  LogicalResult
  matchAndRewrite(SourceOp op, typename SourceOp::Adaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (!isIntegerLike(op.getType()))
      return unsupportedOnType(op, op.getType());
    if (isSignedInteger(op.getType()))
      rewriter.replaceOpWithNewOp<SignedOp>(op, adaptor.getLhs(),
                                            adaptor.getRhs());
    else
      rewriter.replaceOpWithNewOp<UnsignedOp>(op, adaptor.getLhs(),
                                              adaptor.getRhs());
    return success();
  }
};

struct ShiftOpLowering : CIRToCorePattern<cir::ShiftOp> {
  using CIRToCorePattern::CIRToCorePattern;

  LogicalResult
  matchAndRewrite(cir::ShiftOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Type type = op.getType();
    if (!isa<cir::IntType>(type) ||
        !isa<cir::IntType>(op.getAmount().getType()))
      return unsupportedOnType(op, type);
    Value value = adaptor.getValue();
    Value amount = resizeInteger(rewriter, op.getLoc(), adaptor.getAmount(),
                                 cast<cir::IntType>(type).getWidth(),
                                 /*signExtend=*/false);
    if (op.getIsShiftleft())
      rewriter.replaceOpWithNewOp<arith::ShLIOp>(op, value, amount);
    else if (isSignedInteger(type))
      rewriter.replaceOpWithNewOp<arith::ShRSIOp>(op, value, amount);
    else
      rewriter.replaceOpWithNewOp<arith::ShRUIOp>(op, value, amount);
    return success();
  }
};

enum class ConstantOperand { Lhs, Rhs };

template <typename SourceOp, typename TargetOp, ConstantOperand constantOperand,
          uint64_t constant>
struct UnaryAsBinaryOpLowering : CIRToCorePattern<SourceOp> {
  using CIRToCorePattern<SourceOp>::CIRToCorePattern;

  LogicalResult
  matchAndRewrite(SourceOp op, typename SourceOp::Adaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (!isIntegerLike(op.getType()))
      return unsupportedOnType(op, op.getType());
    Value input = adaptor.getInput();
    Value other =
        createIntegerConstant(rewriter, op.getLoc(), input.getType(), constant);
    if (constantOperand == ConstantOperand::Lhs)
      rewriter.replaceOpWithNewOp<TargetOp>(op, other, input);
    else
      rewriter.replaceOpWithNewOp<TargetOp>(op, input, other);
    return success();
  }
};

struct NotOpLowering : CIRToCorePattern<cir::NotOp> {
  using CIRToCorePattern::CIRToCorePattern;

  LogicalResult
  matchAndRewrite(cir::NotOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (!isIntegerLike(op.getType()))
      return unsupportedOnType(op, op.getType());
    Value input = adaptor.getInput();
    auto type = cast<IntegerType>(input.getType());
    Value allOnes = arith::ConstantOp::create(
        rewriter, op.getLoc(), type,
        rewriter.getIntegerAttr(type, APInt::getAllOnes(type.getWidth())));
    rewriter.replaceOpWithNewOp<arith::XOrIOp>(op, input, allOnes);
    return success();
  }
};

struct FNegOpLowering : CIRToCorePattern<cir::FNegOp> {
  using CIRToCorePattern::CIRToCorePattern;

  LogicalResult
  matchAndRewrite(cir::FNegOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (!isFloatingPoint(op.getType()))
      return unsupportedOnType(op, op.getType());
    rewriter.replaceOpWithNewOp<arith::NegFOp>(op, adaptor.getInput());
    return success();
  }
};

/// A fused multiply-add is permitted, not required: the unfused form is one
/// of the results `cir.fmuladd` allows.
struct FMulAddOpLowering : CIRToCorePattern<cir::FMulAddOp> {
  using CIRToCorePattern::CIRToCorePattern;

  LogicalResult
  matchAndRewrite(cir::FMulAddOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (!isFloatingPoint(op.getType()))
      return unsupportedOnType(op, op.getType());
    ValueRange operands = adaptor.getOperands();
    Value product =
        arith::MulFOp::create(rewriter, op.getLoc(), operands[0], operands[1]);
    rewriter.replaceOpWithNewOp<arith::AddFOp>(op, product, operands[2]);
    return success();
  }
};

struct CmpOpLowering : CIRToCorePattern<cir::CmpOp> {
  using CIRToCorePattern::CIRToCorePattern;

  LogicalResult
  matchAndRewrite(cir::CmpOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Type operandType = op.getLhs().getType();
    if (isFloatingPoint(operandType)) {
      rewriter.replaceOpWithNewOp<arith::CmpFOp>(
          op, getFloatPredicate(op.getKind()), adaptor.getLhs(),
          adaptor.getRhs());
      return success();
    }
    if (!isIntegerLike(operandType) && !isa<cir::PointerType>(operandType))
      return unsupportedOnType(op, operandType);
    std::optional<arith::CmpIPredicate> predicate =
        getIntegerPredicate(op.getKind(), isSignedInteger(operandType));
    if (!predicate)
      return unsupported(op.getLoc(), "floating-point comparison kind on " +
                                          describe(operandType));
    rewriter.replaceOpWithNewOp<arith::CmpIOp>(op, *predicate, adaptor.getLhs(),
                                               adaptor.getRhs());
    return success();
  }
};

struct FCmpOpLowering : CIRToCorePattern<cir::FCmpOp> {
  using CIRToCorePattern::CIRToCorePattern;

  LogicalResult
  matchAndRewrite(cir::FCmpOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (!isFloatingPoint(op.getLhs().getType()))
      return unsupportedOnType(op, op.getLhs().getType());
    rewriter.replaceOpWithNewOp<arith::CmpFOp>(
        op, getFloatPredicate(op.getKind()), adaptor.getLhs(),
        adaptor.getRhs());
    return success();
  }
};

/// Aggregate operands are addresses, so one select serves every value type.
struct SelectOpLowering : CIRToCorePattern<cir::SelectOp> {
  using CIRToCorePattern::CIRToCorePattern;

  LogicalResult
  matchAndRewrite(cir::SelectOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (!isa<cir::BoolType>(op.getCondition().getType()))
      return unsupportedOnType(op, op.getCondition().getType());
    rewriter.replaceOpWithNewOp<arith::SelectOp>(op, adaptor.getCondition(),
                                                 adaptor.getTrueValue(),
                                                 adaptor.getFalseValue());
    return success();
  }
};

} // namespace

void populateCIRConvertArithmeticPatterns(ConversionContext &context,
                                          RewritePatternSet &patterns) {
  MLIRContext *mlirContext = patterns.getContext();
  patterns.add<SignlessBinaryOpLowering<cir::AddOp, arith::AddIOp>,
               SignlessBinaryOpLowering<cir::SubOp, arith::SubIOp>,
               SignlessBinaryOpLowering<cir::MulOp, arith::MulIOp>,
               SignlessBinaryOpLowering<cir::AndOp, arith::AndIOp>,
               SignlessBinaryOpLowering<cir::OrOp, arith::OrIOp>,
               SignlessBinaryOpLowering<cir::XorOp, arith::XOrIOp>>(
      context, mlirContext);
  patterns.add<
      SignednessBinaryOpLowering<cir::DivOp, arith::DivSIOp, arith::DivUIOp>,
      SignednessBinaryOpLowering<cir::RemOp, arith::RemSIOp, arith::RemUIOp>,
      SignednessBinaryOpLowering<cir::MaxOp, arith::MaxSIOp, arith::MaxUIOp>,
      SignednessBinaryOpLowering<cir::MinOp, arith::MinSIOp, arith::MinUIOp>>(
      context, mlirContext);
  patterns.add<UnaryAsBinaryOpLowering<cir::IncOp, arith::AddIOp,
                                       ConstantOperand::Rhs, 1>,
               UnaryAsBinaryOpLowering<cir::DecOp, arith::SubIOp,
                                       ConstantOperand::Rhs, 1>,
               UnaryAsBinaryOpLowering<cir::MinusOp, arith::SubIOp,
                                       ConstantOperand::Lhs, 0>,
               ShiftOpLowering, NotOpLowering>(context, mlirContext);
  patterns.add<FloatBinaryOpLowering<cir::FAddOp, arith::AddFOp>,
               FloatBinaryOpLowering<cir::FSubOp, arith::SubFOp>,
               FloatBinaryOpLowering<cir::FMulOp, arith::MulFOp>,
               FloatBinaryOpLowering<cir::FDivOp, arith::DivFOp>,
               FloatBinaryOpLowering<cir::FRemOp, arith::RemFOp>,
               FNegOpLowering, FMulAddOpLowering>(context, mlirContext);
  patterns.add<CmpOpLowering, FCmpOpLowering, SelectOpLowering>(context,
                                                                mlirContext);
}

} // namespace mlir::cirtocore
