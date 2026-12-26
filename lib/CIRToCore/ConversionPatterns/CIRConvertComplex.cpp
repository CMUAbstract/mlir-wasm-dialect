//===- CIRConvertComplex.cpp - ClangIR complex number patterns --*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// A complex value is the address of its real part, which its imaginary part
// follows. Arithmetic is split into scalar ClangIR operations on the parts, so
// it means exactly what the scalar patterns make it mean.
//
//===----------------------------------------------------------------------===//

#include "../ConversionSupport/ConversionUtils.h"
#include "../ConversionSupport/MemoryAccess.h"
#include "../Diagnostics.h"
#include "CIRConversionPatterns.h"

#include "mlir/Dialect/Arith/IR/Arith.h"

#include "clang/CIR/Dialect/IR/CIRDialect.h"

namespace mlir::cirtocore {

/// Makes a pattern run before the scalar pattern of the same operation, which
/// rejects complex operands.
static constexpr unsigned complexBenefit = 2;

static Value createImaginaryPartAddress(ConversionContext &context,
                                        OpBuilder &builder, Location loc,
                                        Type elementType,
                                        Value complexAddress) {
  return offsetAddress(builder, loc, complexAddress,
                       context.getLayout().sizeOf(elementType));
}

namespace {

struct ComplexCreateOpLowering : CIRToCorePattern<cir::ComplexCreateOp> {
  using CIRToCorePattern::CIRToCorePattern;

  LogicalResult
  matchAndRewrite(cir::ComplexCreateOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    Type elementType = op.getReal().getType();
    Value result = createTemporary(context, rewriter, loc, op.getType());
    Value imaginaryAddress =
        createImaginaryPartAddress(context, rewriter, loc, elementType, result);
    if (failed(storeValue(context, rewriter, loc, elementType,
                          adaptor.getReal(), result)) ||
        failed(storeValue(context, rewriter, loc, elementType,
                          adaptor.getImag(), imaginaryAddress)))
      return failure();
    rewriter.replaceOp(op, result);
    return success();
  }
};

/// A scalar operand is its own real part.
struct ComplexRealOpLowering : CIRToCorePattern<cir::ComplexRealOp> {
  using CIRToCorePattern::CIRToCorePattern;

  LogicalResult
  matchAndRewrite(cir::ComplexRealOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (!isa<cir::ComplexType>(op.getOperand().getType())) {
      rewriter.replaceOp(op, adaptor.getOperand());
      return success();
    }
    FailureOr<Value> real = loadValue(context, rewriter, op.getLoc(),
                                      op.getType(), adaptor.getOperand());
    if (failed(real))
      return failure();
    rewriter.replaceOp(op, *real);
    return success();
  }
};

/// A scalar operand has a zero imaginary part.
struct ComplexImagOpLowering : CIRToCorePattern<cir::ComplexImagOp> {
  using CIRToCorePattern::CIRToCorePattern;

  LogicalResult
  matchAndRewrite(cir::ComplexImagOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    if (!isa<cir::ComplexType>(op.getOperand().getType())) {
      Type type = adaptor.getOperand().getType();
      rewriter.replaceOpWithNewOp<arith::ConstantOp>(
          op, type, rewriter.getZeroAttr(type));
      return success();
    }
    Value address = createImaginaryPartAddress(
        context, rewriter, loc, op.getType(), adaptor.getOperand());
    FailureOr<Value> imaginary =
        loadValue(context, rewriter, loc, op.getType(), address);
    if (failed(imaginary))
      return failure();
    rewriter.replaceOp(op, *imaginary);
    return success();
  }
};

struct ComplexRealPtrOpLowering : CIRToCorePattern<cir::ComplexRealPtrOp> {
  using CIRToCorePattern::CIRToCorePattern;

  LogicalResult
  matchAndRewrite(cir::ComplexRealPtrOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    rewriter.replaceOp(op, adaptor.getOperand());
    return success();
  }
};

struct ComplexImagPtrOpLowering : CIRToCorePattern<cir::ComplexImagPtrOp> {
  using CIRToCorePattern::CIRToCorePattern;

  LogicalResult
  matchAndRewrite(cir::ComplexImagPtrOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Type elementType = cast<cir::PointerType>(op.getType()).getPointee();
    rewriter.replaceOp(op, createImaginaryPartAddress(context, rewriter,
                                                      op.getLoc(), elementType,
                                                      adaptor.getOperand()));
    return success();
  }
};

struct ComplexParts {
  Value real;
  Value imaginary;
};

} // namespace

static ComplexParts splitComplex(OpBuilder &builder, Location loc,
                                 Value value) {
  Type elementType = cast<cir::ComplexType>(value.getType()).getElementType();
  Value real = cir::ComplexRealOp::create(builder, loc, elementType, value);
  Value imaginary =
      cir::ComplexImagOp::create(builder, loc, elementType, value);
  return {real, imaginary};
}

namespace {

/// Addition and subtraction act on the two parts independently.
template <typename SourceOp, typename ScalarOp>
struct PartwiseOpLowering : CIRToCorePattern<SourceOp> {
  using CIRToCorePattern<SourceOp>::CIRToCorePattern;

  LogicalResult
  matchAndRewrite(SourceOp op, typename SourceOp::Adaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    ComplexParts lhs = splitComplex(rewriter, loc, op.getLhs());
    ComplexParts rhs = splitComplex(rewriter, loc, op.getRhs());
    Value real = ScalarOp::create(rewriter, loc, lhs.real, rhs.real);
    Value imaginary =
        ScalarOp::create(rewriter, loc, lhs.imaginary, rhs.imaginary);
    rewriter.replaceOpWithNewOp<cir::ComplexCreateOp>(op, op.getType(), real,
                                                      imaginary);
    return success();
  }
};

/// Complex numbers are equal when both parts are.
struct ComplexCmpOpLowering : CIRToCorePattern<cir::CmpOp> {
  using CIRToCorePattern::CIRToCorePattern;

  LogicalResult
  matchAndRewrite(cir::CmpOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Type operandType = op.getLhs().getType();
    if (!isa<cir::ComplexType>(operandType))
      return failure();
    cir::CmpOpKind kind = op.getKind();
    bool isEquality = kind == cir::CmpOpKind::eq;
    if (!isEquality && kind != cir::CmpOpKind::ne)
      return unsupported(op.getLoc(),
                         "ordered comparison of " + describe(operandType));

    Location loc = op.getLoc();
    ComplexParts lhs = splitComplex(rewriter, loc, op.getLhs());
    ComplexParts rhs = splitComplex(rewriter, loc, op.getRhs());
    Value real = cir::CmpOp::create(rewriter, loc, kind, lhs.real, rhs.real);
    Value imaginary =
        cir::CmpOp::create(rewriter, loc, kind, lhs.imaginary, rhs.imaginary);
    Value decided = cir::ConstantOp::create(
        rewriter, loc,
        cir::BoolAttr::get(rewriter.getContext(), op.getType(), !isEquality));
    if (isEquality)
      rewriter.replaceOpWithNewOp<cir::SelectOp>(op, real, imaginary, decided);
    else
      rewriter.replaceOpWithNewOp<cir::SelectOp>(op, real, decided, imaginary);
    return success();
  }
};

} // namespace

void populateCIRConvertComplexPatterns(ConversionContext &context,
                                       RewritePatternSet &patterns) {
  MLIRContext *mlirContext = patterns.getContext();
  patterns.add<ComplexCreateOpLowering, ComplexRealOpLowering,
               ComplexImagOpLowering, ComplexRealPtrOpLowering,
               ComplexImagPtrOpLowering>(context, mlirContext);
  patterns.add<PartwiseOpLowering<cir::ComplexAddOp, cir::AddOp>,
               PartwiseOpLowering<cir::ComplexSubOp, cir::SubOp>,
               PartwiseOpLowering<cir::ComplexFAddOp, cir::FAddOp>,
               PartwiseOpLowering<cir::ComplexFSubOp, cir::FSubOp>>(
      context, mlirContext);
  patterns.add<ComplexCmpOpLowering>(context, mlirContext, complexBenefit);
}

} // namespace mlir::cirtocore
