//===- CIRConvertAtomics.cpp - Atomic operation patterns --------*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// The generated modules are single-threaded, so an atomic operation is the
// sequence of plain memory accesses it stands for and fences do nothing.
//
//===----------------------------------------------------------------------===//

#include "../../ConversionSupport/ConversionUtils.h"
#include "../../ConversionSupport/MemoryAccess.h"
#include "../../ConversionSupport/ScalarBuilder.h"
#include "../../Diagnostics.h"
#include "../CIRConversionPatterns.h"

#include "clang/CIR/Dialect/IR/CIRDialect.h"

namespace mlir::cirtocore {

template <typename AtomicOp> static AccessFlags getAccessFlags(AtomicOp op) {
  return {op.getAlignment(), op.getIsVolatile()};
}

/// The value `cir.atomic.fetch` writes back, or null for an operation that
/// does not exist on integers.
static Value updateInteger(ScalarBuilder scalars, cir::AtomicFetchKind kind,
                           Value old, Value operand, bool isSigned) {
  using arith::CmpIPredicate;
  switch (kind) {
  case cir::AtomicFetchKind::Add:
    return scalars.add(old, operand);
  case cir::AtomicFetchKind::Sub:
    return scalars.sub(old, operand);
  case cir::AtomicFetchKind::And:
    return scalars.bitAnd(old, operand);
  case cir::AtomicFetchKind::Or:
    return scalars.bitOr(old, operand);
  case cir::AtomicFetchKind::Xor:
    return scalars.bitXor(old, operand);
  case cir::AtomicFetchKind::Nand:
    return scalars.bitNot(scalars.bitAnd(old, operand));
  case cir::AtomicFetchKind::Max:
    return scalars.select(
        scalars.compare(isSigned ? CmpIPredicate::sgt : CmpIPredicate::ugt, old,
                        operand),
        old, operand);
  case cir::AtomicFetchKind::Min:
    return scalars.select(
        scalars.compare(isSigned ? CmpIPredicate::slt : CmpIPredicate::ult, old,
                        operand),
        old, operand);
  case cir::AtomicFetchKind::UIncWrap: {
    Value isBelowLimit = scalars.unsignedLess(old, operand);
    Value incremented = scalars.add(old, scalars.constantLike(old, 1));
    Value zero = scalars.constantLike(old, 0);
    return scalars.select(isBelowLimit, incremented, zero);
  }
  case cir::AtomicFetchKind::UDecWrap: {
    Value isZero = scalars.isZero(old);
    Value isAboveLimit = scalars.unsignedLess(operand, old);
    Value wraps = scalars.bitOr(isZero, isAboveLimit);
    return scalars.select(wraps, operand,
                          scalars.sub(old, scalars.constantLike(old, 1)));
  }
  default:
    return nullptr;
  }
}

/// The value `cir.atomic.fetch` writes back, or null for an operation that
/// does not exist on floating-point numbers. The IEEE 754 `maximum` and
/// `minimum` have no f128 implementation.
static Value updateFloat(OpBuilder &builder, Location loc,
                         cir::AtomicFetchKind kind, Value old, Value operand) {
  switch (kind) {
  case cir::AtomicFetchKind::Add:
    return arith::AddFOp::create(builder, loc, old, operand);
  case cir::AtomicFetchKind::Sub:
    return arith::SubFOp::create(builder, loc, old, operand);
  case cir::AtomicFetchKind::Max:
    return arith::MaxNumFOp::create(builder, loc, old, operand);
  case cir::AtomicFetchKind::Min:
    return arith::MinNumFOp::create(builder, loc, old, operand);
  case cir::AtomicFetchKind::Maximum:
    if (old.getType().isF128())
      return nullptr;
    return arith::MaximumFOp::create(builder, loc, old, operand);
  case cir::AtomicFetchKind::Minimum:
    if (old.getType().isF128())
      return nullptr;
    return arith::MinimumFOp::create(builder, loc, old, operand);
  default:
    return nullptr;
  }
}

namespace {

struct AtomicFetchOpLowering : CIRToCorePattern<cir::AtomicFetchOp> {
  using CIRToCorePattern::CIRToCorePattern;

  LogicalResult
  matchAndRewrite(cir::AtomicFetchOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    Type type = op.getVal().getType();
    if (isAggregateType(type))
      return unsupported(loc, "atomic update of " + describe(type));
    FailureOr<Value> old = loadValue(context, rewriter, loc, type,
                                     adaptor.getPtr(), getAccessFlags(op));
    if (failed(old))
      return failure();
    Value updated =
        isa<IntegerType>(old->getType())
            ? updateInteger(ScalarBuilder(rewriter, loc), op.getBinop(), *old,
                            adaptor.getVal(), isSignedInteger(type))
            : updateFloat(rewriter, loc, op.getBinop(), *old, adaptor.getVal());
    if (!updated)
      return unsupported(loc, "atomic '" +
                                  cir::stringifyAtomicFetchKind(op.getBinop()) +
                                  "' on " + describe(type));
    if (failed(storeValue(context, rewriter, loc, type, updated,
                          adaptor.getPtr(), getAccessFlags(op))))
      return failure();
    rewriter.replaceOp(op, op.getFetchFirst() ? *old : updated);
    return success();
  }
};

struct AtomicXchgOpLowering : CIRToCorePattern<cir::AtomicXchgOp> {
  using CIRToCorePattern::CIRToCorePattern;

  LogicalResult
  matchAndRewrite(cir::AtomicXchgOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Type type = op.getVal().getType();
    FailureOr<Value> old = loadValue(context, rewriter, op.getLoc(), type,
                                     adaptor.getPtr(), getAccessFlags(op));
    if (failed(old) || failed(storeValue(context, rewriter, op.getLoc(), type,
                                         adaptor.getVal(), adaptor.getPtr(),
                                         getAccessFlags(op))))
      return failure();
    rewriter.replaceOp(op, *old);
    return success();
  }
};

/// Storing the old value back on a mismatch is unobservable without threads
/// and keeps the operation free of control flow.
struct AtomicCmpXchgOpLowering : CIRToCorePattern<cir::AtomicCmpXchgOp> {
  using CIRToCorePattern::CIRToCorePattern;

  LogicalResult
  matchAndRewrite(cir::AtomicCmpXchgOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    Type type = op.getExpected().getType();
    if (isAggregateType(type) ||
        !isa<IntegerType>(adaptor.getExpected().getType()))
      return unsupported(loc,
                         "atomic compare and exchange of " + describe(type));
    FailureOr<Value> old = loadValue(context, rewriter, loc, type,
                                     adaptor.getPtr(), getAccessFlags(op));
    if (failed(old))
      return failure();
    ScalarBuilder scalars(rewriter, loc);
    Value isExpected = scalars.equal(*old, adaptor.getExpected());
    Value stored = scalars.select(isExpected, adaptor.getDesired(), *old);
    if (failed(storeValue(context, rewriter, loc, type, stored,
                          adaptor.getPtr(), getAccessFlags(op))))
      return failure();
    rewriter.replaceOp(op, {*old, isExpected});
    return success();
  }
};

struct AtomicTestAndSetOpLowering : CIRToCorePattern<cir::AtomicTestAndSetOp> {
  using CIRToCorePattern::CIRToCorePattern;

  LogicalResult
  matchAndRewrite(cir::AtomicTestAndSetOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    Type type = op.getPtr().getType().getPointee();
    FailureOr<Value> old = loadValue(context, rewriter, loc, type,
                                     adaptor.getPtr(), getAccessFlags(op));
    if (failed(old))
      return failure();
    ScalarBuilder scalars(rewriter, loc);
    if (failed(storeValue(context, rewriter, loc, type,
                          scalars.constantLike(*old, 1), adaptor.getPtr(),
                          getAccessFlags(op))))
      return failure();
    rewriter.replaceOp(op,
                       scalars.notEqual(*old, scalars.constantLike(*old, 0)));
    return success();
  }
};

struct AtomicClearOpLowering : CIRToCorePattern<cir::AtomicClearOp> {
  using CIRToCorePattern::CIRToCorePattern;

  LogicalResult
  matchAndRewrite(cir::AtomicClearOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    Value cleared =
        createIntegerConstant(rewriter, loc, rewriter.getI8Type(), 0);
    if (failed(storeValue(context, rewriter, loc,
                          op.getPtr().getType().getPointee(), cleared,
                          adaptor.getPtr(), getAccessFlags(op))))
      return failure();
    rewriter.eraseOp(op);
    return success();
  }
};

struct AtomicFenceOpLowering : CIRToCorePattern<cir::AtomicFenceOp> {
  using CIRToCorePattern::CIRToCorePattern;

  LogicalResult
  matchAndRewrite(cir::AtomicFenceOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    rewriter.eraseOp(op);
    return success();
  }
};

} // namespace

void populateCIRConvertAtomicsPatterns(ConversionContext &context,
                                       RewritePatternSet &patterns) {
  patterns.add<AtomicFetchOpLowering, AtomicXchgOpLowering,
               AtomicCmpXchgOpLowering, AtomicTestAndSetOpLowering,
               AtomicClearOpLowering, AtomicFenceOpLowering>(
      context, patterns.getContext());
}

} // namespace mlir::cirtocore
