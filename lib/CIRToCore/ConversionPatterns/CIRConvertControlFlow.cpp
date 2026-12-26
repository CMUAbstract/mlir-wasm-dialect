//===- CIRConvertControlFlow.cpp - ClangIR control flow ---------*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// The result is flat; lift-cf-to-scf recovers structured control flow from it.
//
//===----------------------------------------------------------------------===//

#include "../ConversionSupport/MemoryAccess.h"
#include "../ConversionSupport/PassedValues.h"
#include "CIRConversionPatterns.h"
#include "WAMI/WAMIOps.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlowOps.h"
#include "mlir/Dialect/UB/IR/UBOps.h"

#include "clang/CIR/Dialect/IR/CIRDialect.h"

namespace mlir::cirtocore {

/// Widest scrutinee lift-cf-to-scf can turn into an index.
static constexpr unsigned maxSwitchWidth = 64;

static void createCompareChain(cir::SwitchFlatOp op,
                               cir::SwitchFlatOp::Adaptor adaptor,
                               ArrayRef<APInt> caseValues,
                               ConversionPatternRewriter &rewriter) {
  Location loc = op.getLoc();
  Value condition = adaptor.getCondition();
  Region *region = op->getParentRegion();
  Region::iterator afterSwitch = std::next(op->getBlock()->getIterator());
  for (auto [value, destination, operands] : llvm::zip_equal(
           caseValues, op.getCaseDestinations(), adaptor.getCaseOperands())) {
    Value caseValue = arith::ConstantOp::create(
        rewriter, loc, condition.getType(),
        rewriter.getIntegerAttr(condition.getType(), value));
    Value matches = arith::CmpIOp::create(
        rewriter, loc, arith::CmpIPredicate::eq, condition, caseValue);
    OpBuilder::InsertPoint comparison = rewriter.saveInsertionPoint();
    Block *nextComparison = rewriter.createBlock(region, afterSwitch);
    rewriter.restoreInsertionPoint(comparison);
    cf::CondBranchOp::create(rewriter, loc, matches, destination, operands,
                             nextComparison, ValueRange());
    rewriter.setInsertionPointToEnd(nextComparison);
  }
  cf::BranchOp::create(rewriter, loc, op.getDefaultDestination(),
                       adaptor.getDefaultOperands());
  rewriter.eraseOp(op);
}

namespace {

struct BrOpLowering : CIRToCorePattern<cir::BrOp> {
  using CIRToCorePattern::CIRToCorePattern;

  LogicalResult
  matchAndRewrite(cir::BrOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    rewriter.replaceOpWithNewOp<cf::BranchOp>(op, op.getDest(),
                                              adaptor.getDestOperands());
    return success();
  }
};

struct BrCondOpLowering : CIRToCorePattern<cir::BrCondOp> {
  using CIRToCorePattern::CIRToCorePattern;

  LogicalResult
  matchAndRewrite(cir::BrCondOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    rewriter.replaceOpWithNewOp<cf::CondBranchOp>(
        op, adaptor.getCond(), op.getDestTrue(), adaptor.getDestOperandsTrue(),
        op.getDestFalse(), adaptor.getDestOperandsFalse());
    return success();
  }
};

struct SwitchFlatOpLowering : CIRToCorePattern<cir::SwitchFlatOp> {
  using CIRToCorePattern::CIRToCorePattern;

  LogicalResult
  matchAndRewrite(cir::SwitchFlatOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    SmallVector<APInt> caseValues = llvm::map_to_vector(
        op.getCaseValues().getAsRange<cir::IntAttr>(),
        [](cir::IntAttr caseValue) { return caseValue.getValue(); });
    Value condition = adaptor.getCondition();
    if (cast<IntegerType>(condition.getType()).getWidth() > maxSwitchWidth) {
      createCompareChain(op, adaptor, caseValues, rewriter);
      return success();
    }

    rewriter.replaceOpWithNewOp<cf::SwitchOp>(
        op, condition, op.getDefaultDestination(), adaptor.getDefaultOperands(),
        ArrayRef<APInt>(caseValues), llvm::to_vector(op.getCaseDestinations()),
        adaptor.getCaseOperands());
    return success();
  }
};

struct ReturnOpLowering : CIRToCorePattern<cir::ReturnOp> {
  using CIRToCorePattern::CIRToCorePattern;

  LogicalResult
  matchAndRewrite(cir::ReturnOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto function = op->getParentOfType<func::FuncOp>();
    const LoweredSignature &signature = context.getSignature(function);
    const ValuePassing &result = signature.result;
    Location loc = op.getLoc();

    SmallVector<Value> returned;
    if (signature.returnsThroughPointer()) {
      if (failed(storeValue(context, rewriter, loc, result.sourceType,
                            adaptor.getInput().front(),
                            function.getArgument(0))))
        return failure();
    } else if (result.kind != PassingKind::Ignore) {
      FailureOr<SmallVector<Value>> passed = createPassedValues(
          context, rewriter, loc, result, adaptor.getInput().front());
      if (failed(passed))
        return failure();
      returned = std::move(*passed);
    }
    rewriter.replaceOpWithNewOp<func::ReturnOp>(op, returned);
    return success();
  }
};

struct UnreachableOpLowering : CIRToCorePattern<cir::UnreachableOp> {
  using CIRToCorePattern::CIRToCorePattern;

  LogicalResult
  matchAndRewrite(cir::UnreachableOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    rewriter.replaceOpWithNewOp<ub::UnreachableOp>(op);
    return success();
  }
};

/// A trapping terminator of its own would be a second kind of function exit,
/// which lift-cf-to-scf cannot structure; the trap is an ordinary operation
/// followed by the one unreachable terminator.
struct TrapOpLowering : CIRToCorePattern<cir::TrapOp> {
  using CIRToCorePattern::CIRToCorePattern;

  LogicalResult
  matchAndRewrite(cir::TrapOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    wami::TrapOp::create(rewriter, op.getLoc());
    rewriter.replaceOpWithNewOp<ub::UnreachableOp>(op);
    return success();
  }
};

} // namespace

void populateCIRConvertControlFlowPatterns(ConversionContext &context,
                                           RewritePatternSet &patterns) {
  patterns.add<BrOpLowering, BrCondOpLowering, SwitchFlatOpLowering,
               ReturnOpLowering, UnreachableOpLowering, TrapOpLowering>(
      context, patterns.getContext());
}

} // namespace mlir::cirtocore
