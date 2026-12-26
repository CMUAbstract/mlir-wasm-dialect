//===- SimplifyRemainder.cpp - Simplify remainder ops ---------------------===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "TransformUtils.h"
#include "Transforms/TransformsPasses.h"

#include "mlir/Analysis/DataFlow/IntegerRangeAnalysis.h"
#include "mlir/Analysis/DataFlow/Utils.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/PatternMatch.h"

namespace mlir::transforms {

#define GEN_PASS_DEF_SIMPLIFYREMAINDER
#include "Transforms/TransformsPasses.h.inc"

static void simplifyRemainder(Operation *op, const IntegerValueRange &lhsRange,
                              IRRewriter &rewriter) {
  Value lhs = op->getOperand(0);
  Value rhs = op->getOperand(1);
  IntegerAttr divisorAttr = getArithConstantIntegerAttr(rhs);
  if (!divisorAttr)
    return;
  const APInt &divisor = divisorAttr.getValue();
  // Existing constant folds handle rem x, 1.
  if (divisor.isOne())
    return;

  bool isSigned = isa<arith::RemSIOp>(op);
  // A non-negative lhs has the same signed and unsigned remainder.
  if (isSigned &&
      (lhsRange.isUninitialized() || lhsRange.getValue().smin().isNegative()))
    return;

  rewriter.setInsertionPoint(op);
  Location loc = op->getLoc();

  if (divisor.isPowerOf2()) {
    Value maskConst = arith::ConstantOp::create(
        rewriter, loc,
        rewriter.getIntegerAttr(op->getResult(0).getType(), divisor - 1));
    rewriter.replaceOp(
        op, arith::AndIOp::create(rewriter, loc, lhs, maskConst).getResult());
    return;
  }

  if (!isSigned || !divisor.isStrictlyPositive())
    return;

  const APInt &smax = lhsRange.getValue().smax();
  if (smax.slt(divisor)) {
    rewriter.replaceOp(op, lhs);
  } else if ((smax - divisor).slt(divisor)) {
    // One conditional subtraction brings lhs into [0, n).
    auto cmp = arith::CmpIOp::create(rewriter, loc, arith::CmpIPredicate::slt,
                                     lhs, rhs);
    auto sub = arith::SubIOp::create(rewriter, loc, lhs, rhs);
    rewriter.replaceOp(
        op, arith::SelectOp::create(rewriter, loc, cmp, lhs, sub).getResult());
  } else {
    rewriter.replaceOp(
        op, arith::RemUIOp::create(rewriter, loc, lhs, rhs).getResult());
  }
}

namespace {
struct SimplifyRemainder final
    : impl::SimplifyRemainderBase<SimplifyRemainder> {
  using SimplifyRemainderBase::SimplifyRemainderBase;

  void runOnOperation() override {
    DataFlowSolver solver;
    // Dead-code analysis plus sparse constant propagation: the range analysis
    // relies on both to resolve constant loop bounds.
    dataflow::loadBaselineAnalyses(solver);
    solver.load<dataflow::IntegerRangeAnalysis>();
    if (failed(solver.initializeAndRun(getOperation())))
      return signalPassFailure();

    // The solver keys its state by the address of a value, which a rewrite may
    // free and reuse, so every lookup precedes the first rewrite.
    SmallVector<std::pair<Operation *, IntegerValueRange>> remOps;
    getOperation()->walk([&](Operation *op) {
      if (!isa<arith::RemUIOp, arith::RemSIOp>(op))
        return;
      auto *lhsState = solver.lookupState<dataflow::IntegerValueRangeLattice>(
          op->getOperand(0));
      remOps.emplace_back(op, lhsState ? lhsState->getValue()
                                       : IntegerValueRange());
    });

    IRRewriter rewriter(&getContext());
    for (auto &[op, lhsRange] : remOps)
      simplifyRemainder(op, lhsRange, rewriter);
  }
};
} // namespace

} // namespace mlir::transforms
