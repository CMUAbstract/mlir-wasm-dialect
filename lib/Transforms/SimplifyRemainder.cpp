//===- SimplifyRemainder.cpp - Simplify remainder ops ------------*- C++
//-*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file simplifies remainder operations using integer range analysis.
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

static void simplifyRemainder(Operation *op, DataFlowSolver &solver,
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
  rewriter.setInsertionPoint(op);
  Location loc = op->getLoc();

  if (divisor.isPowerOf2()) {
    if (isSigned && failed(dataflow::staticallyNonNegative(solver, lhs)))
      return;
    Value maskConst = arith::ConstantOp::create(
        rewriter, loc,
        rewriter.getIntegerAttr(op->getResult(0).getType(), divisor - 1));
    rewriter.replaceOp(
        op, arith::AndIOp::create(rewriter, loc, lhs, maskConst).getResult());
    return;
  }

  if (!isSigned)
    return;

  auto *rangeState =
      solver.lookupState<dataflow::IntegerValueRangeLattice>(lhs);
  if (!rangeState || rangeState->getValue().isUninitialized())
    return;
  const auto &range = rangeState->getValue().getValue();
  int64_t smin = range.smin().getSExtValue();
  int64_t smax = range.smax().getSExtValue();
  int64_t n = divisor.getSExtValue();
  // A non-negative lhs has the same signed and unsigned remainder.
  if (n <= 0 || smin < 0)
    return;

  if (smax < n) {
    rewriter.replaceOp(op, lhs);
  } else if (smax < 2 * n) {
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

    SmallVector<Operation *> remOps;
    getOperation()->walk([&](Operation *op) {
      if (isa<arith::RemUIOp, arith::RemSIOp>(op))
        remOps.push_back(op);
    });

    IRRewriter rewriter(&getContext());
    for (Operation *op : remOps)
      simplifyRemainder(op, solver, rewriter);
  }
};
} // namespace

} // namespace mlir::transforms
