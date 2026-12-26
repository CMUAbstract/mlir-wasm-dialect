//===- AffineSimplifyIf.cpp - Eliminate provable affine.if ops ------------===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file implements a pass that eliminates affine.if operations whose
// conditions are provably always true or always false given enclosing
// affine.for loop bounds. Uses MLIR's Presburger arithmetic (via
// FlatAffineValueConstraints) to check emptiness of the domain intersected
// with the negation of each constraint in the IntegerSet.
//
// Example (nussinov):
//
//   affine.for %arg0 = 0 to 500 {
//     affine.for %arg1 = affine_map<(d0) -> (-d0 + 500)>(%arg0) to 500 {
//       affine.if affine_set<(d0) : (d0 - 1 >= 0)>(%arg1) {
//         ...  // always true since arg1 >= 500 - arg0 >= 1 (when arg0 < 500)
//       }
//     }
//   }
//
// After this pass, the affine.if is removed and the then-block is inlined.
//
//===----------------------------------------------------------------------===//

#include "Transforms/TransformsPasses.h"

#include "mlir/Dialect/Affine/Analysis/AffineAnalysis.h"
#include "mlir/Dialect/Affine/Analysis/AffineStructures.h"
#include "mlir/Dialect/Affine/Analysis/Utils.h"
#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/IntegerSet.h"
#include "llvm/Support/Debug.h"

#define DEBUG_TYPE "affine-simplify-if"

namespace mlir::transforms {

#define GEN_PASS_DEF_AFFINESIMPLIFYIF
#include "Transforms/TransformsPasses.h.inc"

using affine::FlatAffineValueConstraints;

/// Returns the negation -f(x) - 1 >= 0 of the inequality f(x) >= 0.
static SmallVector<int64_t> negatedInequality(ArrayRef<int64_t> row) {
  SmallVector<int64_t> negated =
      llvm::map_to_vector(row, [](int64_t coeff) { return -coeff; });
  negated.back() -= 1;
  return negated;
}

/// Adds the inequality `row` to `cst` and checks whether no point is left.
/// `row` may predate local variables that merging added to `cst`; they take a
/// zero coefficient.
static bool isEmptyWithInequality(FlatAffineValueConstraints &cst,
                                  SmallVector<int64_t> row) {
  while (row.size() < cst.getNumCols())
    row.insert(row.end() - 1, 0);
  cst.addInequality(row);
  return cst.isEmpty();
}

/// Checks that `domain` implies every constraint of `condCst`, i.e. that
/// domain ∧ ¬constraint is empty for each of them.
static bool isAlwaysTrue(const FlatAffineValueConstraints &domain,
                         FlatAffineValueConstraints &condCst) {
  FlatAffineValueConstraints mergedDomain(domain);
  mergedDomain.mergeAndAlignVarsWithOther(0, &condCst);

  // Merging adds columns to both systems when either has local variables, so
  // every test merges its own copy again.
  auto mergedWithCond = [&] {
    FlatAffineValueConstraints test(mergedDomain);
    test.mergeAndAlignVarsWithOther(0, &condCst);
    return test;
  };

  unsigned numIneqs = condCst.getNumInequalities();
  unsigned numEqs = condCst.getNumEqualities();

  for (unsigned i = 0; i < numIneqs; ++i) {
    FlatAffineValueConstraints test = mergedWithCond();
    if (!isEmptyWithInequality(test,
                               negatedInequality(condCst.getInequality64(i))))
      return false;
  }

  for (unsigned i = 0; i < numEqs; ++i) {
    // f(x) = 0 is negated to f(x) - 1 >= 0 ∨ -f(x) - 1 >= 0.
    SmallVector<int64_t> row(condCst.getEquality64(i));
    SmallVector<int64_t> positive(row);
    positive.back() -= 1;

    FlatAffineValueConstraints positiveTest = mergedWithCond();
    if (!isEmptyWithInequality(positiveTest, positive))
      return false;
    FlatAffineValueConstraints negativeTest = mergedWithCond();
    if (!isEmptyWithInequality(negativeTest, negatedInequality(row)))
      return false;
  }

  return true;
}

/// Checks that domain ∧ condition is empty.
static bool isAlwaysFalse(const FlatAffineValueConstraints &domain,
                          FlatAffineValueConstraints &condCst) {
  FlatAffineValueConstraints test(domain);
  test.mergeAndAlignVarsWithOther(0, &condCst);
  test.append(condCst);
  return test.isEmpty();
}

/// Replaces `ifOp` with the non-terminator ops of `block`, or with nothing if
/// `block` is null.
static void replaceIfWithBlockContents(affine::AffineIfOp ifOp, Block *block) {
  if (block)
    for (auto &op : llvm::make_early_inc_range(block->without_terminator()))
      op.moveBefore(ifOp);
  ifOp->erase();
}

/// Removes `ifOp` if its condition is always true or always false within the
/// iteration domain of the enclosing affine ops.
static void trySimplify(affine::AffineIfOp ifOp) {
  SmallVector<Operation *> enclosingOps;
  affine::getEnclosingAffineOps(*ifOp, &enclosingOps);

  SmallVector<Operation *> domainOps;
  for (Operation *op : enclosingOps) {
    if (isa<affine::AffineForOp>(op))
      domainOps.push_back(op);
    else if (auto enclosingIf = dyn_cast<affine::AffineIfOp>(op)) {
      // The condition does not hold in the else region.
      if (!enclosingIf.getThenRegion().isAncestor(ifOp->getParentRegion()))
        continue;
      // Semi-affine sets cannot be flattened (getIndexSet asserts on them);
      // skipping one only over-approximates the domain, which stays sound.
      if (llvm::all_of(enclosingIf.getIntegerSet().getConstraints(),
                       [](AffineExpr e) { return e.isPureAffine(); }))
        domainOps.push_back(op);
    }
  }

  if (domainOps.empty())
    return;

  FlatAffineValueConstraints domain;
  if (failed(affine::getIndexSet(domainOps, &domain)))
    return;

  IntegerSet iSet = ifOp.getIntegerSet();
  SmallVector<Value> operands(ifOp.getOperands());
  affine::canonicalizeSetAndOperands(&iSet, &operands);

  auto condCstOrFailure = FlatAffineValueConstraints::create(iSet, operands);
  if (failed(condCstOrFailure))
    return;
  FlatAffineValueConstraints condCst = std::move(*condCstOrFailure);

  if (isAlwaysTrue(domain, condCst)) {
    LLVM_DEBUG(llvm::dbgs() << "affine-simplify-if: eliminating always-true "
                            << ifOp << "\n");
    replaceIfWithBlockContents(ifOp, ifOp.getThenBlock());
    return;
  }

  if (isAlwaysFalse(domain, condCst)) {
    LLVM_DEBUG(llvm::dbgs() << "affine-simplify-if: eliminating always-false "
                            << ifOp << "\n");
    replaceIfWithBlockContents(ifOp,
                               ifOp.hasElse() ? ifOp.getElseBlock() : nullptr);
  }
}

namespace {
struct AffineSimplifyIf final : impl::AffineSimplifyIfBase<AffineSimplifyIf> {
  using AffineSimplifyIfBase::AffineSimplifyIfBase;

  void runOnOperation() override {
    // walk() is post-order, so simplifying an affine.if only erases nested
    // ifs that were visited before it, and the outer if sees the result of
    // inlining the inner ones.
    SmallVector<affine::AffineIfOp> ifOps;
    getOperation()->walk([&](affine::AffineIfOp ifOp) {
      // Removing an if with results would require merging yields.
      if (ifOp->getNumResults() == 0)
        ifOps.push_back(ifOp);
    });
    for (affine::AffineIfOp ifOp : ifOps)
      trySimplify(ifOp);
  }
};
} // namespace

} // namespace mlir::transforms
