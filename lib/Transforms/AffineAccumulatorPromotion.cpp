//===- AffineAccumulatorPromotion.cpp - Promote affine acc patterns -*- C++
//-*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file implements promotion of load-accumulate-store patterns in affine
// loops to iter_args. Unlike the SCF-level promote-loop-accumulators pass,
// this operates on affine.for/affine.load/affine.store and leverages affine
// dependence analysis to prove non-aliasing between the accumulator and other
// memory accesses. This enables promotion in cases the SCF pass cannot handle:
//
//   - Multiple loads from the same memref (grouped by access identity)
//   - Dynamic loop bounds (no trip count check needed)
//   - Index expressions that differ as SSA values but are structurally equal
//
// Example (nussinov DP kernel):
//
//   affine.for %k = ... {
//     %acc = affine.load %mem[%i, %j]          // accumulator
//     %v1  = affine.load %mem[%i, %k]          // non-aliasing read
//     %v2  = affine.load %mem[%k + 1, %j]      // non-aliasing read
//     %new = max(%acc, %v1 + %v2)
//     affine.store %new, %mem[%i, %j]           // accumulator
//   }
//
// After promotion:
//
//   %init = affine.load %mem[%i, %j]
//   %result = affine.for %k = ... iter_args(%acc = %init) -> (i32) {
//     %v1  = affine.load %mem[%i, %k]
//     %v2  = affine.load %mem[%k + 1, %j]
//     %new = max(%acc, %v1 + %v2)
//     affine.yield %new
//   }
//   affine.store %result, %mem[%i, %j]
//
//===----------------------------------------------------------------------===//

#include "TransformUtils.h"
#include "Transforms/TransformsPasses.h"

#include "mlir/Dialect/Affine/Analysis/AffineAnalysis.h"
#include "mlir/Dialect/Affine/Analysis/LoopAnalysis.h"
#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"

namespace mlir::transforms {

#define GEN_PASS_DEF_AFFINEPROMOTEACCUMULATORS
#include "Transforms/TransformsPasses.h.inc"

namespace {
/// A load and a store of the same loop-invariant address, where the stored
/// value is computed from the loaded one.
struct Candidate {
  affine::AffineLoadOp loadOp;
  affine::AffineStoreOp storeOp;
};
} // namespace

static unsigned getNumEnclosingAffineFors(Operation *op) {
  unsigned depth = 0;
  for (Operation *parent = op->getParentOp(); parent;
       parent = parent->getParentOp()) {
    if (isa<affine::AffineForOp>(parent))
      ++depth;
  }
  return depth;
}

static bool isAddressDefinedOutsideLoop(Value memref, ValueRange mapOperands,
                                        affine::AffineForOp forOp) {
  return forOp.isDefinedOutsideOfLoop(memref) &&
         llvm::all_of(mapOperands, [&](Value operand) {
           return forOp.isDefinedOutsideOfLoop(operand);
         });
}

/// Returns the value written to the address of `loadOp` by a store that
/// precedes `beforeOp` with no memory write in between, and a null value
/// otherwise.
static Value findPrecedingStoreValue(Operation *beforeOp,
                                     affine::AffineLoadOp loadOp) {
  affine::MemRefAccess loadAccess(loadOp);
  for (Operation *prev = beforeOp->getPrevNode(); prev;
       prev = prev->getPrevNode()) {
    // A store to any other address could alias.
    if (auto storeOp = dyn_cast<affine::AffineStoreOp>(prev))
      return affine::MemRefAccess(storeOp) == loadAccess
                 ? storeOp.getValueToStore()
                 : Value();
    if (!isa<affine::AffineLoadOp>(prev) && !isMemoryEffectFree(prev))
      return nullptr;
  }
  return nullptr;
}

/// Returns the load/store pairs in the body of `forOp` that can be carried in
/// an iter_arg instead.
static SmallVector<Candidate> collectCandidates(affine::AffineForOp forOp) {
  Block *body = forOp.getBody();

  SmallVector<affine::AffineLoadOp> loads;
  SmallVector<affine::AffineStoreOp> stores;
  for (auto &op : body->getOperations()) {
    if (auto loadOp = dyn_cast<affine::AffineLoadOp>(&op))
      loads.push_back(loadOp);
    else if (auto storeOp = dyn_cast<affine::AffineStoreOp>(&op))
      stores.push_back(storeOp);
    else if (!isa<affine::AffineYieldOp>(&op) && !isMemoryEffectFree(&op))
      return {};
  }
  if (loads.empty() || stores.empty())
    return {};

  SmallVector<affine::MemRefAccess> loadAccesses(loads.begin(), loads.end());
  SmallVector<affine::MemRefAccess> storeAccesses(stores.begin(), stores.end());

  SmallVector<Candidate> candidates;
  for (const affine::MemRefAccess &storeAccess : storeAccesses) {
    auto storeOp = cast<affine::AffineStoreOp>(storeAccess.opInst);
    if (!affine::isInvariantAccess(storeOp, forOp) ||
        !isAddressDefinedOutsideLoop(storeOp.getMemRef(),
                                     storeOp.getMapOperands(), forOp))
      continue;

    // The location must have exactly one load and one store.
    if (llvm::count(loadAccesses, storeAccess) != 1)
      continue;
    size_t loadIdx = std::distance(loadAccesses.begin(),
                                   llvm::find(loadAccesses, storeAccess));
    affine::AffineLoadOp loadOp = loads[loadIdx];
    if (llvm::count(storeAccesses, loadAccesses[loadIdx]) != 1)
      continue;

    if (!isAddressDefinedOutsideLoop(loadOp.getMemRef(),
                                     loadOp.getMapOperands(), forOp))
      continue;
    if (!dependsOnValueWithinBlock(storeOp.getValueToStore(),
                                   loadOp.getResult(), body))
      continue;

    assert(llvm::none_of(candidates,
                         [&](Candidate c) {
                           return c.loadOp == loadOp || c.storeOp == storeOp;
                         }) &&
           "a location with one load and one store yields one candidate");
    candidates.push_back({loadOp, storeOp});
  }

  // Passing the number of enclosing loops, this one included, makes
  // checkMemrefAccessDependence consider all loop bound constraints.
  unsigned loopDepth = getNumEnclosingAffineFors(loads[0]);
  llvm::erase_if(candidates, [&](Candidate c) {
    affine::MemRefAccess candStoreAccess(c.storeOp);
    auto mayDependOnCandStore = [&](const affine::MemRefAccess &other) {
      if (other.opInst == c.loadOp.getOperation() ||
          other.opInst == c.storeOp.getOperation() ||
          other.memref != c.storeOp.getMemRef())
        return false;
      return !affine::noDependence(affine::checkMemrefAccessDependence(
          candStoreAccess, other, loopDepth));
    };
    return llvm::any_of(loadAccesses, mayDependOnCandStore) ||
           llvm::any_of(storeAccesses, mayDependOnCandStore);
  });
  return candidates;
}

static void promoteLoop(IRRewriter &rewriter, affine::AffineForOp forOp) {
  SmallVector<Candidate> candidates = collectCandidates(forOp);
  if (candidates.empty())
    return;

  rewriter.setInsertionPoint(forOp);
  SmallVector<Value> initValues;
  for (auto &c : candidates) {
    Value init = findPrecedingStoreValue(forOp, c.loadOp);
    if (!init)
      init = affine::AffineLoadOp::create(
          rewriter, c.loadOp.getLoc(), c.loadOp.getMemRef(),
          c.loadOp.getAffineMap(), c.loadOp.getMapOperands());
    initValues.push_back(init);
  }

  unsigned numOrigIterArgs = forOp.getNumRegionIterArgs();
  auto newYieldFn = [&](OpBuilder &, Location,
                        ArrayRef<BlockArgument> accumulators) {
    SmallVector<Value> yieldValues;
    for (auto [c, accumulator] : llvm::zip_equal(candidates, accumulators)) {
      rewriter.replaceAllUsesWith(c.loadOp.getResult(), accumulator);
      // Read after the replacement: the stored value may be the load itself.
      yieldValues.push_back(c.storeOp.getValueToStore());
    }
    return yieldValues;
  };
  auto result = forOp.replaceWithAdditionalYields(
      rewriter, initValues, /*replaceInitOperandUsesInLoop=*/false, newYieldFn);
  if (failed(result))
    return;
  auto newForOp = cast<affine::AffineForOp>(*result);

  rewriter.setInsertionPointAfter(newForOp);
  for (auto [i, c] : llvm::enumerate(candidates))
    affine::AffineStoreOp::create(
        rewriter, c.storeOp.getLoc(), newForOp.getResult(numOrigIterArgs + i),
        c.storeOp.getMemRef(), c.storeOp.getAffineMap(),
        c.storeOp.getMapOperands());

  // replaceWithAdditionalYields moved the body, candidate ops included, into
  // the new loop.
  for (auto &c : candidates)
    rewriter.eraseOp(c.storeOp);
  for (auto &c : candidates)
    if (c.loadOp->use_empty())
      rewriter.eraseOp(c.loadOp);
}

namespace {
struct AffineAccumulatorPromotion final
    : impl::AffinePromoteAccumulatorsBase<AffineAccumulatorPromotion> {
  using AffinePromoteAccumulatorsBase::AffinePromoteAccumulatorsBase;

  void runOnOperation() override {
    IRRewriter rewriter(&getContext());
    for (affine::AffineForOp forOp :
         collectOpsInReversePostOrder<affine::AffineForOp>(getOperation()))
      promoteLoop(rewriter, forOp);
  }
};
} // namespace

} // namespace mlir::transforms
