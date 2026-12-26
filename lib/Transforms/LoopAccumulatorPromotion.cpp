//===- LoopAccumulatorPromotion.cpp - Promote load-acc-store -------*- C++
//-*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file implements promotion of load-accumulate-store patterns in SCF
// loops to iter_args. This eliminates redundant memory traffic for
// accumulation patterns like:
//
//   scf.for %k = ... {
//     %val = memref.load %mem[%i, %j]
//     %new = arith.addf %val, %product
//     memref.store %new, %mem[%i, %j]
//   }
//
// After promotion:
//
//   %init = memref.load %mem[%i, %j]
//   %result = scf.for %k = ... iter_args(%acc = %init) -> (f64) {
//     %new = arith.addf %acc, %product
//     scf.yield %new
//   }
//   memref.store %result, %mem[%i, %j]
//
//===----------------------------------------------------------------------===//

#include "TransformUtils.h"
#include "Transforms/TransformsPasses.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "llvm/ADT/MapVector.h"

namespace mlir::transforms {

#define GEN_PASS_DEF_LOOPACCUMULATORPROMOTION
#include "Transforms/TransformsPasses.h.inc"

namespace {
/// A load and a store of the same loop-invariant address, where the stored
/// value is computed from the loaded one.
struct Candidate {
  memref::LoadOp loadOp;
  memref::StoreOp storeOp;
};
} // namespace

static bool hasPositiveTripCount(scf::ForOp forOp) {
  IntegerAttr lb = getArithConstantIntegerAttr(forOp.getLowerBound());
  IntegerAttr ub = getArithConstantIntegerAttr(forOp.getUpperBound());
  return lb && ub && lb.getValue().slt(ub.getValue());
}

/// Returns the value written to `memref[indices]` by a store that precedes
/// `beforeOp` with no memory write in between, and a null value otherwise.
static Value findPrecedingStoreValue(Operation *beforeOp, Value memref,
                                     OperandRange indices) {
  for (Operation *prev = beforeOp->getPrevNode(); prev;
       prev = prev->getPrevNode()) {
    if (auto storeOp = dyn_cast<memref::StoreOp>(prev)) {
      // A store to any other address could alias.
      bool isSameAddress = storeOp.getMemRef() == memref &&
                           llvm::equal(storeOp.getIndices(), indices);
      return isSameAddress ? storeOp.getValueToStore() : Value();
    }
    if (!isa<memref::LoadOp>(prev) && !isMemoryEffectFree(prev))
      return nullptr;
  }
  return nullptr;
}

/// A function argument or any other non-allocation source could alias.
static bool isFromAlloc(Value memref) {
  return isa_and_nonnull<memref::AllocOp, memref::AllocaOp>(
      memref.getDefiningOp());
}

/// Ops that do not declare their effects (func.call, nested loops) are assumed
/// to access memory unless they are recursively effect-free. Allocating or
/// freeing does not interfere with a promoted location.
static bool mayReadOrWriteMemory(Operation &op) {
  auto memEffects = dyn_cast<MemoryEffectOpInterface>(&op);
  if (!memEffects)
    return !isMemoryEffectFree(&op);
  SmallVector<MemoryEffects::EffectInstance> effects;
  memEffects.getEffects(effects);
  return llvm::any_of(effects, [](const MemoryEffects::EffectInstance &effect) {
    return isa<MemoryEffects::Read, MemoryEffects::Write>(effect.getEffect());
  });
}

/// Returns the memrefs with exactly one load and one store in the body of
/// `forOp` that can be carried in an iter_arg instead.
static SmallVector<Candidate> collectCandidates(scf::ForOp forOp) {
  Block *body = forOp.getBody();

  // MapVector: candidates are visited in program order of their loads, so
  // the emitted IR does not depend on pointer hashing.
  llvm::MapVector<Value, SmallVector<memref::LoadOp>> loadsByMemref;
  DenseMap<Value, SmallVector<memref::StoreOp>> storesByMemref;
  for (Operation &op : *body) {
    if (auto loadOp = dyn_cast<memref::LoadOp>(&op))
      loadsByMemref[loadOp.getMemRef()].push_back(loadOp);
    else if (auto storeOp = dyn_cast<memref::StoreOp>(&op))
      storesByMemref[storeOp.getMemRef()].push_back(storeOp);
    else if (!isa<scf::YieldOp>(&op) && mayReadOrWriteMemory(op))
      return {};
  }

  SmallVector<Candidate> candidates;
  for (auto &[memref, memLoads] : loadsByMemref) {
    auto storeIt = storesByMemref.find(memref);
    if (memLoads.size() != 1 || storeIt == storesByMemref.end() ||
        storeIt->second.size() != 1)
      continue;
    memref::LoadOp loadOp = memLoads[0];
    memref::StoreOp storeOp = storeIt->second[0];

    if (!isFromAlloc(memref) || !forOp.isDefinedOutsideOfLoop(memref))
      continue;
    bool hasSameInvariantIndices =
        llvm::equal(loadOp.getIndices(), storeOp.getIndices()) &&
        llvm::all_of(loadOp.getIndices(), [&](Value index) {
          return forOp.isDefinedOutsideOfLoop(index);
        });
    if (!hasSameInvariantIndices)
      continue;
    if (!dependsOnValueWithinBlock(storeOp.getValueToStore(),
                                   loadOp.getResult(), body))
      continue;

    candidates.push_back({loadOp, storeOp});
  }
  return candidates;
}

static void promoteLoop(IRRewriter &rewriter, scf::ForOp forOp) {
  SmallVector<Candidate> candidates = collectCandidates(forOp);
  if (candidates.empty() || !hasPositiveTripCount(forOp))
    return;

  rewriter.setInsertionPoint(forOp);
  SmallVector<Value> initValues;
  for (auto &c : candidates) {
    Value init = findPrecedingStoreValue(forOp, c.loadOp.getMemRef(),
                                         c.loadOp.getIndices());
    if (!init)
      init =
          memref::LoadOp::create(rewriter, c.loadOp.getLoc(),
                                 c.loadOp.getMemRef(), c.loadOp.getIndices());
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
  auto newForOp = cast<scf::ForOp>(*result);

  rewriter.setInsertionPointAfter(newForOp);
  for (auto [i, c] : llvm::enumerate(candidates))
    memref::StoreOp::create(rewriter, c.storeOp.getLoc(),
                            newForOp.getResult(numOrigIterArgs + i),
                            c.storeOp.getMemRef(), c.storeOp.getIndices());

  // replaceWithAdditionalYields moved the body, candidate ops included, into
  // the new loop.
  for (auto &c : candidates)
    rewriter.eraseOp(c.storeOp);
  for (auto &c : candidates)
    if (c.loadOp->use_empty())
      rewriter.eraseOp(c.loadOp);
}

namespace {
struct LoopAccumulatorPromotion final
    : impl::LoopAccumulatorPromotionBase<LoopAccumulatorPromotion> {
  using LoopAccumulatorPromotionBase::LoopAccumulatorPromotionBase;

  void runOnOperation() override {
    IRRewriter rewriter(&getContext());
    for (scf::ForOp forOp :
         collectOpsInReversePostOrder<scf::ForOp>(getOperation()))
      promoteLoop(rewriter, forOp);
  }
};
} // namespace

} // namespace mlir::transforms
