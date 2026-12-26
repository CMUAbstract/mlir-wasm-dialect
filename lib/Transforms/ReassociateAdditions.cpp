//===- ReassociateAdditions.cpp - Reassociate addi trees ----------*- C++
//-*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file implements reassociation of arith.addi trees to expose common
// sub-expressions for CSE.
//
//===----------------------------------------------------------------------===//

#include "TransformUtils.h"
#include "Transforms/TransformsPasses.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/PatternMatch.h"

#include "llvm/ADT/SmallVector.h"

namespace mlir::transforms {

#define GEN_PASS_DEF_REASSOCIATEADDITIONS
#include "Transforms/TransformsPasses.h.inc"

namespace {
/// An arith.addi in a loop body with its flattened terms.
struct Candidate {
  arith::AddIOp op;
  /// Sorted canonically, so that equal term sets compare equal.
  SmallVector<Value> nonConstTerms;
  int64_t constSum = 0;
};
} // namespace

/// unrealized_conversion_cast(arith.constant) appears after
/// applyPartialConversion for index-to-i32 conversions.
static std::optional<int64_t> getConstantIntThroughOneCast(Value v) {
  if (auto castOp = v.getDefiningOp<UnrealizedConversionCastOp>())
    if (castOp.getNumOperands() == 1)
      v = castOp.getOperand(0);
  if (IntegerAttr attr = getArithConstantIntegerAttr(v))
    return attr.getValue().getSExtValue();
  return std::nullopt;
}

/// Recursively flatten an arith.addi tree into leaf terms.
/// Constants are summed; non-constants are collected.
/// Recurses through arith.addi regardless of where the op is defined.
/// Also recognizes arith.muli of two effective constants (possibly
/// through unrealized_conversion_cast) and folds their product into
/// constSum, so that reassociation can group addresses that differ
/// only by a constant offset.
static void flattenAddiTree(Value v, SmallVectorImpl<Value> &nonConstLeaves,
                            int64_t &constSum) {
  if (auto addOp = v.getDefiningOp<arith::AddIOp>()) {
    flattenAddiTree(addOp.getLhs(), nonConstLeaves, constSum);
    flattenAddiTree(addOp.getRhs(), nonConstLeaves, constSum);
    return;
  }
  if (auto cval = getConstantIntThroughOneCast(v)) {
    constSum += *cval;
    return;
  }
  // Fold muli where both operands are effective constants.
  if (auto mulOp = v.getDefiningOp<arith::MulIOp>()) {
    auto lhsConst = getConstantIntThroughOneCast(mulOp.getLhs());
    auto rhsConst = getConstantIntThroughOneCast(mulOp.getRhs());
    if (lhsConst && rhsConst) {
      constSum += *lhsConst * *rhsConst;
      return;
    }
  }
  nonConstLeaves.push_back(v);
}

/// Number of regions enclosing `block`.
static unsigned getBlockDepth(Block *block) {
  unsigned depth = 0;
  for (Operation *op = block->getParentOp(); op && op->getBlock();
       op = op->getBlock()->getParentOp())
    ++depth;
  return depth;
}

/// Deterministic strict ordering of two distinct blocks: outer blocks
/// first, then by position within the shared region. Never compares
/// pointers, which would make the pass output depend on allocation order.
static bool isBlockOrderedBefore(Block *a, Block *b) {
  unsigned depthA = getBlockDepth(a);
  unsigned depthB = getBlockDepth(b);
  if (depthA != depthB)
    return depthA < depthB;
  assert(a->getParent() == b->getParent() &&
         "all terms of a candidate are visible at the same point, so blocks "
         "at equal depth share a region");
  for (Block &block : *a->getParent()) {
    if (&block == a)
      return true;
    if (&block == b)
      return false;
  }
  llvm_unreachable("block is not in its parent region");
}

/// Sort terms canonically for deterministic grouping.
/// Block arguments first (by owner block, then arg number),
/// then op results (by block, then isBeforeInBlock order).
static void sortTermsCanonically(SmallVectorImpl<Value> &terms) {
  llvm::sort(terms, [](Value a, Value b) {
    bool aIsArg = isa<BlockArgument>(a);
    bool bIsArg = isa<BlockArgument>(b);
    if (aIsArg != bIsArg)
      return aIsArg;
    if (aIsArg) {
      auto argA = cast<BlockArgument>(a);
      auto argB = cast<BlockArgument>(b);
      if (argA.getOwner() != argB.getOwner())
        return isBlockOrderedBefore(argA.getOwner(), argB.getOwner());
      return argA.getArgNumber() < argB.getArgNumber();
    }
    auto *opA = a.getDefiningOp();
    auto *opB = b.getDefiningOp();
    if (opA->getBlock() != opB->getBlock())
      return isBlockOrderedBefore(opA->getBlock(), opB->getBlock());
    if (opA == opB)
      return cast<OpResult>(a).getResultNumber() <
             cast<OpResult>(b).getResultNumber();
    return opA->isBeforeInBlock(opB);
  });
}

/// Build the anchor value by left-folding non-constant terms.
/// Placed after the last-defined term inside the loop body,
/// or at the start of the loop body if all terms are loop-invariant.
static Value buildAnchor(IRRewriter &rewriter, scf::ForOp forOp,
                         ArrayRef<Value> terms) {
  if (terms.size() == 1)
    return terms[0];

  Operation *lastOp = nullptr;
  Block *loopBody = forOp.getBody();
  for (Value term : terms) {
    if (auto *defOp = term.getDefiningOp()) {
      if (auto *ancestor = loopBody->findAncestorOpInBlock(*defOp)) {
        if (!lastOp || lastOp->isBeforeInBlock(ancestor))
          lastOp = ancestor;
      }
    }
  }

  if (lastOp)
    rewriter.setInsertionPointAfter(lastOp);
  else
    rewriter.setInsertionPointToStart(loopBody);

  Location loc = forOp.getLoc();
  Value result = terms[0];
  for (Value term : terms.drop_front())
    result = arith::AddIOp::create(rewriter, loc, result, term);
  return result;
}

static SmallVector<Candidate> collectCandidates(scf::ForOp forOp) {
  SmallVector<Candidate> candidates;
  for (auto &op : forOp.getBody()->getOperations()) {
    auto addOp = dyn_cast<arith::AddIOp>(&op);
    if (!addOp)
      continue;

    Candidate c;
    c.op = addOp;
    flattenAddiTree(addOp.getResult(), c.nonConstTerms, c.constSum);

    // Canonicalization handles pure-constant expressions.
    if (c.nonConstTerms.empty())
      continue;

    sortTermsCanonically(c.nonConstTerms);
    candidates.push_back(std::move(c));
  }
  return candidates;
}

/// Returns the indices of the candidates that share their non-constant terms
/// with another candidate, grouped by those terms in order of first
/// occurrence.
static SmallVector<SmallVector<size_t>>
groupBySharedNonConstTerms(ArrayRef<Candidate> candidates) {
  SmallVector<SmallVector<size_t>> groups;
  for (size_t i = 0; i < candidates.size(); ++i) {
    auto *group = llvm::find_if(groups, [&](ArrayRef<size_t> group) {
      return candidates[group[0]].nonConstTerms == candidates[i].nonConstTerms;
    });
    if (group == groups.end())
      groups.push_back({i});
    else
      group->push_back(i);
  }
  llvm::erase_if(groups,
                 [](ArrayRef<size_t> group) { return group.size() < 2; });
  return groups;
}

static void eraseDeadAddis(IRRewriter &rewriter, Block *block) {
  bool changed = true;
  while (changed) {
    changed = false;
    for (auto &op : llvm::make_early_inc_range(*block)) {
      if (isa<arith::AddIOp>(&op) && op.use_empty()) {
        rewriter.eraseOp(&op);
        changed = true;
      }
    }
  }
}

static void reassociateLoop(IRRewriter &rewriter, scf::ForOp forOp) {
  SmallVector<Candidate> candidates = collectCandidates(forOp);
  if (candidates.empty())
    return;

  SmallVector<SmallVector<size_t>> groups =
      groupBySharedNonConstTerms(candidates);
  for (ArrayRef<size_t> group : groups) {
    const Candidate &exemplar = candidates[group[0]];
    Value anchor = buildAnchor(rewriter, forOp, exemplar.nonConstTerms);

    for (size_t idx : group) {
      Candidate &c = candidates[idx];
      Value replacement = anchor;
      if (c.constSum != 0) {
        rewriter.setInsertionPoint(c.op);
        Value constVal = arith::ConstantOp::create(
            rewriter, c.op.getLoc(),
            rewriter.getIntegerAttr(anchor.getType(), c.constSum));
        replacement =
            arith::AddIOp::create(rewriter, c.op.getLoc(), anchor, constVal);
      }
      rewriter.replaceAllUsesWith(c.op.getResult(), replacement);
    }
  }

  for (ArrayRef<size_t> group : groups)
    for (size_t idx : group)
      if (candidates[idx].op->use_empty())
        rewriter.eraseOp(candidates[idx].op);

  eraseDeadAddis(rewriter, forOp.getBody());
}

namespace {
struct ReassociateAdditions final
    : impl::ReassociateAdditionsBase<ReassociateAdditions> {
  using ReassociateAdditionsBase::ReassociateAdditionsBase;

  void runOnOperation() override {
    IRRewriter rewriter(&getContext());
    for (scf::ForOp forOp :
         collectOpsInReversePostOrder<scf::ForOp>(getOperation()))
      reassociateLoop(rewriter, forOp);
  }
};
} // namespace

} // namespace mlir::transforms
