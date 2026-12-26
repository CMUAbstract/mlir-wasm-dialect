//===- StrengthReduceAccumulatorOffsets.cpp - Fold offsets into inits -----===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "StrengthReduceAccumulatorOffsets.h"
#include "TransformUtils.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/IR/BuiltinOps.h"

using namespace mlir;
using namespace mlir::transforms;

static std::optional<int64_t> getConstantIntThroughCasts(Value v) {
  if (IntegerAttr attr = getArithConstantIntegerAttr(v))
    return attr.getValue().getSExtValue();
  if (auto cast = v.getDefiningOp<UnrealizedConversionCastOp>())
    if (cast.getNumOperands() == 1)
      return getConstantIntThroughCasts(cast.getOperand(0));
  return std::nullopt;
}

/// Recursively compute (a - b) when the difference is a compile-time constant.
/// Returns nullopt if the difference cannot be determined.
/// Walks parallel SSA def-chains through addi, subi, muli, and cast ops.
static std::optional<int64_t> getConstantDifference(Value a, Value b,
                                                    int depth = 0) {
  // cast + muli + addi chains typically nest 4-5 levels deep.
  constexpr int maxDepth = 8;
  if (depth > maxDepth)
    return std::nullopt;
  if (a == b)
    return 0;

  auto ca = getConstantIntThroughCasts(a), cb = getConstantIntThroughCasts(b);
  if (ca && cb) {
    int64_t result;
    if (llvm::SubOverflow(*ca, *cb, result))
      return std::nullopt;
    return result;
  }

  // addi with one shared operand — tries all 4 commutative pairings.
  auto matchSharedOperandAddi = [&](auto aOp,
                                    auto bOp) -> std::optional<int64_t> {
    if (aOp.getLhs() == bOp.getLhs())
      return getConstantDifference(aOp.getRhs(), bOp.getRhs(), depth + 1);
    if (aOp.getRhs() == bOp.getRhs())
      return getConstantDifference(aOp.getLhs(), bOp.getLhs(), depth + 1);
    if (aOp.getLhs() == bOp.getRhs())
      return getConstantDifference(aOp.getRhs(), bOp.getLhs(), depth + 1);
    if (aOp.getRhs() == bOp.getLhs())
      return getConstantDifference(aOp.getLhs(), bOp.getRhs(), depth + 1);
    return std::nullopt;
  };

  // addi: diff propagates directly (symmetric case).
  if (auto aa = a.getDefiningOp<arith::AddIOp>())
    if (auto ab = b.getDefiningOp<arith::AddIOp>())
      if (auto d = matchSharedOperandAddi(aa, ab))
        return d;

  // Asymmetric addi: only one side is addi.
  // a = addi(X, Y): a - b = (X - b) + constY  or  (Y - b) + constX
  auto tryAsymAddi = [&](arith::AddIOp addOp, Value other,
                         bool addIsA) -> std::optional<int64_t> {
    for (int swap = 0; swap < 2; ++swap) {
      Value inner = swap ? addOp.getRhs() : addOp.getLhs();
      Value constSide = swap ? addOp.getLhs() : addOp.getRhs();
      auto cv = getConstantIntThroughCasts(constSide);
      if (!cv)
        continue;
      auto d = addIsA ? getConstantDifference(inner, other, depth + 1)
                      : getConstantDifference(other, inner, depth + 1);
      if (!d)
        continue;
      int64_t result;
      if (addIsA ? llvm::AddOverflow(*d, *cv, result)
                 : llvm::SubOverflow(*d, *cv, result))
        continue;
      return result;
    }
    return std::nullopt;
  };
  // Asymmetric addi fallback: decompose one addi when it has a constant
  // operand.  Fires even when both sides are addi (after symmetric fails)
  // to handle un-CSE'd constants like addi(0,2) vs addi(0,3).
  if (auto aa = a.getDefiningOp<arith::AddIOp>())
    if (auto r = tryAsymAddi(aa, b, /*addIsA=*/true))
      return r;
  if (auto ab = b.getDefiningOp<arith::AddIOp>())
    if (auto r = tryAsymAddi(ab, a, /*addIsA=*/false))
      return r;

  // subi: diff(X-Y, X'-Y) = diff(X, X'); diff(X-Y, X-Y') = diff(Y', Y)
  if (auto sa = a.getDefiningOp<arith::SubIOp>())
    if (auto sb = b.getDefiningOp<arith::SubIOp>()) {
      if (sa.getLhs() == sb.getLhs())
        return getConstantDifference(sb.getRhs(), sa.getRhs(), depth + 1);
      if (sa.getRhs() == sb.getRhs())
        return getConstantDifference(sa.getLhs(), sb.getLhs(), depth + 1);
    }

  // muli with shared constant factor: diff = factor * diff(operands).
  auto ma = a.getDefiningOp<arith::MulIOp>();
  auto mb = b.getDefiningOp<arith::MulIOp>();
  if (ma && mb) {
    for (bool swapA : {false, true}) {
      for (bool swapB : {false, true}) {
        Value factor = ma->getOperand(!swapA);
        if (factor != mb->getOperand(!swapB))
          continue;
        auto fv = getConstantIntThroughCasts(factor);
        if (!fv)
          continue;
        auto d = getConstantDifference(ma->getOperand(swapA),
                                       mb->getOperand(swapB), depth + 1);
        int64_t result;
        if (d && !llvm::MulOverflow(*fv, *d, result))
          return result;
      }
    }
  }

  // Cast ops (index_cast, extsi, unrealized_conversion_cast):
  // diff passes through unchanged.  ExtUIOp is excluded because
  // zero-extension changes the numeric value for negative inputs,
  // making the difference through extui potentially incorrect.
  auto getCastOperand = [](Value v) -> Value {
    if (auto op = v.getDefiningOp<arith::IndexCastOp>())
      return op.getIn();
    if (auto op = v.getDefiningOp<arith::ExtSIOp>())
      return op.getIn();
    if (auto op = v.getDefiningOp<UnrealizedConversionCastOp>())
      if (op.getNumOperands() == 1)
        return op.getOperand(0);
    return {};
  };
  Value aCast = getCastOperand(a), bCast = getCastOperand(b);
  if (aCast && bCast &&
      a.getDefiningOp()->getName() == b.getDefiningOp()->getName())
    return getConstantDifference(aCast, bCast, depth + 1);

  return std::nullopt;
}

namespace {
/// An addi(iterArg, invariant) in a loop body.
struct InvariantAdd {
  arith::AddIOp addOp;
  Value invariant;
  /// Constant distance of `invariant` from the invariant being absorbed.
  int64_t delta;
};
} // namespace

/// Returns the loop-invariant operand of `addOp` if its other operand is
/// `iterArg`, and a null value otherwise.
static Value getInvariantAddend(arith::AddIOp addOp, Value iterArg,
                                scf::ForOp forOp) {
  if (addOp.getLhs() == iterArg && forOp.isDefinedOutsideOfLoop(addOp.getRhs()))
    return addOp.getRhs();
  if (addOp.getRhs() == iterArg && forOp.isDefinedOutsideOfLoop(addOp.getLhs()))
    return addOp.getLhs();
  return {};
}

/// Returns the users of `iterArg` other than `yieldAdd`, with deltas relative
/// to the first one. The result is empty unless every such user is an
/// addi(iterArg, invariant) at a constant distance from the first.
static SmallVector<InvariantAdd> collectInvariantAdds(BlockArgument iterArg,
                                                      arith::AddIOp yieldAdd,
                                                      scf::ForOp forOp) {
  SmallVector<InvariantAdd> adds;
  for (OpOperand &use : iterArg.getUses()) {
    if (use.getOwner() == yieldAdd.getOperation())
      continue;
    auto addOp = dyn_cast<arith::AddIOp>(use.getOwner());
    Value invariant =
        addOp ? getInvariantAddend(addOp, iterArg, forOp) : Value();
    if (!invariant)
      return {};
    // getConstantDifference handles deeply nested patterns like
    // addi(muli(cast(K), 4), base) vs addi(muli(cast(K+1), 4), base).
    auto delta = getConstantDifference(
        invariant, adds.empty() ? invariant : adds.front().invariant);
    if (!delta)
      return {};
    adds.push_back({addOp, invariant, *delta});
  }
  return adds;
}

void mlir::transforms::absorbInvariantIntoAccumulators(IRRewriter &rewriter,
                                                       scf::ForOp forOp) {
  auto yieldOp = cast<scf::YieldOp>(forOp.getBody()->getTerminator());

  for (auto [idx, iterArg] : llvm::enumerate(forOp.getRegionIterArgs())) {
    // Changing the init changes the final result — only safe if unused.
    if (!forOp.getResult(idx).use_empty())
      continue;

    auto yieldAdd = yieldOp.getOperand(idx).getDefiningOp<arith::AddIOp>();
    if (!yieldAdd || !getInvariantAddend(yieldAdd, iterArg, forOp))
      continue;

    SmallVector<InvariantAdd> adds =
        collectInvariantAdds(iterArg, yieldAdd, forOp);
    if (adds.empty())
      continue;

    // Absorbing the smallest invariant makes every delta non-negative, which
    // enables i32.load offset=N folding in wasm.
    InvariantAdd smallest = *llvm::min_element(
        adds, [](const InvariantAdd &a, const InvariantAdd &b) {
          return a.delta < b.delta;
        });
    for (auto &add : adds)
      add.delta -= smallest.delta;

    Value oldInit = forOp.getInitArgs()[idx];
    Location loc = forOp.getLoc();
    rewriter.setInsertionPoint(forOp);
    Value newInit = isConstantZero(oldInit)
                        ? smallest.invariant
                        : Value(arith::AddIOp::create(rewriter, loc, oldInit,
                                                      smallest.invariant));
    forOp.getInitArgsMutable()[idx].set(newInit);

    for (auto &add : adds) {
      Value replacement = iterArg;
      if (add.delta != 0) {
        rewriter.setInsertionPoint(add.addOp);
        Value deltaConst = arith::ConstantOp::create(
            rewriter, loc,
            rewriter.getIntegerAttr(iterArg.getType(), add.delta));
        replacement = arith::AddIOp::create(rewriter, loc, iterArg, deltaConst);
      }
      rewriter.replaceOp(add.addOp, replacement);
    }
  }
}
