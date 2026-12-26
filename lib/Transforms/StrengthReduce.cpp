//===- StrengthReduce.cpp - Strength reduction pass -----------------------===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "StrengthReduceAccumulatorOffsets.h"
#include "TransformUtils.h"
#include "Transforms/TransformsPasses.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Interfaces/InferIntRangeInterface.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"

#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/Support/MathExtras.h"

namespace mlir::transforms {

#define GEN_PASS_DEF_STRENGTHREDUCE
#include "Transforms/TransformsPasses.h.inc"

namespace {
/// A muli or shli of the (possibly cast) IV by a loop-invariant factor.
struct Candidate {
  Operation *op;
  Value ivOrCast;
  /// Null for a shli, which scales by 2^shiftAmount instead.
  Value factor;
  int64_t shiftAmount = -1;

  bool isShift() const { return !factor; }
};
} // namespace

/// Looks through chains of index_cast and single-input
/// unrealized_conversion_cast. Additions and multiplications do not distribute
/// over extsi and extui, because the narrow operation may wrap around.
static Value stripCasts(Value v) {
  while (true) {
    Operation *def = v.getDefiningOp();
    bool isCast = isa_and_nonnull<arith::IndexCastOp>(def) ||
                  (isa_and_nonnull<UnrealizedConversionCastOp>(def) &&
                   def->getNumOperands() == 1);
    if (!isCast)
      return v;
    v = def->getOperand(0);
  }
}

static bool isIVOrCast(Value v, scf::ForOp forOp) {
  return stripCasts(v) == forOp.getInductionVar();
}

/// Cast indexVal to targetType with the kind of cast that exampleCast uses.
/// Returns indexVal unchanged if no cast is needed (types already match).
static Value createIndexCast(OpBuilder &builder, Location loc, Value indexVal,
                             Type targetType, Value exampleCast) {
  if (indexVal.getType() == targetType)
    return indexVal;
  if (exampleCast.getDefiningOp<UnrealizedConversionCastOp>())
    return UnrealizedConversionCastOp::create(builder, loc, targetType,
                                              indexVal)
        .getResult(0);
  return arith::IndexCastOp::create(builder, loc, targetType, indexVal);
}

static Value materializeAsIndex(OpBuilder &builder, Location loc, Value v) {
  if (v.getType().isIndex())
    return v;
  return arith::IndexCastOp::create(builder, loc, builder.getIndexType(), v);
}

static bool allUsesLeadToErasedOps(Value v,
                                   const DenseSet<Operation *> &erasedOps,
                                   DenseSet<Value> &visited) {
  // A value seen before is either covered or still being checked by a caller.
  if (!visited.insert(v).second)
    return true;
  return llvm::all_of(v.getUses(), [&](OpOperand &use) {
    Operation *user = use.getOwner();
    if (erasedOps.contains(user))
      return true;
    // A terminator or a user with side effects is a real use; any other user is
    // dead once all of its results are.
    return isMemoryEffectFree(user) && user->getNumResults() > 0 &&
           llvm::all_of(user->getResults(), [&](Value result) {
             return allUsesLeadToErasedOps(result, erasedOps, visited);
           });
  });
}

/// Whether the IV has no live use left once `erasedOps` are gone.
static bool isIVDeadAfterErasure(Value iv,
                                 const DenseSet<Operation *> &erasedOps) {
  DenseSet<Value> visited;
  return allUsesLeadToErasedOps(iv, erasedOps, visited);
}

/// Splits the operands of the commutative binary `op` into {other, invariant},
/// taking the rhs as the invariant if both are loop-invariant.
static std::optional<std::pair<Value, Value>>
splitOffInvariantOperand(Operation *op, scf::ForOp forOp) {
  Value lhs = op->getOperand(0), rhs = op->getOperand(1);
  if (forOp.isDefinedOutsideOfLoop(rhs))
    return std::pair(lhs, rhs);
  if (forOp.isDefinedOutsideOfLoop(lhs))
    return std::pair(rhs, lhs);
  return std::nullopt;
}

/// Recursively decompose `val` as `IV + offset` where offset is
/// loop-invariant.  Returns the loop-invariant offset, or a null Value
/// if `val` cannot be expressed as IV + (loop-invariant).
/// Materializes offset arithmetic before `forOp` — all created values
/// are loop-invariant.
static Value decomposeAsIVPlusOffset(Value val, scf::ForOp forOp,
                                     IRRewriter &rewriter) {
  if (val == forOp.getInductionVar()) {
    rewriter.setInsertionPoint(forOp);
    return arith::ConstantOp::create(rewriter, forOp.getLoc(),
                                     rewriter.getIndexType(),
                                     rewriter.getIndexAttr(0));
  }

  if (forOp.isDefinedOutsideOfLoop(val))
    return Value();

  if (auto addOp = val.getDefiningOp<arith::AddIOp>()) {
    Value lhs = addOp.getLhs(), rhs = addOp.getRhs();
    if (forOp.isDefinedOutsideOfLoop(rhs)) {
      if (Value lhsOff = decomposeAsIVPlusOffset(lhs, forOp, rewriter)) {
        rewriter.setInsertionPoint(forOp);
        return arith::AddIOp::create(rewriter, addOp.getLoc(), lhsOff, rhs);
      }
    }
    if (forOp.isDefinedOutsideOfLoop(lhs)) {
      if (Value rhsOff = decomposeAsIVPlusOffset(rhs, forOp, rewriter)) {
        rewriter.setInsertionPoint(forOp);
        return arith::AddIOp::create(rewriter, addOp.getLoc(), lhs, rhsOff);
      }
    }
  }

  // subi(inv, IV+off) would give a negative IV coefficient, so only the lhs
  // of a subi may hold the IV.
  if (auto subOp = val.getDefiningOp<arith::SubIOp>()) {
    Value lhs = subOp.getLhs(), rhs = subOp.getRhs();
    if (forOp.isDefinedOutsideOfLoop(rhs)) {
      if (Value lhsOff = decomposeAsIVPlusOffset(lhs, forOp, rewriter)) {
        rewriter.setInsertionPoint(forOp);
        return arith::SubIOp::create(rewriter, subOp.getLoc(), lhsOff, rhs);
      }
    }
  }

  return Value();
}

/// Distribute multiply/shift over IV expressions.
///
/// Uses recursive decomposition to handle arbitrary nesting of
/// addi/subi around the induction variable.  Rewrites:
///   muli(castChain(IV_expr), factor)
///     → addi(muli(castChain(iv), factor), muli(castChain(offset), factor))
/// where IV_expr = iv + offset (with offset loop-invariant).
///
/// After this, the inner muli is found by collectIVScalingCandidates and the
/// wrapping addi is absorbed by absorbInvariantIntoAccumulators.
static void distributeMultiplyOverIVExpr(IRRewriter &rewriter,
                                         scf::ForOp forOp) {
  SmallVector<Operation *> mulOps;
  for (auto &op : forOp.getBody()->getOperations())
    if (isa<arith::MulIOp, arith::ShLIOp>(&op))
      mulOps.push_back(&op);

  for (auto *op : mulOps) {
    Value ivSide, factorSide;
    bool isShift = isa<arith::ShLIOp>(op);
    if (isShift) {
      ivSide = op->getOperand(0);
      factorSide = op->getOperand(1);
      if (!factorSide.getDefiningOp<arith::ConstantOp>() ||
          !forOp.isDefinedOutsideOfLoop(factorSide))
        continue;
    } else if (auto split = splitOffInvariantOperand(op, forOp)) {
      std::tie(ivSide, factorSide) = *split;
    } else {
      continue;
    }

    // A direct iv * factor is already a candidate.
    if (isIVOrCast(ivSide, forOp))
      continue;

    Value inner = stripCasts(ivSide);
    Value offset = decomposeAsIVPlusOffset(inner, forOp, rewriter);
    if (!offset)
      continue;

    Location loc = op->getLoc();
    Type mulType = ivSide.getType();
    auto createScaled = [&](Value v) -> Value {
      Value casted = createIndexCast(rewriter, loc, v, mulType, ivSide);
      if (isShift)
        return arith::ShLIOp::create(rewriter, loc, casted, factorSide);
      return arith::MulIOp::create(rewriter, loc, casted, factorSide);
    };

    rewriter.setInsertionPoint(forOp);
    Value offsetProduct = createScaled(offset);
    rewriter.setInsertionPoint(op);
    Value ivProduct = createScaled(forOp.getInductionVar());
    rewriter.replaceOp(
        op, arith::AddIOp::create(rewriter, loc, ivProduct, offsetProduct)
                .getResult());
  }
}

/// Fold chains of addi with loop-invariant operands.
///
/// Rewrites:
///   addi(addi(variant, inv1), inv2) → addi(variant, addi(inv1, inv2))
///
/// The combined invariant is hoisted before the loop, so
/// absorbInvariantIntoAccumulators sees a single
/// addi(muli_result, combined_offset) and absorbs it into the accumulator
/// init.
static void foldInvariantAddiChains(IRRewriter &rewriter, scf::ForOp forOp) {
  bool changed = true;
  while (changed) {
    changed = false;
    for (auto &op : forOp.getBody()->getOperations()) {
      auto addOp = dyn_cast<arith::AddIOp>(&op);
      if (!addOp)
        continue;
      auto outer = splitOffInvariantOperand(addOp, forOp);
      if (!outer)
        continue;
      auto [addiResult, outerInv] = *outer;

      auto innerAdd = addiResult.getDefiningOp<arith::AddIOp>();
      if (!innerAdd)
        continue;
      auto inner = splitOffInvariantOperand(innerAdd, forOp);
      if (!inner || forOp.isDefinedOutsideOfLoop(inner->first))
        continue;
      auto [variant, innerInv] = *inner;

      Location loc = addOp.getLoc();
      rewriter.setInsertionPoint(forOp);
      Value combined = arith::AddIOp::create(rewriter, loc, innerInv, outerInv);

      rewriter.setInsertionPoint(addOp);
      rewriter.replaceOp(
          addOp,
          arith::AddIOp::create(rewriter, loc, variant, combined).getResult());

      if (innerAdd->use_empty())
        rewriter.eraseOp(innerAdd);

      changed = true;
      break;
    }
  }
}

static SmallVector<Candidate> collectIVScalingCandidates(scf::ForOp forOp) {
  SmallVector<Candidate> candidates;
  for (auto &op : forOp.getBody()->getOperations()) {
    if (auto mulOp = dyn_cast<arith::MulIOp>(&op)) {
      Value lhs = mulOp.getLhs();
      Value rhs = mulOp.getRhs();
      if (isIVOrCast(lhs, forOp) && forOp.isDefinedOutsideOfLoop(rhs))
        candidates.push_back({mulOp, lhs, rhs});
      else if (isIVOrCast(rhs, forOp) && forOp.isDefinedOutsideOfLoop(lhs))
        candidates.push_back({mulOp, rhs, lhs});
    } else if (auto shlOp = dyn_cast<arith::ShLIOp>(&op)) {
      IntegerAttr shift = getArithConstantIntegerAttr(shlOp.getRhs());
      // Shifting by the bit width or more gives poison.
      if (shift && isIVOrCast(shlOp.getLhs(), forOp) &&
          shift.getValue().ult(shift.getValue().getBitWidth()))
        candidates.push_back(
            {shlOp, shlOp.getLhs(), Value(), shift.getValue().getSExtValue()});
    }
  }
  return candidates;
}

/// Whether `forOp` still runs the same iterations after its bounds and step are
/// multiplied by the positive `factor`. An index has 32 bits in WebAssembly, so
/// a product that wraps around would change the trip count.
static bool canScaleBounds(scf::ForOp forOp, int64_t factor) {
  auto fitsScaled = [&](int64_t v) {
    int64_t scaled;
    return !llvm::MulOverflow(v, factor, scaled) && llvm::isInt<32>(scaled);
  };
  auto step = getConstantIntThroughCasts(forOp.getStep());
  if (!step || !fitsScaled(*step))
    return false;

  auto lb = getConstantIntThroughCasts(forOp.getLowerBound());
  if (lb && !fitsScaled(*lb))
    return false;
  // The IV exceeds the upper bound by up to step - 1 when the loop exits.
  auto ub = getConstantIntThroughCasts(forOp.getUpperBound());
  if (ub && (!fitsScaled(*ub) || !fitsScaled(*ub + *step - 1)))
    return false;

  // Bounds only known at run time are assumed to stay in range if the stride is
  // small enough to be an address computation rather than, say, a hash.
  return (lb && ub) || llvm::isUInt<16>(*step * factor);
}

/// Try bounds-based reduction: fold the multiply factor into the loop
/// bounds, eliminating per-iteration multiplies without new iter_args.
/// Requires all candidates to share the same factor, which must be a positive
/// constant that the bounds can be scaled by, and the IV to be dead.
static bool tryBoundsBasedReduction(IRRewriter &rewriter, scf::ForOp forOp,
                                    ArrayRef<Candidate> candidates) {
  const Candidate &first = candidates.front();
  if (first.shiftAmount >= 31)
    return false;
  std::optional<int64_t> factor =
      first.isShift() ? std::optional<int64_t>(1LL << first.shiftAmount)
                      : getConstantIntThroughCasts(first.factor);
  if (!factor || *factor <= 0 || !canScaleBounds(forOp, *factor))
    return false;
  if (!llvm::all_of(candidates, [&](const Candidate &c) {
        return c.factor == first.factor && c.shiftAmount == first.shiftAmount;
      }))
    return false;

  // The rescaled IV no longer takes its original values.
  DenseSet<Operation *> erasedOps;
  for (auto &c : candidates)
    erasedOps.insert(c.op);
  if (!isIVDeadAfterErasure(forOp.getInductionVar(), erasedOps))
    return false;

  rewriter.setInsertionPoint(forOp);
  Location loc = forOp.getLoc();
  Value lb = forOp.getLowerBound();
  Value step = forOp.getStep();

  Value factorIndex = first.isShift()
                          ? Value(arith::ConstantOp::create(
                                rewriter, loc, rewriter.getIndexType(),
                                rewriter.getIndexAttr(*factor)))
                          : materializeAsIndex(rewriter, loc, first.factor);

  Value newLb = lb;
  if (!isConstantZero(lb))
    newLb = arith::MulIOp::create(rewriter, loc, lb, factorIndex);
  Value newUb =
      arith::MulIOp::create(rewriter, loc, forOp.getUpperBound(), factorIndex);
  Value newStep =
      isConstantOne(step)
          ? factorIndex
          : Value(arith::MulIOp::create(rewriter, loc, step, factorIndex));

  forOp.setLowerBound(newLb);
  forOp.setUpperBound(newUb);
  forOp.setStep(newStep);

  for (auto &c : candidates)
    rewriter.replaceOp(c.op, c.ivOrCast);
  return true;
}

/// Absorb a common additive offset into the loop bounds.
/// After bounds-based reduction folds muli into bounds, patterns like
///   addi(cast(iv), base)
/// remain in the loop body.  This eliminates the per-iteration addi by
/// shifting lb and ub by the offset.
static void absorbCommonOffsetIntoBounds(IRRewriter &rewriter,
                                         scf::ForOp forOp) {
  // Clean up dead ops first (e.g., stale addi/cast chains left behind
  // by the distribution phase).  Reverse iteration handles chains:
  // erasing a dead user makes its producer dead in the same pass.
  for (Operation &op : llvm::make_early_inc_range(
           llvm::reverse(forOp.getBody()->getOperations()))) {
    if (!op.use_empty())
      continue;
    if (isa<arith::AddIOp, arith::SubIOp, arith::MulIOp, arith::ShLIOp,
            arith::IndexCastOp, arith::ExtSIOp, arith::ExtUIOp,
            arith::ConstantOp, UnrealizedConversionCastOp>(&op))
      rewriter.eraseOp(&op);
  }

  struct OffsetCandidate {
    arith::AddIOp addOp;
    Value ivOrCast;
    Value offset;
  };
  SmallVector<OffsetCandidate> candidates;

  for (auto &op : forOp.getBody()->getOperations()) {
    auto addOp = dyn_cast<arith::AddIOp>(&op);
    if (!addOp || addOp.getResult().use_empty())
      continue;
    Value lhs = addOp.getLhs(), rhs = addOp.getRhs();
    if (isIVOrCast(lhs, forOp) && forOp.isDefinedOutsideOfLoop(rhs))
      candidates.push_back({addOp, lhs, rhs});
    else if (isIVOrCast(rhs, forOp) && forOp.isDefinedOutsideOfLoop(lhs))
      candidates.push_back({addOp, rhs, lhs});
  }

  if (candidates.empty())
    return;

  Value commonOffset = candidates[0].offset;
  if (!llvm::all_of(candidates, [&](const OffsetCandidate &c) {
        return c.offset == commonOffset;
      }))
    return;

  // The shifted IV no longer takes its original values.
  DenseSet<Operation *> erasedOps;
  for (auto &c : candidates)
    erasedOps.insert(c.addOp.getOperation());
  if (!isIVDeadAfterErasure(forOp.getInductionVar(), erasedOps))
    return;

  rewriter.setInsertionPoint(forOp);
  Location loc = forOp.getLoc();
  Value lb = forOp.getLowerBound();
  Value offsetIndex = materializeAsIndex(rewriter, loc, commonOffset);
  Value newLb =
      isConstantZero(lb)
          ? offsetIndex
          : Value(arith::AddIOp::create(rewriter, loc, lb, offsetIndex));
  Value newUb =
      arith::AddIOp::create(rewriter, loc, forOp.getUpperBound(), offsetIndex);
  forOp.setLowerBound(newLb);
  forOp.setUpperBound(newUb);

  for (auto &c : candidates)
    rewriter.replaceOp(c.addOp, c.ivOrCast);
}

/// Accumulator-based reduction: convert each muli(iv, K) into a
/// loop-carried accumulator that increments by K*step each iteration.
/// Replaces `forOp` with the loop that carries the accumulators.
static void accumulatorReduceLoop(IRRewriter &rewriter, scf::ForOp &forOp,
                                  SmallVector<Candidate> &candidates) {
  // An accumulator for a dead multiply would be wasted.
  llvm::erase_if(candidates, [](const Candidate &c) {
    return c.op->getResult(0).use_empty();
  });
  if (candidates.empty())
    return;

  // Indices into `candidates`, one group per distinct factor and type, in order
  // of first occurrence.
  SmallVector<SmallVector<size_t>> groups;
  DenseMap<std::tuple<Value, int64_t, Type>, size_t> groupOfFactor;
  for (auto [i, c] : llvm::enumerate(candidates)) {
    auto [it, isNewGroup] = groupOfFactor.try_emplace(
        {c.factor, c.shiftAmount, c.op->getResult(0).getType()}, groups.size());
    if (isNewGroup)
      groups.emplace_back();
    groups[it->second].push_back(i);
  }

  Location loc = forOp.getLoc();
  Value lb = forOp.getLowerBound();
  Value step = forOp.getStep();
  rewriter.setInsertionPoint(forOp);

  SmallVector<Value> initValues, increments;
  for (ArrayRef<size_t> group : groups) {
    const Candidate &example = candidates[group[0]];
    Type type = example.op->getResult(0).getType();
    unsigned width = ConstantIntRanges::getStorageBitwidth(type);
    auto createConstant = [&](const APInt &value) -> Value {
      return arith::ConstantOp::create(rewriter, loc,
                                       rewriter.getIntegerAttr(type, value));
    };
    auto createScaled = [&](Value bound) -> Value {
      Value casted =
          createIndexCast(rewriter, loc, bound, type, example.ivOrCast);
      if (!example.isShift())
        return arith::MulIOp::create(rewriter, loc, casted, example.factor);
      Value shiftConst = createConstant(APInt(width, example.shiftAmount));
      return arith::ShLIOp::create(rewriter, loc, casted, shiftConst);
    };

    initValues.push_back(isConstantZero(lb)
                             ? createConstant(APInt::getZero(width))
                             : createScaled(lb));
    if (!isConstantOne(step))
      increments.push_back(createScaled(step));
    else if (example.isShift())
      increments.push_back(
          createConstant(APInt::getOneBitSet(width, example.shiftAmount)));
    else
      increments.push_back(example.factor);
  }

  auto newYieldFn = [&](OpBuilder &b, Location yieldLoc,
                        ArrayRef<BlockArgument> newBbArgs) {
    SmallVector<Value> yieldValues;
    for (auto [group, increment, accumulator] :
         llvm::zip_equal(groups, increments, newBbArgs)) {
      for (size_t idx : group)
        rewriter.replaceAllUsesWith(candidates[idx].op->getResult(0),
                                    accumulator);
      yieldValues.push_back(
          arith::AddIOp::create(b, yieldLoc, accumulator, increment));
    }
    return yieldValues;
  };

  auto result = forOp.replaceWithAdditionalYields(
      rewriter, initValues, /*replaceInitOperandUsesInLoop=*/false, newYieldFn);
  if (failed(result))
    return;
  forOp = cast<scf::ForOp>((*result).getOperation());

  for (auto &c : candidates)
    if (c.op->use_empty())
      rewriter.eraseOp(c.op);
}

static void strengthReduceLoop(IRRewriter &rewriter, scf::ForOp forOp) {
  // The rewrites below do bounds arithmetic on index values.
  if (!forOp.getInductionVar().getType().isIndex())
    return;

  distributeMultiplyOverIVExpr(rewriter, forOp);
  foldInvariantAddiChains(rewriter, forOp);

  // Bounds-based reduction is preferred because it adds no iter_args.
  SmallVector<Candidate> candidates = collectIVScalingCandidates(forOp);
  if (!candidates.empty() &&
      !tryBoundsBasedReduction(rewriter, forOp, candidates))
    accumulatorReduceLoop(rewriter, forOp, candidates);

  absorbInvariantIntoAccumulators(rewriter, forOp);
  absorbCommonOffsetIntoBounds(rewriter, forOp);
}

namespace {
struct StrengthReduce final : impl::StrengthReduceBase<StrengthReduce> {
  using StrengthReduceBase::StrengthReduceBase;

  void runOnOperation() override {
    IRRewriter rewriter(&getContext());
    for (scf::ForOp forOp : collectOpsInPostOrder<scf::ForOp>(getOperation()))
      strengthReduceLoop(rewriter, forOp);
  }
};
} // namespace

} // namespace mlir::transforms
