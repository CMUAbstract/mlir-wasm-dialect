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

#include "mlir/Analysis/DataFlow/IntegerRangeAnalysis.h"
#include "mlir/Analysis/DataFlow/Utils.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/WasmSSA/IR/WasmSSA.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Interfaces/InferIntRangeInterface.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Interfaces/Utils/InferIntRangeCommon.h"

#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/TypeSwitch.h"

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

/// Maps each loop over an index to a range that covers its step, its bounds
/// and every value of its IV, including the final one that ends the loop. All
/// ranges are 64 bits wide.
using LoopRanges = DenseMap<Operation *, ConstantIntRanges>;
} // namespace

static Value stripCasts(Value v) {
  while (Value operand = getDistributiveCastOperand(v))
    v = operand;
  return v;
}

static bool isIVOrCast(Value v, scf::ForOp forOp) {
  // The IV does not wrap around, so even a sign extension of it advances by the
  // step.
  if (auto cast = v.getDefiningOp<arith::IndexCastOp>();
      cast && cast.getIn() == forOp.getInductionVar())
    return true;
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

static ConstantIntRanges getUnknownRange() {
  return ConstantIntRanges::maxRange(64);
}

static ConstantIntRanges getConstantRange(int64_t value) {
  return ConstantIntRanges::constant(APInt(64, value, /*isSigned=*/true));
}

/// Whether no value in `range` wraps around in an index, which has 32 bits in
/// WebAssembly. A loop whose bounds wrap around runs a wrong number of times.
static bool fitsInIndex(const ConstantIntRanges &range) {
  return range.smin().isSignedIntN(32) && range.smax().isSignedIntN(32);
}

static ConstantIntRanges computeLoopRange(scf::ForOp forOp,
                                          DataFlowSolver &solver) {
  std::optional<int64_t> step = getConstantIntThroughCasts(forOp.getStep());
  if (!step)
    return getUnknownRange();

  auto getBoundRange = [&](Value v) {
    auto *state = solver.lookupState<dataflow::IntegerValueRangeLattice>(v);
    return state && !state->getValue().isUninitialized()
               ? state->getValue().getValue()
               : getUnknownRange();
  };
  ConstantIntRanges bounds =
      getBoundRange(forOp.getLowerBound())
          .rangeUnion(getBoundRange(forOp.getUpperBound()));
  // The IV exceeds the upper bound by up to step - 1 when the loop exits.
  return bounds
      .rangeUnion(intrange::inferAdd({bounds, getConstantRange(*step - 1)}))
      .rangeUnion(getConstantRange(*step));
}

/// Returns the size of the allocation if `v` is the result of a malloc call.
static std::optional<int64_t> getMallocSize(Value v) {
  auto callOp = v.getDefiningOp<wasmssa::FuncCallOp>();
  if (!callOp || callOp.getCallee() != "malloc" ||
      callOp->getNumOperands() != 1)
    return std::nullopt;
  auto sizeOp = callOp->getOperand(0).getDefiningOp<wasmssa::ConstOp>();
  if (!sizeOp)
    return std::nullopt;
  return cast<IntegerAttr>(sizeOp.getValue()).getInt();
}

/// Returns the values that `v` can take. `loopRanges` must be up to date for
/// the loops around `v`.
static ConstantIntRanges getRange(Value v, const LoopRanges &loopRanges,
                                  int depth = 0) {
  // base + outerIV * stride chains nest about 4 levels per loop.
  constexpr int maxDepth = 12;
  auto intType = dyn_cast<IntegerType>(v.getType());
  if (depth > maxDepth || (intType && intType.getWidth() < 32))
    return getUnknownRange();

  if (std::optional<int64_t> constant = getConstantIntThroughCasts(v))
    return getConstantRange(*constant);
  if (std::optional<int64_t> size = getMallocSize(v)) {
    // Allocations end at least 64KiB before the largest index.
    constexpr int64_t maxAllocationEnd = (1LL << 31) - (1 << 16);
    return ConstantIntRanges::fromSigned(
        APInt(64, 0),
        APInt(64, std::max<int64_t>(0, maxAllocationEnd - *size)));
  }
  if (scf::ForOp forOp = scf::getForInductionVarOwner(v)) {
    auto it = loopRanges.find(forOp);
    if (it == loopRanges.end() || !fitsInIndex(it->second))
      return getUnknownRange();
    // Only the final value that ends the loop reaches the last `step` values.
    int64_t step = *getConstantIntThroughCasts(forOp.getStep());
    return ConstantIntRanges::fromSigned(it->second.smin(),
                                         it->second.smax() - step);
  }

  auto getOperandRange = [&](Value operand) {
    return getRange(operand, loopRanges, depth + 1);
  };
  if (Value operand = getDistributiveCastOperand(v))
    return getOperandRange(operand);

  Operation *op = v.getDefiningOp();
  if (!isa_and_nonnull<arith::AddIOp, arith::SubIOp, arith::MulIOp,
                       arith::ShLIOp>(op))
    return getUnknownRange();
  ConstantIntRanges operands[] = {getOperandRange(op->getOperand(0)),
                                  getOperandRange(op->getOperand(1))};
  ConstantIntRanges result =
      TypeSwitch<Operation *, ConstantIntRanges>(op)
          .Case([&](arith::AddIOp) { return intrange::inferAdd(operands); })
          .Case([&](arith::SubIOp) { return intrange::inferSub(operands); })
          .Case([&](arith::MulIOp) { return intrange::inferMul(operands); })
          .Case([&](arith::ShLIOp) { return intrange::inferShl(operands); });
  return fitsInIndex(result) ? result : getUnknownRange();
}

/// Try bounds-based reduction: fold the multiply factor into the loop
/// bounds, eliminating per-iteration multiplies without new iter_args.
/// Requires all candidates to share the same factor, which must be a positive
/// constant, the scaled loop not to wrap around, and the IV to be dead. Scales
/// `range`, the range of the loop, as well.
static bool tryBoundsBasedReduction(IRRewriter &rewriter, scf::ForOp forOp,
                                    ConstantIntRanges &range,
                                    ArrayRef<Candidate> candidates) {
  const Candidate &first = candidates.front();
  if (first.shiftAmount >= 31)
    return false;
  std::optional<int64_t> factor =
      first.isShift() ? std::optional<int64_t>(1LL << first.shiftAmount)
                      : getConstantIntThroughCasts(first.factor);
  if (!factor || *factor <= 0)
    return false;
  ConstantIntRanges scaledRange =
      intrange::inferMul({range, getConstantRange(*factor)});
  if (!fitsInIndex(scaledRange))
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

  range = scaledRange;

  for (auto &c : candidates)
    rewriter.replaceOp(c.op, c.ivOrCast);
  return true;
}

/// Absorb a common additive offset into the loop bounds.
/// After bounds-based reduction folds muli into bounds, patterns like
///   addi(cast(iv), base)
/// remain in the loop body.  This eliminates the per-iteration addi by
/// shifting lb and ub by the offset, unless they might wrap around.
static void absorbCommonOffsetIntoBounds(IRRewriter &rewriter, scf::ForOp forOp,
                                         const ConstantIntRanges &range,
                                         const LoopRanges &loopRanges) {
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

  ConstantIntRanges offsetRange = getRange(commonOffset, loopRanges);
  if (!fitsInIndex(intrange::inferAdd({range, offsetRange})))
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

static void strengthReduceLoop(IRRewriter &rewriter, scf::ForOp forOp,
                               const LoopRanges &loopRanges) {
  distributeMultiplyOverIVExpr(rewriter, forOp);
  foldInvariantAddiChains(rewriter, forOp);

  ConstantIntRanges range = loopRanges.at(forOp);
  // Bounds-based reduction is preferred because it adds no iter_args.
  SmallVector<Candidate> candidates = collectIVScalingCandidates(forOp);
  if (!candidates.empty() &&
      !tryBoundsBasedReduction(rewriter, forOp, range, candidates))
    accumulatorReduceLoop(rewriter, forOp, candidates);

  absorbInvariantIntoAccumulators(rewriter, forOp);
  absorbCommonOffsetIntoBounds(rewriter, forOp, range, loopRanges);
}

namespace {
struct StrengthReduce final : impl::StrengthReduceBase<StrengthReduce> {
  using StrengthReduceBase::StrengthReduceBase;

  void runOnOperation() override {
    DataFlowSolver solver;
    dataflow::loadBaselineAnalyses(solver);
    solver.load<dataflow::IntegerRangeAnalysis>();
    if (failed(solver.initializeAndRun(getOperation())))
      return signalPassFailure();

    // The rewrites do bounds arithmetic on index values.
    SmallVector<scf::ForOp> indexLoops = llvm::filter_to_vector(
        collectOpsInPostOrder<scf::ForOp>(getOperation()),
        [](scf::ForOp forOp) {
          return forOp.getInductionVar().getType().isIndex();
        });
    // The solver keys its state by the address of a value, which a rewrite may
    // free and reuse, so every lookup precedes the first rewrite.
    LoopRanges loopRanges;
    for (scf::ForOp forOp : indexLoops)
      loopRanges.try_emplace(forOp, computeLoopRange(forOp, solver));

    IRRewriter rewriter(&getContext());
    for (scf::ForOp forOp : indexLoops)
      strengthReduceLoop(rewriter, forOp, loopRanges);
  }
};
} // namespace

} // namespace mlir::transforms
