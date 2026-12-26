//===- ReassociateReductions.cpp - Tree-reduce sequential chains ----------===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// After loop unrolling, iter_arg reductions become left-folded sequential
// chains (e.g., max(max(max(acc, v0), v1), v2)). This pass restructures
// them into balanced trees (max(acc, max(max(v0, v1), max(v2, v3)))) to
// reduce loop-carried dependency depth from N to 1.
//
//===----------------------------------------------------------------------===//

#include "Transforms/TransformsPasses.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/PatternMatch.h"

#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/SmallVector.h"

namespace mlir::transforms {

#define GEN_PASS_DEF_REASSOCIATEREDUCTIONS
#include "Transforms/TransformsPasses.h.inc"

/// Return true if `val` transitively depends on `arg` through the SSA
/// def-chain within `arg`'s block.
static bool dependsOnArg(Value val, BlockArgument arg) {
  if (val == arg)
    return true;
  auto *defOp = val.getDefiningOp();
  if (!defOp)
    return false;
  Block *block = arg.getOwner();
  SmallVector<Operation *, 16> worklist{defOp};
  llvm::DenseSet<Operation *> visited;
  while (!worklist.empty()) {
    auto *op = worklist.pop_back_val();
    if (!visited.insert(op).second)
      continue;
    for (Value operand : op->getOperands()) {
      if (operand == arg)
        return true;
      if (auto *dep = operand.getDefiningOp())
        if (dep->getBlock() == block)
          worklist.push_back(dep);
    }
  }
  return false;
}

namespace {
/// The associative and commutative binary ops that reduce on their own.
template <typename... OpTs> struct DirectReductionOps {
  static bool matches(Operation *op) { return isa_and_nonnull<OpTs...>(op); }

  static Value create(OperationName name, OpBuilder &builder, Location loc,
                      Value lhs, Value rhs) {
    Value result;
    ((name.getTypeID() == TypeID::get<OpTs>() &&
      (result = OpTs::create(builder, loc, lhs, rhs))) ||
     ...);
    assert(result && "not a direct reduction op");
    return result;
  }
};
using DirectOps =
    DirectReductionOps<arith::MaxSIOp, arith::MaxUIOp, arith::MinSIOp,
                       arith::MinUIOp, arith::AddIOp, arith::MulIOp,
                       arith::AndIOp, arith::OrIOp, arith::XOrIOp>;

/// Describes the "kind" of a reduction so that chain elements can be compared
/// and new reductions can be reconstructed.
struct ReductionKind {
  /// One of DirectOps, or arith.select for a max/min spelled as
  /// select(cmpi pred, A, B), A, B.
  OperationName op;
  arith::CmpIPredicate pred = arith::CmpIPredicate::eq;
  bool selectTrueIsCmpiLhs = true;

  bool isCmpiSelect() const {
    return op.getTypeID() == TypeID::get<arith::SelectOp>();
  }
  bool operator==(const ReductionKind &o) const {
    return op == o.op && pred == o.pred &&
           selectTrueIsCmpiLhs == o.selectTrueIsCmpiLhs;
  }
  bool operator!=(const ReductionKind &o) const { return !(*this == o); }
};

/// Result of matching a single value as a reduction operation.
struct ReductionMatch {
  ReductionKind kind;
  Value opA, opB;
  SmallVector<Operation *, 2> ops;
};

/// The reductions of one kind that lead from an iter_arg to its yielded value.
struct ReductionChain {
  ReductionKind kind;
  /// The operands that do not depend on the iter_arg, from the reduction that
  /// uses the iter_arg to the one that is yielded.
  SmallVector<Value> fresh;
  SmallVector<Operation *> ops;
};
} // namespace

static bool isOrderingPredicate(arith::CmpIPredicate pred) {
  using P = arith::CmpIPredicate;
  return llvm::is_contained(
      {P::slt, P::sle, P::sgt, P::sge, P::ult, P::ule, P::ugt, P::uge}, pred);
}

/// Try to match `val` as a commutative, associative reduction operation.
static std::optional<ReductionMatch> matchReduction(Value val) {
  if (auto sel = val.getDefiningOp<arith::SelectOp>()) {
    auto cmp = sel.getCondition().getDefiningOp<arith::CmpIOp>();
    if (!cmp || !cmp.getResult().hasOneUse() ||
        !isOrderingPredicate(cmp.getPredicate()))
      return std::nullopt;
    Value selT = sel.getTrueValue(), selF = sel.getFalseValue();
    bool selectTrueIsCmpiLhs = selT == cmp.getLhs() && selF == cmp.getRhs();
    if (!selectTrueIsCmpiLhs && !(selT == cmp.getRhs() && selF == cmp.getLhs()))
      return std::nullopt;
    return ReductionMatch{
        {sel->getName(), cmp.getPredicate(), selectTrueIsCmpiLhs},
        selT,
        selF,
        {sel.getOperation(), cmp.getOperation()}};
  }

  Operation *op = val.getDefiningOp();
  if (!DirectOps::matches(op))
    return std::nullopt;
  return ReductionMatch{
      {op->getName()}, op->getOperand(0), op->getOperand(1), {op}};
}

/// Follows reductions of a single kind from `yieldVal` back to `iterArg`.
/// Returns nullopt if another kind of op is on the way or if `iterArg` is used
/// more than once along it.
static std::optional<ReductionChain>
extractReductionChain(Value yieldVal, BlockArgument iterArg) {
  std::optional<ReductionKind> kind;
  SmallVector<Value> fresh;
  SmallVector<Operation *> ops;

  Value current = yieldVal;
  while (current) {
    auto m = matchReduction(current);
    if (!m || (kind && *kind != m->kind))
      return std::nullopt;
    kind = m->kind;

    if (m->opA == iterArg || m->opB == iterArg) {
      fresh.push_back(m->opA == iterArg ? m->opB : m->opA);
      current = nullptr;
    } else if (!dependsOnArg(m->opB, iterArg)) {
      fresh.push_back(m->opB);
      current = m->opA;
    } else if (!dependsOnArg(m->opA, iterArg)) {
      fresh.push_back(m->opA);
      current = m->opB;
    } else {
      return std::nullopt;
    }
    ops.append(m->ops.begin(), m->ops.end());
  }

  std::reverse(fresh.begin(), fresh.end());
  return ReductionChain{*kind, std::move(fresh), std::move(ops)};
}

/// Build a single reduction op matching `kind` with the given operands.
static Value buildReduction(IRRewriter &rewriter, Location loc,
                            const ReductionKind &kind, Value lhs, Value rhs) {
  if (!kind.isCmpiSelect())
    return DirectOps::create(kind.op, rewriter, loc, lhs, rhs);
  Value cmp = arith::CmpIOp::create(rewriter, loc, kind.pred, lhs, rhs);
  Value selT = kind.selectTrueIsCmpiLhs ? lhs : rhs;
  Value selF = kind.selectTrueIsCmpiLhs ? rhs : lhs;
  return arith::SelectOp::create(rewriter, loc, cmp, selT, selF);
}

/// Pairwise-reduce `vals` into a balanced binary tree.
static Value buildBalancedTree(IRRewriter &rewriter, Location loc,
                               const ReductionKind &kind,
                               MutableArrayRef<Value> vals) {
  assert(!vals.empty());
  while (vals.size() > 1) {
    size_t n = vals.size(), out = 0;
    for (size_t i = 0; i + 1 < n; i += 2)
      vals[out++] = buildReduction(rewriter, loc, kind, vals[i], vals[i + 1]);
    if (n & 1)
      vals[out++] = vals[n - 1];
    vals = vals.take_front(out);
  }
  return vals[0];
}

static void reassociateLoop(IRRewriter &rewriter, scf::ForOp forOp) {
  auto yieldOp = cast<scf::YieldOp>(forOp.getBody()->getTerminator());

  for (unsigned idx = 0; idx < forOp.getNumRegionIterArgs(); ++idx) {
    BlockArgument iterArg = forOp.getRegionIterArg(idx);
    auto chain = extractReductionChain(yieldOp.getOperand(idx), iterArg);
    // A tree of two operands is as sequential as the chain it replaces.
    if (!chain || chain->fresh.size() < 3)
      continue;

    // Only the final reduction still depends on the iter_arg.
    rewriter.setInsertionPoint(yieldOp);
    Location loc = forOp.getLoc();
    Value tree = buildBalancedTree(rewriter, loc, chain->kind, chain->fresh);
    Value result = buildReduction(rewriter, loc, chain->kind, iterArg, tree);
    yieldOp.setOperand(idx, result);

    for (auto *op : chain->ops)
      if (op->use_empty())
        rewriter.eraseOp(op);
  }
}

namespace {
struct ReassociateReductions final
    : impl::ReassociateReductionsBase<ReassociateReductions> {
  using ReassociateReductionsBase::ReassociateReductionsBase;

  void runOnOperation() override {
    IRRewriter rewriter(&getContext());
    SmallVector<scf::ForOp> forOps;
    getOperation()->walk([&](scf::ForOp op) { forOps.push_back(op); });
    for (auto forOp : forOps)
      reassociateLoop(rewriter, forOp);
  }
};
} // namespace

} // namespace mlir::transforms
