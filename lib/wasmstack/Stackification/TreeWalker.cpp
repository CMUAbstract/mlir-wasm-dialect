//===- TreeWalker.cpp - Stackification tree walker --------------*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "TreeWalker.h"
#include "WAMI/WAMIOps.h"
#include "mlir/Dialect/WasmSSA/IR/WasmSSA.h"
#include "mlir/IR/Builders.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "llvm/ADT/DenseSet.h"

namespace mlir::wasmstack {

namespace {
/// WebAssembly has no volatile semantics, so memory accesses can be reordered
/// unless they have data dependencies.
struct DepInfo {
  bool readsMemory = false;
  bool writesMemory = false;
  bool hasSideEffects = false;
};
} // namespace

static bool readsUnwrittenLocal(Operation *op) {
  auto localGet = dyn_cast<wasmssa::LocalGetOp>(op);
  return localGet && llvm::all_of(localGet.getLocalVar().getUsers(),
                                  llvm::IsaPred<wasmssa::LocalGetOp>);
}

static DepInfo queryDependencies(Operation *op) {
  DepInfo info;

  if (isa<wasmssa::ConstOp>(op) || readsUnwrittenLocal(op))
    return info;

  // Accesses to written locals are ordered like memory accesses.
  if (isa<wasmssa::LocalSetOp, wasmssa::LocalTeeOp>(op)) {
    info.writesMemory = true;
    return info;
  }

  if (isa<wami::LoadOp, wasmssa::LocalGetOp>(op)) {
    info.readsMemory = true;
    return info;
  }

  if (isa<wami::StoreOp>(op)) {
    info.writesMemory = true;
    info.hasSideEffects = true;
    return info;
  }

  // Global reads behave like memory reads for ordering.
  if (isa<wasmssa::GlobalGetOp>(op)) {
    info.readsMemory = true;
    return info;
  }

  if (isa<wasmssa::FuncCallOp>(op)) {
    info.hasSideEffects = true;
    info.readsMemory = true;
    info.writesMemory = true;
    return info;
  }

  // Trapping operations must not be moved across side effects.
  if (isa<wasmssa::DivSIOp, wasmssa::DivUIOp, wasmssa::RemSIOp,
          wasmssa::RemUIOp>(op)) {
    info.hasSideEffects = true;
    return info;
  }

  if (auto effectIface = dyn_cast<MemoryEffectOpInterface>(op)) {
    SmallVector<MemoryEffects::EffectInstance, 4> effects;
    effectIface.getEffects(effects);
    for (const auto &effect : effects) {
      if (isa<MemoryEffects::Read>(effect.getEffect())) {
        info.readsMemory = true;
        continue;
      }
      if (isa<MemoryEffects::Write>(effect.getEffect())) {
        info.writesMemory = true;
        continue;
      }
      if (isa<MemoryEffects::Allocate, MemoryEffects::Free>(
              effect.getEffect())) {
        info.readsMemory = true;
        info.writesMemory = true;
        info.hasSideEffects = true;
        continue;
      }
      info.hasSideEffects = true;
    }
    return info;
  }

  // Unknown operations are treated conservatively.
  info.readsMemory = true;
  info.writesMemory = true;
  info.hasSideEffects = true;
  return info;
}

static bool mayInterfere(const DepInfo &moved, const DepInfo &crossed) {
  bool memoryHazard =
      (moved.readsMemory && crossed.writesMemory) ||
      (moved.writesMemory && (crossed.readsMemory || crossed.writesMemory));
  return memoryHazard || moved.hasSideEffects || crossed.hasSideEffects;
}

/// Whether `defOp` can be moved to immediately before `insertBefore`, which
/// must follow it in the same block, without reordering observable effects.
static bool isSafeToMove(Operation *defOp, Operation *insertBefore) {
  if (defOp->getBlock() != insertBefore->getBlock())
    return false;

  DepInfo defDeps = queryDependencies(defOp);
  Operation *crossed = defOp->getNextNode();
  for (; crossed && crossed != insertBefore; crossed = crossed->getNextNode())
    if (mayInterfere(defDeps, queryDependencies(crossed)))
      return false;
  bool insertBeforeFollowsDef = crossed == insertBefore;
  return insertBeforeFollowsDef;
}

/// Whether cloning `op` per use is cheaper than storing its result in a local.
static bool shouldRematerialize(Operation *op) {
  return isa<wasmssa::ConstOp>(op) || readsUnwrittenLocal(op);
}

/// An operand must be read on demand, from a local, when a different earlier
/// operand is not guaranteed to be on the stack already: pre-emitting it would
/// put it below that earlier operand. A repeated operand (`%x, %x`) is exempt
/// and keeps its tee/local.get path.
static bool mustMaterializeOnDemand(Operation *op, unsigned operandIdx,
                                    const DenseSet<Operation *> &stackified) {
  auto earlierOperands = op->getOperands().take_front(operandIdx);
  if (llvm::is_contained(earlierOperands, op->getOperand(operandIdx)))
    return false;
  return llvm::any_of(earlierOperands, [&](Value earlier) {
    Operation *earlierDef = earlier.getDefiningOp();
    return !earlierDef || !stackified.contains(earlierDef);
  });
}

/// Swaps the operands of a binary commutative `op` so that operand 1 no
/// longer has to be materialized on demand. Returns whether it did.
static bool maybeCommuteForOrdering(Operation *op, unsigned operandIdx) {
  if (operandIdx != 1 || op->getNumOperands() != 2 ||
      !op->hasTrait<OpTrait::IsCommutative>() ||
      op->getOperand(0) == op->getOperand(1))
    return false;

  Value lhs = op->getOperand(0);
  op->setOperand(0, op->getOperand(1));
  op->setOperand(1, lhs);
  return true;
}

/// Values crossing a region boundary through structured control flow are read
/// from locals instead of relying on long-lived stack values.
static bool requiresLocalBackedOperands(Operation *op) {
  return isa<wasmssa::BlockOp, wasmssa::LoopOp, wasmssa::IfOp,
             wasmssa::BlockReturnOp, wasmssa::BranchIfOp>(op);
}

namespace {
/// Number of uses of each value in a region, nested regions included.
class UseCountAnalysis {
public:
  explicit UseCountAnalysis(Region &region) {
    region.walk([&](Operation *op) {
      for (Value operand : op->getOperands())
        ++useCounts[operand];
    });
  }

  bool hasSingleUse(Value value) const { return useCounts.lookup(value) == 1; }

private:
  DenseMap<Value, unsigned> useCounts;
};

class TreeWalker {
public:
  TreeWalker(Region &region, StackificationPlan &plan)
      : useCount(region), plan(plan) {}

  void processBlock(Block &block);

private:
  void processOperation(Operation *op);

  void stackifyBefore(Operation *defOp, Operation *user);
  void rematerializeForUse(Operation *defOp, Operation *user,
                           unsigned operandIdx);

  /// Whether `defOp` can be moved immediately before one of the several users
  /// of `value`, which then consumes it from the stack.
  bool canUseTee(Operation *defOp, Value value);

  bool canStackify(Operation *defOp, Operation *useOp);

  /// Operations whose result stays on the value stack until the operation
  /// they were placed in front of consumes it.
  DenseSet<Operation *> stackifiedOps;

  /// Snapshot taken before the walk rewires any operand.
  const UseCountAnalysis useCount;
  StackificationPlan &plan;
};
} // namespace

void TreeWalker::processBlock(Block &block) {
  // Snapshot the operations: processing moves and clones them.
  SmallVector<Operation *> ops =
      llvm::to_vector(llvm::make_pointer_range(block));
  // Stackified operations were processed together with their user.
  for (Operation *op : llvm::reverse(ops))
    if (!stackifiedOps.contains(op))
      processOperation(op);
}

void TreeWalker::stackifyBefore(Operation *defOp, Operation *user) {
  defOp->moveBefore(user);
  stackifiedOps.insert(defOp);
  processOperation(defOp);
}

void TreeWalker::rematerializeForUse(Operation *defOp, Operation *user,
                                     unsigned operandIdx) {
  Operation *clone = OpBuilder(user).clone(*defOp);
  user->setOperand(operandIdx, clone->getResult(0));
  stackifiedOps.insert(clone);
  processOperation(clone);
}

void TreeWalker::processOperation(Operation *op) {
  for (Region &region : op->getRegions())
    for (Block &block : region)
      processBlock(block);

  // Operands are visited left to right, so the definition of a later operand
  // ends up closer to `op` and is pushed last: the stack order is
  // [lhs, rhs] with rhs on top.
  for (unsigned i = 0; i < op->getNumOperands(); ++i) {
    bool onDemand = mustMaterializeOnDemand(op, i, stackifiedOps);
    if (onDemand && maybeCommuteForOrdering(op, i))
      onDemand = mustMaterializeOnDemand(op, i, stackifiedOps);

    Value operand = op->getOperand(i);
    Operation *defOp = operand.getDefiningOp();

    // Block arguments arrive on the stack at block entry, possibly not in the
    // position this use needs, so they are conservatively local-backed. A local
    // reference names a local and never is a stack value.
    bool isBlockArgument = !defOp;
    if (isBlockArgument || isa<wasmssa::LocalRefType>(operand.getType()) ||
        requiresLocalBackedOperands(op) || onDemand) {
      plan.requireLocal(operand);
      continue;
    }

    // The first use consumes the stackified value; a further use either gets
    // a clone of its own or reads the tee/local chosen at the first use.
    if (stackifiedOps.contains(defOp)) {
      if (shouldRematerialize(defOp))
        rematerializeForUse(defOp, op, i);
      continue;
    }

    if (canStackify(defOp, op)) {
      stackifyBefore(defOp, op);
      continue;
    }

    if (shouldRematerialize(defOp)) {
      // A definition in another block (an enclosing region) stays there for
      // its other users.
      if (defOp->getBlock() == op->getBlock())
        stackifyBefore(defOp, op);
      else
        rematerializeForUse(defOp, op, i);
      continue;
    }

    if (canUseTee(defOp, operand))
      plan.requireTee(operand);
    else
      plan.requireLocal(operand);
  }
}

bool TreeWalker::canUseTee(Operation *defOp, Value value) {
  return !useCount.hasSingleUse(value) &&
         llvm::any_of(value.getUsers(), [&](Operation *user) {
           return isSafeToMove(defOp, user);
         });
}

bool TreeWalker::canStackify(Operation *defOp, Operation *useOp) {
  return defOp->getNumResults() == 1 &&
         useCount.hasSingleUse(defOp->getResult(0)) &&
         isSafeToMove(defOp, useOp);
}

void stackifyRegion(Region &region, StackificationPlan &plan) {
  TreeWalker walker(region, plan);
  for (Block &block : llvm::reverse(region))
    walker.processBlock(block);
}

} // namespace mlir::wasmstack
