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
/// Memory accesses can be reordered unless they have data dependencies or one
/// of them is volatile.
struct DepInfo {
  bool readsMemory = false;
  bool writesMemory = false;
  bool hasSideEffects = false;
};

/// Decides which operations of a region can be moved or repeated without
/// changing its behavior.
class CodeMotionAnalysis {
public:
  explicit CodeMotionAnalysis(Region &region) {
    region.walk([&](Operation *op) {
      if (isa<wasmssa::LocalSetOp, wasmssa::LocalTeeOp>(op))
        writtenLocals.insert(op->getOperand(0));
    });
  }

  /// Whether cloning `op` per use is cheaper than storing its result in a
  /// local.
  bool shouldRematerialize(Operation *op) const {
    return isa<wasmssa::ConstOp>(op) || readsUnwrittenLocal(op);
  }

  /// Whether `defOp` can be moved to immediately before `insertBefore`, which
  /// must follow it in the same block, without reordering observable effects.
  bool isSafeToMove(Operation *defOp, Operation *insertBefore) const {
    return defOp->getBlock() == insertBefore->getBlock() &&
           findMoveTarget(defOp,
                          [&](Operation *op) { return op == insertBefore; });
  }

  /// Whether `defOp` can be moved to immediately before a user of `value` in
  /// the same block.
  bool isSafeToMoveToAnyUser(Operation *defOp, Value value) const {
    return findMoveTarget(defOp, [&](Operation *op) {
      return llvm::is_contained(op->getOperands(), value);
    });
  }

private:
  bool readsUnwrittenLocal(Operation *op) const {
    auto localGet = dyn_cast<wasmssa::LocalGetOp>(op);
    return localGet && !writtenLocals.contains(localGet.getLocalVar());
  }

  DepInfo queryDependencies(Operation *op) const;

  /// Returns the first operation after `defOp` that satisfies `isTarget`, or
  /// null if `defOp` cannot be moved that far.
  Operation *findMoveTarget(Operation *defOp,
                            function_ref<bool(Operation *)> isTarget) const;

  /// Recorded up front: a parameter can have a user for each case of a switch,
  /// too many to look through at each of its reads.
  DenseSet<Value> writtenLocals;
};
} // namespace

DepInfo CodeMotionAnalysis::queryDependencies(Operation *op) const {
  DepInfo info;

  if (shouldRematerialize(op))
    return info;

  // Accesses to written locals are ordered like memory accesses.
  if (isa<wasmssa::LocalSetOp, wasmssa::LocalTeeOp>(op)) {
    info.writesMemory = true;
    return info;
  }

  if (isa<wasmssa::LocalGetOp>(op)) {
    info.readsMemory = true;
    return info;
  }

  // Reporting a write keeps a volatile load ordered with every other access.
  if (auto loadOp = dyn_cast<wami::LoadOp>(op)) {
    info.readsMemory = true;
    info.writesMemory = loadOp.getIsVolatile();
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

Operation *CodeMotionAnalysis::findMoveTarget(
    Operation *defOp, function_ref<bool(Operation *)> isTarget) const {
  DepInfo defDeps = queryDependencies(defOp);
  for (Operation *crossed = defOp->getNextNode(); crossed;
       crossed = crossed->getNextNode()) {
    if (isTarget(crossed))
      return crossed;
    if (!shouldRematerialize(crossed) &&
        mayInterfere(defDeps, queryDependencies(crossed)))
      return nullptr;
  }
  return nullptr;
}

/// Values crossing a region boundary through structured control flow are read
/// from locals instead of relying on long-lived stack values. So are the
/// operands of an indirect call, whose callee is the first operand but must be
/// pushed last.
static bool requiresLocalBackedOperands(Operation *op) {
  return isa<wasmssa::BlockOp, wasmssa::LoopOp, wasmssa::IfOp,
             wasmssa::BlockReturnOp, wasmssa::BranchIfOp, wami::TryYieldOp,
             wami::CallIndirectOp>(op);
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
      : useCount(region), codeMotion(region), plan(plan) {}

  void processBlock(Block &block);

  /// Falls back to local-only storage for the planned tees whose value would
  /// not be on top of the stack when its first user consumes it.
  void demoteUnconsumableTees();

private:
  void processOperation(Operation *op);

  void stackifyBefore(Operation *defOp, Operation *user);
  void rematerializeForUse(Operation *defOp, Operation *user,
                           unsigned operandIdx);

  /// An operand must be read on demand, from a local, when a different earlier
  /// operand is not guaranteed to be on the stack already: pre-emitting it
  /// would put it below that earlier operand. A repeated operand (`%x, %x`) is
  /// exempt and keeps its tee/local.get path, unless it is cloned for each use.
  bool mustMaterializeOnDemand(Operation *op, unsigned operandIdx) const;

  /// Whether `defOp` can be moved immediately before one of the several users
  /// of `value`, which then consumes it from the stack.
  bool canUseTee(Operation *defOp, Value value) const;

  /// Whether `op` pushes a value that is still on the stack at `later`, which
  /// follows it in the same block.
  bool leavesValueOnStackAt(Operation *op, Operation *later) const;

  bool isConsumedFromStackTop(Value teeValue) const;

  bool canStackify(Operation *defOp, Operation *useOp) const;

  /// Operations whose result stays on the value stack until the operation
  /// they were placed in front of consumes it.
  DenseSet<Operation *> stackifiedOps;

  /// Snapshot taken before the walk rewires any operand.
  const UseCountAnalysis useCount;
  const CodeMotionAnalysis codeMotion;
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

bool TreeWalker::mustMaterializeOnDemand(Operation *op,
                                         unsigned operandIdx) const {
  auto earlierOperands = op->getOperands().take_front(operandIdx);
  Value operand = op->getOperand(operandIdx);
  Operation *defOp = operand.getDefiningOp();
  if (llvm::is_contained(earlierOperands, operand) &&
      !(defOp && codeMotion.shouldRematerialize(defOp)))
    return false;
  return llvm::any_of(earlierOperands, [&](Value earlier) {
    Operation *earlierDef = earlier.getDefiningOp();
    return !earlierDef || !stackifiedOps.contains(earlierDef);
  });
}

void TreeWalker::processOperation(Operation *op) {
  for (Region &region : op->getRegions())
    for (Block &block : region)
      processBlock(block);

  // Operands are visited left to right, so the definition of a later operand
  // ends up closer to `op` and is pushed last: the stack order is
  // [lhs, rhs] with rhs on top.
  for (unsigned i = 0; i < op->getNumOperands(); ++i) {
    Value operand = op->getOperand(i);
    Operation *defOp = operand.getDefiningOp();

    // Block arguments arrive on the stack at block entry, possibly not in the
    // position this use needs, so they are conservatively local-backed. A local
    // reference names a local and never is a stack value.
    bool isBlockArgument = !defOp;
    if (isBlockArgument || isa<wasmssa::LocalRefType>(operand.getType()) ||
        requiresLocalBackedOperands(op) || mustMaterializeOnDemand(op, i)) {
      plan.requireLocal(operand);
      continue;
    }

    if (canStackify(defOp, op)) {
      stackifyBefore(defOp, op);
      continue;
    }

    if (codeMotion.shouldRematerialize(defOp)) {
      // While other uses remain, the definition stays in place: some of them
      // may read its local.
      if (defOp->hasOneUse())
        stackifyBefore(defOp, op);
      else
        rematerializeForUse(defOp, op, i);
      continue;
    }

    bool isAlreadyPlanned = plan.isLocal(operand) || plan.isTee(operand);
    if (isAlreadyPlanned)
      continue;
    if (canUseTee(defOp, operand))
      plan.requireTee(operand);
    else
      plan.requireLocal(operand);
  }
}

bool TreeWalker::canUseTee(Operation *defOp, Value value) const {
  return !useCount.hasSingleUse(value) &&
         codeMotion.isSafeToMoveToAnyUser(defOp, value);
}

static Operation *getFirstUserInDefiningBlock(Value value) {
  Operation *first = nullptr;
  for (Operation *user : value.getUsers())
    if (user->getBlock() == value.getParentBlock() &&
        (!first || user->isBeforeInBlock(first)))
      first = user;
  return first;
}

bool TreeWalker::leavesValueOnStackAt(Operation *op, Operation *later) const {
  return llvm::any_of(op->getResults(), [&](Value result) {
    if (!stackifiedOps.contains(op) && !plan.isTee(result))
      return false;
    Operation *consumer = getFirstUserInDefiningBlock(result);
    return !consumer || !consumer->isBeforeInBlock(later);
  });
}

bool TreeWalker::isConsumedFromStackTop(Value teeValue) const {
  Operation *defOp = teeValue.getDefiningOp();
  Operation *user = getFirstUserInDefiningBlock(teeValue);
  if (!user || user->getOperand(0) != teeValue || defOp->getNumResults() != 1)
    return false;
  return llvm::none_of(
      llvm::make_range(std::next(defOp->getIterator()), user->getIterator()),
      [&](Operation &op) { return leavesValueOnStackAt(&op, user); });
}

void TreeWalker::demoteUnconsumableTees() {
  for (Value value : llvm::to_vector(plan.getTeeOrder()))
    if (!isConsumedFromStackTop(value))
      plan.requireLocal(value);
}

bool TreeWalker::canStackify(Operation *defOp, Operation *useOp) const {
  return defOp->getNumResults() == 1 &&
         useCount.hasSingleUse(defOp->getResult(0)) &&
         codeMotion.isSafeToMove(defOp, useOp);
}

void stackifyRegion(Region &region, StackificationPlan &plan) {
  TreeWalker walker(region, plan);
  for (Block &block : llvm::reverse(region))
    walker.processBlock(block);
  walker.demoteUnconsumableTees();
}

} // namespace mlir::wasmstack
