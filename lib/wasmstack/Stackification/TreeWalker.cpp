//===- TreeWalker.cpp - Stackification tree walker --------------*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file implements the TreeWalker class which performs LLVM-style
// stackification by building expression trees.
//
//===----------------------------------------------------------------------===//

#include "TreeWalker.h"
#include "mlir/Dialect/WasmSSA/IR/WasmSSA.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/OpDefinition.h"
#include "llvm/ADT/STLExtras.h"

namespace mlir::wasmstack {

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

void TreeWalker::processRegion(Region &region) {
  for (Block &block : llvm::reverse(region))
    processBlock(block);
}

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
    // position this use needs, so they are conservatively local-backed.
    bool isBlockArgument = !defOp;
    if (isBlockArgument || requiresLocalBackedOperands(op) || onDemand) {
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

} // namespace mlir::wasmstack
