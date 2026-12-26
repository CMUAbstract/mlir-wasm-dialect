//===- TreeWalker.h - Stackification tree walker ----------------*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file declares the TreeWalker class which performs LLVM-style
// stackification by building expression trees.
//
//===----------------------------------------------------------------------===//

#ifndef LIB_WASMSTACK_STACKIFICATION_TREEWALKER_H
#define LIB_WASMSTACK_STACKIFICATION_TREEWALKER_H

#include "StackificationAnalysis.h"
#include "StackificationPlan.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/Region.h"
#include "llvm/ADT/DenseSet.h"

namespace mlir::wasmstack {

/// Performs LLVM-style stackification in place. Walking bottom-up, it moves
/// single-use definitions immediately before their user, clones cheap
/// definitions per use and commutes operands, so that operands are evaluated
/// in stack order. Values that cannot stay on the stack are recorded in the
/// plan.
class TreeWalker {
  /// Operations whose result stays on the value stack until the operation
  /// they were placed in front of consumes it.
  DenseSet<Operation *> stackifiedOps;

  /// Snapshot taken before the walk rewires any operand.
  const UseCountAnalysis &useCount;
  StackificationPlan &plan;

public:
  TreeWalker(const UseCountAnalysis &useCount, StackificationPlan &plan)
      : useCount(useCount), plan(plan) {}

  void processRegion(Region &region);

private:
  void processBlock(Block &block);
  void processOperation(Operation *op);

  void stackifyBefore(Operation *defOp, Operation *user);
  void rematerializeForUse(Operation *defOp, Operation *user,
                           unsigned operandIdx);

  /// Whether `defOp` can be moved immediately before one of the several users
  /// of `value`, which then consumes it from the stack.
  bool canUseTee(Operation *defOp, Value value);

  bool canStackify(Operation *defOp, Operation *useOp);
};

} // namespace mlir::wasmstack

#endif // LIB_WASMSTACK_STACKIFICATION_TREEWALKER_H
