//===- StackificationAnalysis.h - Stackification analysis -------*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file declares analysis utilities for stackification, including
// dependency analysis and use count tracking.
//
//===----------------------------------------------------------------------===//

#ifndef LIB_WASMSTACK_STACKIFICATION_STACKIFICATIONANALYSIS_H
#define LIB_WASMSTACK_STACKIFICATION_STACKIFICATIONANALYSIS_H

#include "mlir/IR/Operation.h"
#include "mlir/IR/Region.h"
#include "mlir/IR/Value.h"
#include "llvm/ADT/DenseMap.h"

namespace mlir::wasmstack {

/// Whether `defOp` can be moved to immediately before `insertBefore`, which
/// must follow it in the same block, without reordering observable effects.
bool isSafeToMove(Operation *defOp, Operation *insertBefore);

/// Whether cloning `op` per use is cheaper than storing its result in a local.
bool shouldRematerialize(Operation *op);

/// Number of uses of each value in a region, nested regions included.
class UseCountAnalysis {
  DenseMap<Value, unsigned> useCounts;

public:
  explicit UseCountAnalysis(Region &region) {
    region.walk([&](Operation *op) {
      for (Value operand : op->getOperands())
        ++useCounts[operand];
    });
  }

  bool hasSingleUse(Value value) const { return useCounts.lookup(value) == 1; }
};

} // namespace mlir::wasmstack

#endif // LIB_WASMSTACK_STACKIFICATION_STACKIFICATIONANALYSIS_H
