//===- TreeWalker.h - Stackification tree walker ----------------*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef LIB_WASMSTACK_STACKIFICATION_TREEWALKER_H
#define LIB_WASMSTACK_STACKIFICATION_TREEWALKER_H

#include "StackificationPlan.h"
#include "mlir/IR/Region.h"

namespace mlir::wasmstack {

/// Performs LLVM-style stackification of `region` in place. Walking bottom-up,
/// it moves single-use definitions immediately before their user, clones cheap
/// definitions per use and commutes operands, so that operands are evaluated
/// in stack order. Values that cannot stay on the stack are recorded in `plan`.
void stackifyRegion(Region &region, StackificationPlan &plan);

} // namespace mlir::wasmstack

#endif // LIB_WASMSTACK_STACKIFICATION_TREEWALKER_H
