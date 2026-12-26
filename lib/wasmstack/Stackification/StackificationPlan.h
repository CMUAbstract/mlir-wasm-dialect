//===- StackificationPlan.h - Stackification planning state -----*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file defines the plan that stackification analysis produces and local
// allocation and emission consume.
//
//===----------------------------------------------------------------------===//

#ifndef LIB_WASMSTACK_STACKIFICATION_STACKIFICATIONPLAN_H
#define LIB_WASMSTACK_STACKIFICATION_STACKIFICATIONPLAN_H

#include "mlir/IR/Value.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/SetVector.h"

namespace mlir::wasmstack {

/// The SSA values that are stored in locals, in deterministic allocation
/// order. All other values live on the value stack only.
class StackificationPlan {
public:
  /// Every use of `v` reads its local.
  void requireLocal(Value v) {
    teeValues.remove(v);
    localValues.insert(v);
  }

  /// One use of `v` consumes it from the stack and the others read its local,
  /// unless `v` is already local-only.
  void requireTee(Value v) {
    if (!localValues.contains(v))
      teeValues.insert(v);
  }

  bool isLocal(Value v) const { return localValues.contains(v); }
  bool isTee(Value v) const { return teeValues.contains(v); }

  ArrayRef<Value> getLocalOrder() const { return localValues.getArrayRef(); }
  ArrayRef<Value> getTeeOrder() const { return teeValues.getArrayRef(); }

private:
  /// Disjoint: local-only takes precedence over tee.
  llvm::SetVector<Value> localValues;
  llvm::SetVector<Value> teeValues;
};

} // namespace mlir::wasmstack

#endif // LIB_WASMSTACK_STACKIFICATION_STACKIFICATIONPLAN_H
