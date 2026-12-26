//===- TransformUtils.h - Helpers shared by the passes ----------*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef LIB_TRANSFORMS_TRANSFORMUTILS_H
#define LIB_TRANSFORMS_TRANSFORMUTILS_H

#include "mlir/Dialect/Arith/IR/Arith.h"

#include "llvm/ADT/DenseSet.h"

namespace mlir::transforms {

/// Returns the value of `v` if it is an integer arith.constant, and a null
/// attribute otherwise. Unlike m_ConstantInt, other constant-like ops do not
/// match.
inline IntegerAttr getArithConstantIntegerAttr(Value v) {
  if (auto constOp = v.getDefiningOp<arith::ConstantOp>())
    return dyn_cast<IntegerAttr>(constOp.getValue());
  return {};
}

inline bool isConstantZero(Value v) {
  IntegerAttr attr = getArithConstantIntegerAttr(v);
  return attr && attr.getValue().isZero();
}

inline bool isConstantOne(Value v) {
  IntegerAttr attr = getArithConstantIntegerAttr(v);
  return attr && attr.getValue().isOne();
}

/// Returns true if `value` is `source` or is computed from it through
/// operations nested in `body`.
inline bool dependsOnValueWithinBlock(Value value, Value source, Block *body) {
  SmallVector<Value> worklist = {value};
  DenseSet<Value> visited;
  while (!worklist.empty()) {
    Value v = worklist.pop_back_val();
    if (v == source)
      return true;
    if (!visited.insert(v).second)
      continue;
    Operation *defOp = v.getDefiningOp();
    if (defOp && body->findAncestorOpInBlock(*defOp))
      llvm::append_range(worklist, defOp->getOperands());
  }
  return false;
}

/// Returns the `OpT` operations nested under `root` with every operation
/// ahead of the ones nested in it.
template <typename OpT>
SmallVector<OpT> collectOpsInReversePostOrder(Operation *root) {
  SmallVector<OpT> ops;
  root->walk([&](OpT op) { ops.push_back(op); });
  std::reverse(ops.begin(), ops.end());
  return ops;
}

} // namespace mlir::transforms

#endif // LIB_TRANSFORMS_TRANSFORMUTILS_H
