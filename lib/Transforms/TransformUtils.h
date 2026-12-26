//===- TransformUtils.h - Helpers shared by the passes ----------*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef LIB_TRANSFORMS_TRANSFORMUTILS_H
#define LIB_TRANSFORMS_TRANSFORMUTILS_H

#include "mlir/Analysis/AliasAnalysis.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/TypeUtilities.h"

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

/// Returns the constant behind any unrealized_conversion_casts of `v`.
inline std::optional<int64_t> getConstantIntThroughCasts(Value v) {
  if (IntegerAttr attr = getArithConstantIntegerAttr(v))
    return attr.getValue().trySExtValue();
  if (auto cast = v.getDefiningOp<UnrealizedConversionCastOp>())
    if (cast.getNumOperands() == 1)
      return getConstantIntThroughCasts(cast.getOperand(0));
  return std::nullopt;
}

/// Returns the operand of the cast defining `v` if additions and
/// multiplications distribute over that cast, and a null value otherwise.
/// They do not distribute over extsi, extui and index_casts that sign-extend,
/// because the narrow operation may wrap around.
inline Value getDistributiveCastOperand(Value v) {
  if (auto cast = v.getDefiningOp<arith::IndexCastOp>()) {
    // An index has 32 bits in WebAssembly.
    auto getWidth = [](Type type) {
      type = getElementTypeOrSelf(type);
      return type.isIndex() ? 32 : type.getIntOrFloatBitWidth();
    };
    return getWidth(cast.getIn().getType()) < getWidth(cast.getType())
               ? Value()
               : cast.getIn();
  }
  if (auto cast = v.getDefiningOp<UnrealizedConversionCastOp>())
    if (cast.getNumOperands() == 1)
      return cast.getOperand(0);
  return {};
}

inline bool isFromAlloc(Value memref) {
  return isa_and_nonnull<memref::AllocOp, memref::AllocaOp>(
      memref.getDefiningOp());
}

/// Asks `aliasAnalysis` except about globals, whose allocations it does not
/// know.
inline bool mayAlias(AliasAnalysis &aliasAnalysis, Value a, Value b) {
  auto aGlobal = a.getDefiningOp<memref::GetGlobalOp>();
  auto bGlobal = b.getDefiningOp<memref::GetGlobalOp>();
  if (aGlobal && bGlobal)
    return aGlobal.getNameAttr() == bGlobal.getNameAttr();
  if ((aGlobal && isFromAlloc(b)) || (bGlobal && isFromAlloc(a)))
    return false;
  return !aliasAnalysis.alias(a, b).isNo();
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
/// behind the ones nested in it, so that a pass sees inner loops transformed
/// before it inspects the loops around them.
template <typename OpT>
SmallVector<OpT> collectOpsInPostOrder(Operation *root) {
  SmallVector<OpT> ops;
  root->walk([&](OpT op) { ops.push_back(op); });
  return ops;
}

/// Carries the memory location of each candidate (a `loadOp`/`storeOp` pair in
/// the body of `forOp`) in a new iter_arg starting at the matching entry of
/// `initValues`. `storeAfterLoop(candidate, finalValue)` writes the value the
/// loop leaves in the iter_arg back to memory.
template <typename ForOpT, typename CandidatesT, typename StoreAfterLoopFnT>
void carryInIterArgs(RewriterBase &rewriter, ForOpT forOp,
                     CandidatesT &candidates, ArrayRef<Value> initValues,
                     StoreAfterLoopFnT storeAfterLoop) {
  unsigned numOrigIterArgs = forOp.getNumRegionIterArgs();
  auto newYieldFn = [&](OpBuilder &, Location,
                        ArrayRef<BlockArgument> accumulators) {
    SmallVector<Value> yieldValues;
    for (auto [c, accumulator] : llvm::zip_equal(candidates, accumulators)) {
      rewriter.replaceAllUsesWith(c.loadOp.getResult(), accumulator);
      // Read after the replacement: the stored value may be the load itself.
      yieldValues.push_back(c.storeOp.getValueToStore());
    }
    return yieldValues;
  };
  auto result = forOp.replaceWithAdditionalYields(
      rewriter, initValues, /*replaceInitOperandUsesInLoop=*/false, newYieldFn);
  if (failed(result))
    return;
  auto newForOp = cast<ForOpT>(*result);

  rewriter.setInsertionPointAfter(newForOp);
  for (auto [i, c] : llvm::enumerate(candidates))
    storeAfterLoop(c, newForOp.getResult(numOrigIterArgs + i));

  // replaceWithAdditionalYields moved the body, candidate ops included, into
  // the new loop.
  for (auto &c : candidates)
    rewriter.eraseOp(c.storeOp);
  for (auto &c : candidates)
    if (c.loadOp->use_empty())
      rewriter.eraseOp(c.loadOp);
}

} // namespace mlir::transforms

#endif // LIB_TRANSFORMS_TRANSFORMUTILS_H
