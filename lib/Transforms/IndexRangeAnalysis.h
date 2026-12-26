//===- IndexRangeAnalysis.h - Ranges of 32-bit indices ----------*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef LIB_TRANSFORMS_INDEXRANGEANALYSIS_H
#define LIB_TRANSFORMS_INDEXRANGEANALYSIS_H

#include "mlir/Analysis/DataFlow/IntegerRangeAnalysis.h"

namespace mlir::transforms {

/// Whether no value in `range` wraps around in an index, which has 32 bits in
/// WebAssembly.
inline bool fitsInIndex(const ConstantIntRanges &range) {
  return range.smin().isSignedIntN(32) && range.smax().isSignedIntN(32);
}

/// The upstream analysis infers the results of index arithmetic in 64 bits.
/// This one knows nothing about an index result that may wrap around in 32
/// bits, so that a later minsi or select cannot turn it into a wrong range.
class IndexRangeAnalysis : public dataflow::IntegerRangeAnalysis {
public:
  using IntegerRangeAnalysis::IntegerRangeAnalysis;

  LogicalResult visitOperation(
      Operation *op,
      ArrayRef<const dataflow::IntegerValueRangeLattice *> operands,
      ArrayRef<dataflow::IntegerValueRangeLattice *> results) override {
    if (failed(IntegerRangeAnalysis::visitOperation(op, operands, results)))
      return failure();
    for (dataflow::IntegerValueRangeLattice *result : results) {
      const IntegerValueRange &range = result->getValue();
      if (result->getAnchor().getType().isIndex() && !range.isUninitialized() &&
          !fitsInIndex(range.getValue()))
        setToEntryState(result);
    }
    return success();
  }
};

} // namespace mlir::transforms

#endif // LIB_TRANSFORMS_INDEXRANGEANALYSIS_H
