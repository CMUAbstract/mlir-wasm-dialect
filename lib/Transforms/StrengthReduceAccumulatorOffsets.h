//===- StrengthReduceAccumulatorOffsets.h -----------------------*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef LIB_TRANSFORMS_STRENGTHREDUCEACCUMULATOROFFSETS_H
#define LIB_TRANSFORMS_STRENGTHREDUCEACCUMULATOROFFSETS_H

#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/PatternMatch.h"

namespace mlir::transforms {

/// Absorb loop-invariant additive offsets into accumulator init values.
///
/// After accumulator-based reduction, the loop body often contains:
///   addi(acc, base), addi(acc, addi(base, 4)), ...
/// where acc is an iter_arg and base is loop-invariant.
///
/// This absorbs the common base into the init:
///   new_init = old_init + base
/// and replaces each addi: delta=0 -> acc, delta!=0 -> addi(acc, delta).
void absorbInvariantIntoAccumulators(IRRewriter &rewriter, scf::ForOp forOp);

} // namespace mlir::transforms

#endif // LIB_TRANSFORMS_STRENGTHREDUCEACCUMULATOROFFSETS_H
