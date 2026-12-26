//===- LoopCarriedAggregates.h - Aggregates carried by loops ----*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef LIB_CIRTOCORE_PREPARATION_LOOPCARRIEDAGGREGATES_H
#define LIB_CIRTOCORE_PREPARATION_LOOPCARRIEDAGGREGATES_H

#include "../ABI/CIRLayout.h"

#include "mlir/IR/BuiltinOps.h"

namespace mlir::cirtocore {

/// The conversion gives each operation that produces an aggregate one frame
/// slot, which the operation overwrites whenever it is executed again. Only a
/// block argument passed along the back edge of a loop can still denote the
/// previous contents at that point. Copies such arguments at the headers of the
/// loops of a flat ClangIR module.
void copyLoopCarriedAggregates(ModuleOp module, CIRLayout &layout);

} // namespace mlir::cirtocore

#endif // LIB_CIRTOCORE_PREPARATION_LOOPCARRIEDAGGREGATES_H
