//===- OverflowChecks.h - Overflow checks of wide integers ------*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef LIB_CIRTOCORE_PREPARATION_OVERFLOWCHECKS_H
#define LIB_CIRTOCORE_PREPARATION_OVERFLOWCHECKS_H

#include "mlir/IR/BuiltinOps.h"

namespace mlir::cirtocore {

/// Clang widens both operands of an overflow builtin to a type that also holds
/// the result type, which takes 129 bits when signed operands meet an unsigned
/// 128-bit integer. Rewrites such checks on the narrowest type that holds the
/// operands, provided that they are constants or were widened from types that
/// are narrow enough, and expands the others to arithmetic on 128-bit integers.
void legalizeOverflowChecks(ModuleOp module);

} // namespace mlir::cirtocore

#endif // LIB_CIRTOCORE_PREPARATION_OVERFLOWCHECKS_H
