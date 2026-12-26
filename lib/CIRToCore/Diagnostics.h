//===- Diagnostics.h - Rejection of unsupported ClangIR ---------*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef LIB_CIRTOCORE_DIAGNOSTICS_H
#define LIB_CIRTOCORE_DIAGNOSTICS_H

#include "mlir/IR/Attributes.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/Types.h"

#include "llvm/ADT/Twine.h"

namespace mlir::cirtocore {

/// Reports that the input uses something the conversion does not handle and
/// returns failure.
LogicalResult unsupported(Location loc, const Twine &what);

/// Reports that the conversion does not handle `op` on values of `type`.
LogicalResult unsupportedOnType(Operation *op, Type type);

std::string describe(Type type);
std::string describe(Attribute attribute);

} // namespace mlir::cirtocore

#endif // LIB_CIRTOCORE_DIAGNOSTICS_H
